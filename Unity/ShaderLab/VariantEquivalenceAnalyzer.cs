using Ruri.ShaderTools.Pipeline.Batching;
using static Ruri.ShaderTools.Unity.ShaderLab.ShaderLabKeywordDisposition;
using KeywordGroup = Ruri.ShaderTools.Unity.ShaderLab.VariantKeywordPragmas.KeywordGroup;

namespace Ruri.ShaderTools.Unity.ShaderLab;

/// <summary>
/// Narrows D3D11 pragma masks only. The catalog, stage keyword universes, original
/// catch-alls and all bodies stay intact. A scoped-out dimension selects its
/// explicit off row for every represented assignment of the remaining keywords.
/// </summary>
internal static class VariantEquivalenceAnalyzer
{
    // Bits follow EnumerateProgramSlots (V, F, G). All arrays below are in
    // pipeline order (V, optional G, F), including the reported statistics.
    internal const int Vertex = 1, Fragment = 2, Geometry = 4;
    internal const int Shared = Vertex | Fragment, VGF = Shared | Geometry;

    private sealed record Dimension(int Group, string[] Names, HashSet<ushort> Indices)
    {
        public int States => Indices.Count + 1;
    }

    internal static bool ScopeSharedGroups(UnitySerializedPass pass, List<string> names,
        List<KeywordGroup> groups, ShaderLabPassDirectives directives)
    {
        var report = directives.ReportStageStatistics;
        bool geometry = pass.ProgGeometry?.SubPrograms.Count > 0;
        int full = geometry ? VGF : Shared;
        int[] bits = geometry ? [Vertex, Geometry, Fragment] : [Vertex, Fragment];
        string[] labels = geometry ? ["Vertex", "Geometry", "Fragment"] : ["Vertex", "Fragment"];
        var slots = labels.Select(label => pass.GetProgramSlot(label)!).ToArray();
        var routes = slots.Select(slot => LegacyDx11VariantRouting.BuildStage(slot.SubPrograms)).ToArray();
        var indices = routes[0].Keywords.ToDictionary(index => names[index], StringComparer.Ordinal);
        var dimensions = groups.Select((group, index) => (group, index))
            .Where(pair => pair.group.StageMask == full)
            .Select(pair => new Dimension(pair.index, pair.group.Keywords.ToArray(),
                pair.group.Keywords.Select(name => indices[name]).ToHashSet())).ToArray();
        var originalPragmas = report is null ? null : bits.Select(bit => PragmaVariants(bit, false)).ToArray();

        // Scoping can introduce a pragma wrapper and move all inline bodies.
        if (slots.SelectMany(slot => slot.SubPrograms).Any(row => row.SourceCode is { } body
            && (body.Contains("__LINE__", StringComparison.Ordinal)
                || (geometry && (body.Contains('#') || body.Contains('\\'))))))
            return Skip(MacroDependency);

        IEnumerable<int> LocalGroupSizes(int stage)
            => groups.Where(group => group.StageMask == stage).Select(group => group.Keywords.Count);

        IEnumerable<LegacyDx11VariantRouting.GeometryFamily>? families = null;
        if (geometry)
        {
            families = LegacyDx11VariantRouting.ProveGeometryFamilies(names, routes[0], routes[1], routes[2],
                LocalGroupSizes(Vertex), LocalGroupSizes(Geometry), LocalGroupSizes(Fragment));
            if (families is null) return Skip(UnprovenRouting);
        }
        else if (LegacyDx11VariantRouting.ProveFamilies(names, routes[0], routes[1],
            LocalGroupSizes(Vertex), LocalGroupSizes(Fragment)) is null)
            return Skip(UnprovenRouting);

        var writer = new BatchOptionWriter(256 * 1024, requireCompleteCollections: true);
        var stages = new Stage[slots.Length];
        for (int s = 0; s < slots.Length; s++)
        {
            if (Stage.Read(slots[s], writer) is not { } stage) return Skip(UnavailableProgram);
            stages[s] = stage;
        }

        if (families is not null)
        {
            // Previously even a GS-local group was declared on all stages.
            // Check the two stages that would lose visibility of its macros.
            var local = groups.Where(g => g.StageMask == Geometry).SelectMany(g => g.Keywords).ToArray();
            if (local.Any(IsProtected)) return Skip(ProtectedKeyword);
            if (local.Length > 0 && (stages[0].DependsOn(local) || stages[2].DependsOn(local)))
                return Skip(MacroDependency);
            if (!LegacyDx11GeometryInterfaceLinker.ValidateForScoping(families))
                return Skip(UnprovenGeometryInterface);
        }

        var decisions = stages.Select(stage => dimensions.Select(stage.Check).ToArray()).ToArray();
        var counts = stages.Select(stage => stage.Count).ToArray();
        var masks = new int[dimensions.Length];
        var interchangeable = new List<int>();
        for (int i = 0; i < dimensions.Length; i++)
        {
            int required = 0;
            for (int s = 0; s < stages.Length; s++)
                if (decisions[s][i] != RemovedFromStage) required |= bits[s];
            if (required == 0) interchangeable.Add(i);
            else Assign(i, required);
        }

        // Forced assignments are priced first. Every interchangeable dimension
        // must retain exactly one binding, even if every body was identical.
        var prices = UnitCosts(directives.VariantCostProfile, stages);
        var states = interchangeable.Select(i => dimensions[i].States).ToArray();
        var bindings = geometry
            ? ChooseGeometryBindings(counts[0], counts[1], counts[2], states, prices[0], prices[1], prices[2])
            : ChooseVertexBindings(counts[0], counts[1], states, prices[1] / prices[0])?
                .Select(keep => keep ? Vertex : Fragment).ToArray();
        if (bindings is null) return Skip(UnprovenRouting);
        for (int j = 0; j < interchangeable.Count; j++)
            Assign(interchangeable[j], bindings[j]);

        // Each projected row is program-identical to its original partner in
        // the proven family. The selected labels themselves need not still match.
        for (int s = 0; s < stages.Length; s++)
            if (!stages[s].Verify(dimensions, decisions[s], counts[s])) return Skip(UnprovenRouting);

        for (int i = 0; i < dimensions.Length; i++)
        {
            int index = dimensions[i].Group;
            groups[index] = groups[index] with { StageMask = masks[i] };
        }
        for (int s = 0; s < stages.Length; s++)
            Report(s, stages[s].DistinctPrograms, counts[s], decisions[s], prices[s]);
        return true;

        void Assign(int i, int required)
        {
            // No two-stage suffix and no duplicate declaration. If two stages
            // require the group, the third must keep it too.
            int mask = required is Vertex or Geometry or Fragment ? required : full;
            masks[i] = mask;
            for (int s = 0; s < stages.Length; s++)
            {
                if ((mask & bits[s]) == 0)
                    counts[s] /= dimensions[i].States;
                else if (decisions[s][i] == RemovedFromStage)
                    decisions[s][i] = mask == full ? UnsupportedStageMask : KeptForKeywordSpace;
            }
        }

        bool Skip(ShaderLabKeywordDisposition reason)
        {
            if (report is not null)
            {
                var skipped = Enumerable.Repeat(reason, dimensions.Length).ToArray();
                for (int s = 0; s < slots.Length; s++)
                    Report(s, null, slots[s].SubPrograms.Count, skipped);
            }
            return false;
        }

        long? PragmaVariants(int stage, bool scoped)
        {
            long product = 1;
            foreach (var group in groups)
            {
                // Before GS scoping, pair-only and GS-only groups are global.
                int mask = group.StageMask;
                if (geometry && !scoped && mask is not (Vertex or Fragment)) mask = full;
                if ((mask & stage) == 0) continue;
                long states = group.Keywords.Count + 1L;
                if (product > long.MaxValue / states) return null;
                product *= states;
            }
            return product;
        }

        void Report(int s, int? distinct, int projected, ShaderLabKeywordDisposition[] results, double? unitCost = null)
            => report?.Invoke(new(labels[s], slots[s].SubPrograms.Count, distinct, projected,
                dimensions.Select((d, i) => new ShaderLabKeywordDecision(Array.AsReadOnly(d.Names), results[i])).ToArray())
            {
                OriginalPragmaVariants = originalPragmas![s],
                ProjectedPragmaVariants = PragmaVariants(bits[s], unitCost is not null),
                EstimatedCompileCost = unitCost * projected is double cost && double.IsFinite(cost) ? cost : null,
            });
    }

    private const int LegacyWeight = 4, MaxHeuristicWeight = 8;
    private const int LegacyExactLimit = 12, MaxVertexGrowth = 2, MaxExtraVertices = 128;

    private static double[] UnitCosts(ShaderLabVariantCostProfile? profile, Stage[] stages)
    {
        bool geometry = stages.Length == 3;
        if (profile is { VertexRetention: > 0 and <= 1, FragmentRetention: > 0 and <= 1 }
            && (!geometry || profile.GeometryRetention is > 0 and <= 1))
        {
            double vertex = profile.VertexUnitCost * profile.VertexRetention;
            double fragment = profile.FragmentUnitCost * profile.FragmentRetention;
            double gs = (profile.GeometryUnitCost ?? 0) * profile.GeometryRetention;
            double[] prices = geometry ? [vertex, gs, fragment] : [vertex, fragment];
            if (prices.All(price => double.IsFinite(price) && price > 0)) return prices;
        }

        // Bound the influence of source length. Geometry can range from a tiny
        // passthrough to an expensive unrolled stream emitter.
        double Estimate(Stage stage, int min) =>
            Math.Clamp(stage.MeanBodyLength / stages[0].MeanBodyLength, min, MaxHeuristicWeight);
        double ps = Estimate(stages[^1], LegacyWeight);
        return geometry ? [1, Estimate(stages[1], 1), ps] : [1, ps];
    }

    // Both counts include all interchangeable groups. With total state product S,
    // assigning product X to VS gives (vertexCount / S * X, fragmentCount / X).
    internal static bool[]? ChooseVertexBindings(int vertexCount, int fragmentCount, int[] states,
        double fragmentWeight = LegacyWeight)
    {
        if (states.Length == 0) return [];
        long total = 1;
        foreach (int size in states)
        {
            if (size < 2 || total > Math.Min(vertexCount, fragmentCount) / size) return null;
            total *= size;
        }
        if (vertexCount % total != 0 || fragmentCount % total != 0) return null;
        int baseVertices = vertexCount / (int)total;

        // Every reachable product divides S. S fits in an Int32, so there are at
        // most 30 groups. Adding bits low to high keeps the smallest original mask
        // for each product, including ties between differently sized groups.
        var masks = new Dictionary<int, int> { [1] = 0 };
        for (int i = 0; i < states.Length; i++)
            foreach (var (product, mask) in masks.ToArray())
                masks.TryAdd(product * states[i], mask | (1 << i));

        // Anchor the budget to the previous allocator, including its large-pass
        // fallback. Frozen VS pragma space also grows by exactly X / legacyX,
        // even when sparse catalogs have fewer rows than the pragma product.
        int legacyVertices = states.Length <= LegacyExactLimit
            ? baseVertices * BestProduct(LegacyWeight, vertexCount)
            : LegacyGreedyVertices(vertexCount, fragmentCount, states);
        long budget = VertexBudget(vertexCount, legacyVertices);

        // A larger ratio cannot change the ordering for Int32 row counts, even
        // when division of two finite measured prices overflowed to infinity.
        int selected = masks[BestProduct(Math.Min(fragmentWeight, int.MaxValue), budget)];
        var keep = new bool[states.Length];
        for (int i = 0; i < keep.Length; i++) keep[i] = (selected & (1 << i)) != 0;
        return keep;

        int BestProduct(double weight, long vertexBudget)
        {
            double bestCost = double.PositiveInfinity;
            int best = 1;
            foreach (int product in masks.Keys)
            {
                int vertices = baseVertices * product;
                if (vertices > vertexBudget) continue;
                double cost = vertices + weight * (fragmentCount / product);
                // Larger product means fewer fragments for the same cost.
                if (cost < bestCost || (cost == bestCost && product > best))
                {
                    bestCost = cost;
                    best = product;
                }
            }
            return best;
        }
    }

    private static long VertexBudget(int vertexCount, int baseline)
        => Math.Min(vertexCount, Math.Min((long)MaxVertexGrowth * baseline, (long)baseline + MaxExtraVertices));

    // For total interchangeable product S, VS and GS products X and Y determine
    // the FS product S/(XY). Store one deterministic assignment per reachable
    // pair. At most 30 dimensions fit in the catalog, using two bits each.
    internal static int[]? ChooseGeometryBindings(int vertices, int geometries, int fragments, int[] states,
        double vertexCost, double geometryCost, double fragmentCost)
    {
        if (states.Length == 0) return [];
        int limit = Math.Min(vertices, Math.Min(geometries, fragments));
        int total = 1;
        foreach (int size in states)
        {
            if (size < 2 || total > limit / size) return null;
            total *= size;
        }
        if (vertices % total != 0 || geometries % total != 0 || fragments % total != 0) return null;

        var products = new Dictionary<(int V, int G), long> { [(1, 1)] = 0 };
        for (int i = 0; i < states.Length; i++)
        {
            // Leaving the existing entry untouched assigns this group to FS.
            foreach (var ((v, g), code) in products.ToArray())
            {
                Add((v, g * states[i]), code | (1L << (2 * i)));
                Add((v * states[i], g), code | (2L << (2 * i)));
            }
        }

        // No legacy geometry allocator existed. Use the same fixed-price
        // reference as direct passes, pricing GS and FS equally for the cap.
        int baseline = Best(1, LegacyWeight, LegacyWeight, vertices).Vertices;
        // Scale extreme finite costs together so row multiplication cannot overflow.
        int power = Math.Max(0, Math.ILogB(Math.Max(vertexCost, Math.Max(geometryCost, fragmentCost))) - 980);
        long chosen = Best(Math.ScaleB(vertexCost, -power), Math.ScaleB(geometryCost, -power),
            Math.ScaleB(fragmentCost, -power), VertexBudget(vertices, baseline)).Code;
        return Enumerable.Range(0, states.Length).Select(i => ((chosen >> (2 * i)) & 3) switch
        {
            0 => Fragment, 1 => Geometry, _ => Vertex,
        }).ToArray();

        void Add((int V, int G) pair, long code)
        {
            if (!products.TryGetValue(pair, out long old) || code < old) products[pair] = code;
        }

        (int Vertices, long Code) Best(double vc, double gc, double fc, long budget)
        {
            var best = (double.PositiveInfinity, int.MaxValue, int.MaxValue, long.MaxValue);
            int selected = 0;
            foreach (var ((x, y), code) in products)
            {
                int v = vertices / total * x;
                if (v > budget) continue;
                int g = geometries / total * y, f = fragments / (x * y);
                var candidate = (v * vc + g * gc + f * fc, f, g, code);
                if (candidate.CompareTo(best) >= 0) continue;
                best = candidate;
                selected = v;
            }
            return (selected, best.Item4);
        }
    }

    private static int LegacyGreedyVertices(int vertices, int fragments, int[] states)
    {
        foreach (int size in states.OrderDescending())
        {
            if (vertices <= (long)LegacyWeight * fragments) fragments /= size;
            else vertices /= size;
        }
        return vertices;
    }

    private readonly record struct Layout(byte[] Bytes)
    {
        public bool Equals(Layout other) => Bytes.AsSpan().SequenceEqual(other.Bytes);
        public override int GetHashCode()
        {
            var hash = new HashCode();
            hash.AddBytes(Bytes);
            return hash.ToHashCode();
        }
    }

    private readonly record struct ProgramKey(string Body, sbyte Type, sbyte Tier, long Requirements,
        string Extension, Layout Parameters, uint? UnresolvedBlob);

    private sealed class Stage
    {
        private readonly List<(ushort[] Keywords, int Program)> _rows = [];
        private readonly HashSet<string> _bodies = new(StringComparer.Ordinal);
        private long _bodyLength;
        public int Count => _rows.Count;
        public double MeanBodyLength => (double)_bodyLength / Count;
        public int DistinctPrograms { get; private set; }

        public static Stage? Read(UnitySerializedProgram program, BatchOptionWriter writer)
        {
            var stage = new Stage();
            var programs = new Dictionary<ProgramKey, int>();
            try
            {
                // Common parameters are identical by construction within this slot.
                // Require them to be readable, then compare every per-row layout.
                writer.EncodeSymbols(program.CommonParameters);
                bool partialCommon = program.CommonParameters.ConstantBufferParameters.Any(cb => cb.IsPartialCB);
                foreach (var row in program.SubPrograms)
                {
                    if (!row.Success || !string.Equals(row.SourceLanguage, "hlsl", StringComparison.OrdinalIgnoreCase)
                        || string.IsNullOrWhiteSpace(row.SourceCode) || row.Parameters is null)
                        return null;

                    // Includes the final linked entry point, IO semantics, interpolation,
                    // resource declarations and executable code. Match WriteBody exactly.
                    string body = TextLines.TrimTrailingWhitespace(row.SourceCode);
                    stage._bodyLength += body.Length;
                    var parameters = row.Parameters;
                    var layout = new Layout(writer.EncodeSymbols(parameters).ToArray());
                    // Empty tables and partial constant buffers can leave layout
                    // information in an external blob, even with other bindings present.
                    bool empty = parameters.GetResourceBindingCount() == 0 && parameters.ConstantBufferParameters.Count == 0
                        && parameters.VectorParameters.Count == 0 && parameters.MatrixParameters.Count == 0
                        && parameters.DescriptorSetParameters.Count == 0;
                    bool unresolved = empty || partialCommon || parameters.ConstantBufferParameters.Any(cb => cb.IsPartialCB);
                    var key = new ProgramKey(body, row.GpuProgramType, row.ShaderHardwareTier, row.ShaderRequirements,
                        row.SourceFileExtension, layout, unresolved ? row.ParameterBlobIndex : null);
                    if (!programs.TryGetValue(key, out int id))
                    {
                        programs.Add(key, id = programs.Count);
                        stage._bodies.Add(body);
                    }
                    stage._rows.Add((row.KeywordIndices.Order().ToArray(), id));
                }
            }
            catch (Exception e) when (e is NotSupportedException or NullReferenceException)
            {
                // Oversized or malformed symbol tables must not break an existing export.
                return null;
            }
            stage.DistinctPrograms = programs.Count;
            return stage;
        }

        public ShaderLabKeywordDisposition Check(Dimension dimension)
        {
            if (dimension.Names.Any(IsProtected)) return ProtectedKeyword;
            if (Count % dimension.States != 0) return IncompleteCoverage;
            if (DependsOn(dimension.Names)) return MacroDependency;
            return Project(dimension.Indices, dimension.States);
        }

        public bool DependsOn(string[] names)
            => _bodies.Any(body => body.Contains('#') || body.Contains('\\')
                || body.Contains("__FILE__", StringComparison.Ordinal)
                || names.Any(name => ContainsIdentifier(body, name)));

        public bool Verify(Dimension[] dimensions, ShaderLabKeywordDisposition[] decisions, int expected)
        {
            if (expected == Count) return true;
            var removed = new HashSet<ushort>();
            for (int i = 0; i < dimensions.Length; i++)
                if (decisions[i] == RemovedFromStage) removed.UnionWith(dimensions[i].Indices);
            return expected > 0 && Count % expected == 0 && Project(removed, Count / expected) == RemovedFromStage;
        }

        private ShaderLabKeywordDisposition Project(HashSet<ushort> removed, int states)
        {
            var buckets = new Dictionary<string, (int Program, int Count)>(StringComparer.Ordinal);
            foreach (var (keywords, program) in _rows)
            {
                string key = string.Join(",", keywords.Where(index => !removed.Contains(index)));
                if (buckets.TryGetValue(key, out var existing) && existing.Program != program)
                    return DifferentPrograms;
                buckets[key] = (program, existing.Count + 1);
            }
            // Original conditions are unique, and members of a recovered group
            // never co-occur. The full cardinality therefore witnesses every state,
            // including off. Entirely absent buckets still use the same catch-all.
            return buckets.Values.All(bucket => bucket.Count == states) ? RemovedFromStage : IncompleteCoverage;
        }
    }

    private static bool IsProtected(string name)
        => name.StartsWith("UNITY_", StringComparison.Ordinal) || name.StartsWith("SHADER_", StringComparison.Ordinal)
            || name.Contains("STEREO", StringComparison.Ordinal) || name.Contains("INSTANCING", StringComparison.Ordinal)
            || name.StartsWith("XR_", StringComparison.Ordinal) || name.StartsWith("VR_", StringComparison.Ordinal);

    private static bool ContainsIdentifier(ReadOnlySpan<char> body, string name)
    {
        static bool IsIdentifier(char c) => char.IsAsciiLetterOrDigit(c) || c == '_';
        int offset = 0;
        while (body[offset..].IndexOf(name, StringComparison.Ordinal) is int index && index >= 0)
        {
            int start = offset + index;
            offset = start + name.Length;
            if ((start == 0 || !IsIdentifier(body[start - 1])) && (offset == body.Length || !IsIdentifier(body[offset])))
                return true;
        }
        return false;
    }
}
