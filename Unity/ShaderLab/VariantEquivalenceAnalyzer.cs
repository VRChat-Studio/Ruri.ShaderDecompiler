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
    // EnumerateProgramSlots orders a direct graphics pass vertex first.
    private const int Vertex = 1, Fragment = 2;
    internal const int Shared = Vertex | Fragment;

    private sealed record Dimension(int Group, string[] Names, HashSet<ushort> Indices)
    {
        public int States => Indices.Count + 1;
    }

    internal static void ScopeSharedGroups(UnitySerializedPass pass, List<string> names,
        List<KeywordGroup> groups, ShaderLabPassDirectives directives)
    {
        var report = directives.ReportStageStatistics;
        long? vertexPragmas = report is null ? null : PragmaVariants(Vertex);
        long? fragmentPragmas = report is null ? null : PragmaVariants(Fragment);
        var vertex = LegacyDx11VariantRouting.BuildStage(pass.ProgVertex!.SubPrograms);
        var fragment = LegacyDx11VariantRouting.BuildStage(pass.ProgFragment!.SubPrograms);
        var indices = vertex.Keywords.ToDictionary(index => names[index], StringComparer.Ordinal);
        var dimensions = groups.Select((group, index) => (group, index))
            .Where(pair => pair.group.StageMask == Shared)
            .Select(pair => new Dimension(pair.index, pair.group.Keywords.ToArray(),
                pair.group.Keywords.Select(name => indices[name]).ToHashSet())).ToArray();

        // Scoping either stage can introduce the D3D11 pragma wrapper and move
        // every inline body in this pass, even those of the untouched stage.
        var rows = pass.ProgVertex.SubPrograms.Concat(pass.ProgFragment.SubPrograms);
        if (rows.Any(row => row.SourceCode?.Contains("__LINE__", StringComparison.Ordinal) == true))
        {
            Skip(MacroDependency);
            return;
        }

        IEnumerable<int> LocalGroupSizes(int stage)
            => groups.Where(group => group.StageMask == stage).Select(group => group.Keywords.Count);

        // Reject ambiguous conditions and passes that might rely on the external
        // build filter to supply a partner for an otherwise missing projection.
        if (rows.Any(p => p.KeywordIndices.Distinct().Count() != p.KeywordIndices.Count)
            || LegacyDx11VariantRouting.ProveFamilies(names, vertex, fragment,
                LocalGroupSizes(Vertex), LocalGroupSizes(Fragment)) is null)
        {
            Skip(UnprovenRouting);
            return;
        }

        var writer = new BatchOptionWriter(256 * 1024, requireCompleteCollections: true);
        var vs = Stage.Read(pass.ProgVertex, writer);
        var ps = Stage.Read(pass.ProgFragment, writer);
        if (vs is null || ps is null)
        {
            Skip(UnavailableProgram);
            return;
        }

        var v = dimensions.Select(vs.Check).ToArray();
        var f = dimensions.Select(ps.Check).ToArray();
        int vertexCount = vs.Count, fragmentCount = ps.Count;
        var interchangeable = new List<int>();
        for (int i = 0; i < dimensions.Length; i++)
        {
            if (v[i] == RemovedFromStage && f[i] == RemovedFromStage)
                interchangeable.Add(i);
            else if (v[i] == RemovedFromStage)
                vertexCount /= dimensions[i].States;
            else if (f[i] == RemovedFromStage)
                fragmentCount /= dimensions[i].States;
        }

        // Keep each interchangeable group bound on exactly one stage. Price the
        // remaining choices after accounting for all forced stage assignments.
        var (vertexCost, fragmentCost) = UnitCosts(directives.VariantCostProfile, vs, ps);
        var keepOnVertex = ChooseVertexBindings(vertexCount, fragmentCount,
            interchangeable.Select(i => dimensions[i].States).ToArray(), fragmentCost / vertexCost);
        if (keepOnVertex is null)
        {
            Skip(UnprovenRouting);
            return;
        }
        for (int j = 0; j < interchangeable.Count; j++)
        {
            int i = interchangeable[j];
            if (keepOnVertex[j])
            {
                v[i] = KeptForKeywordSpace;
                fragmentCount /= dimensions[i].States;
            }
            else
            {
                f[i] = KeptForKeywordSpace;
                vertexCount /= dimensions[i].States;
            }
        }

        if (!vs.Verify(dimensions, v, vertexCount) || !ps.Verify(dimensions, f, fragmentCount))
        {
            Skip(UnprovenRouting);
            return;
        }

        for (int i = 0; i < dimensions.Length; i++)
        {
            int index = dimensions[i].Group;
            // There is deliberately no empty mask, even when both stages agree.
            int mask = v[i] == RemovedFromStage ? Fragment : f[i] == RemovedFromStage ? Vertex : Shared;
            groups[index] = groups[index] with { StageMask = mask };
        }
        Report(Vertex, vs.Count, vs.DistinctPrograms, vertexCount, v, vertexCost);
        Report(Fragment, ps.Count, ps.DistinctPrograms, fragmentCount, f, fragmentCost);

        void Skip(ShaderLabKeywordDisposition reason)
        {
            if (report is null) return;
            var decisions = Enumerable.Repeat(reason, dimensions.Length).ToArray();
            int vc = pass.ProgVertex.SubPrograms.Count, fc = pass.ProgFragment.SubPrograms.Count;
            Report(Vertex, vc, null, vc, decisions);
            Report(Fragment, fc, null, fc, decisions);
        }

        long? PragmaVariants(int stage)
        {
            long product = 1;
            foreach (var group in groups)
            {
                if ((group.StageMask & stage) == 0) continue;
                long states = group.Keywords.Count + 1L;
                if (product > long.MaxValue / states) return null;
                product *= states;
            }
            return product;
        }

        void Report(int stage, int original, int? distinct, int projected, ShaderLabKeywordDisposition[] decisions,
            double? unitCost = null)
            => report?.Invoke(new(stage == Vertex ? "Vertex" : "Fragment", original, distinct, projected,
                dimensions.Select((d, i) => new ShaderLabKeywordDecision(Array.AsReadOnly(d.Names), decisions[i])).ToArray())
            {
                OriginalPragmaVariants = stage == Vertex ? vertexPragmas : fragmentPragmas,
                ProjectedPragmaVariants = PragmaVariants(stage),
                EstimatedCompileCost = unitCost * projected is double cost && double.IsFinite(cost) ? cost : null,
            });
    }

    private const int LegacyWeight = 4, MaxHeuristicWeight = 8;
    private const int LegacyExactLimit = 12, MaxVertexGrowth = 2, MaxExtraVertices = 128;

    private static (double Vertex, double Fragment) UnitCosts(ShaderLabVariantCostProfile? profile, Stage vs, Stage ps)
    {
        if (profile is { VertexRetention: > 0 and <= 1, FragmentRetention: > 0 and <= 1 })
        {
            double vertex = profile.VertexUnitCost * profile.VertexRetention;
            double fragment = profile.FragmentUnitCost * profile.FragmentRetention;
            if (double.IsFinite(vertex) && vertex > 0 && double.IsFinite(fragment) && fragment > 0)
                return (vertex, fragment);
        }

        // Count every catalog row, including repeated bodies. Text size is only a
        // weak proxy for compiler work, so bound its influence in both directions.
        return (1, Math.Clamp(ps.MeanBodyLength / vs.MeanBodyLength, LegacyWeight, MaxHeuristicWeight));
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
        long budget = Math.Min(vertexCount, Math.Min((long)MaxVertexGrowth * legacyVertices,
            (long)legacyVertices + MaxExtraVertices));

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
            if (_bodies.Any(body => body.Contains('#') || body.Contains('\\')
                || body.Contains("__FILE__", StringComparison.Ordinal)
                || dimension.Names.Any(name => ContainsIdentifier(body, name))))
                return MacroDependency;
            return Project(dimension.Indices, dimension.States);
        }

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
