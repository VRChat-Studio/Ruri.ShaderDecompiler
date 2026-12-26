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
        List<KeywordGroup> groups, Action<ShaderLabStageStatistics>? report)
    {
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
        bool[] keepOnVertex = ChooseVertexBindings(vertexCount, fragmentCount,
            interchangeable.Select(i => dimensions[i].States).ToArray());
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
        Report("Vertex", vs.Count, vs.DistinctPrograms, vertexCount, v);
        Report("Fragment", ps.Count, ps.DistinctPrograms, fragmentCount, f);

        void Skip(ShaderLabKeywordDisposition reason)
        {
            if (report is null) return;
            var decisions = Enumerable.Repeat(reason, dimensions.Length).ToArray();
            int vc = pass.ProgVertex.SubPrograms.Count, fc = pass.ProgFragment.SubPrograms.Count;
            Report("Vertex", vc, null, vc, decisions);
            Report("Fragment", fc, null, fc, decisions);
        }

        void Report(string stage, int original, int? distinct, int projected, ShaderLabKeywordDisposition[] decisions)
            => report?.Invoke(new(stage, original, distinct, projected, dimensions.Select((d, i) =>
                new ShaderLabKeywordDecision(Array.AsReadOnly(d.Names), decisions[i])).ToArray()));
    }

    // Relative compile costs are a heuristic. Both input counts still include
    // every interchangeable dimension. Keeping a group on VS divides the PS count.
    internal static bool[] ChooseVertexBindings(int vertexCount, int fragmentCount, int[] states)
    {
        const long FragmentWeight = 4;
        const int ExactLimit = 12;
        var keep = new bool[states.Length];
        if (states.Length > ExactLimit)
        {
            // Make the largest decisions first, removing each group from the
            // currently more expensive stage. Stable ordering breaks size ties.
            foreach (int i in Enumerable.Range(0, states.Length).OrderByDescending(i => states[i]))
            {
                keep[i] = vertexCount <= FragmentWeight * fragmentCount;
                if (keep[i]) fragmentCount /= states[i];
                else vertexCount /= states[i];
            }
            return keep;
        }

        long bestCost = long.MaxValue;
        int bestMask = 0, bestFragments = int.MaxValue;
        for (int mask = 0; mask < (1 << states.Length); mask++)
        {
            int vs = vertexCount, ps = fragmentCount;
            for (int i = 0; i < states.Length; i++)
            {
                if ((mask & (1 << i)) != 0) ps /= states[i];
                else vs /= states[i];
            }
            long cost = vs + FragmentWeight * ps;
            if (cost < bestCost || (cost == bestCost && ps < bestFragments))
            {
                bestCost = cost;
                bestFragments = ps;
                bestMask = mask;
            }
        }
        for (int i = 0; i < keep.Length; i++) keep[i] = (bestMask & (1 << i)) != 0;
        return keep;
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
        public int Count => _rows.Count;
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
