using Ruri.ShaderTools.Pipeline.Batching;

namespace Ruri.ShaderTools.Unity.ShaderLab;

internal sealed record StageRowGroup(string Key, List<UnitySerializedSubProgram> Members, bool IsEquivalent)
{
    public UnitySerializedSubProgram Representative => Members[0];
    public IEnumerable<UnitySerializedSubProgram> EmittedRows => IsEquivalent && Members.Count > 1 ? Members.Take(1) : Members;
}

internal sealed record CanonicalStage(List<StageRowGroup> Groups, string? Diagnostic)
{
    public IEnumerable<UnitySerializedSubProgram> Representatives => Groups.Select(group => group.Representative);
}

internal static class LegacyDx11StageRowCanonicalizer
{
    internal static CanonicalStage Canonicalize(UnitySerializedProgram program)
    {
        var groups = new List<StageRowGroup>();
        string? diagnostic = null;
        BatchOptionWriter? writer = null;
        bool partialCommon = false;
        foreach (var group in program.SubPrograms.GroupBy(row => string.Join(",", row.KeywordIndices.Order()), StringComparer.Ordinal))
        {
            var members = group.ToList();
            var indices = members[0].KeywordIndices;
            // The key preserves multiplicity, so this check covers every member.
            bool valid = indices.Count == indices.Distinct().Count();
            if (!valid) diagnostic = "DUPLICATE_KEYWORD_INDEX";
            else if (members.Count > 1 && !Equivalent(members))
            {
                valid = false;
                diagnostic ??= "DUPLICATE_VARIANT_CONDITION: source selection is ambiguous";
            }
            groups.Add(new(group.Key, members, valid));
        }
        return new(groups, diagnostic);

        bool Equivalent(List<UnitySerializedSubProgram> members)
        {
            var first = members[0];
            if (members.Any(row => !row.Success || !string.Equals(row.SourceLanguage, "hlsl", StringComparison.OrdinalIgnoreCase)
                || string.IsNullOrWhiteSpace(row.SourceCode) || row.Parameters is null
                || !string.Equals(row.SourceCode, first.SourceCode, StringComparison.Ordinal)
                || row.BlobIndex != first.BlobIndex || row.ParameterBlobIndex != first.ParameterBlobIndex
                || row.GpuProgramType != first.GpuProgramType
                || row.ShaderHardwareTier != first.ShaderHardwareTier || row.ShaderRequirements != first.ShaderRequirements
                || row.SourceFileExtension != first.SourceFileExtension || row.Parameters.DebugName != first.Parameters.DebugName))
                return false;

            try
            {
                if (writer is null)
                {
                    var candidate = new BatchOptionWriter(256 * 1024, requireCompleteCollections: true);
                    partialCommon = ParameterLayout.ReadCommon(program, candidate);
                    writer = candidate;
                }
                var layout = ParameterLayout.Read(first, partialCommon, writer);
                return members.Skip(1).All(row => ParameterLayout.Read(row, partialCommon, writer) == layout);
            }
            catch (Exception e) when (e is NotSupportedException or NullReferenceException)
            {
                // Malformed or oversized tables cannot establish equality.
                return false;
            }
        }
    }

    // Called only after every stage has been validated. Unpaired groups have no update.
    internal static int Commit(IEnumerable<StageRowGroup> groups, IReadOnlyDictionary<UnitySerializedSubProgram, string> updates)
    {
        var changed = new HashSet<UnitySerializedSubProgram>(ReferenceEqualityComparer.Instance);
        foreach (var group in groups)
        {
            if (!updates.TryGetValue(group.Representative, out string? source)) continue;
            foreach (var member in group.Members)
                if (member.SourceCode != source && changed.Add(member))
                    member.SourceCode = source;
        }
        return changed.Count;
    }
}

// Shared by exact duplicate detection and the less restrictive cross-condition pragma projection.
internal readonly record struct ParameterLayout(byte[] Bytes, uint? UnresolvedBlob)
{
    internal static bool ReadCommon(UnitySerializedProgram program, BatchOptionWriter writer)
    {
        writer.EncodeSymbols(program.CommonParameters);
        return program.CommonParameters.ConstantBufferParameters.Any(cb => cb.IsPartialCB);
    }

    internal static ParameterLayout Read(UnitySerializedSubProgram row, bool partialCommon, BatchOptionWriter writer)
    {
        var parameters = row.Parameters;
        var bytes = writer.EncodeSymbols(parameters).ToArray();
        bool empty = parameters.GetResourceBindingCount() == 0 && parameters.ConstantBufferParameters.Count == 0
            && parameters.VectorParameters.Count == 0 && parameters.MatrixParameters.Count == 0
            && parameters.DescriptorSetParameters.Count == 0;
        bool unresolved = empty || partialCommon || parameters.ConstantBufferParameters.Any(cb => cb.IsPartialCB);
        return new(bytes, unresolved ? row.ParameterBlobIndex : null);
    }

    public bool Equals(ParameterLayout other) => UnresolvedBlob == other.UnresolvedBlob && Bytes.AsSpan().SequenceEqual(other.Bytes);
    public override int GetHashCode()
    {
        var hash = new HashCode();
        hash.AddBytes(Bytes);
        hash.Add(UnresolvedBlob);
        return hash.ToHashCode();
    }
}
