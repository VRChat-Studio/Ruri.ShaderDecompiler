namespace Ruri.ShaderTools.Unity.ShaderLab;

internal static class VariantKeywordPragmas
{
    internal sealed record KeywordGroup(int StageMask, List<string> Keywords);

    public static void Write(IndentedWriter writer, UnitySerializedPass pass, List<string> names,
        List<string> passKeywords, string? engineKeyword, ShaderLabPassDirectives? directives, bool commentsOnly)
    {
        var layout = directives?.KeywordLayout ?? ShaderLabKeywordLayout.Independent;
        var keywords = passKeywords.Where(keyword => keyword != engineKeyword).ToArray();
        var independent = keywords.Select(keyword => $"#pragma multi_compile _ {keyword}").ToArray();
        if (layout == ShaderLabKeywordLayout.Independent || keywords.Length == 0)
        {
            WriteLines(independent);
            return;
        }

        var stages = pass.EnumerateProgramSlots().Where(slot => slot.Program.SubPrograms.Count > 0).ToArray();
        var indices = stages.SelectMany(slot => KeywordSymbols.DistinctIndices(slot.Program.SubPrograms)).Distinct().ToArray();
        if (stages.Any(slot => slot.Program.SubPrograms.Any(program => program.KeywordIndices.Count > 0)
                && !LegacyDx11VariantRouting.CanCatalogStage(slot.Program, names))
            || indices.Length != passKeywords.Count)
        {
            WriteLines(independent);
            return;
        }

        var stageMasks = keywords.ToDictionary(keyword => keyword, _ => 0, StringComparer.Ordinal);
        var cooccurrence = keywords.ToDictionary(keyword => keyword, _ => new HashSet<string>(StringComparer.Ordinal),
            StringComparer.Ordinal);
        for (int stageIndex = 0; stageIndex < stages.Length; stageIndex++)
        {
            foreach (var program in stages[stageIndex].Program.SubPrograms)
            {
                var active = program.KeywordIndices.Select(index => names[index]).Where(keyword => keyword != engineKeyword).ToArray();
                foreach (string keyword in active)
                {
                    stageMasks[keyword] |= 1 << stageIndex;
                    cooccurrence[keyword].UnionWith(active);
                }
            }
        }

        var groups = new List<KeywordGroup>();
        foreach (string keyword in keywords)
        {
            int mask = stageMasks[keyword];
            var group = groups.FirstOrDefault(group => group.StageMask == mask
                && !group.Keywords.Any(cooccurrence[keyword].Contains));
            if (group is null)
                groups.Add(new(mask, [keyword]));
            else
                group.Keywords.Add(keyword);
        }

        bool scopeStages = layout == ShaderLabKeywordLayout.CacheStageGroups
            && stages.Any(slot => slot.Stage == "Vertex") && stages.Any(slot => slot.Stage == "Fragment")
            && stages.All(slot => slot.Stage is "Vertex" or "Fragment" or "Geometry");
        // Freeze the original groups first. Re-grouping after projection could turn
        // two independent dimensions into one mutually exclusive declaration.
        if (scopeStages && stages.Length == 2 && commentsOnly && directives is not null
            && groups.Any(group => group.StageMask == VariantEquivalenceAnalyzer.Shared))
            VariantEquivalenceAnalyzer.ScopeSharedGroups(pass, names, groups, directives);

        var restored = groups.Select(group =>
        {
            string suffix = string.Empty;
            if (scopeStages)
            {
                for (int stageIndex = 0; stageIndex < stages.Length; stageIndex++)
                {
                    if (group.StageMask == (1 << stageIndex) && stages[stageIndex].Stage is "Vertex" or "Fragment")
                        suffix = "_" + stages[stageIndex].Stage.ToLowerInvariant();
                }
            }
            return $"#pragma multi_compile{suffix} _ {string.Join(' ', group.Keywords)}";
        }).ToArray();
        if (restored.SequenceEqual(independent))
        {
            WriteLines(independent);
            return;
        }

        writer.Line("#if defined(SHADER_API_D3D11)");
        WriteLines(restored);
        writer.Line("#else");
        WriteLines(independent);
        writer.Line("#endif");

        void WriteLines(IEnumerable<string> lines)
        {
            foreach (string line in lines)
                writer.Line(line);
        }
    }
}
