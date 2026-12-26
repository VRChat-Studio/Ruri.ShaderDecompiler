namespace Ruri.ShaderTools.Unity.ShaderLab;

internal static class VariantKeywordPragmas
{
    internal sealed record KeywordGroup(int StageMask, bool IsLocal, List<string> Keywords);

    private static string Pragma(bool isLocal, string stageSuffix, string keywords)
        => $"#pragma multi_compile{(isLocal ? "_local" : "")}{stageSuffix} _ {keywords}";

    public static void Write(IndentedWriter writer, UnitySerializedPass pass, List<string> names, KeywordScopes scopes,
        List<string> passKeywords, string? engineKeyword, ShaderLabPassDirectives? directives, bool commentsOnly)
    {
        var layout = directives?.KeywordLayout ?? ShaderLabKeywordLayout.Independent;
        // Resolve once, so even a failed grouping proof and the non-D3D11 branch
        // keep the same global override semantics as the optimized declarations.
        var keywords = passKeywords.Where(name => name != engineKeyword).Select(name =>
        {
            var decision = scopes.Resolve(name, out byte? flags);
            directives?.ReportKeywordScope?.Invoke(name, flags, decision);
            return (Name: name, IsLocal: decision == ShaderLabKeywordScopeDecision.Local);
        }).ToArray();
        var independent = keywords.Select(keyword => Pragma(keyword.IsLocal, "", keyword.Name)).ToArray();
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

        var stageMasks = keywords.ToDictionary(keyword => keyword.Name, _ => 0, StringComparer.Ordinal);
        var cooccurrence = keywords.ToDictionary(keyword => keyword.Name, _ => new HashSet<string>(StringComparer.Ordinal),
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
        foreach (var (keyword, isLocal) in keywords)
        {
            int mask = stageMasks[keyword];
            var group = groups.FirstOrDefault(group => group.StageMask == mask && group.IsLocal == isLocal
                && !group.Keywords.Any(cooccurrence[keyword].Contains));
            if (group is null)
                groups.Add(new(mask, isLocal, [keyword]));
            else
                group.Keywords.Add(keyword);
        }

        // The mask uses slot order, not pipeline order. An empty declared slot
        // still emits a stage pragma and cannot establish a complete chain.
        bool scopeStages = layout == ShaderLabKeywordLayout.CacheStageGroups
            && stages.Length == pass.EnumerateProgramSlots().Count()
            && (stages.Select(s => s.Stage).ToArray() is ["Vertex", "Fragment"] or ["Vertex", "Fragment", "Geometry"]);
        // Freeze the original groups first. Re-grouping after projection could turn
        // two independent dimensions into one mutually exclusive declaration.
        bool geometryScoped = false;
        if (scopeStages && commentsOnly && directives is not null)
        {
            if (stages.Length == 2 && groups.Any(group => group.StageMask == VariantEquivalenceAnalyzer.Shared))
                VariantEquivalenceAnalyzer.ScopeSharedGroups(pass, names, groups, directives);
            else if (stages.Length == 3 && groups.Any(group => group.StageMask is
                VariantEquivalenceAnalyzer.VGF or VariantEquivalenceAnalyzer.Geometry))
                geometryScoped = VariantEquivalenceAnalyzer.ScopeSharedGroups(pass, names, groups, directives);
        }

        var restored = groups.Select(group =>
        {
            string suffix = !scopeStages ? "" : group.StageMask switch
            {
                VariantEquivalenceAnalyzer.Vertex => "_vertex",
                VariantEquivalenceAnalyzer.Fragment => "_fragment",
                VariantEquivalenceAnalyzer.Geometry when geometryScoped => "_geometry",
                _ => "",
            };
            return Pragma(group.IsLocal, suffix, string.Join(' ', group.Keywords));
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
