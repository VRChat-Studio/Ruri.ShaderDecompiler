namespace Ruri.ShaderTools.Unity.ShaderLab;

/// <summary>
/// A rendered ShaderLab document: the <c>.shader</c> text plus the per-variant
/// source files it includes.
///
/// The caller writes <see cref="VariantFiles"/> into a folder named after the
/// <c>.shader</c> stem — the include paths in <see cref="ShaderText"/> assume
/// exactly that layout.
/// </summary>
public sealed record ShaderLabDocument(string ShaderText, IReadOnlyDictionary<string, string> VariantFiles);

public enum ShaderLabKeywordLayout
{
    Independent,
    CacheGroups,
    CacheStageGroups,
}

public sealed record ShaderLabPassDirectives(IEnumerable<string> Annotations, ShaderLabKeywordLayout KeywordLayout)
{
    /// <summary>Optional measured costs for allocating interchangeable D3D11 keyword groups.</summary>
    public ShaderLabVariantCostProfile? VariantCostProfile { get; init; }

    /// <summary>Optional per-pass observer in pipeline order (VS, optional GS, FS).</summary>
    public Action<ShaderLabStageStatistics>? ReportStageStatistics { get; init; }

    /// <summary>Once per declared keyword in this pass, before grouping. Reports the symbol,
    /// raw flags (null without a trustworthy mapping) and scope decision.</summary>
    public Action<string, byte?, ShaderLabKeywordScopeDecision>? ReportKeywordScope { get; init; }
}

/// <summary>Only Local emits a non-overridable keyword. All fallback reasons preserve global scope.</summary>
public enum ShaderLabKeywordScopeDecision
{
    Global,
    Local,
    LegacyNames,
    MissingFlags,
    LengthMismatch,
    InvalidName,
    DuplicateName,
    IndexOutOfRange,
    DuplicateIndex,
    UnknownFlags,
    Dynamic,
    BuiltIn,
}

/// <summary>
/// Per-variant compile costs in the same units and fractions of catalog rows retained by the build.
/// All active stage costs must be finite and positive, all fractions in (0, 1]. Invalid profiles fall back
/// to the source-length heuristic for the entire pass. These estimates only affect pricing.
/// </summary>
public sealed record ShaderLabVariantCostProfile(double VertexUnitCost, double FragmentUnitCost,
    double VertexRetention = 1, double FragmentRetention = 1)
{
    /// <summary>Required for measured pricing on geometry passes. Ignored on direct passes.</summary>
    public double? GeometryUnitCost { get; init; }
    public double GeometryRetention { get; init; } = 1;
}

/// <summary>
/// Counts refer to original catalog rows and their projections, before Unity's own filtering.
/// DistinctPrograms is null when the program identity could not be established.
/// </summary>
public sealed record ShaderLabStageStatistics(string Stage, int OriginalVariants, int? DistinctPrograms,
    int ProjectedVariants, IReadOnlyList<ShaderLabKeywordDecision> Decisions)
{
    /// <summary>Cartesian products of the D3D11 pragma groups before and after scoping.
    /// A product outside the range of Int64 is reported as null.</summary>
    public long? OriginalPragmaVariants { get; init; }
    public long? ProjectedPragmaVariants { get; init; }

    /// <summary>Projected rows times effective unit cost, in profile units or heuristic VS units.
    /// Null if analysis was skipped or the estimate cannot be represented.</summary>
    public double? EstimatedCompileCost { get; init; }
}

/// <summary>One recovered shared multi_compile group, with an implicit off state.</summary>
public sealed record ShaderLabKeywordDecision(IReadOnlyList<string> Keywords, ShaderLabKeywordDisposition Disposition);

public enum ShaderLabKeywordDisposition
{
    RemovedFromStage,
    KeptForKeywordSpace,
    ProtectedKeyword,
    MacroDependency,
    IncompleteCoverage,
    DifferentPrograms,
    UnprovenRouting,
    UnavailableProgram,
    UnprovenGeometryInterface,
    UnsupportedStageMask,
}

public delegate ShaderLabPassDirectives ShaderLabPassOptions(int subShaderIndex, int passIndex,
    UnitySerializedPass pass, IReadOnlyList<string> keywordNames, string? enginePassKeyword);

/// <summary>
/// Reassembles a decompiled Unity shader asset into ShaderLab source.
///
/// Structure only. Render-state formatting, property declarations, keyword
/// conditions, variant files and the HLSL-for-Unity fixups each live in their own
/// type — this walks the asset and delegates. Keep it that way: these concerns
/// change for unrelated reasons and used to sit in one 1600-line file where a
/// blend-mode tweak and a vertex-semantic fix touched the same source.
/// </summary>
public static class ShaderLabWriter
{
    /// <summary>Render with every variant body inline.</summary>
    public static string Write(UnityShaderMetadata metadata, ShaderLabPassOptions? passOptions = null)
        => Render(metadata, new VariantFileSet(folderName: null), passOptions);

    /// <summary>
    /// Render with each multi-variant stage's bodies split into
    /// <c>&lt;folder&gt;/&lt;variant&gt;.hlsl</c> files, referenced by
    /// <c>#include</c>.
    ///
    /// Preferred for real pipeline shaders: a pass can carry dozens of variants
    /// per stage, and inlining them all produces a file large enough to stall an
    /// editor import.
    /// </summary>
    public static ShaderLabDocument WriteSplit(UnityShaderMetadata metadata, string variantFolderName, ShaderLabPassOptions? passOptions = null)
    {
        var files = new Dictionary<string, string>(StringComparer.Ordinal);
        string shaderText = WriteSplitTo(metadata, variantFolderName, files.Add, passOptions);
        return new ShaderLabDocument(shaderText, files);
    }

    public static string WriteSplitTo(UnityShaderMetadata metadata, string variantFolderName, Action<string, string> writeVariant,
        ShaderLabPassOptions? passOptions = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(variantFolderName);
        ArgumentNullException.ThrowIfNull(writeVariant);
        // Splitting is offered to the whole document; each STAGE then decides whether it has
        // anything to split (see WriteStage). A shader no stage splits adds no files and gets
        // no folder.
        return Render(metadata, new VariantFileSet(variantFolderName, writeVariant), passOptions);
    }

    private static string Render(UnityShaderMetadata metadata, VariantFileSet variants, ShaderLabPassOptions? passOptions)
    {
        ArgumentNullException.ThrowIfNull(metadata);

        var writer = new IndentedWriter();
        writer.Line($"Shader \"{metadata.ParsedForm.Name}\" {{");
        writer.Indent();

        WriteProperties(writer, metadata.ParsedForm.PropInfo);

        var scopes = new KeywordScopes(metadata.ParsedForm);
        for (int subShaderIndex = 0; subShaderIndex < metadata.ParsedForm.SubShaders.Count; subShaderIndex++)
        {
            WriteSubShader(writer, scopes, metadata.ParsedForm.SubShaders[subShaderIndex], subShaderIndex, variants, passOptions);
        }

        if (!string.IsNullOrWhiteSpace(metadata.ParsedForm.FallbackName))
        {
            writer.Line($"Fallback \"{metadata.ParsedForm.FallbackName}\"");
        }

        if (!string.IsNullOrWhiteSpace(metadata.ParsedForm.CustomEditorName))
        {
            writer.Line($"CustomEditor \"{metadata.ParsedForm.CustomEditorName}\"");
        }

        writer.Unindent();
        writer.Line("}");

        return writer.ToString();
    }

    private static void WriteProperties(IndentedWriter writer, UnitySerializedProperties properties)
    {
        if (properties.Props.Count == 0)
        {
            return;
        }

        writer.Line("Properties {");
        writer.Indent();

        foreach (UnitySerializedProperty property in UniqueProperties(properties.Props))
        {
            string declaration = ShaderLabDeclarations.BuildProperty(property);
            if (!string.IsNullOrWhiteSpace(declaration))
            {
                writer.Line(declaration);
            }
        }

        writer.Unindent();
        writer.Line("}");
    }

    private static List<UnitySerializedProperty> UniqueProperties(List<UnitySerializedProperty> properties)
    {
        var indices = new Dictionary<string, int>(StringComparer.Ordinal);
        var unique = new List<UnitySerializedProperty>(properties.Count);
        foreach (var property in properties)
        {
            if (indices.TryAdd(property.Name, unique.Count))
            {
                unique.Add(property);
                continue;
            }

            int index = indices[property.Name];
            var previous = unique[index];
            if (previous.Type != property.Type || previous.Flags != property.Flags ||
                ShaderLabDeclarations.PropertyValue(previous) != ShaderLabDeclarations.PropertyValue(property) ||
                (previous.Attributes.Count > 0 && property.Attributes.Count > 0 &&
                    !previous.Attributes.SequenceEqual(property.Attributes, StringComparer.Ordinal)))
                throw new InvalidDataException($"Conflicting duplicate ShaderLab property '{property.Name}'.");

            if (previous.Attributes.Count == 0 && property.Attributes.Count > 0)
                unique[index] = property;
        }
        return unique;
    }

    private static void WriteSubShader(
        IndentedWriter writer,
        KeywordScopes scopes,
        UnitySerializedSubShader subShader,
        int subShaderIndex,
        VariantFileSet variants,
        ShaderLabPassOptions? passOptions)
    {
        writer.Line("SubShader {");
        writer.Indent();

        ShaderLabDeclarations.WriteTags(writer, subShader.Tags.Tags);
        if (subShader.LOD != 0)
        {
            writer.Line($"LOD {subShader.LOD}");
        }

        for (int passIndex = 0; passIndex < subShader.Passes.Count; passIndex++)
        {
            WritePass(writer, scopes, subShader, subShader.Passes[passIndex], subShaderIndex, passIndex, variants, passOptions);
        }

        writer.Unindent();
        writer.Line("}");
    }

    private static void WritePass(
        IndentedWriter writer,
        KeywordScopes scopes,
        UnitySerializedSubShader subShader,
        UnitySerializedPass pass,
        int subShaderIndex,
        int passIndex,
        VariantFileSet variants,
        ShaderLabPassOptions? passOptions)
    {
        if (pass.Type == (int)UnitySerializedPassType.GrabPass)
        {
            WriteGrabPass(writer, pass);
            return;
        }

        if (!string.IsNullOrWhiteSpace(pass.UseName))
        {
            writer.Line($"UsePass \"{pass.UseName}\"");
            return;
        }

        writer.Line("Pass {");
        writer.Indent();

        if (!string.IsNullOrWhiteSpace(pass.State.Name))
        {
            writer.Line($"Name \"{pass.State.Name}\"");
        }

        if (pass.State.LOD != 0)
        {
            writer.Line($"LOD {pass.State.LOD}");
        }

        foreach (string command in RenderStateFormatter.BuildCommands(pass.State))
        {
            if (!string.IsNullOrWhiteSpace(command))
            {
                writer.Line(command);
            }
        }

        // SubShader tags inherit into every pass, so a pass only declares what it
        // adds or overrides. Both tag maps get the same treatment.
        var subShaderTags = subShader.Tags.Tags;
        var stateTags = ShaderLabDeclarations.WithoutInherited(pass.State.Tags.Tags, subShaderTags);
        var passTags = ShaderLabDeclarations.WithoutInherited(pass.Tags.Tags, subShaderTags);
        ShaderLabDeclarations.WriteTags(writer, stateTags);
        ShaderLabDeclarations.WriteTags(writer, passTags);

        if (HasAnyProgram(pass))
        {
            VariantChainWriter.WriteProgram(writer, scopes, pass, subShaderIndex, passIndex, variants,
                ShaderLabDeclarations.EnginePassKeyword(subShaderTags.Concat(stateTags).Concat(passTags)), passOptions);
        }

        writer.Unindent();
        writer.Line("}");
    }

    private static void WriteGrabPass(IndentedWriter writer, UnitySerializedPass pass)
    {
        static string Escape(string value) => value.Replace("\\", "\\\\").Replace("\"", "\\\"")
            .Replace("\r", "\\r").Replace("\n", "\\n").Replace("\t", "\\t");

        writer.Line("GrabPass {");
        writer.Indent();
        if (!string.IsNullOrWhiteSpace(pass.TextureName))
            writer.Line($"\"{Escape(pass.TextureName)}\"");
        if (!string.IsNullOrWhiteSpace(pass.State.Name))
            writer.Line($"Name \"{Escape(pass.State.Name)}\"");

        // ShaderLab keys ignore case. Last wins within each map, with pass tags overriding state.
        var tags = new Dictionary<string, UnityTagMapEntry>(StringComparer.OrdinalIgnoreCase);
        foreach (var tag in pass.State.Tags.Tags.Concat(pass.Tags.Tags))
            tags[tag.First] = tag;
        ShaderLabDeclarations.WriteTags(writer, tags.Values.Select(tag => new UnityTagMapEntry
        {
            First = Escape(tag.First), Second = Escape(tag.Second),
        }).ToList());
        writer.Unindent();
        writer.Line("}");
    }

    private static bool HasAnyProgram(UnitySerializedPass pass)
    {
        foreach ((_, UnitySerializedProgram program) in pass.EnumerateProgramSlots())
        {
            if (program.SubPrograms.Count > 0)
            {
                return true;
            }
        }
        return false;
    }
}
