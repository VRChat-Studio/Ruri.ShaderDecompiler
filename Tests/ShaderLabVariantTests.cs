using Ruri.ShaderTools.Unity.ShaderLab;
using Xunit;
using static Ruri.ShaderTools.Unity.ShaderLab.ShaderLabKeywordDisposition;

namespace Ruri.ShaderTools.Tests;

public sealed partial class ShaderLabVariantTests
{
    private const string Catalog = "// VRCRipper stages catalog";

    private static UnityShaderMetadata Fixture(string[] names, int[] masks, Func<int, int> vertex, Func<int, int> fragment)
    {
        UnitySerializedProgram Stage(Func<int, int> body, string semantic) => new()
        {
            SubPrograms = masks.Select((mask, index) => new UnitySerializedSubProgram
            {
                Success = true, BlobIndex = (uint)index,
                KeywordIndices = Enumerable.Range(0, names.Length).Where(i => (mask & (1 << i)) != 0)
                    .Select(i => (ushort)i).ToList(),
                SourceCode = $"float4 main() : {semantic} {{ return {body(mask)}.0; }}",
            }).ToList(),
        };
        var pass = new UnitySerializedPass
        {
            ProgVertex = Stage(vertex, "SV_POSITION"), ProgFragment = Stage(fragment, "SV_Target"),
        };
        return new()
        {
            ParsedForm = new()
            {
                Name = "Synthetic", KeywordNames = [.. names], SubShaders = [new() { Passes = [pass] }],
            },
        };
    }

    private static UnitySerializedPass Pass(UnityShaderMetadata shader) => shader.ParsedForm.SubShaders.Single().Passes.Single();
    private static UnityShaderMetadata Binary() => Fixture(["KEY"], [0, 1], mask => mask, _ => 0);
    private static int[] LightMasks(int states, params int[] modes)
        => [.. from mode in modes
               from light in Enumerable.Range(0, states)
               select mode | (light == 0 ? 0 : 1 << (light - 1))];

    private static string Write(UnityShaderMetadata shader, List<ShaderLabStageStatistics>? stats = null,
        ShaderLabKeywordLayout layout = ShaderLabKeywordLayout.CacheStageGroups, string annotation = Catalog,
        ShaderLabVariantCostProfile? profile = null, Action<string, byte?, ShaderLabKeywordScopeDecision>? reportScope = null)
        => ShaderLabWriter.Write(shader, (_, _, _, _, _) => new([annotation], layout)
        {
            VariantCostProfile = profile,
            ReportStageStatistics = stats is null ? null : stats.Add,
            ReportKeywordScope = reportScope,
        });

    // Parse the actual two emitted pragma branches, so a declaration in the
    // non-D3D11 fallback cannot hide an unbound catalog keyword on D3D11.
    private static string[] Pragmas(string source, bool d3d = true)
    {
        Assert.DoesNotContain("#pragma shader_feature", source);
        var result = new List<string>();
        bool visible = true;
        foreach (string line in source.Split('\n').Select(s => s.Trim()))
        {
            if (line.StartsWith("// Stage:")) break;
            if (line == "#if defined(SHADER_API_D3D11)") visible = d3d;
            if (line == "#else") visible = !d3d;
            if (line == "#endif") visible = true;
            if (!visible) continue;
            if (!line.StartsWith("#pragma multi_compile")) continue;
            Assert.Matches(@"^#pragma multi_compile(_local)?(_vertex|_fragment|_geometry)? _ \S", line);
            result.Add(line);
        }
        return result.ToArray();
    }

    [Fact]
    public void OnlyStaticLocalRestoresScopeAcrossAllFlagBytes()
    {
        var shader = Binary();
        var indices = Enumerable.Range(0, 256).Select(i => (ushort)i).ToList();
        shader.ParsedForm.KeywordNames = indices.Select(i => $"K{i}").ToList();
        shader.ParsedForm.KeywordFlags = indices.Select(i => (byte)i).ToList();
        foreach (var (_, slot) in Pass(shader).EnumerateProgramSlots())
            slot.SubPrograms[1].KeywordIndices = [.. indices];

        var reports = new List<(string, byte?, ShaderLabKeywordScopeDecision)>();
        string source = Write(shader, layout: ShaderLabKeywordLayout.Independent,
            reportScope: (name, flags, decision) => reports.Add((name, flags, decision)));
        var lines = Pragmas(source);
        Assert.Equal(256, reports.Count);
        Assert.Equal(256, lines.Length);
        foreach (ushort i in indices)
        {
            var expected = i switch
            {
                0 => ShaderLabKeywordScopeDecision.Global,
                1 => ShaderLabKeywordScopeDecision.Local,
                2 or 3 => ShaderLabKeywordScopeDecision.Dynamic,
                _ => ShaderLabKeywordScopeDecision.UnknownFlags,
            };
            Assert.Equal(($"K{i}", (byte?)i, expected), reports[i]);
            Assert.Equal(i == 1 ? "#pragma multi_compile_local _ K1" : $"#pragma multi_compile _ K{i}", lines[i]);
        }
    }

    [Theory]
    [InlineData(ShaderLabKeywordLayout.Independent)]
    [InlineData(ShaderLabKeywordLayout.CacheGroups)]
    [InlineData(ShaderLabKeywordLayout.CacheStageGroups)]
    public void ScopeSeparatesExclusiveGroupsAndPreservesBothBranches(ShaderLabKeywordLayout layout)
    {
        // Encounter order intentionally differs from the serialized name/flag order.
        var shader = Fixture(["G1", "L1", "G2", "L2"], [0, 2, 1, 8, 4], m => m, m => m);
        string legacy = Write(shader, layout: layout);
        shader.ParsedForm.KeywordFlags = [0, 0, 0, 0];
        Assert.Equal(legacy, Write(shader, layout: layout));
        shader.ParsedForm.KeywordFlags = [0, 1, 0, 1];
        string source = Write(shader, layout: layout);
        string[] independent = ["#pragma multi_compile_local _ L1", "#pragma multi_compile _ G1",
            "#pragma multi_compile_local _ L2", "#pragma multi_compile _ G2"];
        string[] grouped = ["#pragma multi_compile_local _ L1 L2", "#pragma multi_compile _ G1 G2"];
        Assert.Equal(layout == ShaderLabKeywordLayout.Independent ? independent : grouped, Pragmas(source));
        Assert.Equal(independent, Pragmas(source, false));
        Assert.Equal(independent, Pragmas(ShaderLabWriter.Write(shader)));
        Assert.Equal(legacy.Split("// Stage: Vertex").Last(), source.Split("// Stage: Vertex").Last());
        AssertRoutes(shader, source, [0, 1, 2, 4, 8, 3, 6, 9, 12]);
        AssertRoutes(shader, source, Enumerable.Range(0, 16), d3d: false);
    }

    [Theory]
    [InlineData(ShaderLabKeywordScopeDecision.MissingFlags)]
    [InlineData(ShaderLabKeywordScopeDecision.LengthMismatch)]
    [InlineData(ShaderLabKeywordScopeDecision.LegacyNames)]
    [InlineData(ShaderLabKeywordScopeDecision.DuplicateName)]
    [InlineData(ShaderLabKeywordScopeDecision.InvalidName)]
    [InlineData(ShaderLabKeywordScopeDecision.IndexOutOfRange)]
    [InlineData(ShaderLabKeywordScopeDecision.DuplicateIndex)]
    public void BrokenScopeMappingRetainsLegacyOutput(ShaderLabKeywordScopeDecision reason)
    {
        var shader = Fixture(["A", "B"], [0, 1, 2], m => m, _ => 0);
        var pass = Pass(shader);
        var form = shader.ParsedForm;
        form.KeywordFlags = [1, 0];
        switch (reason)
        {
            case ShaderLabKeywordScopeDecision.MissingFlags: form.KeywordFlags.Clear(); break;
            case ShaderLabKeywordScopeDecision.LengthMismatch: form.KeywordFlags.RemoveAt(1); break;
            case ShaderLabKeywordScopeDecision.LegacyNames:
                pass.NameIndices = [new() { First = "A", Second = 0 }, new() { First = "B", Second = 1 }];
                form.KeywordNames.Clear();
                break;
            case ShaderLabKeywordScopeDecision.DuplicateName: form.KeywordNames[1] = "A"; break;
            case ShaderLabKeywordScopeDecision.InvalidName: form.KeywordNames[1] = "BAD-NAME"; break;
            case ShaderLabKeywordScopeDecision.IndexOutOfRange:
                pass.ProgFragment!.SubPrograms[1].KeywordIndices.Add(ushort.MaxValue);
                break;
            case ShaderLabKeywordScopeDecision.DuplicateIndex:
                pass.ProgVertex!.SubPrograms[1].KeywordIndices.Add(0);
                break;
        }

        var reports = new List<ShaderLabKeywordScopeDecision>();
        string source = Write(shader, reportScope: (_, flags, decision) =>
        {
            Assert.Null(flags);
            reports.Add(decision);
        });
        Assert.NotEmpty(reports);
        Assert.All(reports, decision => Assert.Equal(reason, decision));
        Assert.DoesNotContain("multi_compile_local", source);
        form.KeywordFlags.Clear();
        Assert.Equal(Write(shader), source);
    }

    [Theory]
    [InlineData(ShaderLabKeywordLayout.Independent)]
    [InlineData(ShaderLabKeywordLayout.CacheGroups)]
    [InlineData(ShaderLabKeywordLayout.CacheStageGroups)]
    public void ReferencedNullNameFallsBackToGlobalDeclarations(ShaderLabKeywordLayout layout)
    {
        var shader = Fixture(["A", null!], [0, 1, 2], m => m, _ => 0);
        shader.ParsedForm.KeywordFlags = [1, 1];
        var reported = new List<string>();
        string source = Write(shader, layout: layout, reportScope: (name, flags, decision) =>
        {
            Assert.Null(flags);
            Assert.Equal(ShaderLabKeywordScopeDecision.InvalidName, decision);
            reported.Add(name);
        });

        Assert.Equal(["A", "KEYWORD_1"], reported);
        Assert.Equal(["#pragma multi_compile _ A", "#pragma multi_compile _ KEYWORD_1"], Pragmas(source));
        Assert.Contains("defined(KEYWORD_1)", source);
        Assert.Equal(Write(shader, layout: ShaderLabKeywordLayout.Independent), source);
    }

    [Fact]
    public void ACorruptLaterPassCannotChangeScopeOfAnEarlierDeclaration()
    {
        var shader = Binary();
        var second = Pass(Binary());
        second.ProgVertex!.SubPrograms[1].KeywordIndices.Add(1);
        shader.ParsedForm.SubShaders.Add(new() { Passes = [second] });
        string legacy = ShaderLabWriter.Write(shader);
        shader.ParsedForm.KeywordFlags = [1];
        Assert.Equal(legacy, ShaderLabWriter.Write(shader));
    }

    [Fact]
    public void SeparateScopesMustStillProveEveryStageCombination()
    {
        // Three choices used to cover the fragment-only group. The two scopes
        // now require four assignments, so KEY must stay bound on both stages.
        var shader = Fixture(["KEY", "A", "B"], [0, 1, 3, 5], _ => 0, m => m);
        Pass(shader).ProgVertex!.SubPrograms.RemoveRange(2, 2);
        shader.ParsedForm.KeywordFlags = [0, 1, 0];
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats);
        Assert.Equal(["#pragma multi_compile _ KEY", "#pragma multi_compile_local_fragment _ A",
            "#pragma multi_compile_fragment _ B"], Pragmas(source));
        Assert.Equal(2, stats.Count);
        Assert.All(stats, stage => Assert.Equal(UnprovenRouting, Assert.Single(stage.Decisions).Disposition));
        AssertRoutes(shader, source, Enumerable.Range(0, 8));
    }

    [Theory]
    [InlineData("FOG_LINEAR", "vertex")]
    [InlineData("FOG_EXP", "vertex")]
    [InlineData("FOG_EXP2", "vertex")]
    [InlineData("VERTEXLIGHT_ON", "vertex")]
    [InlineData("SHADOWS_SCREEN", "fragment")]
    [InlineData("SHADOWS_DEPTH", "fragment")]
    [InlineData("SHADOWS_CUBE", "fragment")]
    [InlineData("SHADOWS_SOFT", "fragment")]
    [InlineData("SHADOWS_SHADOWMASK", "fragment")]
    [InlineData("SHADOWS_SPLIT_SPHERES", "fragment")]
    [InlineData("SHADOWS_SINGLE_CASCADE", "fragment")]
    [InlineData("SHADOWS_NATIVE", "fragment")]
    [InlineData("SHADOWS_CUBE_IN_DEPTH_TEX", "fragment")]
    [InlineData("DIRECTIONAL", "fragment")]
    [InlineData("POINT", "vertex")]
    [InlineData("POINT_NOATT", "vertex")]
    [InlineData("SPOT", "vertex")]
    [InlineData("POINT_COOKIE", "vertex")]
    [InlineData("DIRECTIONAL_COOKIE", "fragment")]
    [InlineData("LIGHTPROBE_SH", "vertex")]
    [InlineData("LIGHT_PROBE_PROXY_VOLUME", "fragment")]
    [InlineData("UNITY_LIGHT_PROBE_PROXY_VOLUME", "fragment")]
    [InlineData("LIGHTMAP_ON", "vertex")]
    [InlineData("LIGHTMAP_OFF", "vertex")]
    [InlineData("DIRLIGHTMAP_OFF", "fragment")]
    [InlineData("DIRLIGHTMAP_COMBINED", "fragment")]
    [InlineData("DYNAMICLIGHTMAP_OFF", "fragment")]
    [InlineData("DYNAMICLIGHTMAP_ON", "fragment")]
    [InlineData("LIGHTMAP_SHADOW_MIXING", "fragment")]
    [InlineData("UNITY_LIGHTMAP_FULL_HDR", "fragment")]
    [InlineData("UNITY_SPECCUBE_BOX_PROJECTION", "fragment")]
    [InlineData("UNITY_SPECCUBE_BLENDING", "fragment")]
    [InlineData("STEREO_INSTANCING_ON", "vertex")]
    [InlineData("STEREO_MULTIVIEW_ON", "vertex")]
    [InlineData("STEREO_CUBEMAP_RENDER_ON", "vertex")]
    [InlineData("UNITY_SINGLE_PASS_STEREO", "vertex")]
    [InlineData("INSTANCING_ON", "vertex")]
    [InlineData("PROCEDURAL_ON", "vertex")]
    [InlineData("PROCEDURAL_INSTANCING_ON", "vertex")]
    [InlineData("DOTS_INSTANCING_ON", "vertex")]
    [InlineData("UNITY_HDR_ON", "fragment")]
    [InlineData("UNITY_USE_NATIVE_HDR", "fragment")]
    [InlineData("SOFTPARTICLES_ON", "fragment")]
    [InlineData("ETC1_EXTERNAL_ALPHA", "fragment")]
    [InlineData("EDITOR_VISUALIZATION", "fragment")]
    [InlineData("BILLBOARD_FACE_CAMERA_POS", "vertex")]
    [InlineData("LOD_FADE_PERCENTAGE", "vertex")]
    [InlineData("LOD_FADE_CROSSFADE", "fragment")]
    [InlineData("UNITY_HARDWARE_TIER1", "vertex")]
    [InlineData("UNITY_HARDWARE_TIER2", "fragment")]
    [InlineData("UNITY_HARDWARE_TIER3", "vertex")]
    public void BuiltInCannotBecomeLocalEvenInOneStage(string name, string stage)
    {
        var shader = Fixture([name], [0, 1], m => m, m => m);
        var pass = Pass(shader);
        (stage == "vertex" ? pass.ProgFragment : pass.ProgVertex)!.SubPrograms.RemoveAt(1);
        string legacy = Write(shader);
        shader.ParsedForm.KeywordFlags = [1];
        var reports = new List<(string, byte?, ShaderLabKeywordScopeDecision)>();
        string source = Write(shader, reportScope: (key, flags, decision) => reports.Add((key, flags, decision)));
        Assert.Equal((name, (byte?)1, ShaderLabKeywordScopeDecision.BuiltIn), Assert.Single(reports));
        Assert.Equal(legacy, source);
        Assert.Equal([$"#pragma multi_compile_{stage} _ {name}"], Pragmas(source));
        Assert.Equal([$"#pragma multi_compile _ {name}"], Pragmas(source, false));
        AssertRoutes(shader, source, [0, 1]);
    }

    [Fact]
    public void BuiltInVetoDoesNotDiscardAdjacentMaterialScope()
    {
        var shader = Fixture(["SHADOWS_SCREEN", "_CUSTOM", "_OTHER"], [0, 1, 2, 4], m => m, m => m);
        shader.ParsedForm.KeywordFlags = [1, 1, 1];
        string source = Write(shader);
        Assert.Equal(["#pragma multi_compile _ SHADOWS_SCREEN", "#pragma multi_compile_local _ _CUSTOM _OTHER"],
            Pragmas(source));
        Assert.Equal(["#pragma multi_compile _ SHADOWS_SCREEN", "#pragma multi_compile_local _ _CUSTOM",
            "#pragma multi_compile_local _ _OTHER"], Pragmas(source, false));
        AssertRoutes(shader, source, [0, 1, 2, 3, 4, 5]);
    }

    [Theory]
    [InlineData(ShaderLabKeywordLayout.Independent)]
    [InlineData(ShaderLabKeywordLayout.CacheGroups)]
    [InlineData(ShaderLabKeywordLayout.CacheStageGroups)]
    public void OnlyExactEngineNamesOverrideMaterialScope(ShaderLabKeywordLayout layout)
    {
        string[] engine = ["FOG_LINEAR", "STEREO_INSTANCING_ON", "INSTANCING_ON"];
        string[] material = ["FOG_CUSTOM", "_USE_STEREO_UV", "_MY_INSTANCING_MODE", "VR_RIM", "fog_linear",
            "SHADOWS_CUSTOM", "LIGHTPROBE_CUSTOM", "LIGHTMAP_CUSTOM", "DIRLIGHTMAP_CUSTOM",
            "DYNAMICLIGHTMAP_CUSTOM", "LOD_FADE_CUSTOM"];
        string[] names = [.. engine, .. material];
        // All keywords are mutually exclusive, so only scope separates the two groups.
        int[] masks = [0, .. Enumerable.Range(0, names.Length).Select(i => 1 << i)];
        var shader = Fixture(names, masks, m => m, m => m);
        shader.ParsedForm.KeywordFlags = [.. Enumerable.Repeat((byte)1, names.Length)];
        var reported = new List<string>();
        string source = Write(shader, layout: layout, reportScope: (name, flags, decision) =>
        {
            Assert.Equal((byte)1, flags);
            Assert.Equal(engine.Contains(name) ? ShaderLabKeywordScopeDecision.BuiltIn
                : ShaderLabKeywordScopeDecision.Local, decision);
            reported.Add(name);
        });

        Assert.Equal(names, reported);
        string[] independent = [.. engine.Select(name => $"#pragma multi_compile _ {name}"),
            .. material.Select(name => $"#pragma multi_compile_local _ {name}")];
        string[] grouped = [$"#pragma multi_compile _ {string.Join(' ', engine)}",
            $"#pragma multi_compile_local _ {string.Join(' ', material)}"];
        Assert.Equal(layout == ShaderLabKeywordLayout.Independent ? independent : grouped, Pragmas(source));
        Assert.Equal(independent, Pragmas(source, false));
        AssertRoutes(shader, source, masks);
    }

    [Theory]
    [InlineData("_USE_STEREO_UV")]
    [InlineData("_MY_INSTANCING_MODE")]
    [InlineData("VR_RIM")]
    [InlineData("XR_CUSTOM")]
    [InlineData("UNITY_CUSTOM")]
    [InlineData("SHADER_CUSTOM")]
    public void StageProtectedMaterialKeywordRemainsLocalOnBothStages(string name)
    {
        var shader = Fixture([name], [0, 1], _ => 0, _ => 0);
        shader.ParsedForm.KeywordFlags = [1];
        var stats = new List<ShaderLabStageStatistics>();
        Assert.Equal([$"#pragma multi_compile_local _ {name}"], Pragmas(Write(shader, stats)));
        Assert.Equal(2, stats.Count);
        Assert.All(stats, stage => Assert.Equal(ProtectedKeyword, Assert.Single(stage.Decisions).Disposition));
    }

    [Fact]
    public void LocalScopePreservesEngineMacroAndUsePass()
    {
        var shader = Fixture(["KEY", "UNITY_PASS_FORWARDADD"], [2, 3], m => m, _ => 0);
        Pass(shader).Tags.Tags.Add(new() { First = "LightMode", Second = "ForwardAdd" });
        shader.ParsedForm.SubShaders[0].Passes.Add(new() { UseName = "Other/FORWARD" });
        shader.ParsedForm.KeywordFlags = [1, 1];
        var reported = new List<string>();
        string source = Write(shader, reportScope: (name, _, _) => reported.Add(name));
        Assert.Equal(["KEY"], reported);
        Assert.Equal(["#pragma multi_compile_local_vertex _ KEY"], Pragmas(source));
        Assert.Equal(["#pragma multi_compile_local _ KEY"], Pragmas(source, false));
        Assert.Contains("defined(UNITY_PASS_FORWARDADD)", source);
        Assert.Contains("UsePass \"Other/FORWARD\"", source);
    }

    [Fact]
    public void LocalStageSuffixesPreserveGeometryRoutingCatalogAndSplitFiles()
    {
        int[] masks = [7, 5, 6, 4, 3, 1, 2, 0];
        var shader = GeometryFixture(["VS_KEY", "GS_KEY", "PS_KEY"], masks, 1, 2, 4);
        ShaderLabDocument Split() => ShaderLabWriter.WriteSplit(shader, "parts",
            (_, _, _, _, _) => new([Catalog], ShaderLabKeywordLayout.CacheStageGroups));
        var original = Split();
        shader.ParsedForm.KeywordFlags = [1, 1, 1];
        var split = Split();
        string source = Write(shader);
        Assert.Equal(["#pragma multi_compile_local_vertex _ VS_KEY", "#pragma multi_compile_local_geometry _ GS_KEY",
            "#pragma multi_compile_local_fragment _ PS_KEY"], Pragmas(source));
        Assert.Equal(["#pragma multi_compile_local _ VS_KEY", "#pragma multi_compile_local _ GS_KEY",
            "#pragma multi_compile_local _ PS_KEY"], Pragmas(source, false));
        Assert.Equal(Pragmas(source), Pragmas(split.ShaderText));
        Assert.Equal(Pragmas(source, false), Pragmas(split.ShaderText, false));
        Assert.Equal(original.ShaderText, split.ShaderText.Replace("multi_compile_local", "multi_compile"));
        Assert.Equal(24, split.VariantFiles.Count);
        foreach (var (name, contents) in original.VariantFiles) Assert.Equal(contents, split.VariantFiles[name]);
        AssertRoutes(shader, source, masks);
        AssertRoutes(shader, source, masks, d3d: false);
    }

    [Fact]
    public void OppositeScopesPreserveCatalogBranchesFallbackAndSplitFiles()
    {
        var shader = Fixture(["KEY_A", "KEY_B"], [3, 1, 0, 2], m => m & 1, m => m & 2);
        var pass = Pass(shader);
        pass.ProgFragment!.SubPrograms[0].KeywordIndices.Reverse();
        const string annotation = Catalog + " KEY_A KEY_B";
        var baseline = ShaderLabWriter.WriteSplit(shader, "parts", (_, _, _, _, _) =>
            new([annotation], ShaderLabKeywordLayout.Independent));
        int calls = 0;
        var result = ShaderLabWriter.WriteSplit(shader, "parts", (sub, index, original, names, engine) =>
        {
            calls++;
            Assert.Equal((0, 0), (sub, index));
            Assert.Same(pass, original);
            Assert.Equal(shader.ParsedForm.KeywordNames, names);
            Assert.Null(engine);
            return new([annotation], ShaderLabKeywordLayout.CacheStageGroups);
        });
        Assert.Equal(1, calls);
        Assert.Contains(annotation, result.ShaderText);
        Assert.Equal(["#pragma multi_compile_vertex _ KEY_A", "#pragma multi_compile_fragment _ KEY_B"],
            Pragmas(result.ShaderText));
        Assert.Equal(Pragmas(baseline.ShaderText), Pragmas(result.ShaderText, false));
        Assert.Equal(baseline.ShaderText.Split("// Stage: Vertex").Last(), result.ShaderText.Split("// Stage: Vertex").Last());
        Assert.Equal(8, result.VariantFiles.Count);
        foreach (var (name, contents) in baseline.VariantFiles) Assert.Equal(contents, result.VariantFiles[name]);
        Assert.Equal<ushort>([1, 0], pass.ProgFragment.SubPrograms[0].KeywordIndices);
        AssertRoutes(shader, Write(shader), [0, 1, 2, 3]);
    }

    [Fact]
    public void EquivalentTogglesStayBoundOnceAndFavorCheaperVertexCompiles()
    {
        var shader = Fixture(["FIRST", "SECOND"], [0, 1, 2, 3], _ => 1, _ => 2);
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats);
        Assert.Equal(["#pragma multi_compile_vertex _ FIRST", "#pragma multi_compile_vertex _ SECOND"], Pragmas(source));
        Assert.Equal(["Vertex", "Fragment"], stats.Select(s => s.Stage));
        Assert.Equal([4, 1], stats.Select(s => s.ProjectedVariants));
        Assert.All(stats, stage =>
        {
            Assert.Equal(4, stage.OriginalVariants);
            Assert.Equal(1, stage.DistinctPrograms);
            Assert.All(stage.Decisions, d => Assert.Equal(
                stage.Stage == "Vertex" ? KeptForKeywordSpace : RemovedFromStage, d.Disposition));
        });
        AssertRoutes(shader, source, [0, 1, 2, 3]);
        Assert.Equal(source, Write(shader));
    }

    [Fact]
    public void ExpensiveSharedDimensionStaysOnVertexEvenWithTwiceAsManyVertexRows()
    {
        string[] names = [.. Enumerable.Range(1, 12).Select(i => $"LIGHT_{i}"), "VS_LOCAL"];
        const int local = 1 << 12;
        int[] masks = LightMasks(13, 0, local);
        var shader = Fixture(names, masks, m => m & local, _ => 0);
        Pass(shader).ProgFragment!.SubPrograms.RemoveRange(13, 13);
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats);
        Assert.Equal([26, 1], stats.Select(s => s.ProjectedVariants));
        Assert.All(Pragmas(source), line => Assert.StartsWith("#pragma multi_compile_vertex ", line));
        AssertRoutes(shader, source, masks);
    }

    [Fact]
    public void ExactSearchBeatsWeightedGreedyWithoutDroppingAnyKeyword()
    {
        // State counts 3, 3, 2, 2. Greedy gives 9 + 4*4 = 25, optimum is 12 + 4*3 = 24.
        int[] masks = [.. from a in new[] { 0, 1, 2 }
                          from b in new[] { 0, 4, 8 }
                          from c in new[] { 0, 16, 32, 48 }
                          select a | b | c];
        var shader = Fixture(["A1", "A2", "B1", "B2", "C", "D"], masks, _ => 1, _ => 2);
        var stats = new List<ShaderLabStageStatistics>();
        var profile = new ShaderLabVariantCostProfile(1, 4);
        string source = Write(shader, stats, profile: profile);
        Assert.Equal([12, 3], stats.Select(s => s.ProjectedVariants));
        Assert.Single(Pragmas(source), line => line.StartsWith("#pragma multi_compile_fragment "));
        AssertRoutes(shader, source, masks);
        Assert.Equal(source, Write(shader, profile: profile));
    }

    [Fact]
    public void ForcedVertexGroupsArePricedBeforeInterchangeableGroups()
    {
        int[] masks = [0, 1, 2, 4, 8, 16, 17, 18, 20, 24];
        var shader = Fixture(["A", "B", "C", "D", "TOGGLE"], masks, m => m & 15, _ => 0);
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats, profile: new(1, 4));
        // Once the five-state group is VS-only, 5 + 4*2 costs less than 10 + 4*1.
        Assert.Equal(["#pragma multi_compile_vertex _ A B C D", "#pragma multi_compile_fragment _ TOGGLE"], Pragmas(source));
        Assert.Equal([5, 2], stats.Select(s => s.ProjectedVariants));
        AssertRoutes(shader, source, masks);
    }

    [Fact]
    public void LargeSearchFindsTheExactTieWithFewerFragmentsInOriginalGroupOrder()
    {
        // The old greedy plan (416,128) ties (512,104) at weight 4.
        int[] states = [.. Enumerable.Repeat(2, 12), 13];
        const int count = 13 * 4096;
        var keep = VariantEquivalenceAnalyzer.ChooseVertexBindings(count, count, states);
        Assert.NotNull(keep);
        Assert.Equal([.. Enumerable.Repeat(true, 9), false, false, false, false], keep);
        Assert.Equal(keep, VariantEquivalenceAnalyzer.ChooseVertexBindings(count, count, states));
    }

    [Fact]
    public void WeightedCostUsesWideArithmeticAndBreaksTiesInFavorOfFewerFragments()
    {
        // Both plans cost 2,400,000,000, beyond the signed 32-bit range.
        var keep = VariantEquivalenceAnalyzer.ChooseVertexBindings(1_600_000_000, 400_000_000, [2]);
        Assert.NotNull(keep);
        Assert.True(Assert.Single(keep));
    }

    // 12 shared assignments, eight VS-only combinations. ALWAYS is present in
    // every row, so the pragma products are twice the catalog counts.
    private static (UnityShaderMetadata Shader, int[] Masks) Forward(bool vertexUsesSecond, bool fragmentUsesSecond)
    {
        int[] masks = [.. from local in new[] { 0, 32, 64, 128 }
                          from toggle in new[] { 0, 16 }
                          from mode in new[] { 0, 4, 8 }
                          from shared in Enumerable.Range(0, 4)
                          select 256 | local | toggle | mode | shared];
        var shader = Fixture(["FIRST", "SECOND", "MODE_A", "MODE_B", "LOCAL", "X", "Y", "Z", "ALWAYS"],
            masks, m => m & (vertexUsesSecond ? ~1 : ~3), m => m & (fragmentUsesSecond ? ~1 : ~3));
        var fragments = Pass(shader).ProgFragment!.SubPrograms;
        fragments.RemoveRange(12, 84);
        foreach (var row in fragments) row.SourceCode = row.SourceCode!.PadLeft(800);
        return (shader, masks);
    }

    [Fact]
    public void HeavyFragmentMovesTheToggleToVertexWithoutRewritingCatalogCounts()
    {
        var (shader, masks) = Forward(true, true);
        var stats = new List<ShaderLabStageStatistics>();
        var source = Write(shader, stats);
        Assert.Equal([96, 12], stats.Select(s => s.OriginalVariants));
        Assert.Equal([96, 6], stats.Select(s => s.ProjectedVariants));
        Assert.Equal<long?>([192, 24], stats.Select(s => s.OriginalPragmaVariants));
        Assert.Equal<long?>([192, 12], stats.Select(s => s.ProjectedPragmaVariants));
        Assert.Equal<double?>([96, 48], stats.Select(s => s.EstimatedCompileCost));
        Assert.Contains("#pragma multi_compile_vertex _ FIRST", Pragmas(source));
        Assert.Contains("#pragma multi_compile _ SECOND", Pragmas(source));
        AssertRoutes(shader, source, masks);

        stats.Clear();
        var legacy = Write(shader, stats, profile: new(1, 4));
        Assert.Equal([48, 12], stats.Select(s => s.ProjectedVariants));
        Assert.Contains("#pragma multi_compile_fragment _ FIRST", Pragmas(legacy));
        Assert.Equal(Pragmas(legacy, false), Pragmas(source, false));
        Assert.Equal(legacy.Split("// Stage: Vertex").Last(), source.Split("// Stage: Vertex").Last());
    }

    [Fact]
    public void ForcedVertexReductionPrecedesPricingAtFortyEightToTwelve()
    {
        var (shader, masks) = Forward(false, true);
        var stats = new List<ShaderLabStageStatistics>();
        var source = Write(shader, stats, profile: new(1, 4));
        Assert.Equal([48, 6], stats.Select(s => s.ProjectedVariants));
        Assert.Contains("#pragma multi_compile_vertex _ FIRST", Pragmas(source));
        Assert.Contains("#pragma multi_compile_fragment _ SECOND", Pragmas(source));
        AssertRoutes(shader, source, masks);
    }

    [Fact]
    public void MeasuredRetentionPricesTwoTogglesWithoutChangingTheirStateCounts()
    {
        var (shader, masks) = Forward(false, false);
        var stats = new List<ShaderLabStageStatistics>();
        var source = Write(shader, stats);
        Assert.Equal([48, 6], stats.Select(s => s.ProjectedVariants));
        Assert.Contains("#pragma multi_compile_vertex _ FIRST", Pragmas(source));
        Assert.Contains("#pragma multi_compile_fragment _ SECOND", Pragmas(source));
        AssertRoutes(shader, source, masks);

        stats.Clear();
        var profile = new ShaderLabVariantCostProfile(1, 7, VertexRetention: 0.25);
        var measured = Write(shader, stats, profile: profile);
        Assert.Equal([96, 3], stats.Select(s => s.ProjectedVariants));
        Assert.Equal<double?>([24, 21], stats.Select(s => s.EstimatedCompileCost));
        Assert.Equal<long?>([192, 6], stats.Select(s => s.ProjectedPragmaVariants));
        Assert.Contains("#pragma multi_compile_vertex _ FIRST", Pragmas(measured));
        Assert.Contains("#pragma multi_compile_vertex _ SECOND", Pragmas(measured));
        AssertRoutes(shader, measured, masks);
        Assert.Equal(source, Write(shader));
    }

    [Fact]
    public void HeuristicPricesEveryTrimmedRowIncludingRepeatedPrograms()
    {
        var shader = Fixture(["KEY", "A", "B"], [0, 1, 2, 3, 4, 5], m => m & 6, m => m & 4);
        foreach (var row in Pass(shader).ProgVertex!.SubPrograms)
            row.SourceCode = row.SourceCode!.PadLeft(100);
        foreach (var row in Pass(shader).ProgFragment!.SubPrograms)
            row.SourceCode = row.SourceCode!.PadLeft(row.KeywordIndices.Contains(2) ? 800 : 425) + new string(' ', 600);
        var stats = new List<ShaderLabStageStatistics>();
        Write(shader, stats);
        // Mean length (4*425 + 2*800)/6 = 550, so each of three projected rows costs 5.5.
        Assert.Equal(3, stats[1].ProjectedVariants);
        Assert.Equal(16.5, stats[1].EstimatedCompileCost);
    }

    [Theory]
    [InlineData(10, 1, 1)]
    [InlineData(2, 4, 0.125)]
    [InlineData(double.MaxValue, double.Epsilon, 1)]
    public void CheapFragmentsCanKeepBothToggles(double vertex, double fragment, double retention)
    {
        var shader = Fixture(["FIRST", "SECOND"], [0, 1, 2, 3], _ => 0, _ => 1);
        var stats = new List<ShaderLabStageStatistics>();
        var source = Write(shader, stats, profile: new(vertex, fragment, FragmentRetention: retention));
        Assert.Equal([1, 4], stats.Select(s => s.ProjectedVariants));
        Assert.All(Pragmas(source), line => Assert.StartsWith("#pragma multi_compile_fragment ", line));
        AssertRoutes(shader, source, [0, 1, 2, 3]);
    }

    [Theory]
    [InlineData(0, 1, 1, 1)]
    [InlineData(1, -1, 1, 1)]
    [InlineData(double.NaN, 1, 1, 1)]
    [InlineData(1, double.PositiveInfinity, 1, 1)]
    [InlineData(1, 1, 0, 1)]
    [InlineData(1, 1, 1, -0.1)]
    [InlineData(1, 1, 1.1, 1)]
    [InlineData(1, 1, 1, double.NaN)]
    public void InvalidProfilesUseTheWholeHeuristic(double v, double f, double vr, double fr)
    {
        var (shader, _) = Forward(true, true);
        var stats = new List<ShaderLabStageStatistics>();
        Assert.Equal(Write(shader), Write(shader, stats, profile: new(v, f, vr, fr)));
        Assert.Equal<double?>([96, 48], stats.Select(s => s.EstimatedCompileCost));
    }

    [Fact]
    public void OverflowingPriceRatioStillFavorsFewerFragmentsWithinBudget()
    {
        var (shader, _) = Forward(false, false);
        var stats = new List<ShaderLabStageStatistics>();
        Write(shader, stats, profile: new(double.Epsilon, double.MaxValue));
        Assert.Equal([96, 3], stats.Select(s => s.ProjectedVariants));
        Assert.Null(stats[1].EstimatedCompileCost);
    }

    [Fact]
    public void SparsePragmaProductCanOverflowWithoutAffectingTheProjection()
    {
        var shader = Fixture(["KEY"], [0, 1], _ => 0, _ => 0);
        for (ushort i = 1; i <= 62; i++)
        {
            shader.ParsedForm.KeywordNames.Add($"ALWAYS_{i}");
            foreach (var (_, stage) in Pass(shader).EnumerateProgramSlots())
                foreach (var row in stage.SubPrograms) row.KeywordIndices.Add(i);
        }
        var stats = new List<ShaderLabStageStatistics>();
        Write(shader, stats);
        Assert.Equal([2, 1], stats.Select(s => s.ProjectedVariants));
        Assert.All(stats, s => Assert.Null(s.OriginalPragmaVariants));
        Assert.Null(stats[0].ProjectedPragmaVariants);
        Assert.Equal(1L << 62, stats[1].ProjectedPragmaVariants);
    }

    [Fact]
    public void AllEquivalentExclusiveGroupRetainsEveryCatalogKeywordOnD3D11()
    {
        var shader = Fixture(["RED", "GREEN", "BLUE"], [0, 1, 2, 4], _ => 0, _ => 0);
        var source = Write(shader);
        Assert.Equal(["#pragma multi_compile_vertex _ RED GREEN BLUE"], Pragmas(source));
        Assert.Equal(3, Pragmas(source, false).Length);
        AssertRoutes(shader, source, [0, 1, 2, 4]);
    }

    [Theory]
    [InlineData(13)]
    [InlineData(4)]
    public void CompleteMultiChoiceDimensionCanReduceFragmentToThreePrograms(int states)
    {
        string[] names = [.. Enumerable.Range(1, states - 1).Select(i => $"LIGHT_{i}"), "MODE_A", "MODE_B"];
        int modeA = 1 << (states - 1), modeB = 1 << states;
        int[] masks = LightMasks(states, 0, modeA, modeB);
        var shader = Fixture(names, masks, m => m, m => m & (modeA | modeB));
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats);
        Assert.Equal("#pragma multi_compile_vertex _ " + string.Join(' ', names.Take(states - 1)), Pragmas(source)[0]);
        Assert.Equal("#pragma multi_compile _ MODE_A MODE_B", Pragmas(source)[1]);
        Assert.Equal(3 * states, stats[1].OriginalVariants);
        Assert.Equal(3, stats[1].DistinctPrograms);
        Assert.Equal(3, stats[1].ProjectedVariants);
        AssertRoutes(shader, source, masks);
    }

    [Fact]
    public void MissingStatesAreNotFilledByTheCatchAllEvenWhenRowCountIsDivisible()
    {
        // KEY_A has both states for no mode, but only on for B and C.
        // It must co-occur with each mode to be recovered as a separate toggle.
        var shader = Fixture(["KEY_A", "KEY_B", "KEY_C"], [0, 1, 3, 5], m => m, _ => 0);
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats);
        Assert.Contains("#pragma multi_compile _ KEY_A", Pragmas(source));
        Assert.Equal(IncompleteCoverage, stats[1].Decisions[0].Disposition);
        AssertRoutes(shader, source, [0, 1, 2, 3, 4, 5]);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ExclusiveLocalModesGiveThreeLegalAssignmentsPerSharedFamily(bool fragmentLocal)
    {
        string[] names = [.. Enumerable.Range(1, 12).Select(i => $"LIGHT_{i}"), "LOCAL_A", "LOCAL_B"];
        const int a = 1 << 12, b = 1 << 13;
        int[] masks = LightMasks(13, 0, a, b);
        var shader = Fixture(names, masks, m => fragmentLocal ? m : m & (a | b), m => fragmentLocal ? m & (a | b) : m);
        var pass = Pass(shader);
        (fragmentLocal ? pass.ProgVertex : pass.ProgFragment)!.SubPrograms.RemoveRange(13, 26);
        // A linker without the D3D11 pragma groups must still require four local assignments.
        Assert.Null(LegacyDx11VariantRouting.ProveVariantFamilies(shader.ParsedForm.KeywordNames, pass));
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats);
        var local = stats[fragmentLocal ? 1 : 0];
        Assert.Equal(39, local.OriginalVariants);
        Assert.Equal(3, local.ProjectedVariants);
        Assert.Equal(3, local.DistinctPrograms);
        Assert.Equal(RemovedFromStage, Assert.Single(local.Decisions).Disposition);
        string suffix = fragmentLocal ? "fragment" : "vertex";
        Assert.Contains($"#pragma multi_compile_{suffix} _ LOCAL_A LOCAL_B", Pragmas(source));
        Assert.Equal(names.Length, Pragmas(source, false).Length);
        AssertRoutes(shader, source, masks);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void LocalGroupProductRequiresEveryLegalNonDefaultAssignment(bool complete)
    {
        int[] masks = [.. from key in new[] { 0, 1 }
                          from mode in new[] { 0, 2, 4 }
                          from toggle in new[] { 0, 8 }
                          select key | mode | toggle];
        var shader = Fixture(["KEY", "MODE_A", "MODE_B", "TOGGLE"], masks, _ => 0, m => m);
        var pass = Pass(shader);
        pass.ProgVertex!.SubPrograms.RemoveAll(row => row.KeywordIndices.Any(i => i != 0));
        if (!complete) pass.ProgFragment!.SubPrograms.RemoveAt(masks.Length - 1);
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats);
        Assert.Equal(complete ? RemovedFromStage : UnprovenRouting, Assert.Single(stats[0].Decisions).Disposition);
        Assert.Equal(complete ? "#pragma multi_compile_fragment _ KEY" : "#pragma multi_compile _ KEY", Pragmas(source)[0]);
        AssertRoutes(shader, source, masks);
    }

    [Fact]
    public void NoEmptyDefaultAndMissingBucketsKeepFirstListedBody()
    {
        // No assignment with ALWAYS disabled exists. The first row has KEY on.
        int[] masks = [7, 6, 3, 2];
        var shader = Fixture(["KEY", "ALWAYS", "MODE"], masks, m => m, m => m & 6);
        string source = Write(shader);
        Assert.Contains("#pragma multi_compile_vertex _ KEY", Pragmas(source));
        AssertRoutes(shader, source, Enumerable.Range(0, 8));
    }

    [Fact]
    public void MultipleEliminationsSelectTheOriginalJointOffRow()
    {
        int[] masks = [.. Enumerable.Range(0, 16).Reverse()];
        var shader = Fixture(["KA", "KB", "KC", "KD"], masks, m => m & 3, m => m & 12);
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats);
        Assert.Equal(["#pragma multi_compile_vertex _ KA", "#pragma multi_compile_vertex _ KB",
            "#pragma multi_compile_fragment _ KC", "#pragma multi_compile_fragment _ KD"], Pragmas(source));
        Assert.All(stats, s => Assert.Equal(4, s.ProjectedVariants));
        AssertRoutes(shader, source, masks);
    }

    [Theory]
    [InlineData("Texture")]
    [InlineData("Sampler")]
    [InlineData("NestedMember")]
    [InlineData("Binding")]
    [InlineData("UAV")]
    [InlineData("Tier")]
    [InlineData("Type")]
    [InlineData("Requirements")]
    [InlineData("Interface")]
    [InlineData("UnresolvedBlob")]
    public void AProgramDifferencePreventsEliminationEvenWithMatchingBlobIndices(string field)
    {
        var shader = Binary();
        var rows = Pass(shader).ProgFragment!.SubPrograms;
        foreach (var row in rows)
        {
            row.BlobIndex = 1;
            row.Parameters = new()
            {
                TextureParameters = [new("albedo", 0, 2, 1)],
                SamplerParameters = [new() { InlineState = InlineSamplerState.FromUnityFlags(0) }],
                ConstantBufferParameters = [new() { Size = 32, StructParameters = [
                    new() { StructSize = 32, VectorMembers = [new() { Name = "tint" }] }] }],
                BufferBindingParameters = [new("data", 0)],
                UAVParameters = [new() { Name = "output" }],
                DebugName = row.KeywordIndices.Count.ToString(),
            };
        }
        // Separate but equal tables, including nested members and sampler state.
        Assert.Equal(["#pragma multi_compile_vertex _ KEY"], Pragmas(Write(shader)));
        var changed = rows[1];
        switch (field)
        {
            case "Texture": changed.Parameters.TextureParameters[0].Index++; break;
            case "Sampler": changed.Parameters.SamplerParameters[0].InlineState = InlineSamplerState.FromUnityFlags(1); break;
            case "NestedMember": changed.Parameters.ConstantBufferParameters[0].StructParameters[0].VectorMembers[0].Index = 16; break;
            case "Binding": changed.Parameters.BufferBindingParameters[0].Index++; break;
            case "UAV": changed.Parameters.UAVParameters[0].OriginalIndex++; break;
            case "Tier": changed.ShaderHardwareTier++; break;
            case "Type": changed.GpuProgramType++; break;
            case "Requirements": changed.ShaderRequirements++; break;
            case "Interface": changed.SourceCode = changed.SourceCode!.Replace("SV_Target", "SV_Target1"); break;
            case "UnresolvedBlob":
                rows[0].Parameters = new();
                rows[0].ParameterBlobIndex = 4;
                changed.Parameters = new();
                changed.ParameterBlobIndex = 5;
                break;
            default: throw new ArgumentException(field);
        }
        var stats = new List<ShaderLabStageStatistics>();
        Assert.Equal(["#pragma multi_compile _ KEY"], Pragmas(Write(shader, stats)));
        Assert.Equal(DifferentPrograms, Assert.Single(stats[1].Decisions).Disposition);
    }

    [Theory]
    [InlineData(false, true, 5, false)]
    [InlineData(false, true, null, false)]
    [InlineData(true, false, 5, false)]
    [InlineData(false, true, 4, true)]
    [InlineData(false, false, 5, true)]
    public void PartialConstantBuffersRequireMatchingParameterBlobs(
        bool partialCommon, bool partialRow, int? secondBlob, bool equivalent)
    {
        var shader = Binary();
        var stage = Pass(shader).ProgFragment!;
        stage.CommonParameters.ConstantBufferParameters.Add(new() { Name = "Common", IsPartialCB = partialCommon });
        foreach (var row in stage.SubPrograms)
        {
            row.Parameters.ConstantBufferParameters = [
                new() { Name = "Full", Size = 16 }, new() { Name = "Other", Size = 32, IsPartialCB = partialRow }];
        }
        stage.SubPrograms[0].ParameterBlobIndex = 4;
        stage.SubPrograms[1].ParameterBlobIndex = (uint?)secondBlob;
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats);
        Assert.Equal(equivalent ? "#pragma multi_compile_vertex _ KEY" : "#pragma multi_compile _ KEY", Assert.Single(Pragmas(source)));
        Assert.Equal(equivalent ? 1 : 2, stats[1].DistinctPrograms);
        Assert.Equal(equivalent ? RemovedFromStage : DifferentPrograms, Assert.Single(stats[1].Decisions).Disposition);
    }

    [Theory]
    [InlineData(ShaderLabKeywordLayout.Independent)]
    [InlineData(ShaderLabKeywordLayout.CacheGroups)]
    [InlineData(ShaderLabKeywordLayout.CacheStageGroups)]
    public void EquivalentRowsMatchSingleRowBaselineAcrossWriters(ShaderLabKeywordLayout layout)
    {
        var shader = Binary();
        ShaderLabPassOptions options = (_, _, _, _, _) => new([Catalog], layout);
        var baseline = ShaderLabWriter.WriteSplit(shader, "parts", options);
        var inline = Write(shader, layout: layout);
        var pass = Pass(shader);
        var rows = pass.ProgFragment!.SubPrograms;
        rows.Add(Pass(Binary()).ProgFragment!.SubPrograms[1]);
        rows.Add(rows[0]);
        Assert.Equal(4, LegacyDx11VariantRouting.ProveVariantFamilies(shader.ParsedForm.KeywordNames, pass)!.Count);
        for (int i = 0; i < 2; i++)
        {
            var stats = new List<ShaderLabStageStatistics>();
            Assert.Equal(inline, Write(shader, stats, layout));
            if (layout == ShaderLabKeywordLayout.CacheStageGroups)
            {
                Assert.Equal(4, stats[1].OriginalVariants);
                Assert.Equal(1, stats[1].ProjectedVariants);
            }
            var split = ShaderLabWriter.WriteSplit(shader, "parts", options);
            Assert.Equal(baseline.ShaderText, split.ShaderText);
            Assert.Equal(baseline.VariantFiles, split.VariantFiles);
            var files = new Dictionary<string, string>();
            Assert.Equal(baseline.ShaderText, ShaderLabWriter.WriteSplitTo(shader, "parts", files.Add, options));
            Assert.Equal(baseline.VariantFiles, files);
        }
        Assert.Equal(4, rows.Count);
        Assert.Same(rows[0], rows[3]);
    }

    [Fact]
    public void ConflictingSourceKeepsEveryBodyAndBlocksProjection()
    {
        var shader = Binary();
        var rows = Pass(shader).ProgFragment!.SubPrograms;
        var conflict = Pass(Binary()).ProgFragment!.SubPrograms[1];
        conflict.SourceCode += " // distinct source";
        rows.Add(conflict);
        var stats = new List<ShaderLabStageStatistics>();
        var source = Write(shader, stats);
        Assert.Contains(rows[1].SourceCode + Environment.NewLine, source);
        Assert.Contains(conflict.SourceCode, source);
        Assert.Equal(2, stats.Count);
        Assert.All(stats, s => Assert.Equal(UnprovenRouting, Assert.Single(s.Decisions).Disposition));
        var split = ShaderLabWriter.WriteSplit(shader, "parts");
        Assert.Equal(5, split.VariantFiles.Count);
        Assert.DoesNotContain("distinct source", split.VariantFiles["Sub0_Pass0_Fragment_b1.hlsl"]);
        Assert.Contains("distinct source", split.VariantFiles["Sub0_Pass0_Fragment_b1_v2.hlsl"]);
    }

    [Fact]
    public void OnlyOneLogicalBodyStaysInlineAndRealFileCollisionsSurvive()
    {
        var shader = Fixture([], [0], _ => 1, _ => 2);
        var baseline = ShaderLabWriter.Write(shader);
        foreach (var (_, stage) in Pass(shader).EnumerateProgramSlots())
            stage.SubPrograms.Add(stage.SubPrograms[0]);
        var split = ShaderLabWriter.WriteSplit(shader, "parts");
        Assert.Equal(baseline, split.ShaderText);
        Assert.Empty(split.VariantFiles);

        shader = Binary();
        var rows = Pass(shader).ProgFragment!.SubPrograms;
        rows[1].BlobIndex = rows[0].BlobIndex;
        rows.Add(rows[1]);
        split = ShaderLabWriter.WriteSplit(shader, "parts");
        Assert.Equal(4, split.VariantFiles.Count);
        Assert.Contains("Sub0_Pass0_Fragment_b0_v2.hlsl", split.VariantFiles.Keys);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void DuplicateParameterLayoutsRequireMatchingBlobs(bool partialCommon, bool partialRow)
    {
        var shader = Binary();
        var stage = Pass(shader).ProgFragment!;
        stage.CommonParameters.ConstantBufferParameters.Add(new() { IsPartialCB = partialCommon });
        var rows = stage.SubPrograms;
        rows.Add(Pass(Binary()).ProgFragment!.SubPrograms[1]);
        foreach (var row in rows.Skip(1))
            row.Parameters.ConstantBufferParameters = [new() { IsPartialCB = partialRow,
                StructParameters = [new() { VectorMembers = [new() { Name = "tint" }] }] }];
        rows[2].ParameterBlobIndex = 7;
        bool Proven() => LegacyDx11VariantRouting.ProveVariantFamilies(shader.ParsedForm.KeywordNames, Pass(shader)) is not null;
        Assert.False(Proven());
        rows[1].ParameterBlobIndex = 6;
        Assert.False(Proven());
        rows[1].ParameterBlobIndex = 7;
        Assert.True(Proven());
        rows[2].Parameters.ConstantBufferParameters[0].StructParameters[0].VectorMembers[0].Index = 16;
        Assert.False(Proven());
        var split = ShaderLabWriter.WriteSplit(shader, "parts");
        Assert.Equal(5, split.VariantFiles.Count);
        Assert.Contains("Sub0_Pass0_Fragment_b1_v2.hlsl", split.VariantFiles.Keys);
    }

    [Theory]
    [InlineData("DuplicateRow")]
    [InlineData("DuplicateIndex")]
    [InlineData("MissingHlsl")]
    [InlineData("Failed")]
    [InlineData("NotHlsl")]
    [InlineData("MissingParameters")]
    [InlineData("MalformedCommon")]
    [InlineData("OversizedParameters")]
    public void AmbiguousOrIncompleteInputsRetainOriginalDeclarations(string problem)
    {
        var shader = Binary();
        var stage = Pass(shader).ProgFragment!;
        var row = stage.SubPrograms[1];
        switch (problem)
        {
            case "DuplicateRow":
                stage.SubPrograms.Add(new() { Success = true, KeywordIndices = [.. row.KeywordIndices],
                    SourceCode = row.SourceCode, BlobIndex = row.BlobIndex + 1 });
                break;
            case "DuplicateIndex": row.KeywordIndices.Add(0); break;
            case "MissingHlsl": row.SourceCode = " "; break;
            case "Failed": row.Success = false; break;
            case "NotHlsl": row.SourceLanguage = "glsl"; break;
            case "MissingParameters": row.Parameters = null!; break;
            case "MalformedCommon": stage.CommonParameters.TextureParameters = null!; break;
            case "OversizedParameters": row.Parameters.EntryPoint = new string('x', 256 * 1024); break;
            default: throw new ArgumentException(problem);
        }
        var stats = new List<ShaderLabStageStatistics>();
        Assert.Equal(["#pragma multi_compile _ KEY"], Pragmas(Write(shader, stats)));
        Assert.Equal(2, stats.Count);
        Assert.All(stats, s => Assert.Equal(s.OriginalVariants, s.ProjectedVariants));
        if (problem is "DuplicateRow" or "DuplicateIndex")
            Assert.All(stats, s => Assert.Equal(UnprovenRouting, Assert.Single(s.Decisions).Disposition));
    }

    [Fact]
    public void InvalidSymbolsOrAliasesKeepTheIndependentFallback()
    {
        var shader = Fixture(["KEY", "KEY"], [0, 1, 2, 3], m => m, _ => 0);
        foreach (var names in new List<string>[] { ["KEY", "KEY"], ["KEY", "BAD-NAME"], ["KEY"], ["KEY", "defined"] })
        {
            shader.ParsedForm.KeywordNames = names;
            Assert.Equal(Write(shader, layout: ShaderLabKeywordLayout.Independent), Write(shader));
        }
    }

    [Fact]
    public void IncompletePartnersBlockOtherwiseEquivalentProjection()
    {
        var shader = Fixture(["MODE", "KEY"], [0, 1, 2, 3], m => m, m => m & 1);
        Pass(shader).ProgVertex!.SubPrograms.RemoveRange(1, 2);
        var stats = new List<ShaderLabStageStatistics>();
        Assert.Contains("#pragma multi_compile _ KEY", Pragmas(Write(shader, stats, profile: new(1, 1000))));
        Assert.All(stats, s =>
        {
            Assert.Null(s.EstimatedCompileCost);
            Assert.Equal(s.OriginalPragmaVariants, s.ProjectedPragmaVariants);
            Assert.All(s.Decisions, d => Assert.Equal(UnprovenRouting, d.Disposition));
        });
    }

    [Fact]
    public void CompleteLocalAssignmentsRemainLocalAfterSharedReduction()
    {
        var shader = Fixture(["SHARED", "VS_LOCAL", "PS_LOCAL"], [0, 1, 2, 3], m => m, m => m & 2);
        foreach (var row in Pass(shader).ProgFragment!.SubPrograms)
            if (row.KeywordIndices.Remove(1)) row.KeywordIndices.Add(2);
        string source = Write(shader);
        Assert.Equal(["#pragma multi_compile_vertex _ SHARED", "#pragma multi_compile_vertex _ VS_LOCAL",
            "#pragma multi_compile_fragment _ PS_LOCAL"], Pragmas(source));
        AssertRoutes(shader, source, Enumerable.Range(0, 8));
    }

    [Fact]
    public void ExcludedEngineMacroRemainsAnIndependentLocalIndexForRouting()
    {
        var shader = Fixture(["KEY", "UNITY_PASS_FORWARDADD", "A", "B"], [0, 3, 7, 11], _ => 0, m => m);
        var pass = Pass(shader);
        pass.Tags.Tags.Add(new() { First = "LightMode", Second = "ForwardAdd" });
        pass.ProgVertex!.SubPrograms.RemoveRange(2, 2);
        pass.ProgVertex.SubPrograms[1].KeywordIndices.Remove(1);
        // KEY has all three local choices but only with the engine macro enabled.
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats);
        Assert.Equal(["#pragma multi_compile _ KEY", "#pragma multi_compile_fragment _ A B"], Pragmas(source));
        Assert.All(stats, s => Assert.Equal(UnprovenRouting, Assert.Single(s.Decisions).Disposition));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ManyLocalKeywordsUseActualGroupSizesWithoutOverflow(bool exclusive)
    {
        var shader = Fixture(["KEY"], [0, 1], _ => 0, m => m);
        var rows = Pass(shader).ProgFragment!.SubPrograms;
        for (ushort i = 1; i <= 32; i++)
        {
            shader.ParsedForm.KeywordNames.Add($"LOCAL_{i}");
            if (exclusive)
                rows.Add(new() { Success = true, KeywordIndices = [0, i], SourceCode = rows[1].SourceCode });
            else
                rows[1].KeywordIndices.Add(i);
        }
        // One 33-state local group is complete. 32 co-occurring toggles would
        // require 2^32 rows, so the proof must fail without wrapping or throwing.
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats);
        Assert.Equal(exclusive ? RemovedFromStage : UnprovenRouting, Assert.Single(stats[0].Decisions).Disposition);
        Assert.Equal(exclusive ? "#pragma multi_compile_fragment _ KEY" : "#pragma multi_compile _ KEY", Pragmas(source)[0]);
    }

    [Fact]
    public void LegacyNameTableAndEngineMacroRemainInOriginalRouting()
    {
        var shader = Fixture(["KEY", "UNITY_PASS_FORWARDADD"], [2, 3], m => m, _ => 0);
        var pass = Pass(shader);
        pass.NameIndices = [new() { First = "KEY", Second = 0 }, new() { First = "UNITY_PASS_FORWARDADD", Second = 1 }];
        shader.ParsedForm.KeywordNames.Clear();
        pass.Tags.Tags.Add(new() { First = "LightMode", Second = "ForwardAdd" });
        string source = Write(shader);
        Assert.Equal(["#pragma multi_compile_vertex _ KEY"], Pragmas(source));
        Assert.Contains("defined(UNITY_PASS_FORWARDADD)", source);
        Assert.DoesNotContain("KEYWORD_", source);
    }

    [Theory]
    [InlineData("UNITY_CUSTOM")]
    [InlineData("STEREO_INSTANCING_ON")]
    [InlineData("STEREO_MULTIVIEW_ON")]
    [InlineData("PROCEDURAL_INSTANCING_ON")]
    [InlineData("XR_VIEW")]
    [InlineData("VR_MODE")]
    public void EngineAndVrKeywordsRemainShared(string name)
    {
        var shader = Fixture([name], [0, 1], _ => 0, _ => 0);
        Assert.Equal(["#pragma multi_compile _ " + name], Pragmas(Write(shader)));
    }

    [Theory]
    [InlineData("Vertex")]
    [InlineData("Fragment")]
    public void LineNumberInOneStagePreventsTheOtherFromMovingInlineBodies(string stage)
    {
        var shader = Fixture(["KEY"], [0, 1], _ => 0, _ => 1);
        var row = Pass(shader).GetProgramSlot(stage)!.SubPrograms[1];
        row.SourceCode = "static const int line = __LINE__;\n" + row.SourceCode;
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats);
        Assert.Equal(Write(shader, layout: ShaderLabKeywordLayout.Independent), source);
        Assert.Equal(2, stats.Count);
        Assert.All(stats, st =>
        {
            Assert.Equal(MacroDependency, Assert.Single(st.Decisions).Disposition);
            Assert.Equal(st.OriginalVariants, st.ProjectedVariants);
        });
    }

    [Theory]
    [InlineData("#ifdef KEY\n#endif")]
    [InlineData("#include \"lighting.hlsl\"")]
    [InlineData("static const int x = KEY;")]
    [InlineData("static const int x = __LINE__;")]
    public void EqualSourceTextWithPreprocessorDependenciesDoesNotProveEquality(string prefix)
    {
        var shader = Binary();
        foreach (var row in Pass(shader).ProgFragment!.SubPrograms) row.SourceCode = prefix + "\n" + row.SourceCode;
        Assert.Equal(["#pragma multi_compile _ KEY"], Pragmas(Write(shader)));
    }

    [Fact]
    public void OnlyPlainAnnotationsAndDirectCacheStagePassesAreEligible()
    {
        var shader = Binary();
        const string original = "#pragma multi_compile _ KEY";
        Assert.Equal([original], Pragmas(ShaderLabWriter.Write(shader)));
        Assert.Equal([original], Pragmas(Write(shader, layout: ShaderLabKeywordLayout.CacheGroups)));
        Assert.Equal([original], Pragmas(Write(shader, annotation: Catalog + "\n#define VALUE KEY")));
        foreach (var stage in new[] { "Geometry", "Hull", "Domain", "Compute", "RayTracing" })
        {
            var other = Binary();
            Pass(other).SetProgramSlot(stage, new() { SubPrograms = [new() { Success = true, SourceCode = "void main() {}" }] });
            Assert.Equal([original], Pragmas(Write(other)));
        }
    }

    [Fact]
    public void NoKeywordIsLostWhenOnlyOneStageOriginallyDeclaredIt()
    {
        var shader = Fixture(["KEY"], [0, 1], _ => 0, _ => 0);
        Pass(shader).ProgFragment!.SubPrograms.RemoveAt(1);
        Assert.Equal(["#pragma multi_compile_vertex _ KEY"], Pragmas(Write(shader)));
    }

    // Independent oracle: evaluate generated guards under stage-visible macros,
    // then compare to exact original rows (or the original default for holes).
    private static void AssertRoutes(UnityShaderMetadata shader, string source, IEnumerable<int> masks, bool d3d = true)
    {
        var names = shader.ParsedForm.KeywordNames;
        var declarations = Pragmas(source, d3d).Select(line => line.Split(' ')).ToArray();
        Assert.Equal(names.Order(), declarations.SelectMany(parts => parts.Skip(3)).Order());
        foreach (var (stage, slot) in Pass(shader).EnumerateProgramSlots())
        {
            string suffix = "_" + stage.ToLowerInvariant();
            var visible = declarations.Where(p => p[1] is "multi_compile" or "multi_compile_local"
                    || p[1].EndsWith(suffix, StringComparison.Ordinal))
                .SelectMany(p => p.Skip(3)).ToHashSet();
            var universe = slot.SubPrograms.SelectMany(p => p.KeywordIndices).Distinct().ToArray();
            var fallback = slot.SubPrograms.FirstOrDefault(p => p.KeywordIndices.Count == 0) ?? slot.SubPrograms.First();
            string block = source.Split("#ifdef SHADER_STAGE_" + stage.ToUpperInvariant())[1].Split("#endif")[0];
            foreach (int mask in masks)
            {
                var active = universe.Where(i => (mask & (1 << i)) != 0).ToHashSet();
                var expected = slot.SubPrograms.SingleOrDefault(p => active.SetEquals(p.KeywordIndices));
                var enabled = active.Select(i => names[i]).Where(visible.Contains).ToHashSet();
                var projected = slot.SubPrograms.SingleOrDefault(p => enabled.SetEquals(p.KeywordIndices.Select(i => names[i])));
                Assert.Equal(expected is null, projected is null);
                var selected = ReadBranch(block, enabled);
                Assert.Equal((projected ?? fallback).BlobIndex, selected);
                var row = slot.SubPrograms.Single(p => p.BlobIndex == selected);
                Assert.Equal((expected ?? fallback).SourceCode, row.SourceCode);
                Assert.Equal((expected ?? fallback).ParameterBlobIndex, row.ParameterBlobIndex);
            }
        }
    }

    private static uint ReadBranch(string block, HashSet<string> enabled)
    {
        bool match = true;
        foreach (string line in block.Split('\n').Select(s => s.Trim()))
        {
            if (line.StartsWith("#if ") || line.StartsWith("#elif "))
                match = line[(line.IndexOf(' ') + 1)..].Split(" && ").All(term =>
                    enabled.Contains(term[(term.IndexOf('(') + 1)..^1]) != term.StartsWith('!'));
            if (line == "#else") match = true;
            if (match && line.StartsWith("// Stage:")) return uint.Parse(line.Split("Blob: ")[1].Split(',')[0]);
        }
        throw new InvalidOperationException("No body selected");
    }
}
