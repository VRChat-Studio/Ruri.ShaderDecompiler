using Ruri.ShaderTools.Unity.ShaderLab;
using Ruri.ShaderTools.Pipeline;
using Silk.NET.SPIRV;
using Xunit;
using static Ruri.ShaderTools.Unity.ShaderLab.ShaderLabKeywordDisposition;

namespace Ruri.ShaderTools.Tests;

public sealed partial class ShaderLabVariantTests
{
    private static readonly ShaderLabVariantCostProfile EqualCosts = new(1, 1) { GeometryUnitCost = 1 };

    // Deliberately distinct VG and GF semantics. A direct VS->FS comparison fails.
    private const string VertexBody = """
        struct SPIRV_Cross_Input { float4 p : POSITION; };
        struct SPIRV_Cross_Output { float4 v : TEXCOORD0; };
        SPIRV_Cross_Output main(SPIRV_Cross_Input stage_input)
        {
            SPIRV_Cross_Output o;
            o.v = stage_input.p + VALUE;
            return o;
        }
        """;
    private const string GeometryBody = """
        struct SPIRV_Cross_Input { float4 v : TEXCOORD0; };
        struct SPIRV_Cross_Output
        {
            float4 data : TEXCOORD4;
            float4 pos : SV_Position;
        };
        [maxvertexcount(3)]
        void main(triangle SPIRV_Cross_Input stage_input[3], inout TriangleStream<SPIRV_Cross_Output> geometry_stream)
        {
            SPIRV_Cross_Output o;
            for (int i = 0; i < 3; i++)
            {
                o.pos = stage_input[i].v;
                o.data = o.pos + VALUE;
                geometry_stream.Append(o);
            }
            geometry_stream.RestartStrip();
        }
        """;
    private const string FragmentBody = """
        struct SPIRV_Cross_Input { float4 data : TEXCOORD4; };
        struct SPIRV_Cross_Output { float4 color : SV_Target0; };
        SPIRV_Cross_Output main(SPIRV_Cross_Input stage_input)
        {
            SPIRV_Cross_Output o;
            o.color = stage_input.data + VALUE;
            return o;
        }
        """;

    private static UnityShaderMetadata GeometryFixture(string[] names, int[] shared,
        int v = 0, int g = 0, int f = 0, int[]? vertices = null, int[]? geometries = null, int[]? fragments = null)
    {
        UnitySerializedProgram Slot(string body, int affected, int[]? masks) => new()
        {
            SubPrograms = (masks ?? shared).Select((mask, index) => new UnitySerializedSubProgram
            {
                BlobIndex = (uint)index, ParameterBlobIndex = (uint)(mask & affected), Success = true,
                KeywordIndices = Enumerable.Range(0, names.Length).Where(i => (mask & (1 << i)) != 0)
                    .Select(i => (ushort)i).ToList(),
                SourceCode = body.Replace("VALUE", $"{mask & affected}.0"),
            }).ToList(),
        };
        var pass = new UnitySerializedPass
        {
            ProgVertex = Slot(VertexBody, v, vertices),
            ProgGeometry = Slot(GeometryBody, g, geometries),
            ProgFragment = Slot(FragmentBody, f, fragments),
        };
        return new() { ParsedForm = new()
        {
            Name = "Geometry", KeywordNames = [.. names], SubShaders = [new() { Passes = [pass] }],
        } };
    }

    [Fact]
    public void PipelineOrderIsIndependentOfSlotBitsAndSplitSourceIsUntouched()
    {
        int[] masks = [7, 5, 6, 4, 3, 1, 2, 0];
        var shader = GeometryFixture(["VS_KEY", "GS_KEY", "PS_KEY"], masks, 1, 2, 4);
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats);
        Assert.Equal(["Vertex", "Geometry", "Fragment"], stats.Select(s => s.Stage));
        Assert.Equal([2, 2, 2], stats.Select(s => s.ProjectedVariants));
        Assert.Equal(["#pragma multi_compile_vertex _ VS_KEY", "#pragma multi_compile_geometry _ GS_KEY",
            "#pragma multi_compile_fragment _ PS_KEY"], Pragmas(source));
        AssertRoutes(shader, source, masks);

        ShaderLabDocument Split(ShaderLabKeywordLayout layout) =>
            ShaderLabWriter.WriteSplit(shader, "parts", (_, _, _, _, _) => new([Catalog], layout));
        var before = Split(ShaderLabKeywordLayout.Independent);
        var after = Split(ShaderLabKeywordLayout.CacheStageGroups);
        Assert.Equal(Pragmas(before.ShaderText), Pragmas(after.ShaderText, false));
        Assert.Equal(before.ShaderText.Split("// Stage: Vertex").Last(), after.ShaderText.Split("// Stage: Vertex").Last());
        Assert.Contains(Catalog, after.ShaderText);
        Assert.Equal(24, after.VariantFiles.Count);
        foreach (var (name, body) in before.VariantFiles) Assert.Equal(body, after.VariantFiles[name]);
    }

    [Theory]
    [InlineData(0, 1, 1)]
    [InlineData(1, 0, 1)]
    [InlineData(1, 1, 0)]
    public void TwoRequiredStagesRetainOneGlobalDeclaration(int v, int g, int f)
    {
        var shader = GeometryFixture(["KEY"], [0, 1], v, g, f);
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats);
        Assert.Equal(["#pragma multi_compile _ KEY"], Pragmas(source));
        Assert.All(stats, s => Assert.Equal(2, s.ProjectedVariants));
        Assert.Single(stats, s => s.Decisions.Single().Disposition == UnsupportedStageMask);
        AssertRoutes(shader, source, [0, 1]);
    }

    [Theory]
    [InlineData("Vertex")]
    [InlineData("Geometry")]
    [InlineData("Fragment")]
    public void PairOnlySharedKeywordBlocksEntireProjection(string missing)
    {
        var shader = GeometryFixture(["COMMON", "PAIR"], [0, 1, 2, 3], f: 1);
        Pass(shader).GetProgramSlot(missing)!.SubPrograms.RemoveRange(2, 2);
        AssertSkipped(shader, UnprovenRouting);
        AssertRoutes(shader, Write(shader), [0, 1, 2, 3]);
    }

    private const string EmitHelper = """
        void EmitHelper(bool enabled, inout TriangleStream<SPIRV_Cross_Output> sink)
        {
            SPIRV_Cross_Output o;
            if (enabled) sink.Append(o);
        }
        """;

    private static UnitySerializedPass EmissionPass(string body, string helpers = "", string kind = "TriangleStream")
    {
        var pass = Pass(GeometryFixture([], [0]));
        string prefix = GeometryBody[..GeometryBody.IndexOf("[maxvertexcount", StringComparison.Ordinal)];
        pass.ProgGeometry!.SubPrograms.Single().SourceCode = (prefix + $$"""
            {{helpers}}
            [maxvertexcount(3)]
            void main(triangle SPIRV_Cross_Input stage_input[3], inout TriangleStream<SPIRV_Cross_Output> entry_stream)
            {
                SPIRV_Cross_Output o;
                {{body}}
            }
            """).Replace("TriangleStream", kind);
        return pass;
    }

    [Fact]
    public void StandalonePrimitiveIdLinksWithoutEntryEdits()
    {
        var pass = EmissionPass("entry_stream.Append(o);");
        var gs = pass.ProgGeometry!.SubPrograms.Single();
        string source = HlslGeometrySystemInputs.Restore("static int vrcr_gs_primitive_27;\n" + gs.SourceCode,
            new([new(BuiltIn.PrimitiveId, 27, "int")], 1, new("triangle", 3)));
        Assert.Contains("uint _ruri_geometry_primitive_id : SV_PrimitiveID", source);
        Assert.Contains("vrcr_gs_primitive_27 = asint(_ruri_geometry_primitive_id);", source);
        gs.SourceCode = source;
        var result = LegacyDx11GeometryInterfaceLinker.Link(pass, allowPadding: false);
        Assert.True(result.Success, result.Diagnostic);
        Assert.Equal(source, gs.SourceCode);
    }

    [Theory]
    [InlineData("float4", false, true)]
    [InlineData("uint", false, false)]
    [InlineData("float4", true, true)]
    public void RecoveredVertexFieldStillRequiresProducerAndSupportedTopology(string type, bool instanced, bool accepted)
    {
        var pass = EmissionPass("entry_stream.Append(o);");
        var gs = pass.ProgGeometry!.SubPrograms.Single();
        string stripped = gs.SourceCode!.Replace("struct SPIRV_Cross_Input { float4 v : TEXCOORD0; };", "");
        var plan = new HlslGeometrySystemInputs.Plan(
            instanced ? [new(BuiltIn.InvocationId, 12, "uint")] : [], instanced ? 32u : 1u, new("triangle", 3), true);
        string source = HlslGeometrySystemInputs.Restore(
            (instanced ? "static uint vrcr_gs_invocation_12;\n" : "") + stripped, plan);
        Assert.Contains("float4 _ruri_geometry_unused : TEXCOORD0;", source);
        Assert.Equal(instanced, source.Contains("SV_GSInstanceID"));
        var vs = pass.ProgVertex!.SubPrograms.Single();
        vs.SourceCode = vs.SourceCode!.Replace("float4 v :", type + " v :");
        gs.SourceCode = source;
        var result = LegacyDx11GeometryInterfaceLinker.Link(pass, allowPadding: false);
        Assert.Equal(accepted, result.Success);
        Assert.Equal(source, gs.SourceCode);
    }

    private static UnityShaderMetadata StereoGeometry()
    {
        var shader = GeometryFixture(["STEREO_INSTANCING_ON"], [0, 1], g: 1);
        var pass = Pass(shader);
        pass.ProgVertex!.SubPrograms[1].SourceCode = """
            struct SPIRV_Cross_Input
            {
                float4 p : POSITION0;
                uint gl_InstanceIndex : SV_InstanceID;
            };
            struct SPIRV_Cross_Output
            {
                float4 v : TEXCOORD0;
                uint vrcr_io_70_SV_InstanceID : TEXCOORD4;
                uint vrcr_io_71_SV_RenderTargetArrayIndex : TEXCOORD5;
                uint gl_Layer : SV_RenderTargetArrayIndex;
            };
            SPIRV_Cross_Output main(SPIRV_Cross_Input stage_input)
            {
                SPIRV_Cross_Output o;
                o.v = stage_input.p;
                o.vrcr_io_70_SV_InstanceID = stage_input.gl_InstanceIndex;
                o.vrcr_io_71_SV_RenderTargetArrayIndex = stage_input.gl_InstanceIndex & 1u;
                o.gl_Layer = o.vrcr_io_71_SV_RenderTargetArrayIndex;
                return o;
            }
            """;
        pass.ProgGeometry!.SubPrograms[1].SourceCode = """
            static uint vrcr_io_43_SV_InstanceID[3];
            static uint vrcr_io_44_SV_RenderTargetArrayIndex[3];
            struct SPIRV_Cross_Input
            {
                uint vrcr_io_43_SV_InstanceID : TEXCOORD4;
                uint vrcr_io_44_SV_RenderTargetArrayIndex : TEXCOORD5;
            };
            struct SPIRV_Cross_Output
            {
                float2 data : TEXCOORD4;
                float4 gl_Position : SV_Position;
                uint gl_Layer : SV_RenderTargetArrayIndex;
            };
            static uint vrcr_gs_primitive_174 = 0u;
            static uint vrcr_gs_invocation_178 = 0u;
            void geom_main(triangle SPIRV_Cross_Input stage_input[3], inout TriangleStream<SPIRV_Cross_Output> geometry_stream)
            {
                SPIRV_Cross_Output o;
                o.data = float2(vrcr_gs_invocation_178, vrcr_gs_primitive_174);
                o.gl_Position = float4(o.data, 0.0, 1.0);
                o.gl_Layer = vrcr_io_44_SV_RenderTargetArrayIndex[0];
                if (vrcr_io_43_SV_InstanceID[0]) geometry_stream.Append(o);
            }
            [instance(32)]
            [maxvertexcount(144)]
            void main(triangle SPIRV_Cross_Input stage_input[3], inout TriangleStream<SPIRV_Cross_Output> geometry_stream, uint _ruri_geometry_primitive_id : SV_PrimitiveID, uint vrcr_gs_invocation_178_param : SV_GSInstanceID)
            {
                vrcr_gs_primitive_174 = _ruri_geometry_primitive_id;
                vrcr_gs_invocation_178 = vrcr_gs_invocation_178_param;
                for (int i = 0; i < 3; i++)
                {
                    vrcr_io_43_SV_InstanceID[i] = stage_input[i].vrcr_io_43_SV_InstanceID;
                }
                for (int i = 0; i < 3; i++)
                {
                    vrcr_io_44_SV_RenderTargetArrayIndex[i] = stage_input[i].vrcr_io_44_SV_RenderTargetArrayIndex;
                }
                geom_main(stage_input, geometry_stream);
            }
            """;
        pass.ProgFragment!.SubPrograms[1].SourceCode = FragmentBody
            .Replace("float4 data", "float2 data")
            .Replace("stage_input.data + VALUE", "float4(stage_input.data, 0.0, 1.0)");
        return shader;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void InstancedGeometryPreservesBothScalarInputsAndVertexLoops(bool reverse)
    {
        var shader = StereoGeometry();
        var pass = Pass(shader);
        var gs = pass.ProgGeometry!.SubPrograms[1];
        if (reverse) gs.SourceCode = gs.SourceCode!.ReplaceLineEndings("\n")
            .Replace("[instance(32)]\n[maxvertexcount(144)]", "[maxvertexcount(144)] /* comment */ [instance(32)]")
            .ReplaceLineEndings("\r\n");
        string original = gs.SourceCode!;
        var result = LegacyDx11GeometryInterfaceLinker.Link(pass);
        Assert.True(result.Success, result.Diagnostic);
        Assert.Equal(2, result.CompatibleTriples);
        Assert.Equal(1, result.AddedPaddingFields);
        Assert.Equal(6, result.SourceProofs.Count);
        var changed = Assert.Single(result.SourceProofs, p => p.BeforeSha256 != p.AfterSha256);
        Assert.Equal("Geometry", changed.Stage);
        Assert.Equal(gs.BlobIndex, changed.BlobIndex);
        Assert.Equal(["TEXCOORD0"], changed.PaddingSemantics);
        const string firstField = "    uint vrcr_io_43_SV_InstanceID : TEXCOORD4;";
        string newline = original.Contains("\r\n") ? "\r\n" : "\n";
        Assert.Equal(original.Replace(firstField,
            "    float4 _ruri_geometry_padding_TEXCOORD0 : TEXCOORD0;" + newline + firstField), gs.SourceCode);
        var exact = LegacyDx11GeometryInterfaceLinker.Link(pass, allowPadding: false);
        Assert.True(exact.Success, exact.Diagnostic);
        Assert.Equal("EXACT_SOURCE_CHAIN_VALIDATED", exact.Status);
        Assert.Equal(0, exact.AddedPaddingFields);
        Assert.All(exact.SourceProofs, p => Assert.Equal(p.BeforeSha256, p.AfterSha256));
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats);
        Assert.Equal(["#pragma multi_compile _ STEREO_INSTANCING_ON"], Pragmas(source));
        Assert.Equal(3, stats.Count);
        Assert.All(stats, s => Assert.Equal(ProtectedKeyword, Assert.Single(s.Decisions).Disposition));
        AssertRoutes(shader, source, [0, 1]);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void InstanceAttributeSurvivesLineDirectiveWithOrWithoutSignedInvocation(bool readInvocation)
    {
        var pass = EmissionPass("entry_stream.Append(o);");
        var gs = pass.ProgGeometry!.SubPrograms.Single();
        string input = "static int vrcr_gs_primitive_27;\n"
            + (readInvocation ? "static int vrcr_gs_invocation_12;\n" : "")
            + gs.SourceCode!.Replace("[maxvertexcount", "[instance(4)]\n#line 32 \"geometry.hlsl\"\n[maxvertexcount");
        var inputs = new List<HlslGeometrySystemInputs.Input> { new(BuiltIn.PrimitiveId, 27, "int") };
        if (readInvocation) inputs.Add(new(BuiltIn.InvocationId, 12, "int"));
        string source = HlslGeometrySystemInputs.Restore(input, new(inputs, 4, new("triangle", 3)));
        Assert.Contains("vrcr_gs_primitive_27 = asint(_ruri_geometry_primitive_id);", source);
        Assert.Equal(readInvocation, source.Contains("SV_GSInstanceID"));
        if (readInvocation) Assert.Contains(", int vrcr_gs_invocation_12_param : SV_GSInstanceID", source);
        gs.SourceCode = source;
        var result = LegacyDx11GeometryInterfaceLinker.Link(pass, allowPadding: false);
        Assert.True(result.Success, result.Diagnostic);
        Assert.Equal(source, gs.SourceCode);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void LegacyPrimitiveExtractionAfterInvocationRequiresSeparateTarget(bool alias)
    {
        var pass = EmissionPass("entry_stream.Append(o);");
        var gs = pass.ProgGeometry!.SubPrograms.Single();
        string target = alias ? "vrcr_gs_invocation_12" : "primitive";
        string input = "static uint vrcr_gs_invocation_12;\n" + (alias ? "" : "static uint primitive;\n")
            + gs.SourceCode!.Replace("float4 v : TEXCOORD0;", $"float4 v : TEXCOORD0;\n    uint {target} : SV_PrimitiveID;")
                .Replace("SPIRV_Cross_Output o;", $"{target} = stage_input.{target};\n    SPIRV_Cross_Output o;");
        gs.SourceCode = HlslGeometrySystemInputs.Restore(input,
            new([new(BuiltIn.InvocationId, 12, "uint")], 4, new("triangle", 3)));
        if (alias)
        {
            Assert.Equal("UNSUPPORTED_GEOMETRY_PRIMITIVE_ID_GLUE", AssertGeometryRollback(pass));
            return;
        }
        var result = LegacyDx11GeometryInterfaceLinker.Link(pass);
        Assert.True(result.Success, result.Diagnostic);
        Assert.Contains("SV_GSInstanceID, uint _ruri_geometry_primitive_id : SV_PrimitiveID)", gs.SourceCode);
        Assert.Contains("primitive = _ruri_geometry_primitive_id;", gs.SourceCode);
        Assert.DoesNotContain("stage_input.primitive", gs.SourceCode);
        var exact = LegacyDx11GeometryInterfaceLinker.Link(pass, allowPadding: false);
        Assert.True(exact.Success, exact.Diagnostic);
    }

    [Theory]
    [InlineData("\n")]
    [InlineData("\r\n")]
    public void LineDirectiveCannotExposeCommentedStreamEmissionOrAttributes(string newline)
    {
        const string directive = "#line 32 \"geometry.hlsl\" /*\n";
        var rejected = EmissionPass((directive + "entry_stream.Append(o);\n*/\nreturn;").ReplaceLineEndings(newline));
        Assert.StartsWith("UNPROVEN_GEOMETRY_EMISSION", AssertGeometryRollback(rejected));

        var pass = EmissionPass("entry_stream.Append(o);");
        var gs = pass.ProgGeometry!.SubPrograms.Single();
        string source = gs.SourceCode!.Replace("[maxvertexcount",
            "[instance(4)]\n" + directive + "[instance(9)]\n*/\n[maxvertexcount").ReplaceLineEndings(newline);
        gs.SourceCode = HlslGeometrySystemInputs.Restore(source, new([], 4, new("triangle", 3)));
        Assert.Equal(source, gs.SourceCode);
        var linked = LegacyDx11GeometryInterfaceLinker.Link(pass, allowPadding: false);
        Assert.True(linked.Success, linked.Diagnostic);
        Assert.Equal(source, gs.SourceCode);
    }

    [Theory]
    [InlineData("stage_input")]
    [InlineData("entry_stream")]
    [InlineData("_ruri_geometry_primitive_id")]
    public void LegacyPrimitiveCannotShadowAnEntryParameter(string name)
    {
        var pass = EmissionPass("entry_stream.Append(o);");
        var gs = pass.ProgGeometry!.SubPrograms.Single();
        gs.SourceCode = $"static uint {name};\n" + gs.SourceCode!
            .Replace("float4 v : TEXCOORD0;", $"float4 v : TEXCOORD0;\n    uint {name} : SV_PrimitiveID;")
            .Replace("SPIRV_Cross_Output o;", $"{name} = stage_input.{name};\n    SPIRV_Cross_Output o;");
        Assert.Equal("UNSUPPORTED_GEOMETRY_PRIMITIVE_ID_GLUE", AssertGeometryRollback(pass));
    }

    [Theory]
    [InlineData("[instance(32)]", "[instance(0)]")]
    [InlineData("[instance(32)]", "[instance(33)]")]
    [InlineData("[instance(32)]", "[instance(32)][instance(32)]")]
    [InlineData("[maxvertexcount(144)]", "")]
    [InlineData("[maxvertexcount(144)]", "[maxvertexcount(1025)]")]
    [InlineData("[maxvertexcount(144)]", "[maxvertexcount(144)][maxvertexcount(144)]")]
    [InlineData("vrcr_gs_invocation_178_param", "_ruri_geometry_primitive_id")]
    [InlineData("vrcr_gs_invocation_178 = vrcr_gs_invocation_178_param;", "vrcr_gs_primitive_174 = vrcr_gs_invocation_178_param;")]
    [InlineData("SV_GSInstanceID", "SV_PrimitiveID")]
    [InlineData("SV_GSInstanceID", "TEXCOORD9")]
    [InlineData("uint vrcr_gs_invocation_178_param", "float vrcr_gs_invocation_178_param")]
    [InlineData(" = vrcr_gs_invocation_178_param;", " = 0u;")]
    [InlineData("static uint vrcr_gs_primitive_174", "static float vrcr_gs_primitive_174")]
    [InlineData("geometry_stream.Append(o);", "return;")]
    [InlineData("triangle SPIRV_Cross_Input", "line SPIRV_Cross_Input")]
    public void UnprovenInstancedGeometryRollsBackEveryStage(string before, string after)
    {
        var pass = Pass(StereoGeometry());
        var gs = pass.ProgGeometry!.SubPrograms[1];
        Assert.Contains(before, gs.SourceCode);
        gs.SourceCode = gs.SourceCode!.Replace(before, after);
        AssertGeometryRollback(pass);
    }

    private static string AssertGeometryRollback(UnitySerializedPass pass)
    {
        var rows = pass.EnumerateProgramSlots().SelectMany(s => s.Program.SubPrograms).ToArray();
        var original = rows.Select(r => r.SourceCode).ToArray();
        var result = LegacyDx11GeometryInterfaceLinker.Link(pass);
        Assert.False(result.Success);
        Assert.Equal("PARTIAL", result.Status);
        Assert.Equal(original, rows.Select(r => r.SourceCode));
        Assert.Empty(result.SourceProofs);
        Assert.Equal(0, result.CompatibleTriples);
        Assert.Equal(0, result.AddedPaddingFields);
        Assert.Equal(0, result.ReorderedInterfaces);
        Assert.Equal(0, result.PropagatedFlatFields);
        return result.Diagnostic;
    }

    private static void AssertEmissionRejected(UnitySerializedPass pass)
    {
        var rows = pass.EnumerateProgramSlots().SelectMany(slot => slot.Program.SubPrograms).ToArray();
        var before = rows.Select(row => row.SourceCode).ToArray();
        var result = LegacyDx11GeometryInterfaceLinker.Link(pass);
        Assert.False(result.Success);
        Assert.StartsWith("UNPROVEN_GEOMETRY_EMISSION", result.Diagnostic);
        Assert.Empty(result.SourceProofs);
        Assert.Equal(0, result.CompatibleTriples);
        Assert.Equal(before, rows.Select(row => row.SourceCode));
    }

    [Theory]
    [InlineData("TriangleStream")]
    [InlineData("LineStream")]
    [InlineData("PointStream")]
    public void FurEntryForwardsStreamThroughRenamedParametersAndOrdinaryOverloads(string kind)
    {
        const string helpers = """
            cbuffer Foo : register(b0) { float _FurLength; };
            tbuffer Bar : register(t1) { float _Scale; };
            struct LocalData { float x; };
            float Scale(float x) { return x * _Scale; }
            float2 Scale(float2 x) { return x * _Scale; }
            void Emit(inout TriangleStream<SPIRV_Cross_Output> target, float4 v)
            {
                SPIRV_Cross_Output output;
                output.pos = v;
                output.data = Scale(v.x) + v;
                target.Append(output);
            }
            void geom_main(SPIRV_Cross_Input vertices[3], inout TriangleStream<SPIRV_Cross_Output> stream)
            {
                for (int i = 0; i < 3; i++)
                    if (0.0 < _FurLength) Emit(stream, vertices[i].v);
            }
            """;
        var pass = EmissionPass("geom_main(stage_input, entry_stream);", helpers, kind);
        var result = LegacyDx11GeometryInterfaceLinker.Link(pass);
        Assert.True(result.Success, result.Diagnostic);
        Assert.Equal(1, result.CompatibleTriples);
        Assert.Equal(3, result.SourceProofs.Count);
    }

    [Theory]
    [InlineData("i < 3")]
    [InlineData("a <= b")]
    [InlineData("x << 1")]
    [InlineData("x >> 1")]
    [InlineData("a >= b && x != y")]
    [InlineData("values[index(a, b)]")]
    [InlineData("check({1, 2}, x)")]
    [InlineData("check(\"),\", ',')")]
    public void StreamArgumentSurvivesOperatorsAndNestedDelimiters(string expression)
    {
        var pass = EmissionPass($"EmitHelper({expression}, entry_stream);", EmitHelper);
        var result = LegacyDx11GeometryInterfaceLinker.Link(pass);
        Assert.True(result.Success, result.Diagnostic);
        AssertEmissionRejected(EmissionPass($"EmitHelper({expression}, other);", EmitHelper));
    }

    [Theory]
    [InlineData("if (false) { entry_stream.Append(o); }")]
    [InlineData("if (0) entry_stream.Append(o);")]
    [InlineData("if (0.0f) entry_stream.Append(o);")]
    [InlineData("if (0 == 1) entry_stream.Append(o);")]
    [InlineData("if (2 == 3) { entry_stream.Append(o); }")]
    [InlineData("if ((0 == 1)) entry_stream.Append(o);")]
    [InlineData("if (true) {} else { entry_stream.Append(o); }")]
    [InlineData("if (true) if (false) entry_stream.Append(o); else return;")]
    [InlineData("if (1 != 1) entry_stream.Append(o);")]
    [InlineData("if (2 <= 1 || 1 >= 2) entry_stream.Append(o);")]
    [InlineData("if (!(2 == 2) && enabled) entry_stream.Append(o);")]
    [InlineData("for (; 0 == 1;) entry_stream.Append(o);")]
    [InlineData("for (; false;) { geom_main(stage_input, entry_stream); }")]
    [InlineData("for (; false; geom_main(stage_input, entry_stream)) {}")]
    [InlineData("while (false) entry_stream.Append(o);")]
    [InlineData("while (true) { break; entry_stream.Append(o); }")]
    [InlineData("switch (0) { case 0: break; default: entry_stream.Append(o); }")]
    [InlineData("switch (1) { default: entry_stream.Append(o); case 1: return; }")]
    [InlineData("return; geom_main(stage_input, entry_stream);")]
    [InlineData("/* entry_stream.Append(o); */ // geom_main(stage_input, entry_stream);")]
    [InlineData("log(\"entry_stream.Append(o);\");")]
    [InlineData("obj.entry_stream.Append(o);")]
    [InlineData("obj->entry_stream.Append(o);")]
    [InlineData("geom_main(stage_input, other);")]
    [InlineData("geom_main(entry_stream, stage_input);")]
    [InlineData("entry_stream.RestartStrip();")]
    public void UnreachableOrUnboundStreamCannotProveEmission(string body)
    {
        const string helper = """
            void geom_main(SPIRV_Cross_Input input[3], inout TriangleStream<SPIRV_Cross_Output> output)
            {
                SPIRV_Cross_Output o;
                output.Append(o);
            }
            """;
        AssertEmissionRejected(EmissionPass(body, helper));
    }

    [Theory]
    [InlineData("if (0 < i) entry_stream.Append(o);")]
    [InlineData("if (0.0 < _FurLength) { entry_stream.Append(o); }")]
    [InlineData("if (1 == mode) entry_stream.Append(o);")]
    [InlineData("while (true) { entry_stream.Append(o); break; }")]
    [InlineData("if (false) return; else entry_stream.Append(o);")]
    [InlineData("if (0 == 0) entry_stream.Append(o);")]
    [InlineData("if (2 != 3 && 2 <= 2) entry_stream.Append(o);")]
    [InlineData("[loop] for (;;) { entry_stream.Append(o); break; }")]
    [InlineData("if (false) if (true) return; else return; entry_stream.Append(o);")]
    [InlineData("switch (0) { case 0: case 1: entry_stream.Append(o); break; }")]
    [InlineData("switch (2) { case 0: break; default: entry_stream.Append(o); }")]
    [InlineData("switch (mode) { case 0: break; default: entry_stream.Append(o); }")]
    [InlineData("do { entry_stream.Append(o); } while (false);")]
    [InlineData("if (false) do { return; } while (false); else entry_stream.Append(o);")]
    public void LiveEmissionSurvivesControlFlow(string body)
    {
        var result = LegacyDx11GeometryInterfaceLinker.Link(EmissionPass(body));
        Assert.True(result.Success, result.Diagnostic);
    }

    [Fact]
    public void MutualHelperCycleWithoutAppendTerminatesAndRejects()
    {
        const string helpers = """
            void CycleB(inout TriangleStream<SPIRV_Cross_Output> s);
            void CycleA(inout TriangleStream<SPIRV_Cross_Output> s) { CycleB(s); }
            void CycleB(inout TriangleStream<SPIRV_Cross_Output> s) { CycleA(s); }
            """;
        AssertEmissionRejected(EmissionPass("CycleA(entry_stream);", helpers));
    }

    [Theory]
    [InlineData("empty-stream")]
    [InlineData("return-only")]
    [InlineData("unused-helper")]
    [InlineData("constant-false")]
    [InlineData("flat")]
    [InlineData("centroid")]
    [InlineData("sample")]
    [InlineData("noperspective")]
    [InlineData("type")]
    [InlineData("topology")]
    [InlineData("max")]
    [InlineData("instance")]
    [InlineData("position")]
    [InlineData("unlinked")]
    public void RejectsUnprovenGeometryWithoutRepairingInputs(string problem)
    {
        var shader = GeometryFixture(["KEY"], [0, 1], v: 1);
        var pass = Pass(shader);
        var gs = pass.ProgGeometry!.SubPrograms[1];
        var ps = pass.ProgFragment!.SubPrograms[1];
        switch (problem)
        {
            case "empty-stream": gs.SourceCode = gs.SourceCode!.Replace("geometry_stream.Append(o);", "/* geometry_stream.Append(o); */"); break;
            case "return-only": gs.SourceCode = """
                struct SPIRV_Cross_Input { float4 v : TEXCOORD0; };
                [maxvertexcount(3)]
                void main(triangle SPIRV_Cross_Input stage_input[3]) { return; }
                """; break;
            case "unused-helper": gs.SourceCode = """
                struct SPIRV_Cross_Input { float4 v : TEXCOORD0; };
                struct SPIRV_Cross_Output
                {
                    float4 data : TEXCOORD4;
                    float4 pos : SV_Position;
                };
                void EmitUnused(inout TriangleStream<SPIRV_Cross_Output> geometry_stream, SPIRV_Cross_Output value)
                {
                    geometry_stream.Append(value);
                }
                [maxvertexcount(3)]
                void main(triangle SPIRV_Cross_Input stage_input[3], inout TriangleStream<SPIRV_Cross_Output> geometry_stream)
                {
                }
                """; break;
            case "constant-false": gs.SourceCode = gs.SourceCode!.Replace(
                "geometry_stream.Append(o);", "if (false) { geometry_stream.Append(o); }"); break;
            case "type": gs.SourceCode = gs.SourceCode!.Replace("float4 v", "float2 v"); break;
            case "topology": gs.SourceCode = gs.SourceCode!.Replace("TriangleStream", "InvalidStream"); break;
            case "max": gs.SourceCode = gs.SourceCode!.Replace("count(3)", "count(0)"); break;
            case "instance": gs.SourceCode = "[instance(2)]\n" + gs.SourceCode; break;
            case "position": gs.SourceCode = gs.SourceCode!.Replace("SV_Position", "TEXCOORD6"); break;
            case "unlinked": gs.SourceCode = gs.SourceCode!.Replace("float4 data", "float padding : TEXCOORD1;\nfloat4 data"); break;
            default: ps.SourceCode = ps.SourceCode!.Replace("float4 data", (problem == "flat" ? "nointerpolation" : problem) + " float4 data"); break;
        }
        string? before = gs.SourceCode;
        AssertSkipped(shader, UnprovenGeometryInterface);
        Assert.Equal(before, gs.SourceCode);
    }

    private static void AssertSkipped(UnityShaderMetadata shader, ShaderLabKeywordDisposition reason)
    {
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats);
        Assert.Equal(Pragmas(Write(shader, layout: ShaderLabKeywordLayout.CacheGroups)), Pragmas(source));
        Assert.Equal(3, stats.Count);
        Assert.All(stats, s =>
        {
            Assert.Equal(s.OriginalVariants, s.ProjectedVariants);
            Assert.Equal(s.OriginalPragmaVariants, s.ProjectedPragmaVariants);
            Assert.Null(s.EstimatedCompileCost);
            Assert.NotEmpty(s.Decisions);
            Assert.All(s.Decisions, d => Assert.Equal(reason, d.Disposition));
        });
    }

    [Fact]
    public void EquivalentGeometryRowsShareTripleButReceiveEveryEdit()
    {
        var shader = GeometryFixture(["KEY"], [0, 1], g: 1);
        var pass = Pass(shader);
        foreach (var ps in pass.ProgFragment!.SubPrograms)
            ps.SourceCode = ps.SourceCode!.Replace("float4 data", "nointerpolation float4 data");
        var rows = pass.ProgGeometry!.SubPrograms;
        var copy = GeometryFixture(["KEY"], [0, 1], g: 1);
        rows.Add(Pass(copy).ProgGeometry!.SubPrograms[1]);
        rows.Add(rows[1]);
        var result = LegacyDx11InterfaceLinker.Link(pass);
        Assert.True(result.Success, result.Diagnostic);
        Assert.Equal(2, result.GeometryChain!.CompatibleTriples);
        Assert.Equal(2, result.GeometryChain.PropagatedFlatFields);
        Assert.Equal(7, result.GeometryChain.SourceProofs.Count);
        Assert.Equal(3, result.ChangedPrograms);
        Assert.Equal(rows[1].SourceCode, rows[2].SourceCode);
        Assert.Contains("nointerpolation float4 data", rows[2].SourceCode);
        Assert.Equal(["#pragma multi_compile_geometry _ KEY"], Pragmas(Write(shader)));
        Assert.True(LegacyDx11GeometryInterfaceLinker.Link(pass, allowPadding: false).Success);
        rows[2].SourceCode += " ";
        Assert.StartsWith("DUPLICATE_VARIANT_CONDITION", AssertGeometryRollback(pass));
        AssertSkipped(shader, UnprovenRouting);
    }

    [Fact]
    public void GeometryDuplicatesRequireMatchingBlobsEvenWithCompleteParameters()
    {
        var pass = Pass(GeometryFixture(["KEY"], [0, 1], g: 1));
        var rows = pass.ProgGeometry!.SubPrograms;
        rows.Add(Pass(GeometryFixture(["KEY"], [0, 1], g: 1)).ProgGeometry!.SubPrograms[1]);
        foreach (var row in rows.Skip(1))
            row.Parameters.ConstantBufferParameters.Add(new() { Name = "Full", Size = 16 });
        rows[2].ParameterBlobIndex = 2;
        Assert.StartsWith("DUPLICATE_VARIANT_CONDITION", AssertGeometryRollback(pass));
    }

    [Fact]
    public void OnlyFinalLinkedInterfacesCanBeScopedAndProofCannotGoStale()
    {
        var shader = GeometryFixture(["KEY"], [0, 1], g: 1);
        var pass = Pass(shader);
        foreach (var ps in pass.ProgFragment!.SubPrograms)
            ps.SourceCode = ps.SourceCode!.Replace("float4 data", "nointerpolation float4 data");
        AssertSkipped(shader, UnprovenGeometryInterface);
        var link = LegacyDx11InterfaceLinker.Link(pass);
        Assert.True(link.Success, link.Diagnostic);
        Assert.Equal(2, link.GeometryChain!.PropagatedFlatFields);
        Assert.Equal(["#pragma multi_compile_geometry _ KEY"], Pragmas(Write(shader)));
        var row = pass.ProgGeometry!.SubPrograms[1];
        row.SourceCode = row.SourceCode!.Replace("nointerpolation", "centroid");
        AssertSkipped(shader, UnprovenGeometryInterface);
    }

    [Theory]
    [InlineData("local")]
    [InlineData("family")]
    [InlineData("fallback")]
    [InlineData("duplicate")]
    [InlineData("index")]
    public void RouteProofRequiresAllThreeDefaultsAndCompleteNonDefaultLocalProducts(string problem)
    {
        var shader = GeometryFixture(["KEY", "MODE", "LOCAL"], [1, 3], f: 2, geometries: [1, 3, 5, 7]);
        var gs = Pass(shader).ProgGeometry!.SubPrograms;
        switch (problem)
        {
            case "local": gs.RemoveAt(3); break;
            case "family": Pass(shader).ProgFragment!.SubPrograms.Add(new() { KeywordIndices = [1] }); break;
            case "fallback": gs.Reverse(); break;
            case "duplicate":
                gs.Add(new() { Success = true, KeywordIndices = [.. gs[0].KeywordIndices],
                    SourceCode = gs[0].SourceCode, ParameterBlobIndex = gs[0].ParameterBlobIndex, BlobIndex = 99 });
                break;
            case "index": gs[0].KeywordIndices.Add(0); break;
        }
        AssertSkipped(shader, UnprovenRouting);
    }

    [Fact]
    public void GeometryOnlyLocalGroupIsScopedOnlyAfterProofAndMacroCheck()
    {
        var shader = GeometryFixture(["KEY", "LEFT", "RIGHT"], [0, 1], f: 1, geometries: [0, 1, 2, 3, 4, 5]);
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats);
        Assert.Equal(["#pragma multi_compile_fragment _ KEY", "#pragma multi_compile_geometry _ LEFT RIGHT"], Pragmas(source));
        Assert.Equal([6L, 6L, 6L], stats.Select(s => s.OriginalPragmaVariants!.Value));
        Assert.Equal([1L, 3L, 2L], stats.Select(s => s.ProjectedPragmaVariants!.Value));
        AssertRoutes(shader, source, [0, 1, 2, 3, 4, 5]);
        Pass(shader).ProgVertex!.SubPrograms[0].SourceCode += "\nstatic int x = LEFT;";
        AssertSkipped(shader, MacroDependency);
    }

    [Theory]
    [InlineData("STEREO_INSTANCING_ON")]
    [InlineData("UNITY_SINGLE_PASS_STEREO")]
    [InlineData("STEREO_MULTIVIEW_ON")]
    [InlineData("INSTANCING_ON")]
    [InlineData("XR_VIEW")]
    [InlineData("VR_VIEW")]
    public void ProtectedGeometryGroupsRemainBoundGlobally(string name)
    {
        var shader = GeometryFixture([name, "OTHER"], [0, 1, 2, 3], v: 2);
        string source = Write(shader);
        Assert.Equal(["#pragma multi_compile _ " + name, "#pragma multi_compile_vertex _ OTHER"], Pragmas(source));
        AssertRoutes(shader, source, [0, 1, 2, 3]);
    }

    [Theory]
    [InlineData("__LINE__")]
    [InlineData("__FILE__")]
    [InlineData("#define LOCAL KEY")]
    [InlineData("static int x = KEY;")]
    [InlineData("\\")]
    public void GeometryMacroDependenciesBlockUnsafeRemoval(string prefix)
    {
        var shader = GeometryFixture(["KEY"], [0, 1], v: 1);
        foreach (var row in Pass(shader).ProgGeometry!.SubPrograms) row.SourceCode = prefix + "\n" + row.SourceCode;
        Assert.Equal(["#pragma multi_compile _ KEY"], Pragmas(Write(shader)));
    }

    [Fact]
    public void OnlyThreePlainCacheStagesCanOptIn()
    {
        var shader = GeometryFixture(["KEY"], [0, 1], g: 1);
        const string global = "#pragma multi_compile _ KEY";
        Assert.Equal([global], Pragmas(Write(shader, layout: ShaderLabKeywordLayout.CacheGroups)));
        Assert.Equal([global], Pragmas(Write(shader, annotation: "// catalog\n#define KEY 1")));
        foreach (string other in new[] { "Hull", "Domain", "Compute", "RayTracing" })
        {
            var withExtra = GeometryFixture(["KEY"], [0, 1], g: 1);
            var pass = Pass(withExtra);
            pass.SetProgramSlot(other, pass.ProgVertex!);
            Assert.Equal([global], Pragmas(Write(withExtra)));
        }
        Pass(shader).ProgGeometry = new();
        Assert.Equal([global], Pragmas(Write(shader)));
    }

    [Fact]
    public void UnavailableGeometryProgramAndMacroAliasesFailClosed()
    {
        var shader = GeometryFixture(["KEY"], [0, 1], v: 1);
        Pass(shader).ProgGeometry!.SubPrograms[0].Success = false;
        AssertSkipped(shader, UnavailableProgram);
        var alias = GeometryFixture(["SAME", "SAME"], [0, 1, 2, 3], v: 1);
        Assert.Equal(["#pragma multi_compile _ SAME"], Pragmas(Write(alias)));
    }

    [Fact]
    public void EveryLocalProducerMustMatchEveryConsumerInTheSharedFamily()
    {
        var shader = GeometryFixture(["KEY", "LOCAL"], [0, 1], f: 1, vertices: [0, 1, 2, 3]);
        var row = Pass(shader).ProgVertex!.SubPrograms[3];
        row.SourceCode = row.SourceCode!.Replace("float4 v", "float2 v");
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats);
        Assert.All(stats, s => Assert.Equal(UnprovenGeometryInterface, s.Decisions.Single().Disposition));
        Assert.Equal(["#pragma multi_compile _ KEY", "#pragma multi_compile_vertex _ LOCAL"], Pragmas(source));
    }

    [Fact]
    public void ProtectedGeometryLocalMacroCannotLoseVisibilityOnOtherStages()
    {
        var shader = GeometryFixture(["KEY", "STEREO_INSTANCING_ON"], [0, 1], v: 1, geometries: [0, 1, 2, 3]);
        AssertSkipped(shader, ProtectedKeyword);
    }

    [Theory]
    [InlineData("blob")]
    [InlineData("tier")]
    [InlineData("requirements")]
    [InlineData("type")]
    [InlineData("layout")]
    [InlineData("extension")]
    public void GeometryProgramIdentityIncludesMetadata(string field)
    {
        var shader = GeometryFixture(["KEY"], [0, 1], f: 1);
        var gs = Pass(shader).ProgGeometry!.SubPrograms[1];
        switch (field)
        {
            case "blob": gs.ParameterBlobIndex = 10; break;
            case "tier": gs.ShaderHardwareTier++; break;
            case "requirements": gs.ShaderRequirements++; break;
            case "type": gs.GpuProgramType++; break;
            case "layout": gs.Parameters.TextureParameters.Add(new() { Name = "extra" }); break;
            case "extension": gs.SourceFileExtension = ".hlsli"; break;
        }
        var stats = new List<ShaderLabStageStatistics>();
        Assert.Equal(["#pragma multi_compile _ KEY"], Pragmas(Write(shader, stats)));
        Assert.Equal(DifferentPrograms, stats[1].Decisions.Single().Disposition);
    }

    [Fact]
    public void JointOffMustExistEvenWhenIndividualRowCountsDivide()
    {
        // A and B do co-occur, but the A+B+MODE bucket lacks its joint off row.
        int[] masks = [0, 1, 2, 3, 5, 6, 7, 8];
        var shader = GeometryFixture(["A", "B", "MODE", "OTHER"], masks);
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats);
        Assert.All(stats, s => Assert.Equal(8, s.ProjectedVariants));
        AssertRoutes(shader, source, Enumerable.Range(0, 12));
    }

    [Fact]
    public void MeasuredGeometryRetentionAffectsBindingAndInvalidProfilesFallBackTogether()
    {
        var shader = GeometryFixture(["KEY"], [0, 1]);
        var stats = new List<ShaderLabStageStatistics>();
        var profile = EqualCosts with { GeometryUnitCost = 2, GeometryRetention = .125 };
        Assert.Equal(["#pragma multi_compile_geometry _ KEY"], Pragmas(Write(shader, stats, profile: profile)));
        Assert.Equal([1d, .5, 1d], stats.Select(s => s.EstimatedCompileCost!.Value));
        foreach (var invalid in new[] { profile with { GeometryRetention = 0 }, profile with { GeometryRetention = 1.1 },
            profile with { GeometryUnitCost = double.NaN }, profile with { VertexUnitCost = double.PositiveInfinity },
            profile with { GeometryUnitCost = null } })
            Assert.Equal(Write(shader), Write(shader, profile: invalid));
    }

    // Compact synthetic catalogs reproduce the real fur passes' legal keyword
    // products and gaps without requiring any shader assets on the test machine.
    [Theory]
    [InlineData("FORWARD_FUR")]
    [InlineData("FORWARD_FUR_PRE")]
    public void ForwardFurKeepsStereoAndDirectionalAndBindsBothEquivalentToggles(string name)
    {
        string[] names = ["DIRECTIONAL", "STEREO_INSTANCING_ON", "UNITY_SINGLE_PASS_STEREO",
            "LIGHTPROBE_SH", "SHADOWS_SCREEN", "VERTEXLIGHT_ON", "FOG_LINEAR", "FOG_EXP", "FOG_EXP2"];
        int[] shared = [.. from lights in new[] { 0, 8, 16, 24 } from eyes in new[] { 0, 2, 4 } select 1 | lights | eyes];
        int[] vertices = [.. from fog in new[] { 0, 64, 128, 256 } from light in new[] { 0, 32 }
                           from mask in shared select mask | fog | light];
        var shader = GeometryFixture(names, shared, 6 | 32 | 64 | 128 | 256, 6, 6, vertices);
        Pass(shader).Name = name;
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats, profile: EqualCosts);
        Assert.Equal([96, 12, 12], stats.Select(s => s.OriginalVariants));
        Assert.Equal([24, 6, 6], stats.Select(s => s.ProjectedVariants));
        Assert.Equal([192L, 24L, 24L], stats.Select(s => s.OriginalPragmaVariants!.Value));
        Assert.Equal([48L, 12L, 12L], stats.Select(s => s.ProjectedPragmaVariants!.Value));
        Assert.Equal(["#pragma multi_compile _ DIRECTIONAL",
            "#pragma multi_compile _ STEREO_INSTANCING_ON UNITY_SINGLE_PASS_STEREO",
            "#pragma multi_compile_geometry _ LIGHTPROBE_SH", "#pragma multi_compile_fragment _ SHADOWS_SCREEN",
            "#pragma multi_compile_vertex _ VERTEXLIGHT_ON", "#pragma multi_compile_vertex _ FOG_LINEAR FOG_EXP FOG_EXP2"],
            Pragmas(source));
        AssertRoutes(shader, source, vertices.Concat(vertices.Select(m => m - 1)));
        var weighted = new List<ShaderLabStageStatistics>();
        Write(shader, weighted, profile: new(1, 8) { GeometryUnitCost = 8 });
        Assert.Equal([48, 6, 3], weighted.Select(s => s.ProjectedVariants));
    }

    [Theory]
    [InlineData("FORWARD_ADD_FUR", false)]
    [InlineData("FORWARD_ADD_FUR", true)]
    [InlineData("FORWARD_ADD_FUR_PRE", true)]
    [InlineData("FUWA_WORLD_LIGHT_FUR", true)]
    public void SparseAdditionalLightsKeepCatchAllAndOnlyWorldFogCanShrink(string name, bool fog)
    {
        string[] lights = ["POINT", "DIRECTIONAL", "SPOT", "POINT_COOKIE", "DIRECTIONAL_COOKIE",
            "STEREO_INSTANCING_ON", "UNITY_SINGLE_PASS_STEREO", "SHADOWS_DEPTH", "SHADOWS_SCREEN",
            "SHADOWS_CUBE", "SHADOWS_SOFT"];
        string[] names = fog ? [.. lights, "FOG_LINEAR", "FOG_EXP", "FOG_EXP2"] : lights;
        int[] eyes = [0, 32, 64];
        int[] modes = fog ? [0, 2048, 4096, 8192] : [0];
        int[] combos = [1, 2, 4, 8, 16, 1 | 512, 1 | 512 | 1024, 8 | 512, 8 | 512 | 1024,
            4 | 128, 4 | 128 | 1024, 2 | 256, 16 | 256];
        int[] shared = [.. from combo in combos from eye in eyes select combo | eye];
        int[] vertices = [.. from mode in modes from mask in shared select mode | mask];
        bool world = name == "FUWA_WORLD_LIGHT_FUR";
        var shader = GeometryFixture(names, world ? vertices : shared, 96 | 14336, 96, 2047, vertices);
        Pass(shader).Name = name;
        var stats = new List<ShaderLabStageStatistics>();
        string source = Write(shader, stats);
        Assert.Equal([vertices.Length, 39, 39], stats.Select(s => s.ProjectedVariants));
        if (world) Assert.Equal([156, 156, 156], stats.Select(s => s.OriginalVariants));
        else Assert.All(stats, s => Assert.Equal(s.OriginalVariants, s.ProjectedVariants));
        Assert.Contains("#pragma multi_compile _ SHADOWS_SOFT", Pragmas(source));
        if (fog) Assert.Contains("#pragma multi_compile_vertex _ FOG_LINEAR FOG_EXP FOG_EXP2", Pragmas(source));
        // Include missing combinations such as DIRECTIONAL + SOFT + stereo.
        AssertRoutes(shader, source, from mode in modes from eye in eyes from light in new[] { 0, 1, 2, 4, 8, 16 }
            from shadow in new[] { 0, 128, 256, 512 } from soft in new[] { 0, 1024 }
            select mode | eye | light | shadow | soft);
    }
}
