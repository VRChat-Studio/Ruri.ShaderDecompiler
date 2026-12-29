using Xunit;

namespace Ruri.ShaderTools.Tests;

public sealed class LegacyDx11InterfaceLinkerTests
{
    private const string EmptyPixel = "void main()\n{\n}";
    private const string Conflict = "PAIR_TYPE_CONFLICT: consumed pixel semantic TEXCOORD24";
    private const string UnionConflict = "PASS_UNION_CONFLICT: semantic TEXCOORD24 has incompatible scalar type or interpolation";

    private static string Prefix(string modifiers) => modifiers.Length == 0 ? "" : modifiers + " ";

    private static string Vertex(string type = "float4", string modifiers = "") => $$"""
        static float4 gl_Position;
        static {{type}} TEXCOORD_5;
        struct SPIRV_Cross_Output
        {
            {{Prefix(modifiers)}}{{type}} TEXCOORD_5 : TEXCOORD24;
            float4 gl_Position : SV_Position;
        };
        SPIRV_Cross_Output main()
        {
            gl_Position = float4(0.0, 0.0, 0.0, 1.0);
            TEXCOORD_5 = ({{type}})1;
            SPIRV_Cross_Output stage_output;
            stage_output.TEXCOORD_5 = TEXCOORD_5;
            stage_output.gl_Position = gl_Position;
            return stage_output;
        }
        """;

    // A null swizzle omits the read entirely. A bare use consumes the full static.
    private static string Pixel(string type, string modifiers = "", string? swizzle = "")
    {
        string value = swizzle == null ? "0.0" : $"dot(TEXCOORD_5{swizzle}, TEXCOORD_5{swizzle})";
        return $$"""
            static {{type}} TEXCOORD_5;
            static float4 color;
            struct SPIRV_Cross_Input
            {
                {{Prefix(modifiers)}}{{type}} TEXCOORD_5 : TEXCOORD24;
            };
            struct SPIRV_Cross_Output { float4 color : SV_Target0; };
            void frag_main()
            {
                color = {{value}};
            }
            SPIRV_Cross_Output main(SPIRV_Cross_Input stage_input)
            {
                TEXCOORD_5 = stage_input.TEXCOORD_5;
                frag_main();
                SPIRV_Cross_Output stage_output;
                stage_output.color = color;
                return stage_output;
            }
            """;
    }

    // Fragment-only keywords make every sibling a consumer of the same VS.
    private static UnitySerializedPass Pass(string vertex, params string[] pixels) => new()
    {
        ProgVertex = new()
        {
            SubPrograms = [new() { Success = true, BlobIndex = 5, ParameterBlobIndex = 7, SourceCode = vertex }],
        },
        ProgFragment = new()
        {
            SubPrograms = pixels.Select((source, i) => new UnitySerializedSubProgram
            {
                Success = true, BlobIndex = (uint)(10 + i), SourceCode = source,
                KeywordIndices = i == 0 ? [] : [(ushort)i],
            }).ToList(),
        },
    };

    private static void AssertRollback(UnitySerializedPass pass, string diagnostic)
    {
        var rows = pass.EnumerateProgramSlots().SelectMany(slot => slot.Program.SubPrograms).ToArray();
        var before = rows.Select(row => row.SourceCode).ToArray();
        var result = LegacyDx11InterfaceLinker.Link(pass);
        Assert.False(result.Success);
        Assert.Equal("PARTIAL", result.Status);
        Assert.Equal(diagnostic, result.Diagnostic);
        Assert.Equal(before, rows.Select(row => row.SourceCode));
        Assert.Equal(0, result.CompatiblePairs);
        Assert.Equal(0, result.ChangedPrograms);
        Assert.Equal(0, result.AddedPaddingFields);
        Assert.Equal(0, result.WidenedFields);
        Assert.Equal(0, result.VariantFamilies);
        Assert.Equal(0, result.PreservedUnpairedPrograms);
        Assert.False(result.RequiresPairedCompilation);
        Assert.Empty(result.PrunedOutputs);
        Assert.Empty(result.PropagatedFlatOutputs);
    }

    [Theory]
    [InlineData("float3", "xyz")]
    [InlineData("float2", "xy")]
    public void CentroidPixelInputWidensWithoutChangingVertex(string type, string swizzle)
    {
        string vertex = Vertex(), pixel = Pixel(type, "centroid");
        var pass = Pass(vertex, pixel);
        var result = LegacyDx11InterfaceLinker.Link(pass);
        Assert.True(result.Success, result.Diagnostic);
        Assert.Equal(1, result.CompatiblePairs);
        Assert.Equal(1, result.ChangedPrograms);
        Assert.Equal(1, result.WidenedFields);
        Assert.Equal(0, result.AddedPaddingFields);
        Assert.Empty(result.PropagatedFlatOutputs);
        Assert.Equal(vertex, pass.ProgVertex!.SubPrograms.Single().SourceCode);
        Assert.Equal(pixel.Replace("centroid " + type, "centroid float4")
            .Replace("stage_input.TEXCOORD_5;", $"stage_input.TEXCOORD_5.{swizzle};"),
            pass.ProgFragment!.SubPrograms.Single().SourceCode);
    }

    [Theory]
    [InlineData("", "linear")]
    [InlineData("", "noperspective")]
    [InlineData("", "sample")]
    [InlineData("", "linear centroid")]
    [InlineData("", "sample noperspective")]
    [InlineData("linear", "")]
    [InlineData("linear", "linear")]
    [InlineData("linear", "centroid")]
    [InlineData("linear", "noperspective")]
    [InlineData("linear", "sample")]
    [InlineData("linear", "noperspective centroid")]
    [InlineData("centroid", "centroid")]
    public void PixelInterpolationSelectionSurvivesWidthMatching(string output, string input)
    {
        string vertex = Vertex("float4", output);
        string full = Pixel("float4", input);
        var pass = Pass(vertex, full, Pixel("float2", input));
        var result = LegacyDx11InterfaceLinker.Link(pass);
        Assert.True(result.Success, result.Diagnostic);
        Assert.Equal(1, result.WidenedFields);
        Assert.Equal(vertex, pass.ProgVertex!.SubPrograms.Single().SourceCode);
        Assert.Equal(full, pass.ProgFragment!.SubPrograms[0].SourceCode);
        string widened = pass.ProgFragment.SubPrograms[1].SourceCode!;
        Assert.Contains($"\n    {Prefix(input)}float4 TEXCOORD_5 : TEXCOORD24;", widened);
        Assert.Contains("TEXCOORD_5 = stage_input.TEXCOORD_5.xy;", widened);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SiblingPixelVariantsKeepIndependentModifiers(bool reverse)
    {
        string[] modes = ["centroid", "sample", "", "noperspective", "linear"];
        if (reverse) Array.Reverse(modes);
        var pass = Pass(Vertex(), modes.Select(mode => Pixel("float3", mode)).ToArray());
        var result = LegacyDx11InterfaceLinker.Link(pass);
        Assert.True(result.Success, result.Diagnostic);
        Assert.Equal(modes.Length, result.CompatiblePairs);
        Assert.Equal(modes.Length, result.WidenedFields);
        Assert.Equal(0, result.VariantFamilies);
        Assert.Equal(Vertex(), pass.ProgVertex!.SubPrograms.Single().SourceCode);
        for (int i = 0; i < modes.Length; i++)
            Assert.Contains($"\n    {Prefix(modes[i])}float4 TEXCOORD_5 : TEXCOORD24;",
                pass.ProgFragment!.SubPrograms[i].SourceCode);
    }

    [Fact]
    public void SyntheticPaddingDoesNotInheritPixelInterpolation()
    {
        // The original VS field is dead, so only the PS contributes this slot to the union.
        string unused = Pixel("float3", "centroid", null);
        var pass = Pass(Vertex(), unused, EmptyPixel);
        var result = LegacyDx11InterfaceLinker.Link(pass);
        Assert.True(result.Success, result.Diagnostic);
        Assert.Equal("TEXCOORD24", Assert.Single(result.PrunedOutputs).Semantic);
        Assert.Equal(2, result.AddedPaddingFields);
        Assert.Equal(unused, pass.ProgFragment!.SubPrograms[0].SourceCode);
        string vs = pass.ProgVertex!.SubPrograms.Single().SourceCode!;
        Assert.Contains("stage_output.vrcrl_pad_TEXCOORD24 = float3(0.0f, 0.0f, 0.0f);", vs);
        foreach (var source in new[] { vs, pass.ProgFragment.SubPrograms[1].SourceCode })
            Assert.Contains("\n    float3 vrcrl_pad_TEXCOORD24 : TEXCOORD24;", source);
    }

    [Theory]
    [InlineData("float")]
    [InlineData("int")]
    [InlineData("uint")]
    public void UnanimousFlatConsumersPropagateWithProof(string type)
    {
        var pass = Pass(Vertex(type + "4"), Pixel(type + "3", "nointerpolation"),
            Pixel(type + "4", "nointerpolation"), EmptyPixel);
        var result = LegacyDx11InterfaceLinker.Link(pass);
        Assert.True(result.Success, result.Diagnostic);
        var proof = Assert.Single(result.PropagatedFlatOutputs);
        Assert.Equal(5u, proof.VertexBlobIndex);
        Assert.Equal(7u, proof.ParameterBlobIndex);
        Assert.Equal("TEXCOORD24", proof.Semantic);
        Assert.Equal(type, proof.ScalarType);
        Assert.Equal([10u, 11u], proof.CompatibleConsumedPixelBlobIndices);
        Assert.Contains($"nointerpolation {type}4 TEXCOORD_5", pass.ProgVertex!.SubPrograms.Single().SourceCode);
        Assert.Contains($"nointerpolation {type}4 TEXCOORD_5", pass.ProgFragment!.SubPrograms[0].SourceCode);
        Assert.Contains($"nointerpolation {type}4 vrcrl_pad_TEXCOORD24", pass.ProgFragment.SubPrograms[2].SourceCode);
    }

    [Fact]
    public void MixedOrExplicitlyConflictingFlatModesRollBack()
    {
        AssertRollback(Pass(Vertex(), Pixel("float3", "nointerpolation"), Pixel("float3", "centroid")), Conflict);
        AssertRollback(Pass(Vertex("float4", "linear"), Pixel("float3", "nointerpolation")), Conflict);
        AssertRollback(Pass(Vertex("float4", "nointerpolation"), Pixel("float3", "centroid")), Conflict);
        AssertRollback(Pass(Vertex("float4", "centroid"), Pixel("float3", "sample")), Conflict);
        AssertRollback(Pass(Vertex(), Pixel("float3", "nointerpolation"), Pixel("float3", "centroid", null)), UnionConflict);
    }

    [Fact]
    public void DifferentAuthoredVertexModesRequireProvenSeparateFamilies()
    {
        var pass = Pass(Vertex("float4", "centroid"), Pixel("float3", "centroid"), Pixel("float2", "sample"));
        pass.ProgVertex!.SubPrograms.Add(new()
        {
            Success = true, BlobIndex = 6, KeywordIndices = [1], SourceCode = Vertex("float4", "sample"),
        });
        AssertRollback(pass, UnionConflict);
        var result = LegacyDx11InterfaceLinker.Link(pass, null, ["UNUSED", "SAMPLE_MODE"]);
        Assert.True(result.Success, result.Diagnostic);
        Assert.Equal(2, result.CompatiblePairs);
        Assert.Equal(2, result.VariantFamilies);
        Assert.Contains("centroid float4 TEXCOORD_5", pass.ProgFragment!.SubPrograms[0].SourceCode);
        Assert.Contains("sample float4 TEXCOORD_5", pass.ProgFragment.SubPrograms[1].SourceCode);
    }

    [Theory]
    [InlineData("centroid centroid")]
    [InlineData("centroid sample")]
    [InlineData("linear noperspective")]
    [InlineData("nointerpolation centroid")]
    [InlineData("nointerpolation linear")]
    public void ContradictoryModifiersRollBack(string modifiers)
    {
        AssertRollback(Pass(Vertex(), Pixel("float3", modifiers)), "AMBIGUOUS_INTERPOLATION_MODIFIERS");
        AssertRollback(Pass(Vertex("float4", modifiers), Pixel("float3")), "AMBIGUOUS_INTERPOLATION_MODIFIERS");
    }

    [Theory]
    [InlineData("int")]
    [InlineData("uint")]
    [InlineData("min16int")]
    [InlineData("min16uint")]
    public void IntegerVaryingsRequireFlatInterpolation(string type)
    {
        foreach (string mode in new[] { "", "linear", "centroid" })
            AssertRollback(Pass(Vertex(type, mode), Pixel(type, mode)), Conflict);
        var flat = LegacyDx11InterfaceLinker.Link(Pass(Vertex(type, "nointerpolation"), Pixel(type, "nointerpolation")));
        Assert.True(flat.Success, flat.Diagnostic);
        Assert.Empty(flat.PropagatedFlatOutputs);
    }

    [Theory]
    [InlineData("uint", "")]
    [InlineData("int", "linear")]
    [InlineData("min16uint", "centroid")]
    [InlineData("min16int", "sample")]
    public void UnusedIntegerInputCannotGiveSyntheticFieldsNonFlatInterpolation(string type, string mode)
    {
        string unused = Pixel(type, mode, null);
        var pass = Pass(Vertex(type), unused, EmptyPixel);
        var result = LegacyDx11InterfaceLinker.Link(pass);
        Assert.True(result.Success, result.Diagnostic);
        Assert.Equal("TEXCOORD24", Assert.Single(result.PrunedOutputs).Semantic);
        Assert.Empty(result.PropagatedFlatOutputs);
        Assert.Equal(2, result.AddedPaddingFields);
        Assert.Equal(unused, pass.ProgFragment!.SubPrograms[0].SourceCode);
        string vertex = pass.ProgVertex!.SubPrograms.Single().SourceCode!;
        Assert.DoesNotContain("stage_output.TEXCOORD_5 =", vertex);
        foreach (string? source in new[] { vertex, pass.ProgFragment.SubPrograms[1].SourceCode })
            Assert.Contains($"    nointerpolation {type} vrcrl_pad_TEXCOORD24 : TEXCOORD24;", source);
    }

    [Theory]
    [InlineData("half")]
    [InlineData("min16float")]
    [InlineData("min10float")]
    public void ReducedPrecisionVaryingsRequireMatchingModesAndKeepTheirType(string type)
    {
        AssertRollback(Pass(Vertex(type + "4"), Pixel(type + "3", "centroid")), Conflict);
        var pass = Pass(Vertex(type + "4", "centroid"), Pixel(type + "3", "centroid"));
        var result = LegacyDx11InterfaceLinker.Link(pass);
        Assert.True(result.Success, result.Diagnostic);
        Assert.Contains($"centroid {type}4 TEXCOORD_5 : TEXCOORD24;", pass.ProgFragment!.SubPrograms[0].SourceCode);
    }

    [Fact]
    public void UnpairedIntegerProducerDoesNotEnterPaddingOrFlatProofs()
    {
        string original = Vertex("uint");
        var pass = Pass(Vertex(), Pixel("float3"), Pixel("float3"));
        pass.ProgFragment!.SubPrograms[1].KeywordIndices = [1, 2];
        pass.ProgVertex!.SubPrograms.Add(new() { Success = true, BlobIndex = 6, KeywordIndices = [1], SourceCode = original });
        pass.ProgVertex.SubPrograms.Add(new() { Success = true, BlobIndex = 7, KeywordIndices = [1, 2], SourceCode = Vertex() });
        AssertRollback(pass, "UNPAIRED_VARIANT: no exact shared-keyword projection partner");
        var result = LegacyDx11InterfaceLinker.Link(pass, null, ["UNUSED", "A", "B"], () => true);
        Assert.True(result.Success, result.Diagnostic);
        Assert.True(result.RequiresPairedCompilation);
        Assert.Equal(1, result.PreservedUnpairedPrograms);
        Assert.Equal(original, pass.ProgVertex.SubPrograms[1].SourceCode);
        Assert.Empty(result.PropagatedFlatOutputs);
        Assert.Empty(result.PrunedOutputs);
    }

    [Fact]
    public void IntegerSystemValuesRemainOutsideTheVaryingFlatCheck()
    {
        var pass = Pass(Vertex("uint").Replace("TEXCOORD24", "SV_RenderTargetArrayIndex"),
            Pixel("uint").Replace("TEXCOORD24", "SV_RenderTargetArrayIndex"));
        var result = LegacyDx11InterfaceLinker.Link(pass);
        Assert.True(result.Success, result.Diagnostic);
        Assert.Empty(result.PropagatedFlatOutputs);
        Assert.Equal(0, result.AddedPaddingFields);
    }

    [Theory]
    [InlineData("int", "float")]
    [InlineData("uint", "float")]
    [InlineData("float", "int")]
    [InlineData("float", "uint")]
    [InlineData("int", "uint")]
    public void ScalarTypeMismatchRollsBack(string output, string input)
        => AssertRollback(Pass(Vertex(output, "nointerpolation"), Pixel(input, "nointerpolation")), Conflict);

    [Theory]
    [InlineData(".z")]
    [InlineData(".w")]
    [InlineData(".rgba")]
    [InlineData("")]
    public void MissingProducerLanesRollBack(string read)
    {
        AssertRollback(Pass(Vertex("float2"), Pixel("float4", "centroid", read)),
            "MISSING_PRODUCER_LANES: consumed pixel semantic TEXCOORD24 reads components outside the original vertex output width");
        var pass = Pass(Vertex("float2"), Pixel("float4", "centroid", ".xy"));
        var result = LegacyDx11InterfaceLinker.Link(pass);
        Assert.True(result.Success, result.Diagnostic);
        Assert.Equal(1, result.WidenedFields);
        Assert.Contains("stage_output.TEXCOORD_5 = float4(TEXCOORD_5, 0.0f, 0.0f);",
            pass.ProgVertex!.SubPrograms.Single().SourceCode);
    }

    [Fact]
    public void EquivalentRowsLinkOnceAndCountChangedObjectsByReference()
    {
        var pass = Pass(Vertex(), Pixel("float3", "centroid"));
        var rows = pass.ProgFragment!.SubPrograms;
        var first = rows[0];
        first.KeywordIndices = [2, 1];
        var copy = new UnitySerializedSubProgram
        {
            Success = true, SourceCode = first.SourceCode, BlobIndex = first.BlobIndex, KeywordIndices = [1, 2],
        };
        rows.AddRange([copy, first]);
        var result = LegacyDx11InterfaceLinker.Link(pass);
        Assert.True(result.Success, result.Diagnostic);
        Assert.Equal(1, result.CompatiblePairs);
        Assert.Equal(1, result.WidenedFields);
        Assert.Equal(2, result.ChangedPrograms);
        Assert.Equal(first.SourceCode, copy.SourceCode);
        Assert.Contains("centroid float4", copy.SourceCode);
        Assert.Equal<ushort>([2, 1], first.KeywordIndices);
        Assert.Same(first, rows[2]);
    }

    [Fact]
    public void EquivalentDuplicatesPreserveProvenFamilies()
    {
        var pass = Pass(Vertex("float4", "centroid"), Pixel("float3", "centroid"), Pixel("float2", "sample"));
        pass.ProgVertex!.SubPrograms.Add(new()
        {
            Success = true, BlobIndex = 6, KeywordIndices = [1], SourceCode = Vertex("float4", "sample"),
        });
        var rows = pass.ProgFragment!.SubPrograms;
        rows.Add(new() { Success = true, BlobIndex = 11, KeywordIndices = [1], SourceCode = rows[1].SourceCode });
        var result = LegacyDx11InterfaceLinker.Link(pass, null, ["UNUSED", "SAMPLE_MODE"]);
        Assert.True(result.Success, result.Diagnostic);
        Assert.Equal(2, result.CompatiblePairs);
        Assert.Equal(2, result.VariantFamilies);
        Assert.Equal(3, result.ChangedPrograms);
        Assert.Equal(rows[1].SourceCode, rows[2].SourceCode);
    }

    [Theory]
    [InlineData("index")]
    [InlineData("source")]
    [InlineData("blob")]
    [InlineData("type")]
    [InlineData("tier")]
    [InlineData("requirements")]
    [InlineData("extension")]
    [InlineData("success")]
    [InlineData("language")]
    [InlineData("parameters")]
    [InlineData("malformed")]
    [InlineData("parameterBlob")]
    [InlineData("completeParameterBlob")]
    public void DuplicateConflictRollsBackEveryStage(string field)
    {
        var pass = Pass(Vertex(), Pixel("float3"), Pixel("float3"));
        var rows = pass.ProgFragment!.SubPrograms;
        var copy = new UnitySerializedSubProgram { Success = true, BlobIndex = 11, KeywordIndices = [1], SourceCode = rows[1].SourceCode };
        rows.Add(copy);
        switch (field)
        {
            case "index": copy.KeywordIndices.Add(1); break;
            case "source": copy.SourceCode += " "; break;
            case "blob": copy.BlobIndex++; break;
            case "type": copy.GpuProgramType++; break;
            case "tier": copy.ShaderHardwareTier++; break;
            case "requirements": copy.ShaderRequirements++; break;
            case "extension": copy.SourceFileExtension = ".hlsli"; break;
            case "success": copy.Success = false; break;
            case "language": copy.SourceLanguage = "glsl"; break;
            case "parameters": copy.Parameters.TextureParameters.Add(new() { Name = "extra" }); break;
            case "malformed": copy.Parameters.TextureParameters = null!; break;
            case "parameterBlob": copy.ParameterBlobIndex = 42; break;
            case "completeParameterBlob":
                foreach (var row in rows.Skip(1))
                    row.Parameters.ConstantBufferParameters.Add(new() { Name = "Full", Size = 16 });
                rows[1].ParameterBlobIndex = 41;
                copy.ParameterBlobIndex = 42;
                break;
            default: throw new ArgumentException(field);
        }
        AssertRollback(pass, field == "index" ? "DUPLICATE_KEYWORD_INDEX"
            : "DUPLICATE_VARIANT_CONDITION: source selection is ambiguous");
    }

    [Fact]
    public void LateFailureRollsBackEntirePass()
    {
        string vertex = Vertex().Replace("static float4 gl_Position;", "static float dead;\nstatic float4 gl_Position;")
            .Replace("float4 gl_Position :", "float dead : TEXCOORD25;\n    float4 gl_Position :")
            .Replace("return stage_output;", "stage_output.dead = dead;\n    return stage_output;");
        // Fail during the last PS rewrite after planning pruning, flat propagation and widening.
        var pass = Pass(vertex, Pixel("float2", "nointerpolation"), "static float vrcrl_pad_TEXCOORD24;\n" + EmptyPixel);
        var rows = pass.ProgFragment!.SubPrograms;
        rows.Add(new() { Success = true, BlobIndex = rows[0].BlobIndex, SourceCode = rows[0].SourceCode });
        AssertRollback(pass, "PADDING_IDENTIFIER_COLLISION");
    }
}
