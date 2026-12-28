using System.Text.RegularExpressions;
using Ruri.ShaderTools.Spirv.SymbolInjection;
using Ruri.ShaderTools.Pipeline;
using Ruri.ShaderTools.Pipeline.Frontend;
using Ruri.ShaderTools.Spirv.ConstantBuffers;
using Ruri.ShaderTools.Spirv;
using Silk.NET.SPIRV;
using Xunit;
using Decoration = Ruri.ShaderTools.Spirv.Decoration;
using StorageClass = Ruri.ShaderTools.Spirv.StorageClass;
using static Ruri.ShaderTools.Spirv.SpvOpCode;

namespace Ruri.ShaderTools.Tests;

public sealed class GeometryInvocationInputTests
{
    // FXC /T gs_5_0:
    // struct GSIn  { float4 pos : TEXCOORD0; };
    // struct GSOut { float4 pos : SV_Position; uint inst : TEXCOORD0; };
    // [instance(4)] [maxvertexcount(3)]
    // void main(triangle GSIn input[3], uint id : SV_GSInstanceID, inout TriangleStream<GSOut> stream)
    private static readonly byte[] InstancedGeometryDxbc = Convert.FromBase64String("""
        RFhCQ9xqFHJOPy03Ahp+7q1xi3UBAAAA6AIAAAUAAAA0AAAAoAAAANQAAAA0AQAATAIAAFJERUZkAAAAAAAAAAAA
        AAAAAAAAPAAAAAAFU0cAAQAAPAAAAFJEMTE8AAAAGAAAACAAAAAoAAAAJAAAAAwAAAAAAAAATWljcm9zb2Z0IChS
        KSBITFNMIFNoYWRlciBDb21waWxlciAxMC4xAElTR04sAAAAAQAAAAgAAAAgAAAAAAAAAAAAAAADAAAAAAAAAA8P
        AABURVhDT09SRACrq6tPU0c1WAAAAAIAAAAIAAAAAAAAAEAAAAAAAAAAAQAAAAMAAAAAAAAADwAAAAAAAABMAAAA
        AAAAAAAAAAABAAAAAQAAAAEOAABTVl9Qb3NpdGlvbgBURVhDT09SRACrq6tTSEVYEAEAAFAAAgBEAAAAaggAAV8A
        AATyECAAAwAAAAAAAABfAAACAFACAM4AAAIEAAAAXRgAAY8AAAMAABEAAAAAAFwoAAFnAAAE8iAQAAAAAAABAAAA
        ZQAAAxIgEAABAAAAXgAAAgMAAAA2AAAG8iAQAAAAAABGHiAAAAAAAAAAAAA2AAAEEiAQAAEAAAAKUAIAdQAAAwAA
        EQAAAAAANgAABvIgEAAAAAAARh4gAAEAAAAAAAAANgAABBIgEAABAAAAClACAHUAAAMAABEAAAAAADYAAAbyIBAA
        AAAAAEYeIAACAAAAAAAAADYAAAQSIBAAAQAAAApQAgB1AAADAAARAAAAAAB2AAADAAARAAAAAAA+AAABU1RBVJQA
        AAALAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAwAAAAAAAAAAAAAA
        AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAMAAAAFAAAAAwAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAA
        AAAAAAAAAAAAAAAAAAAAAAAA
        """);

    // FXC /T gs_5_0 with BOTH BuiltIn Position input and BuiltIn InvocationId input.
    private static readonly byte[] InstancedGeometryWithPositionDxbc = Convert.FromBase64String("""
        RFhCQ4KJ+CLQfRTojyD1YH/JneEBAAAAeAMAAAUAAAA0AAAAoAAAANQAAAA0AQAA3AIAAFJERUZkAAAAAAAAAAAA
        AAAAAAAAPAAAAAAFU0cAAQAAPAAAAFJEMTE8AAAAGAAAACAAAAAoAAAAJAAAAAwAAAAAAAAATWljcm9zb2Z0IChS
        KSBITFNMIFNoYWRlciBDb21waWxlciAxMC4xAElTR04sAAAAAQAAAAgAAAAgAAAAAAAAAAEAAAADAAAAAAAAAA8P
        AABTVl9Qb3NpdGlvbgBPU0c1WAAAAAIAAAAIAAAAAAAAAEAAAAAAAAAAAQAAAAMAAAAAAAAADwAAAAAAAABMAAAA
        AAAAAAAAAAABAAAAAQAAAAEOAABTVl9Qb3NpdGlvbgBURVhDT09SRACrq6tTSEVYoAEAAFAAAgBoAAAAaggAAWEA
        AAXyECAAAwAAAAAAAAABAAAAXwAAAgBQAgBoAAACAgAAAM4AAAIEAAAAXRgAAY8AAAMAABEAAAAAAFwoAAFnAAAE
        8iAQAAAAAAABAAAAZQAAAxIgEAABAAAAXgAAAgMAAABWAAAEEgAQAAAAAAAKUAIANgAACOIAEAAAAAAAAkAAAAAA
        AAAAAAAAAAAAAAAAAAAAAAAI8gAQAAEAAADGDxAAAAAAAEYeIAAAAAAAAAAAADYAAAXyIBAAAAAAAEYOEAABAAAA
        NgAABBIgEAABAAAAClACAHUAAAMAABEAAAAAAAAAAAjyABAAAQAAAMYPEAAAAAAARh4gAAEAAAAAAAAAAAAACPIA
        EAAAAAAARg4QAAAAAABGHiAAAgAAAAAAAAA2AAAF8iAQAAAAAABGDhAAAQAAADYAAAQSIBAAAQAAAApQAgB1AAAD
        AAARAAAAAAA2AAAF8iAQAAAAAABGDhAAAAAAADYAAAQSIBAAAQAAAApQAgB1AAADAAARAAAAAAB2AAADAAARAAAA
        AAA+AAABU1RBVJQAAAAQAAAAAgAAAAAAAAAEAAAAAwAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAABAAAA
        AwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAABAAAAAAAAAAMAAAAFAAAAAwAAAAAAAAAAAAAAAAAAAAQA
        AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
        """);

    [Theory]
    [InlineData(50)]
    [InlineData(51)]
    [InlineData(60)]
    public void InstancedGeometryDxbcRecoversSvGsInstanceIdAndInstanceAttribute(uint shaderModel)
    {
        using var decompiler = new ShaderDecompiler();
        DecompileResult result = decompiler.Decompile(InstancedGeometryDxbc, new DecompileOptions
        {
            ShaderModel = shaderModel,
            KeepIntermediates = true,
        });

        Assert.True(result.Success, result.ErrorMessage);
        Assert.Equal(PipelineStage.Geometry, result.Stage);
        string source = result.SourceCode!;
        Assert.Contains("[instance(4)]", source);
        Assert.Contains("[maxvertexcount(3)]", source);
        var parameter = Assert.Single(Regex.Matches(source, @"\buint (vrcr_gs_invocation_\d+)_param : SV_GSInstanceID\b"));
        string sentinel = parameter.Groups[1].Value;
        Assert.Contains($"{sentinel} = {sentinel}_param;", source);

        // The temporary emission rewrite must leave the captured FinalSpirv untouched.
        Assert.NotSame(result.SpirvAfterFrontend, result.FinalSpirv);
        Assert.Equal(result.SpirvAfterFrontend, result.FinalSpirv);
        AssertTemporaryLayout(result.FinalSpirv!);
        SpirvModule finalModule = SpirvModule.Parse(result.FinalSpirv!);
        Assert.Contains(finalModule.Instructions, i =>
            i.OpCode == OpDecorate && i.WordCount == 4
            && i[2] == Decoration.BuiltIn && i[3] == (uint)BuiltIn.InvocationId);
    }

    [Theory]
    [InlineData(50u)]
    [InlineData(51u)]
    [InlineData(60u)]
    public void InstancedGeometryComposesWithPositionInputLowering(uint model)
    {
        using var decompiler = new ShaderDecompiler();
        DecompileResult result = decompiler.Decompile(InstancedGeometryWithPositionDxbc, new DecompileOptions
        {
            ShaderModel = model,
            KeepIntermediates = true,
        });

        Assert.True(result.Success, result.ErrorMessage);
        string source = result.SourceCode!;
        Assert.Contains("[instance(4)]", source);
        Assert.Contains("[maxvertexcount(3)]", source);
        var input = Assert.Single(Regex.Matches(source, @"\bstruct\s+SPIRV_Cross_Input\s*\{([^{}]*)\}"));
        Assert.Single(Regex.Matches(input.Groups[1].Value, @":\s*SV_Position\s*;"));
        Assert.Equal(result.SpirvAfterFrontend, result.FinalSpirv);
        var snapshot = result.FinalSpirv!.ToArray();
        var ops = SpirvModule.Parse(snapshot).Instructions;
        Assert.Equal(2, ops.Count(i => i.OpCode == OpDecorate && i[2] == Decoration.BuiltIn && i[3] == (uint)BuiltIn.Position));
        Assert.Equal(model != 50, ops.Any(i => i.OpCode == (ushort)Op.UConvert));
        var emission = model == 50 ? result.FinalSpirv! : LegacyDx11UnsignedFloatLowering.ApplyForEmission(result.FinalSpirv!);
        var (position, location) = LegacyDx11GeometryPositionInput.Lower(emission, "main");
        Assert.Equal(snapshot, result.FinalSpirv);
        Assert.NotNull(location);
        Assert.DoesNotContain($"TEXCOORD{location};", input.Groups[1].Value);
        AssertTemporaryLayout(position);
        var temporary = HlslGeometrySystemInputs.Lower(position, positionLowered: true).Spirv;
        var emitted = SpirvModule.Parse(temporary).Instructions;
        var output = Assert.Single(ops, i => i.OpCode == OpVariable && i[3] == StorageClass.Output &&
            ops.Any(d => d.OpCode == OpDecorate && d[1] == i[2] && d[2] == Decoration.BuiltIn && d[3] == (uint)BuiltIn.Position));
        var positionDecoration = Assert.Single(emitted, i => i.OpCode == OpDecorate &&
            i[2] == Decoration.BuiltIn && i[3] == (uint)BuiltIn.Position);
        Assert.Equal(output[2], positionDecoration[1]);
        ValidateIfAvailable(temporary, "vulkan1.3");
        CompileGeometryIfAvailable(source);
        Assert.Matches(@"uint vrcr_gs_invocation_\d+_param : SV_GSInstanceID", source);
    }

    [Theory]
    [InlineData(51u, false)]
    [InlineData(60u, false)]
    [InlineData(51u, true)]
    [InlineData(60u, true)]
    public void PositionOutsideSelectedInterfaceIsIgnored(uint model, bool secondGeometry)
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10300, 0, null, false,
            secondStage: secondGeometry ? ExecutionModel.Geometry : null));
        InsertBefore(module, OpTypeVoid, OpDecorate, 27, Decoration.BuiltIn, (uint)BuiltIn.Position);
        InsertBefore(module, OpFunction, OpVariable, 13, 27, StorageClass.Input);
        string name = secondGeometry ? "gs" : "main";
        var bytes = module.ToBytes();
        ValidateIfAvailable(bytes, "vulkan1.1");
        Assert.Same(bytes, LegacyDx11GeometryPositionInput.Lower(bytes, name).Spirv);
        if (secondGeometry)
            Assert.Throws<InvalidOperationException>(() => LegacyDx11GeometryPositionInput.Lower(bytes, "other"));

        using var decompiler = new ShaderDecompiler();
        var result = decompiler.Decompile(bytes, new DecompileOptions
        {
            ShaderModel = model, Symbols = new() { EntryPoint = name }, KeepIntermediates = true,
        });
        Assert.True(result.Success, result.ErrorMessage);
        Assert.Equal(bytes, result.FinalSpirv);
        var input = Assert.Single(Regex.Matches(result.SourceCode!, @"\bstruct\s+SPIRV_Cross_Input\s*\{([^{}]*)\}"));
        Assert.DoesNotContain("SV_Position", input.Groups[1].Value);
        Assert.Contains("TEXCOORD0", input.Groups[1].Value);
    }

    [Theory]
    [InlineData(false, 50u)]
    [InlineData(false, 51u)]
    [InlineData(false, 60u)]
    [InlineData(true, 50u)]
    [InlineData(true, 51u)]
    [InlineData(true, 60u)]
    public void PositionLocationFollowsAllMatrixColumns(bool member, uint model)
    {
        var module = PositionModule();
        AddInterface(module, 4, 29);
        // Three vertices, each consuming two locations from a float4x2 matrix.
        if (member)
        {
            InsertBefore(module, OpTypeVoid, OpDecorate, 27, Decoration.Block);
            InsertBefore(module, OpTypeVoid, OpMemberDecorate, 27, 0, Decoration.Location, 4);
        }
        else InsertBefore(module, OpTypeVoid, OpDecorate, 29, Decoration.Location, 4);
        InsertBefore(module, OpFunction, OpTypeMatrix, 25, 7, 2);
        if (member) InsertBefore(module, OpFunction, OpTypeStruct, 27, 25);
        InsertBefore(module, OpFunction, OpTypeArray, 28, member ? 27u : 25u, 9);
        InsertBefore(module, OpFunction, OpTypePointer, 30, StorageClass.Input, 28);
        InsertBefore(module, OpFunction, OpVariable, 30, 29, StorageClass.Input);
        var bytes = module.ToBytes();
        var original = bytes.ToArray();
        var (lowered, sentinel) = LegacyDx11GeometryPositionInput.Lower(bytes);
        Assert.Equal(6u, sentinel);
        Assert.Equal(original, bytes);
        Assert.Contains(SpirvModule.Parse(lowered).Instructions, i =>
            i.OpCode == OpDecorate && i[1] == 14 && i[2] == Decoration.Location && i[3] == 6);
        ValidateIfAvailable(lowered, "vulkan1.1");
        using var decompiler = new ShaderDecompiler();
        var result = decompiler.Decompile(bytes, new DecompileOptions { ShaderModel = model, KeepIntermediates = true });
        Assert.True(result.Success, result.ErrorMessage);
        var (position, slot) = LegacyDx11GeometryPositionInput.Lower(result.FinalSpirv!);
        Assert.Equal(member ? 6u : 18u, slot);
        if (member)
            for (int i = 0; i < 3; i++)
                Assert.Contains($"_29[{i}]._m0 = stage_input[{i}]._27__m0;", result.SourceCode);
        ValidateIfAvailable(HlslGeometrySystemInputs.Lower(position, positionLowered: true).Spirv, "vulkan1.1");
        CompileGeometryIfAvailable(result.SourceCode!);
    }

    private static SpirvModule PositionModule(uint? invocations = null)
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10300, 0, invocations, false));
        var location = module.Instructions.Single(i => i.OpCode == OpDecorate && i[1] == 14);
        location[2] = Decoration.BuiltIn;
        location[3] = (uint)BuiltIn.Position;
        return module;
    }

    [Theory]
    [InlineData("output")]
    [InlineData("input")]
    [InlineData("member")]
    [InlineData("location")]
    public void PositionGroupsRespectInputTargets(string mode)
    {
        var module = PositionModule();
        InsertBefore(module, OpTypeVoid, OpDecorationGroup, 25);
        if (mode is "input" or "member")
        {
            module.Instructions.RemoveAll(i => i.OpCode == OpDecorate && i[1] == 14);
            InsertBefore(module, OpTypeVoid, OpDecorate, 25, Decoration.BuiltIn, (uint)BuiltIn.Position);
        }
        else InsertBefore(module, OpTypeVoid, OpDecorate, 25, Decoration.Location, 2);
        if (mode == "member")
        {
            InsertBefore(module, OpTypeVoid, OpGroupMemberDecorate, 25, 27, 0);
            InsertBefore(module, OpTypeArray, OpTypeStruct, 27, 7);
            module.Instructions.Single(i => i.OpCode == OpTypeArray)[2] = 27;
        }
        else if (mode == "output")
        {
            AddInterface(module, 4, 27);
            InsertBefore(module, OpFunction, OpVariable, 15, 27, StorageClass.Output);
            InsertBefore(module, OpTypeVoid, OpGroupDecorate, 25, 27);
            var (bytes, slot) = LegacyDx11GeometryPositionInput.Lower(module.ToBytes());
            Assert.Equal(0u, slot);
            ValidateIfAvailable(bytes, "vulkan1.1");
            return;
        }
        else InsertBefore(module, OpTypeVoid, OpGroupDecorate, 25, 14);
        Assert.Contains("grouped", Assert.Throws<InvalidOperationException>(
            () => LegacyDx11GeometryPositionInput.Lower(module.ToBytes())).Message);
    }

    [Fact]
    public void PositionRestorationOnlyReplacesTheInputSemanticToken()
    {
        const string source = """
            /* struct SPIRV_Cross_Input { float4 f : TEXCOORD0; }; */
              struct  SPIRV_Cross_Input
            {
                // : TEXCOORD0;
                float4 SV_Position : /* }; */
                    tExCoOrD0 ;
            } ;
            struct SPIRV_Cross_Output { float4 p : TEXCOORD0; };
            """;
        Assert.Equal(source.Replace("tExCoOrD0", "SV_Position"), LegacyDx11GeometryPositionInput.RestoreSemantic(source, 0));
    }

    [Theory]
    [InlineData("SV_Position")]
    [InlineData("SV_POSITION0")]
    [InlineData("texcoord0")]
    public void PositionRejectsConflictingSemantics(string semantic)
    {
        string source = $"struct SPIRV_Cross_Input {{ float4 x : TEXCOORD0; float4 y : {semantic}; }};";
        Assert.Throws<InvalidOperationException>(() => LegacyDx11GeometryPositionInput.RestoreSemantic(source, 0));
    }

    [Theory]
    [InlineData("length")]
    [InlineData("float")]
    [InlineData("inner")]
    [InlineData("cycle")]
    [InlineData("dag")]
    [InlineData("overlap")]
    public void PositionValidatesTopologyAndNestedTypes(string scenario)
    {
        var module = PositionModule();
        var length = module.Instructions.Single(i => i.OpCode == OpConstant && i[2] == 9);
        if (scenario == "length") length[3] = 2;
        else if (scenario == "float") length[1] = 6;
        else
        {
            uint type = 7;
            if (scenario == "dag")
            {
                for (int i = 0; i < 30; i++)
                {
                    uint parent = module.AllocateId();
                    InsertBefore(module, OpFunction, OpTypeStruct, parent, type, type);
                    type = parent;
                }
            }
            if (scenario == "inner")
            {
                InsertBefore(module, OpFunction, OpConstant, 6, 26, 3);
                InsertBefore(module, OpFunction, OpTypeArray, 25, 7, 26);
                type = 25;
            }
            if (scenario == "cycle")
            {
                InsertBefore(module, OpFunction, OpTypeStruct, 25, 25);
                type = 25;
            }
            InsertBefore(module, OpFunction, OpTypeArray, 27, type, 9);
            InsertBefore(module, OpFunction, OpTypePointer, 28, StorageClass.Input, 27);
            InsertBefore(module, OpFunction, OpVariable, 28, 29, StorageClass.Input);
            AddInterface(module, 4, 29);
            InsertBefore(module, OpTypeVoid, OpDecorate, 29, Decoration.Location, 1);
            if (scenario == "overlap")
            {
                AddInterface(module, 4, 30);
                InsertBefore(module, OpFunction, OpVariable, 13, 30, StorageClass.Input);
                InsertBefore(module, OpTypeVoid, OpDecorate, 30, Decoration.Location, 1);
            }
        }
        if (scenario == "dag")
            Assert.Equal((1u << 30) + 1, LegacyDx11GeometryPositionInput.Lower(module.ToBytes()).SentinelLocation);
        else Assert.Throws<InvalidOperationException>(() => LegacyDx11GeometryPositionInput.Lower(module.ToBytes()));
    }

    [Theory]
    [InlineData(50u)]
    [InlineData(51u)]
    [InlineData(60u)]
    public void PositionOnlyRetainsInvocations(uint model)
    {
        var bytes = PositionModule(4).ToBytes();
        using var decompiler = new ShaderDecompiler();
        var result = decompiler.Decompile(bytes, new DecompileOptions { ShaderModel = model });
        Assert.True(result.Success, result.ErrorMessage);
        Assert.Single(Regex.Matches(result.SourceCode!, @"\[instance\(4\)\]"));
        Assert.DoesNotContain("SV_GSInstanceID", result.SourceCode);
        CompileGeometryIfAvailable(result.SourceCode!);
    }

    [Fact]
    public void PositionWithoutSystemParametersCleansOnlyGlobalNops()
    {
        var module = PositionModule();
        InsertBefore(module, OpTypeVoid, OpNop);
        InsertBefore(module, OpEmitVertex, OpNop);
        var (position, sentinel) = LegacyDx11GeometryPositionInput.Lower(module.ToBytes());
        Assert.Equal(0u, sentinel);
        var (emission, plan) = HlslGeometrySystemInputs.Lower(position, positionLowered: true);
        Assert.Null(plan);
        var ops = SpirvModule.Parse(emission).Instructions;
        int nop = ops.IndexOf(Assert.Single(ops, i => i.OpCode == OpNop));
        Assert.InRange(nop, ops.FindIndex(i => i.OpCode == OpLabel) + 1, ops.FindIndex(i => i.OpCode == OpFunctionEnd) - 1);
        Assert.Equal(OpEmitVertex, ops[nop + 1].OpCode);
        ValidateIfAvailable(emission, "vulkan1.1");
    }

    private static bool ToolAvailable(string tool)
    {
        if ((Environment.GetEnvironmentVariable("PATH") ?? "").Split(Path.PathSeparator)
            .Any(dir => File.Exists(Path.Combine(dir, tool)))) return true;
        Console.WriteLine($"Skipping optional validation because {tool} is unavailable.");
        return false;
    }

    private static void CompileGeometryIfAvailable(string source)
    {
        string tool = OperatingSystem.IsWindows() ? "dxc.exe" : "dxc";
        if (!ToolAvailable(tool)) return;
        var directory = Directory.CreateTempSubdirectory("ruri-gs-");
        try
        {
            File.WriteAllText(Path.Combine(directory.FullName, "shader.hlsl"), source);
            using var compiler = System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(
                tool, "-T gs_6_0 -E main -Fo shader.dxil shader.hlsl")
                { WorkingDirectory = directory.FullName, RedirectStandardError = true })!;
            string error = compiler.StandardError.ReadToEnd();
            compiler.WaitForExit();
            Assert.True(compiler.ExitCode == 0, error + Environment.NewLine + source);
        }
        finally { directory.Delete(recursive: true); }
    }

    private static void ValidateIfAvailable(byte[] bytes, string environment)
    {
        string tool = OperatingSystem.IsWindows() ? "spirv-val.exe" : "spirv-val";
        if (!ToolAvailable(tool)) return;
        using var validator = System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(
            tool, $"--target-env {environment} -") { RedirectStandardInput = true, RedirectStandardError = true })!;
        validator.StandardInput.BaseStream.Write(bytes);
        validator.StandardInput.Close();
        string error = validator.StandardError.ReadToEnd();
        validator.WaitForExit();
        Assert.True(validator.ExitCode == 0, error);
    }

    [Fact]
    public void SyntheticSignedInvocationIdOnSpirv13RemovesInterfaceEntryAndRestoresIntParameter()
    {
        byte[] spirv = BuildGeometrySpirv(version: 0x00010300u, signedness: 1, invocations: 2);
        byte[] expected = spirv.ToArray();
        (byte[] rewritten, HlslGeometrySystemInputs.Plan? plan) = HlslGeometrySystemInputs.Lower(spirv);

        Assert.NotNull(plan);
        Assert.Equal("int", Assert.Single(plan.Inputs).HlslType);
        Assert.Equal(2u, plan.Invocations);

        SpirvModule lowered = SpirvModule.Parse(rewritten);
        SpirvInstruction entry = Assert.Single(lowered.Instructions, i => i.OpCode == OpEntryPoint);
        SpirvLiteral.EntryPointName(entry.Words, out int ifaceStart);
        Assert.DoesNotContain(12u, entry.Words[ifaceStart..].ToArray());
        Assert.DoesNotContain(lowered.Instructions, i =>
            i.OpCode == OpDecorate && i.WordCount == 4 && i[2] == Decoration.BuiltIn && i[3] == (uint)BuiltIn.InvocationId);

        using var decompiler = new ShaderDecompiler();
        DecompileResult result = decompiler.Decompile(spirv, new DecompileOptions
        {
            Format = ShaderBinaryFormat.SpirV,
            ShaderModel = 50,
            KeepIntermediates = true,
        });
        Assert.True(result.Success, result.ErrorMessage);
        Assert.Contains("[instance(2)]", result.SourceCode!);
        Assert.Matches(@"\bint\s+vrcr_gs_invocation_12_param\s*:\s*SV_GSInstanceID\b", result.SourceCode!);
        Assert.Equal(expected, result.FinalSpirv);
        Assert.Equal(expected, spirv);
    }

    [Fact]
    public void NonInstancedGeometryAndNonGeometryModulesPassThroughUnchanged()
    {
        byte[] noInvocation = BuildGeometrySpirv(version: 0x00010600u, signedness: 0, invocations: null, includeInvocationBuiltIn: false);
        (byte[] same1, HlslGeometrySystemInputs.Plan? plan1) = HlslGeometrySystemInputs.Lower(noInvocation);
        Assert.Same(noInvocation, same1);
        Assert.Null(plan1);

        byte[] vertex = BuildGeometrySpirv(version: 0x00010600u, signedness: 0, invocations: null, executionModel: (uint)ExecutionModel.Vertex);
        (byte[] same2, HlslGeometrySystemInputs.Plan? plan2) = HlslGeometrySystemInputs.Lower(vertex);
        Assert.Same(vertex, same2);
        Assert.Null(plan2);
    }

    [Theory]
    [InlineData("store")]
    [InlineData("location")]
    [InlineData("member")]
    public void RejectsUnsupportedInvocationIdPatternsFailClosed(string mode)
    {
        byte[] spirv = BuildGeometrySpirv(
            version: 0x00010600u,
            signedness: 0,
            invocations: 2,
            extraStore: mode == "store",
            extraLocation: mode == "location",
            extraMemberBuiltIn: mode == "member");

        Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Lower(spirv));
    }

    [Fact]
    public void RejectsMalformedSpirvAndMismatchedEmittedInstanceCount()
    {
        Assert.Throws<ArgumentException>(() => HlslGeometrySystemInputs.Lower([1, 2, 3]));

        string mismatched = Source.Replace("[maxvertexcount", "[instance(8)]\n[maxvertexcount");
        var error = Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Restore(mismatched, Invocation));
        Assert.Equal("Duplicate or conflicting [instance(8)] for SPIR-V Invocations.", error.Message);
    }

    private static byte[] BuildGeometrySpirv(
        uint version,
        uint signedness,
        uint? invocations,
        bool includeInvocationBuiltIn = true,
        uint executionModel = (uint)ExecutionModel.Geometry,
        bool extraStore = false,
        bool extraLocation = false,
        bool extraMemberBuiltIn = false,
        uint invocationId = 12,
        bool vertexInput = true,
        ExecutionModel? secondStage = null,
        bool primitiveId = false,
        bool primitiveOutput = false)
    {
        var words = new List<uint> { SpirvModule.MagicNumber, version, 0, Math.Max(primitiveId ? 34u : 32u, invocationId + 1), 0 };
        void Op(ushort op, params uint[] ops)
        {
            words.Add(MakeInstructionWord(op, (ushort)(ops.Length + 1)));
            words.AddRange(ops);
        }

        Op(OpCapability, (uint)Capability.Shader);
        if (executionModel == (uint)ExecutionModel.Geometry)
            Op(OpCapability, (uint)Capability.Geometry);
        Op(OpMemoryModel, (uint)AddressingModel.Logical, (uint)MemoryModel.Glsl450);

        vertexInput &= executionModel == (uint)ExecutionModel.Geometry;
        var ids = new List<uint> { 16 };
        if (includeInvocationBuiltIn) ids.Add(invocationId);
        if (vertexInput) ids.Add(14);
        if (extraMemberBuiltIn) ids.Add(29);
        if (primitiveId) ids.Add(27);
        if (primitiveOutput) ids.Add(3);
        if (secondStage is ExecutionModel other)
        {
            Op(OpEntryPoint, [executionModel, 4, 0x7367, .. ids]); // gs
            if (other == ExecutionModel.Geometry)
            {
                Op(OpEntryPoint, (uint)other, 28, 0x6568746f, 0x72, 30, 27); // other
                Op(OpExecutionMode, 28, (uint)ExecutionMode.Triangles);
                Op(OpExecutionMode, 28, (uint)ExecutionMode.OutputTriangleStrip);
                Op(OpExecutionMode, 28, (uint)ExecutionMode.OutputVertices, 3);
            }
            else Op(OpEntryPoint, (uint)other, 28, other == ExecutionModel.Vertex ? 0x7376u : 0x7370u, 30); // vs / ps
            if (other == ExecutionModel.Fragment)
                Op(OpExecutionMode, 28, (uint)ExecutionMode.OriginUpperLeft);
        }
        else
            Op(OpEntryPoint, [executionModel, 4, 0x6E69616Du, 0u, .. ids]);

        if (executionModel == (uint)ExecutionModel.Geometry)
        {
            if (invocations is uint inv)
                Op(OpExecutionMode, 4, (uint)ExecutionMode.Invocations, inv);
            Op(OpExecutionMode, 4, (uint)ExecutionMode.Triangles);
            Op(OpExecutionMode, 4, (uint)ExecutionMode.OutputTriangleStrip);
            Op(OpExecutionMode, 4, (uint)ExecutionMode.OutputVertices, 3);
        }

        if (includeInvocationBuiltIn)
            Op(OpDecorate, invocationId, Decoration.BuiltIn, (uint)BuiltIn.InvocationId);
        if (extraLocation)
            Op(OpDecorate, invocationId, Decoration.Location, 5);
        if (extraMemberBuiltIn)
            Op(OpMemberDecorate, 25, 0, Decoration.BuiltIn, (uint)BuiltIn.InvocationId);
        Op(OpDecorate, 16, Decoration.BuiltIn, (uint)BuiltIn.Position);

        if (vertexInput) Op(OpDecorate, 14, Decoration.Location, 0);
        if (primitiveOutput) Op(OpDecorate, 3, Decoration.BuiltIn, (uint)BuiltIn.PrimitiveId);
        if (primitiveId) Op(OpDecorate, 27, Decoration.BuiltIn, (uint)BuiltIn.PrimitiveId);
        if (secondStage is not null)
            Op(OpDecorate, 30, secondStage == ExecutionModel.Fragment ? Decoration.Location : Decoration.BuiltIn, 0);

        Op(OpTypeVoid, 1);
        Op((ushort)Silk.NET.SPIRV.Op.TypeFunction, 2, 1);
        Op(OpTypeInt, 5, 32, signedness);
        Op(OpTypeFloat, 6, 32);
        Op(OpTypeVector, 7, 6, 4);
        Op(OpTypePointer, 11, StorageClass.Input, 5);
        Op(OpTypePointer, 15, StorageClass.Output, 7);
        Op(OpConstant, 5, 19, 0);
        Op(OpConstant, 6, 20, 0);
        if (extraMemberBuiltIn)
        {
            Op(OpTypeStruct, 25, 5);
            Op(OpTypePointer, 28, StorageClass.Input, 25);
            Op(OpVariable, 28, 29, StorageClass.Input);
        }
        if (vertexInput)
        {
            Op(OpConstant, 5, 9, 3);
            Op(OpTypeArray, 10, 7, 9);
            Op(OpTypePointer, 13, StorageClass.Input, 10);
            Op(OpTypePointer, 17, StorageClass.Input, 7);
            Op(OpVariable, 13, 14, StorageClass.Input);
        }
        if (secondStage is not null) Op(OpVariable, 15, 30, StorageClass.Output);
        if (primitiveOutput)
        {
            Op(OpTypePointer, 25, StorageClass.Output, 5);
            Op(OpVariable, 25, 3, StorageClass.Output);
        }
        if (primitiveId) Op(OpVariable, 11, 27, StorageClass.Input);
        if (includeInvocationBuiltIn) Op(OpVariable, 11, invocationId, StorageClass.Input);
        Op(OpVariable, 15, 16, StorageClass.Output);

        Op(OpFunction, 1, 4, 0, 2);
        Op(OpLabel, 8);
        if (includeInvocationBuiltIn || primitiveId)
        {
            uint value = 21;
            if (includeInvocationBuiltIn) Op(OpLoad, 5, 21, invocationId);
            if (extraStore) Op(OpStore, invocationId, 19);
            if (primitiveId)
            {
                Op(OpLoad, 5, 32, 27);
                value = 32;
                if (includeInvocationBuiltIn)
                {
                    Op(OpIAdd, 5, 33, 21, 32);
                    value = 33;
                }
                if (primitiveOutput) Op(OpStore, 3, 32);
            }
            Op(signedness == 0 ? (ushort)112 : (ushort)111, 6, 22, value);
            Op(OpCompositeConstruct, 7, 23, 22, 20, 20, 20);
        }
        else
            Op(OpCompositeConstruct, 7, 23, 20, 20, 20, 20);
        if (vertexInput)
        {
            Op(OpAccessChain, 17, 18, 14, 19);
            Op(OpLoad, 7, 24, 18);
            Op((ushort)Silk.NET.SPIRV.Op.FAdd, 7, 26, 24, 23);
        }
        Op(OpStore, 16, vertexInput ? 26u : 23u);
        if (executionModel == (uint)ExecutionModel.Geometry)
        {
            Op(OpEmitVertex);
            Op(OpEndPrimitive);
        }
        Op(253); // OpReturn
        Op(OpFunctionEnd);

        if (secondStage is not null)
        {
            Op(OpFunction, 1, 28, 0, 2);
            Op(OpLabel, 29);
            if (secondStage == ExecutionModel.Geometry)
            {
                Op(OpAccessChain, 17, 25, 27, 19);
                Op(OpLoad, 7, 31, 25);
            }
            else Op(OpCompositeConstruct, 7, 31, 20, 20, 20, 20);
            Op(OpStore, 30, 31);
            Op(253);
            Op(OpFunctionEnd);
        }

        byte[] bytes = new byte[words.Count * 4];
        Buffer.BlockCopy(words.ToArray(), 0, bytes, 0, bytes.Length);
        return bytes;
    }

    private static void AssertTemporaryLayout(byte[] input)
    {
        byte[] original = input.ToArray();
        var (bytes, plan) = HlslGeometrySystemInputs.Lower(input);
        Assert.NotNull(plan);
        Assert.Equal(original, input);
        var module = SpirvModule.Parse(bytes);
        var ops = module.Instructions;
        int lastMode = ops.FindLastIndex(i => i.OpCode is OpCapability or OpExtension or OpExtInstImport or OpMemoryModel
            or OpEntryPoint or OpExecutionMode or OpExecutionModeId or OpString or OpSource or OpSourceContinued or OpSourceExtension);
        int firstAnnotation = ops.FindIndex(i => i.OpCode is OpModuleProcessed or OpDecorate or OpMemberDecorate
            or OpDecorationGroup or OpGroupDecorate or OpGroupMemberDecorate || IsTypeDeclaration(i.OpCode));
        Assert.True(lastMode >= 0 && firstAnnotation > lastMode);
        bool inFunction = false;
        foreach (var i in ops)
        {
            if (i.OpCode == OpFunction) inFunction = true;
            if (i.OpCode == OpFunctionEnd) inFunction = false;
            if (!inFunction) Assert.NotEqual(OpNop, i.OpCode);
            if (i.OpCode is OpName or OpMemberName)
                Assert.InRange(ops.IndexOf(i), lastMode + 1, firstAnnotation - 1);
        }
        Assert.False(inFunction);
        foreach (var system in plan.Inputs)
        {
            var name = Assert.Single(ops, i => i.OpCode == OpName && SpirvLiteral.ReadString(i.Words, 2) == system.SentinelName);
            Assert.Equal(system.Id, name[1]);
            var variable = Assert.Single(ops, i => i.OpCode == OpVariable && i[2] == name[1]);
            Assert.Equal(StorageClass.Private, variable[3]);
            var ptr = Assert.Single(ops, i => i.OpCode == OpTypePointer && i[1] == variable[1]);
            Assert.Equal(StorageClass.Private, ptr[2]);
            Assert.True(ptr.Offset < variable.Offset && ptr[1] < module.Header[3]);
            Assert.DoesNotContain(ops, i => i.OpCode == OpDecorate && i[1] == name[1]);
            var entry = Assert.Single(ops, i => i.OpCode == OpEntryPoint);
            SpirvLiteral.EntryPointName(entry.Words, out int start);
            Assert.Equal(module.Header[1] >= 0x10400, entry.Words[start..].Contains(name[1]));
        }
    }

    [Theory]
    [InlineData(0x10300u)]
    [InlineData(0x10400u)]
    [InlineData(0x10600u)]
    public void NoDebugInputHasValidTemporaryLayout(uint version)
    {
        AssertTemporaryLayout(BuildGeometrySpirv(version, 0, 32));
    }

    [Theory]
    [InlineData(50, ExecutionModel.Vertex)]
    [InlineData(51, ExecutionModel.Vertex)]
    [InlineData(60, ExecutionModel.Vertex)]
    [InlineData(50, ExecutionModel.Fragment)]
    [InlineData(51, ExecutionModel.Fragment)]
    [InlineData(60, ExecutionModel.Fragment)]
    public void UnselectedGeometryDoesNotAffectOtherEntry(uint model, ExecutionModel other)
    {
        using var decompiler = new ShaderDecompiler();
        byte[] bytes = BuildGeometrySpirv(0x10300, 0, 2, secondStage: other);
        bool vertex = other == ExecutionModel.Vertex;
        var result = decompiler.Decompile(bytes, new DecompileOptions
        {
            ShaderModel = model, Symbols = new() { EntryPoint = vertex ? "vs" : "ps" },
        });
        Assert.True(result.Success, result.ErrorMessage);
        Assert.Equal(vertex ? PipelineStage.Vertex : PipelineStage.Fragment, result.Stage);
        Assert.DoesNotContain("SV_GSInstanceID", result.SourceCode);
        Assert.Contains(vertex ? "SV_Position" : "SV_Target", result.SourceCode);
    }

    [Fact]
    public void OutputStorageClassAndArrayLengthDoNotConsumeIdThree()
    {
        var input = BuildGeometrySpirv(0x10600, 0, 4, invocationId: 3);
        AssertTemporaryLayout(input);
        using var decompiler = new ShaderDecompiler();
        var result = decompiler.Decompile(input);
        Assert.True(result.Success, result.ErrorMessage);
        Assert.Contains("vrcr_gs_invocation_3_param : SV_GSInstanceID", result.SourceCode);
    }

    private static void AddInterface(SpirvModule module, uint entryId, uint id)
    {
        var entry = module.Instructions.Single(i => i.OpCode == OpEntryPoint && i[2] == entryId);
        entry.SetWords([MakeInstructionWord(OpEntryPoint, (ushort)(entry.WordCount + 1)), .. entry.Words[1..], id]);
    }

    [Theory]
    [InlineData(50u)]
    [InlineData(51u)]
    [InlineData(60u)]
    public void FragmentPrimitiveIdDoesNotAffectSelectedGeometry(uint model)
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10300, 0, null, false, secondStage: ExecutionModel.Fragment));
        AddInterface(module, 28, 27);
        InsertBefore(module, OpTypeVoid, OpDecorate, 27, Decoration.BuiltIn, (uint)BuiltIn.PrimitiveId);
        InsertBefore(module, OpTypeVoid, OpDecorate, 27, 14); // Flat
        InsertBefore(module, OpFunction, OpVariable, 11, 27, StorageClass.Input);
        var ops = module.Instructions;
        ops.Insert(ops.FindLastIndex(i => i.OpCode == OpStore),
            module.CreateInstruction(OpLoad, [MakeInstructionWord(OpLoad, 4), 5, 25, 27]));
        var bytes = module.ToBytes();
        Assert.Same(bytes, HlslGeometrySystemInputs.Lower(bytes, entryName: "gs").Spirv);
        using var decompiler = new ShaderDecompiler();
        var result = decompiler.Decompile(bytes, new DecompileOptions
        {
            ShaderModel = model, Symbols = new() { EntryPoint = "gs" },
        });
        Assert.True(result.Success, result.ErrorMessage);
        Assert.Equal(PipelineStage.Geometry, result.Stage);
        Assert.DoesNotContain("SV_PrimitiveID", result.SourceCode);
    }

    [Fact]
    public void PrimitiveIdOutputBlockSurvivesInputLowering()
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10400, 0, 2, primitiveId: true));
        AddInterface(module, 4, 29);
        InsertBefore(module, OpTypeVoid, OpDecorate, 25, Decoration.Block);
        InsertBefore(module, OpTypeVoid, OpMemberDecorate, 25, 0, Decoration.BuiltIn, (uint)BuiltIn.PrimitiveId);
        InsertBefore(module, OpFunction, OpTypeStruct, 25, 5);
        InsertBefore(module, OpFunction, OpTypePointer, 28, StorageClass.Output, 25);
        InsertBefore(module, OpFunction, OpVariable, 28, 29, StorageClass.Output);
        var (bytes, plan) = HlslGeometrySystemInputs.Lower(module.ToBytes());
        Assert.Equal(2, plan!.Inputs.Count);
        var ops = SpirvModule.Parse(bytes).Instructions;
        Assert.Single(ops, i => i.OpCode == OpMemberDecorate && i[1] == 25 && i[4] == (uint)BuiltIn.PrimitiveId);
        Assert.Single(ops, i => i.OpCode == OpVariable && i[2] == 29 && i[3] == StorageClass.Output);
        Assert.Single(ops, i => i.OpCode == OpTypePointer && i[2] == StorageClass.Private);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void UnusedInputOutsideEntryDoesNotChangeVertexProof(bool vertex)
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10400, 0, 2, vertexInput: vertex));
        InsertBefore(module, OpFunction, OpVariable, vertex ? 13u : 11u, 27, StorageClass.Input);
        InsertBefore(module, OpTypeVoid, OpDecorate, 27, Decoration.Location, 1);
        Assert.Equal(!vertex, HlslGeometrySystemInputs.Lower(module.ToBytes()).Plan!.Stripped);
    }

    [Theory]
    [InlineData("storage")]
    [InlineData("float")]
    [InlineData("wide-high")]
    [InlineData("wide-short")]
    [InlineData("wide-valid")]
    public void VertexArrayRequiresMatchingPointerAndIntegerLength(string scenario)
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10400, 0, 2));
        var length = module.Instructions.Single(i => i.OpCode == OpConstant && i[2] == 9);
        if (scenario == "storage")
            module.Instructions.Single(i => i.OpCode == OpVariable && i[2] == 14)[3] = StorageClass.Output;
        else if (scenario == "float")
            length[1] = 6;
        else
        {
            InsertBefore(module, OpMemoryModel, OpCapability, (uint)Capability.Int64);
            InsertBefore(module, OpConstant, OpTypeInt, 25, 64, 0);
            length[1] = 25;
            if (scenario != "wide-short")
                length.SetWords([MakeInstructionWord(OpConstant, 5), 25, 9, 3, scenario == "wide-high" ? 1u : 0u]);
        }
        if (scenario == "wide-valid")
            Assert.False(HlslGeometrySystemInputs.Lower(module.ToBytes()).Plan!.Stripped);
        else
            Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Lower(module.ToBytes()));
    }

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public void UniformInterfaceFollowsReachableMergedAccessChains(bool called, bool staleLoad)
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10400, 0, 2));
        module.Header[3] = 48;
        AddInterface(module, 4, 39);
        InsertBefore(module, OpTypeVoid, OpDecorate, 35, Decoration.ArrayStride, 16);
        InsertBefore(module, OpTypeVoid, OpDecorate, 36, Decoration.Block);
        InsertBefore(module, OpTypeVoid, OpMemberDecorate, 36, 0, Decoration.Offset, 0);
        foreach (uint id in new uint[] { 38, 39 })
        {
            InsertBefore(module, OpTypeVoid, OpDecorate, id, Decoration.DescriptorSet, 0);
            InsertBefore(module, OpTypeVoid, OpDecorate, id, Decoration.Binding, 0);
        }
        InsertBefore(module, OpFunction, OpTypeArray, 35, 7, 9);
        InsertBefore(module, OpFunction, OpTypeStruct, 36, 35);
        InsertBefore(module, OpFunction, OpTypePointer, 37, StorageClass.Uniform, 36);
        InsertBefore(module, OpFunction, OpVariable, 37, 38, StorageClass.Uniform);
        InsertBefore(module, OpFunction, OpVariable, 37, 39, StorageClass.Uniform);
        InsertBefore(module, OpFunction, OpTypePointer, 40, StorageClass.Uniform, 7);
        if (called) InsertBefore(module, OpEmitVertex, OpFunctionCall, 1, 46, 44);
        void Append(ushort op, params uint[] operands) => module.Instructions.Add(
            module.CreateInstruction(op, [MakeInstructionWord(op, (ushort)(operands.Length + 1)), .. operands]));
        Append(OpFunction, 1, 44, 0, 2);
        Append(OpLabel, 45);
        Append(OpAccessChain, 40, 41, 39, 19, 19);
        Append(OpLoad, 7, 42, 41);
        if (staleLoad) Append(OpLoad, 36, 43, 39);
        Append((ushort)Op.Return);
        Append(OpFunctionEnd);

        var structurer = new ConstantBufferStructurer();
        var structured = structurer.Rewrite(module.ToBytes(), new());
        var snapshot = structured.ToArray();
        Assert.Equal(38u, structurer.MergedUniforms![39]);
        if (staleLoad)
        {
            Assert.Contains("still referenced", Assert.Throws<InvalidOperationException>(
                () => HlslGeometrySystemInputs.Lower(structured, structurer.MergedUniforms)).Message);
            return;
        }
        var (bytes, _) = HlslGeometrySystemInputs.Lower(structured, structurer.MergedUniforms);
        Assert.Equal(snapshot, structured);
        var ops = SpirvModule.Parse(bytes).Instructions;
        var entry = Assert.Single(ops, i => i.OpCode == OpEntryPoint);
        SpirvLiteral.EntryPointName(entry.Words, out int start);
        var ids = entry.Words[start..].ToArray();
        Assert.DoesNotContain(39u, ids);
        Assert.Equal(called ? 1 : 0, ids.Count(id => id == 38));
        Assert.Single(ops, i => i.OpCode == OpAccessChain && i[3] == 38);
        structurer.ResetRunState();
        Assert.Null(structurer.MergedUniforms);
    }

    [Theory]
    [InlineData("length")]
    [InlineData("cycle")]
    [InlineData("short-array")]
    [InlineData("short-vector")]
    [InlineData("undefined")]
    public void ForwardArrayDependenciesAreCheckedBeforeEmission(string scenario)
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10400, 0, 2));
        if (scenario == "short-array") InsertBefore(module, OpFunction, OpTypeArray, 27, 7);
        else InsertBefore(module, OpFunction, OpTypeArray, 27, scenario switch
        {
            "cycle" => 28u, "short-vector" => 30u, "undefined" => 31u, _ => 7u,
        }, 29);
        InsertBefore(module, OpFunction, OpTypeStruct, 28, 27);
        InsertBefore(module, OpFunction, OpConstant, 5, 29, 8);
        if (scenario == "short-vector") InsertBefore(module, OpFunction, OpTypeVector, 30);
        if (scenario != "length")
        {
            Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Lower(module.ToBytes()));
            return;
        }
        var ops = SpirvModule.Parse(HlslGeometrySystemInputs.Lower(module.ToBytes()).Spirv).Instructions;
        int length = Assert.Single(ops, i => i.OpCode == OpConstant && i[2] == 29).Offset;
        int array = Assert.Single(ops, i => i.OpCode == OpTypeArray && i[1] == 27).Offset;
        int block = Assert.Single(ops, i => i.OpCode == OpTypeStruct && i[1] == 28).Offset;
        Assert.True(length < array && array < block);
    }

    [Fact]
    public void MixedSignedSystemInputsKeepDistinctPointerTypes()
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10400, 0, 4, primitiveId: true));
        InsertBefore(module, OpVariable, OpTypeInt, 25, 32, 1);
        InsertBefore(module, OpVariable, OpTypePointer, 28, StorageClass.Input, 25);
        module.Instructions.Single(i => i.OpCode == OpVariable && i[2] == 27)[1] = 28;
        module.Instructions.Single(i => i.OpCode == OpLoad && i[3] == 27)[1] = 25;
        var (bytes, plan) = HlslGeometrySystemInputs.Lower(module.ToBytes());
        var ops = SpirvModule.Parse(bytes).Instructions;
        foreach (var (id, type) in new[] { (12u, 5u), (27u, 25u) })
        {
            var variable = Assert.Single(ops, i => i.OpCode == OpVariable && i[2] == id);
            var pointer = Assert.Single(ops, i => i.OpCode == OpTypePointer && i[1] == variable[1]);
            Assert.Equal(StorageClass.Private, pointer[2]);
            Assert.Equal(type, pointer[3]);
            Assert.True(pointer.Offset < variable.Offset);
        }
        string source = HlslGeometrySystemInputs.Restore("static int vrcr_gs_primitive_27;\n" + Source, plan!);
        Assert.Contains("vrcr_gs_primitive_27 = asint(_ruri_geometry_primitive_id);", source);
        Assert.Contains("vrcr_gs_invocation_12 = vrcr_gs_invocation_12_param;", source);
    }

    [Theory]
    [InlineData("case32")]
    [InlineData("case64")]
    [InlineData("selector")]
    [InlineData("bound")]
    public void UnsignedWideningDistinguishesSwitchOperandsAndInvalidIds(string scenario)
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10300, 0, 2));
        InsertBefore(module, OpMemoryModel, OpCapability, (uint)Capability.Int64);
        InsertBefore(module, OpFunction, OpTypeInt, 25, 64, 0);
        uint wide = scenario == "bound" ? (uint)module.IdBound : 27u;
        InsertBefore(module, (ushort)Op.ConvertUToF, (ushort)Op.UConvert, 25, wide, 21);
        module.Instructions.Single(i => i.OpCode == (ushort)Op.ConvertUToF)[3] = wide;
        if (scenario == "bound")
            InsertBefore(module, OpEmitVertex, OpIAdd, 25, 28, wide, wide);
        else
        {
            InsertBefore(module, OpEmitVertex, (ushort)Op.SelectionMerge, 28, 0);
            if (scenario == "case32")
                InsertBefore(module, OpEmitVertex, OpSwitch, 21, 28, wide, 28);
            else
            {
                InsertBefore(module, OpFunction, OpConstant, 25, 29, 0, 0);
                InsertBefore(module, OpEmitVertex, OpSwitch, scenario == "selector" ? wide : 29u, 28, wide, wide, 28);
            }
            InsertBefore(module, OpEmitVertex, OpLabel, 28);
        }
        var input = module.ToBytes();
        var result = LegacyDx11UnsignedFloatLowering.ApplyForEmission(input);
        if (scenario is "selector" or "bound") Assert.Same(input, result);
        else
        {
            var ops = SpirvModule.Parse(result).Instructions;
            Assert.DoesNotContain(ops, i => i.OpCode == (ushort)Op.UConvert);
            Assert.Equal(21u, Assert.Single(ops, i => i.OpCode == (ushort)Op.ConvertUToF)[3]);
            Assert.Equal(module.Instructions.Single(i => i.OpCode == OpSwitch).Words.ToArray(),
                Assert.Single(ops, i => i.OpCode == OpSwitch).Words.ToArray());
            ValidateIfAvailable(result, "vulkan1.1");
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void OnlyExclusiveUnsignedFloatWideningIsRemoved(bool wideMath)
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10400, 0, 2));
        InsertBefore(module, OpMemoryModel, OpCapability, (uint)Capability.Int64);
        InsertBefore(module, OpFunction, OpTypeInt, 25, 64, 0);
        var convert = module.Instructions.Single(i => i.OpCode == (ushort)Op.ConvertUToF);
        InsertBefore(module, (ushort)Op.ConvertUToF, (ushort)Op.UConvert, 25, 27, 21);
        convert[3] = 27;
        if (wideMath) InsertBefore(module, OpEmitVertex, OpIAdd, 25, 28, 27, 27);
        var bytes = module.ToBytes();
        var snapshot = bytes.ToArray();
        var lowered = LegacyDx11UnsignedFloatLowering.Apply(bytes);
        Assert.Equal(snapshot, bytes);
        if (wideMath) Assert.Equal(snapshot, lowered);
        var ops = SpirvModule.Parse(lowered).Instructions;
        Assert.Equal(wideMath ? 27u : 21u, Assert.Single(ops, i => i.OpCode == (ushort)Op.ConvertUToF)[3]);
        Assert.Equal(wideMath, ops.Any(i => i.OpCode == (ushort)Op.UConvert));
    }

    [Fact]
    public void EmptyGeometryWithNeitherSystemValueStillRestoresThePrimitive()
    {
        byte[] input = BuildGeometrySpirv(0x10400, 0, null, false, vertexInput: false);
        using var decompiler = new ShaderDecompiler();
        var result = decompiler.Decompile(input, new DecompileOptions { KeepIntermediates = true });
        Assert.True(result.Success, result.ErrorMessage);
        Assert.Contains("float4 _ruri_geometry_unused : TEXCOORD0;", result.SourceCode);
        Assert.DoesNotContain("SV_GSInstanceID", result.SourceCode);
        Assert.DoesNotContain("SV_PrimitiveID", result.SourceCode);
        Assert.Equal(input, result.FinalSpirv);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void MissingVertexInputRecoversPrimitiveWithoutChangingSnapshot(bool primitiveId)
    {
        var input = BuildGeometrySpirv(0x10300, 1, 2, vertexInput: false, primitiveId: primitiveId);
        var original = input.ToArray();
        using var decompiler = new ShaderDecompiler();
        var result = decompiler.Decompile(input, new DecompileOptions { KeepIntermediates = true });
        Assert.True(result.Success, result.ErrorMessage);
        Assert.Contains("float4 _ruri_geometry_unused : TEXCOORD0;", result.SourceCode);
        Assert.Contains("triangle SPIRV_Cross_Input stage_input[3]", result.SourceCode);
        Assert.Equal(original, result.FinalSpirv);
        Assert.Equal(original, input);
        AssertTemporaryLayout(input);
    }

    [Theory]
    [InlineData(ExecutionMode.InputPoints, "point", 1)]
    [InlineData(ExecutionMode.InputLines, "line", 2)]
    [InlineData(ExecutionMode.Triangles, "triangle", 3)]
    [InlineData(ExecutionMode.InputLinesAdjacency, "lineadj", 4)]
    [InlineData(ExecutionMode.InputTrianglesAdjacency, "triangleadj", 6)]
    public void StrippedVertexInputPreservesTopology(ExecutionMode mode, string primitive, int count)
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10400, 0, null, false, vertexInput: false, primitiveId: true));
        module.Instructions.Single(i => i.OpCode == OpExecutionMode && i[2] == (uint)ExecutionMode.Triangles)[2] = (uint)mode;
        using var decompiler = new ShaderDecompiler();
        var result = decompiler.Decompile(module.ToBytes());
        Assert.True(result.Success, result.ErrorMessage);
        Assert.Contains($"{primitive} SPIRV_Cross_Input stage_input[{count}]", result.SourceCode);
        Assert.Contains("float4 _ruri_geometry_unused : TEXCOORD0;", result.SourceCode);
        Assert.DoesNotContain("SV_GSInstanceID", result.SourceCode);
    }

    [Theory]
    [InlineData("missing")]
    [InlineData("duplicate")]
    [InlineData("conflict")]
    [InlineData("unknown")]
    public void InvalidStrippedInputProofIsRejected(string problem)
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10400, 0, 2, vertexInput: false));
        if (problem == "missing")
            module.Instructions.RemoveAll(i => i.OpCode == OpExecutionMode && i[2] == (uint)ExecutionMode.Triangles);
        else if (problem == "unknown")
        {
            InsertBefore(module, OpFunction, OpVariable, 11, 27, StorageClass.Input);
            InsertBefore(module, OpEmitVertex, OpLoad, 5, 28, 27);
        }
        else
            InsertBefore(module, OpDecorate, OpExecutionMode, 4,
                (uint)(problem == "duplicate" ? ExecutionMode.Triangles : ExecutionMode.InputLines));
        Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Lower(module.ToBytes()));
    }

    [Fact]
    public void StrippedDxbcRequiresUnusedSignatureAndRestoresItsType()
    {
        var plan = Invocation with { Stripped = true };
        string source = Source.Replace("float4 v : TEXCOORD0;", "");
        byte[] dxbc = InstancedGeometryDxbc.ToArray();
        Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Restore(source, plan, dxbc));
        int record = dxbc.AsSpan().IndexOf("ISGN"u8) + 16;
        dxbc[record + 21] = 0;
        Assert.Contains("float4 _ruri_geometry_unused : TEXCOORD0;", HlslGeometrySystemInputs.Restore(source, plan, dxbc));
        dxbc[record + 12] = 1;
        dxbc[record + 20] = 6;
        Assert.Contains("uint2 _ruri_geometry_unused : TEXCOORD1;", HlslGeometrySystemInputs.Restore(source, plan, dxbc));
        Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Restore(Source, plan, dxbc));
    }

    [Fact]
    public void MissingInputPlanCannotHideVertexReadsOrMalformedDeclarations()
    {
        var plan = Invocation with { Stripped = true };
        string source = Source.Replace("struct SPIRV_Cross_Input { float4 v : TEXCOORD0; };", "");
        Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Restore(
            source.Replace(" stream)", " stream) { float4 p = stage_input[0].v; } void other()"), plan));
        Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Restore(
            "struct SPIRV_Cross_Input;\n" + source, plan));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void MainDefinitionMustReceiveThePrimitiveEvenWithMatchingPrototype(bool stripped)
    {
        string source = Source.Replace("triangle SPIRV_Cross_Input stage_input[3], ", "");
        if (stripped) source = source.Replace("float4 v : TEXCOORD0;", "");
        string prototype = "void main(triangle SPIRV_Cross_Input stage_input[3]);\n";
        foreach (var text in new[] { source, prototype + source })
            Assert.Contains("SPIRV_Cross_Input", Assert.Throws<InvalidOperationException>(
                () => HlslGeometrySystemInputs.Restore(text, Invocation with { Stripped = stripped })).Message);
    }

    [Theory]
    [InlineData("triangle", 3, "", "stage_input, stream", true)]
    [InlineData("", 3, "", "stage_input, stream", true)]
    [InlineData("line", 3, "", "stage_input, stream", false)]
    [InlineData("triangle", 2, "", "stage_input, stream", false)]
    [InlineData("triangle", 3, "float4 v = vertices[0].v;", "stage_input, stream", false)]
    [InlineData("triangle", 3, "float4 v = (vertices[0]).v;", "stage_input, stream", false)]
    [InlineData("triangle", 3, "", "other, stream", false)]
    [InlineData("triangle", 3, "", "stage_input", false)]
    public void StrippedHelperMustAcceptOnlyForwardedUnreadVertices(string mode, int count, string read, string args, bool valid)
    {
        string helper = $"void geom_main({mode} SPIRV_Cross_Input vertices[{count}], inout TriangleStream<SPIRV_Cross_Output> sink) {{ {read} }}\n";
        string source = Source.Replace("struct SPIRV_Cross_Input { float4 v : TEXCOORD0; };", "")
            .Replace("[maxvertexcount", helper + "[maxvertexcount")
            .Replace(" stream)", $" stream) {{ geom_main({args}); }} void other()");
        string Restore() => HlslGeometrySystemInputs.Restore(source, Invocation with { Stripped = true });
        if (!valid) Assert.Throws<InvalidOperationException>(Restore);
        else
        {
            var text = Restore();
            Assert.Contains(helper, text);
            Assert.Contains("geom_main(stage_input, stream);", text);
            Assert.StartsWith("struct SPIRV_Cross_Input", text);
        }
    }

    private static byte[] Signature(params DxbcSignatureElement[] fields)
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        writer.Write("DXBC"u8);
        writer.Write(new byte[16]);
        writer.Write(1);
        writer.Write(0);
        writer.Write(1);
        writer.Write(36);
        writer.Write("ISG1"u8);
        writer.Write(0);
        writer.Write(fields.Length);
        writer.Write(8);
        int name = 8 + fields.Length * 32;
        foreach (var field in fields)
        {
            writer.Write(field.Stream);
            writer.Write(name);
            writer.Write(field.SemanticIndex);
            writer.Write(field.SystemValue);
            writer.Write(field.ComponentType);
            writer.Write(field.Register);
            writer.Write(field.Mask);
            writer.Write(field.UsedMask);
            writer.Write((ushort)0);
            writer.Write(field.MinPrecision);
            name += field.SemanticName.Length + 1;
        }
        foreach (var field in fields) writer.Write(System.Text.Encoding.ASCII.GetBytes(field.SemanticName + "\0"));
        stream.Position = 24;
        writer.Write((int)stream.Length);
        stream.Position = 40;
        writer.Write((int)stream.Length - 44);
        return stream.ToArray();
    }

    [Fact]
    public void StrippedSignatureChecksPrimitiveAndPositionMetadata()
    {
        var primitive = new DxbcSignatureElement("SV_PrimitiveID", 0, 7, 1, uint.MaxValue, 1, 1);
        var position = new DxbcSignatureElement("SV_Position", 0, 1, 3, 0, 15, 0);
        var plan = new HlslGeometrySystemInputs.Plan([new(BuiltIn.PrimitiveId, 27, "uint")], 1, new("triangle", 3), true);
        string source = Source.Replace("float4 v : TEXCOORD0;", "").Replace("vrcr_gs_invocation_12", "vrcr_gs_primitive_27");
        string Restore(params DxbcSignatureElement[] fields) => HlslGeometrySystemInputs.Restore(source, plan, Signature(fields));
        Assert.Contains("float4 _ruri_geometry_unused : SV_Position;", Restore(position, primitive));
        Assert.Throws<InvalidOperationException>(() => Restore(primitive, primitive));
        Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Restore(
            Source.Replace("float4 v : TEXCOORD0;", ""), Invocation with { Stripped = true }, Signature(primitive)));
        foreach (var bad in new[] {
            primitive with { Mask = 2 }, primitive with { ComponentType = 3 }, primitive with { Register = 1 },
            primitive with { SemanticIndex = 1 }, primitive with { Stream = 1 }, primitive with { UsedMask = 2 },
            primitive with { MinPrecision = 1 }, primitive with { SemanticName = "TEXCOORD" },
            position with { SemanticIndex = 1 }, position with { SemanticName = "TEXCOORD" },
            position with { ComponentType = 1 }, position with { Mask = 7 }, position with { SystemValue = 0 },
        }) Assert.Throws<InvalidOperationException>(() => Restore(bad));
    }

    [Fact]
    public void NoInputSignatureUsesFallbackEvenWithOtherChunks()
    {
        var dxbc = Signature(new DxbcSignatureElement("TEXCOORD", 0, 0, 1, 4, 1, 1));
        "OSG1"u8.CopyTo(dxbc.AsSpan(36));
        var text = HlslGeometrySystemInputs.Restore(Source.Replace("float4 v : TEXCOORD0;", ""),
            Invocation with { Stripped = true }, dxbc);
        Assert.Contains("float4 _ruri_geometry_unused : TEXCOORD0;", text);
        Assert.DoesNotContain("TEXCOORD16", text);
    }

    [Fact]
    public void PackedFieldsReserveOnlyGeneratedNames()
    {
        var first = new DxbcSignatureElement("TEXCOORD", 0, 0, 3, 0, 3, 0);
        var second = new DxbcSignatureElement("COLOR", 0, 0, 2, 0, 12, 0);
        string source = Source.Replace("float4 v : TEXCOORD0;", "");
        string Restore(string name, params DxbcSignatureElement[] fields) => HlslGeometrySystemInputs.Restore(
            $"static int {name};\n" + source, Invocation with { Stripped = true }, Signature(fields));
        var text = Restore("_ruri_geometry_unusedColor", first, second);
        Assert.Contains("float2 _ruri_geometry_unused : TEXCOORD0;", text);
        Assert.Contains("int2 _ruri_geometry_unused_2 : TEXCOORD2;", text);
        Assert.Contains("float4 _ruri_geometry_unused : TEXCOORD0;", Restore("_ruri_geometry_unused_2"));
        Assert.Throws<InvalidOperationException>(() => Restore("_ruri_geometry_unused", first, second));
        Assert.Throws<InvalidOperationException>(() => Restore("_ruri_geometry_unused_2", first, second));
        Assert.Throws<InvalidOperationException>(() => Restore("other", first, second with { Mask = 6 }));
        Assert.Throws<InvalidOperationException>(() => Restore("other", first with { Mask = 5 }));
        Assert.Throws<InvalidOperationException>(() => Restore("other", first with { Register = 32 }));
    }

    [Fact]
    public void ForwardBufferArrayMovesOnlyInEmissionCopy()
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10400, 0, 2));
        InsertBefore(module, OpTypeFloat, OpTypeStruct, 27, 10);
        var bytes = module.ToBytes();
        var original = bytes.ToArray();
        var (lowered, _) = HlslGeometrySystemInputs.Lower(bytes);
        Assert.Equal(original, bytes);
        var ops = SpirvModule.Parse(lowered).Instructions;
        int array = ops.FindIndex(i => i.OpCode == OpTypeArray && i[1] == 10);
        int block = ops.FindIndex(i => i.OpCode == OpTypeStruct && i[1] == 27);
        Assert.True(array >= 0 && block >= 0 && array < block);
        Assert.True(Assert.Single(ops, i => i.OpCode == OpConstant && i[2] == 9).Offset < ops[array].Offset);
    }

    [Fact]
    public void PrimitiveIdAlongsideVertexArrayStillAllowsLowering()
    {
        AssertTemporaryLayout(BuildGeometrySpirv(0x10300, 1, 2, primitiveId: true));
    }

    [Theory]
    [InlineData(0x10300u, false, 0u, true)]
    [InlineData(0x10400u, false, 1u, false)]
    [InlineData(0x10600u, true, 0u, true)]
    [InlineData(0x10300u, true, 1u, false)]
    public void PrimitiveIdIsStandaloneAndPreservesOutputs(uint version, bool invocation, uint signed, bool output)
    {
        var bytes = BuildGeometrySpirv(version, signed, invocation ? 4u : 1u, invocation,
            primitiveId: true, primitiveOutput: output);
        var original = bytes.ToArray();
        AssertTemporaryLayout(bytes);
        using var decompiler = new ShaderDecompiler();
        var result = decompiler.Decompile(bytes, new DecompileOptions { KeepIntermediates = true });
        Assert.True(result.Success, result.ErrorMessage);
        Assert.Equal(original, result.FinalSpirv);
        Assert.Equal(original, bytes);
        var source = result.SourceCode!;
        Assert.Contains("uint _ruri_geometry_primitive_id : SV_PrimitiveID", source);
        Assert.Contains(signed == 0 ? "vrcr_gs_primitive_27 = _ruri_geometry_primitive_id;"
            : "vrcr_gs_primitive_27 = asint(_ruri_geometry_primitive_id);", source);
        Assert.DoesNotContain("stage_input.gl_PrimitiveIDIn", source);
        Assert.Equal(output ? 2 : 1, Regex.Matches(source, ": SV_PrimitiveID").Count);
        Assert.Equal(invocation, source.Contains("SV_GSInstanceID"));
        Assert.DoesNotContain("[instance(1)]", source);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PrimitiveIdRejectsNonLoadUses(bool invocation)
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10400, 0, 1, invocation, primitiveId: true));
        InsertBefore(module, OpEmitVertex, OpStore, 27, 19);
        Assert.Contains("non-load SSA use", Assert.Throws<InvalidOperationException>(
            () => HlslGeometrySystemInputs.Lower(module.ToBytes())).Message);
    }

    private static void InsertBefore(SpirvModule module, ushort before, ushort op, params uint[] operands)
    {
        var instruction = module.CreateInstruction(op, [MakeInstructionWord(op, (ushort)(operands.Length + 1)), .. operands]);
        module.Instructions.Insert(module.Instructions.FindIndex(i => i.OpCode == before), instruction);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ReplacingLastDebugNameRespectsAllPreambleSections(bool withSource)
    {
        // LocalSizeId is a compute execution mode. Keep this module valid on its own.
        var module = SpirvModule.Parse(SpirvLiteral.WordsToBytes([
            SpirvModule.MagicNumber, 0x10600, 0, 10, 0,
            MakeInstructionWord(OpCapability, 2), (uint)Capability.Shader,
            MakeInstructionWord(OpExtInstImport, 6), 3, 0x4c534c47, 0x6474732e, 0x3035342e, 0,
            MakeInstructionWord(OpMemoryModel, 3), (uint)AddressingModel.Logical, (uint)MemoryModel.Glsl450,
            MakeInstructionWord(OpEntryPoint, 5), 5, 4, 0x6E69616D, 0, // GLCompute main
            MakeInstructionWord(OpExecutionModeId, 6), 4, (uint)ExecutionMode.LocalSizeId, 9, 9, 9,
            MakeInstructionWord(OpName, 3), 4, 0x00646c6f,
            MakeInstructionWord(OpModuleProcessed, 2), 0,
            MakeInstructionWord(OpTypeVoid, 2), 1,
            MakeInstructionWord((ushort)Op.TypeFunction, 3), 2, 1,
            MakeInstructionWord(OpTypeInt, 4), 5, 32, 0,
            MakeInstructionWord(OpConstant, 4), 5, 9, 1,
            MakeInstructionWord(OpFunction, 5), 1, 4, 0, 2,
            MakeInstructionWord(OpLabel, 2), 8,
            MakeInstructionWord((ushort)Op.Return, 1),
            MakeInstructionWord(OpFunctionEnd, 1),
        ]));
        InsertBefore(module, OpExtInstImport, OpExtension, SpirvLiteral.BytesToWords("SPV_KHR_storage_buffer_storage_class\0\0\0\0"u8));
        if (withSource)
        {
            InsertBefore(module, OpName, OpString, 6, 0x0063732e);
            InsertBefore(module, OpName, OpSource, 2, 450, 6, 0x61);
            InsertBefore(module, OpName, OpSourceContinued, 0x62);
            InsertBefore(module, (ushort)Op.Return, OpLine, 6, 1, 1);
        }
        var bytes = module.ToBytes();
        Assert.Same(bytes, DebugNameInjector.Inject(bytes, [], []));
        var ops = SpirvModule.Parse(DebugNameInjector.Inject(bytes, [new(4, "replacement")], [])).Instructions;
        var name = Assert.Single(ops, i => i.OpCode == OpName);
        Assert.Equal("replacement", SpirvLiteral.ReadString(name.Words, 2));
        Assert.Equal(withSource ? OpSourceContinued : OpExecutionModeId, ops[ops.IndexOf(name) - 1].OpCode);
        Assert.Equal(OpModuleProcessed, ops[ops.IndexOf(name) + 1].OpCode);
        if (withSource) Assert.Equal(OpLine, ops[ops.FindIndex(i => i.OpCode == (ushort)Op.Return) - 1].OpCode);
    }

    [Fact]
    public void DecorationRemovalPreservesUnrelatedGroupsAndBlockNops()
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10400, 0, 1));
        InsertBefore(module, OpTypeVoid, OpDecorate, 12, 14);
        InsertBefore(module, OpTypeVoid, OpDecorate, 12, Decoration.NonWritable);
        InsertBefore(module, OpTypeVoid, OpDecorationGroup, 27);
        InsertBefore(module, OpTypeVoid, OpGroupDecorate, 27, 14);
        InsertBefore(module, OpTypeVoid, OpNop);
        InsertBefore(module, OpEmitVertex, OpNop);
        AssertTemporaryLayout(module.ToBytes());
        var (bytes, _) = HlslGeometrySystemInputs.Lower(module.ToBytes());
        var ops = SpirvModule.Parse(bytes).Instructions;
        Assert.Single(ops, i => i.OpCode == OpNop);
        Assert.Single(ops, i => i.OpCode == OpGroupDecorate && i[2] == 14);
    }

    [Theory]
    [InlineData("group", "decoration group")]
    [InlineData("group-member", "decoration group")]
    [InlineData("indirect", "decoration group")]
    [InlineData("duplicate", "result ID")]
    [InlineData("bound", "result ID")]
    [InlineData("flat", "Unsupported decoration")]
    [InlineData("nonwritable", "Unsupported decoration")]
    [InlineData("overlong", "Malformed geometry OpDecorate")]
    [InlineData("member-target", "member or string decoration")]
    [InlineData("member-string", "member or string decoration")]
    [InlineData("string", "member or string decoration")]
    [InlineData("decorate-id", "non-load SSA use")]
    [InlineData("name", "collides")]
    public void RejectsInvalidTargets(string problem, string diagnostic)
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10600, 0, 1));
        var builtin = module.Instructions.First(i => i.OpCode == OpDecorate && i[1] == 12);
        switch (problem)
        {
            case "group":
            case "group-member":
            case "indirect":
                if (problem == "indirect") builtin[1] = 27;
                InsertBefore(module, OpTypeVoid, OpDecorationGroup, 27);
                if (problem == "group-member") InsertBefore(module, OpTypeVoid, OpGroupMemberDecorate, 27, 12, 0);
                else InsertBefore(module, OpTypeVoid, OpGroupDecorate, 27, 12);
                break;
            case "duplicate": InsertBefore(module, OpFunction, OpVariable, 11, 12, StorageClass.Input); break;
            case "bound": module.Header[3] = 26; break;
            case "flat": InsertBefore(module, OpTypeVoid, OpDecorate, 12, 14, 1); break;
            case "nonwritable": InsertBefore(module, OpTypeVoid, OpDecorate, 12, Decoration.NonWritable, 1); break;
            case "overlong": builtin.SetWords([MakeInstructionWord(OpDecorate, 5), .. builtin.Words[1..], 0]); break;
            case "member-target": InsertBefore(module, OpTypeVoid, OpMemberDecorate, 12, 0, Decoration.Offset, 0); break;
            case "member-string": InsertBefore(module, OpTypeVoid, 5633, 12, 0, 5635, 0x41); break;
            case "string": InsertBefore(module, OpTypeVoid, 5632, 12, 5635, 0x41); break;
            case "decorate-id": InsertBefore(module, OpTypeVoid, (ushort)Op.DecorateId, 12, 46, 9); break;
            case "name": module.InsertDebugName(14, "vrcr-gs__invocation-12_param"); break;
        }
        var error = Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Lower(module.ToBytes()));
        Assert.Contains(diagnostic, error.Message);
    }

    [Theory]
    [InlineData(0u)]
    [InlineData(0xffffffffu)]
    public void InvalidHeaderBoundFailsBeforeAllocatingAnalysisTables(uint bound)
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10600, 0, 2));
        module.Header[3] = bound;
        var error = Assert.Throws<ArgumentException>(() => HlslGeometrySystemInputs.Lower(module.ToBytes()));
        Assert.Contains("ID bound", error.Message);
        Assert.Throws<ArgumentException>(() => module.AllocateId());
        Assert.Equal(bound, module.Header[3]);
    }

    [Fact]
    public void LastAvailableIdCanOnlyBeAllocatedOnce()
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10600, 0, 2));
        module.Header[3] = SpirvModule.MaxIdBound - 1;
        Assert.Equal(SpirvModule.MaxIdBound - 1, module.AllocateId());
        Assert.Throws<InvalidOperationException>(() => module.AllocateId());
        Assert.Equal(SpirvModule.MaxIdBound, module.Header[3]);
        var error = Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Lower(module.ToBytes()));
        Assert.Contains("ID bound exhausted", error.Message);
    }

    [Theory]
    [InlineData(0u, "range")]
    [InlineData(33u, "range")]
    [InlineData(2u, "duplicate")]
    [InlineData(2u, "short")]
    [InlineData(2u, "long")]
    [InlineData(2u, "id")]
    public void RejectsInvalidInvocations(uint count, string problem)
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10300, 0, count));
        var mode = module.Instructions.First(i => i.OpCode == OpExecutionMode);
        switch (problem)
        {
            case "duplicate": InsertBefore(module, OpDecorate, OpExecutionMode, 4, 0, count); break;
            case "short": mode.SetWords([MakeInstructionWord(OpExecutionMode, 3), 4, 0]); break;
            case "long": mode.SetWords([MakeInstructionWord(OpExecutionMode, 5), 4, 0, count, 0]); break;
            case "id": mode.SetWords([MakeInstructionWord(OpExecutionModeId, 4), 4, 0, 9]); break;
        }
        var error = Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Lower(module.ToBytes()));
        Assert.Contains("Invocations execution mode", error.Message);
    }

    [Theory]
    [InlineData(OpCopyObject)]
    [InlineData(OpAccessChain)]
    [InlineData(OpBitcast)]
    [InlineData(OpFunctionCall)]
    public void RejectsNonLoadConsumers(ushort opcode)
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10300, 0, 1));
        if (opcode == OpFunctionCall) InsertBefore(module, OpEmitVertex, opcode, 1, 27, 4, 12);
        else InsertBefore(module, OpEmitVertex, opcode, 11, 27, 12);
        var error = Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Lower(module.ToBytes()));
        Assert.Contains("non-load SSA use", error.Message);
    }

    [Theory]
    [InlineData(3u, 4u)]
    [InlineData(32u, 32u)]
    public void LiteralControlsAlignmentAndSwitchCasesDoNotConsumePointer(uint id, uint alignment)
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10300, 0, 1, invocationId: id));
        var load = module.Instructions.First(i => i.OpCode == OpLoad);
        load.SetWords([MakeInstructionWord(OpLoad, 6), 5, 21, id, 3, alignment]);
        InsertBefore(module, OpEmitVertex, 247, 27, 0); // OpSelectionMerge
        InsertBefore(module, OpEmitVertex, OpSwitch, 21, 27, id, 27);
        InsertBefore(module, OpEmitVertex, OpLabel, 27);
        AssertTemporaryLayout(module.ToBytes());
    }

    [Fact]
    public void ArrayLengthMemberThreeDoesNotConsumePointerThree()
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10300, 0, 1, invocationId: 3));
        InsertBefore(module, OpTypeVoid, OpDecorate, 25, Decoration.ArrayStride, 4);
        InsertBefore(module, OpTypeVoid, OpDecorate, 27, Decoration.Block);
        for (uint n = 0; n < 4; n++)
            InsertBefore(module, OpTypeVoid, OpMemberDecorate, 27, n, Decoration.Offset, 4 * n);
        InsertBefore(module, OpTypeVoid, OpDecorate, 29, Decoration.DescriptorSet, 0);
        InsertBefore(module, OpTypeVoid, OpDecorate, 29, Decoration.Binding, 0);
        InsertBefore(module, OpFunction, OpTypeRuntimeArray, 25, 5);
        InsertBefore(module, OpFunction, OpTypeStruct, 27, 5, 5, 5, 25);
        InsertBefore(module, OpFunction, OpTypePointer, 28, StorageClass.StorageBuffer, 27);
        InsertBefore(module, OpFunction, OpVariable, 28, 29, StorageClass.StorageBuffer);
        InsertBefore(module, OpEmitVertex, (ushort)Op.ArrayLength, 5, 30, 29, 3);
        AssertTemporaryLayout(module.ToBytes());
    }

    [Fact]
    public void MemberStringIndexAndSpecConstantOpcodeAreLiterals()
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10300, 0, 1, invocationId: 3));
        InsertBefore(module, OpFunction, OpTypeStruct, 25, 5, 5, 5, 5);
        InsertBefore(module, OpTypeVoid, 5633, 25, 3, 5635, 0x41);
        AssertTemporaryLayout(module.ToBytes());

        module = SpirvModule.Parse(BuildGeometrySpirv(0x10300, 0, 1, invocationId: OpIAdd));
        InsertBefore(module, OpFunction, (ushort)Op.SpecConstantOp, 5, 27, OpIAdd, 19, 9);
        AssertTemporaryLayout(module.ToBytes());
    }

    // Exercise the three image mask positions, and both memory access lists.
    // The adjacent ID must remain visible even when the mask matches the ID too.
    [Theory]
    [InlineData((ushort)Op.ImageWrite, 64u, new uint[] { 14, 19, 24, 64, 19 })]
    [InlineData(OpImageRead, 64u, new uint[] { 7, 27, 14, 19, 64, 19 })]
    [InlineData(OpImageGather, 32u, new uint[] { 7, 27, 14, 19, 20, 32, 19 })]
    [InlineData(OpCopyMemory, 32u, new uint[] { 16, 18, 2, 32, 48, 19 })]
    [InlineData(OpCopyMemorySized, 32u, new uint[] { 16, 18, 9, 2, 32, 48, 19 })]
    public void LiteralMaskOrAlignmentDoesNotHideAdjacentId(ushort opcode, uint id, uint[] operands)
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10400, 0, 1, invocationId: id));
        InsertBefore(module, OpEmitVertex, opcode, operands);
        AssertTemporaryLayout(module.ToBytes());
        var instruction = Assert.Single(module.Instructions, i => i.OpCode == opcode);
        instruction[instruction.WordCount - 1] = id;
        var error = Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Lower(module.ToBytes()));
        Assert.Contains("non-load SSA use", error.Message);
    }

    [Theory]
    [InlineData(OpCopyMemory, new uint[] { 12, 18 })]
    [InlineData(OpCopyMemory, new uint[] { 16, 12 })]
    [InlineData(OpCopyMemory, new uint[] { 16, 18, 40, 12, 2, 4 })]
    [InlineData(OpCopyMemorySized, new uint[] { 16, 18, 12 })]
    [InlineData(OpCopyMemorySized, new uint[] { 16, 18, 9, 2, 4, 48, 12 })]
    public void RejectsInvocationInCopyMemoryIdSlots(ushort opcode, uint[] operands)
    {
        var module = SpirvModule.Parse(BuildGeometrySpirv(0x10400, 0, 1));
        InsertBefore(module, OpEmitVertex, opcode, operands);
        var error = Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Lower(module.ToBytes()));
        Assert.Contains("non-load SSA use", error.Message);
    }

    private static readonly HlslGeometrySystemInputs.Plan Invocation =
        new([new(BuiltIn.InvocationId, 12, "uint")], 4, new("triangle", 3));

    private const string Source = """
        static uint vrcr_gs_invocation_12 = 0u;
        struct SPIRV_Cross_Input { float4 v : TEXCOORD0; };
        struct SPIRV_Cross_Output { float4 p : SV_Position; };
        [maxvertexcount(3)]
        void main(triangle SPIRV_Cross_Input stage_input[3], inout TriangleStream<SPIRV_Cross_Output> stream)
        {
        }
        """;

    [Theory]
    [InlineData("[instance(8)]\n\n")]
    [InlineData("[instance(8)]\n// intervening comment\n")]
    [InlineData("[instance(8)] /* intervening\n comment */ ")]
    [InlineData("[instance(8)]\r\n  #line 42 \"geometry.hlsl\"\r\n")]
    [InlineData("[instance(4)]\n[instance(4)]\n")]
    public void RejectsConflictingOrDuplicateInstanceAttributes(string attributes)
    {
        var source = Source.Replace("[maxvertexcount", attributes + "[maxvertexcount");
        var error = Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Restore(source, Invocation));
        Assert.Contains("instance(", error.Message);
    }

    [Fact]
    public void MatchingInstanceAcrossCommentsIsPreservedExactlyOnce()
    {
        string source = Source.Replace("[maxvertexcount", "[instance(4)]\n/* void main(void) {} */\n\n[maxvertexcount")
            .Replace(" stream)", " stream /* : SV_GSInstanceID */)").ReplaceLineEndings("\r\n");
        string restored = HlslGeometrySystemInputs.Restore(source, Invocation);
        Assert.Single(Regex.Matches(restored, @"\[instance\("));
        Assert.Contains("[instance(4)]\r\n/* void main(void) {} */\r\n\r\n[maxvertexcount", restored);
        Assert.Contains("vrcr_gs_invocation_12 = vrcr_gs_invocation_12_param;", restored);
    }

    [Theory]
    [InlineData(", uint id : SV_GSInstanceID", "SV_GSInstanceID")]
    [InlineData(", uint id : sv_gsinstanceid0", "SV_GSInstanceID")]
    [InlineData(", uint vrcr_gs_invocation_12_param", "collision")]
    [InlineData(", uint vrcr_gs_invocation_12", "collision")]
    public void RejectsExistingInvocationParameters(string parameter, string diagnostic)
    {
        string source = Source.Replace(" stream)", " stream" + parameter + ")");
        var error = Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Restore(source, Invocation));
        Assert.Contains(diagnostic, error.Message);
    }

    [Fact]
    public void RejectsUndefinedInputStructAndVoidEntry()
    {
        string missing = Source.Replace("struct SPIRV_Cross_Input { float4 v : TEXCOORD0; };", "");
        var error = Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Restore(missing, Invocation));
        Assert.Contains("SPIRV_Cross_Input", error.Message);
        string empty = Regex.Replace(Source, @"void main\([^)]+\)", "void main(void)");
        var emptyError = Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Restore(empty, Invocation));
        Assert.Contains("input parameters", emptyError.Message);
    }

    [Theory]
    [InlineData("struct SPIRV_Cross_Input { /* no members */ };")]
    [InlineData("void helper() { struct SPIRV_Cross_Input { float4 v : TEXCOORD0; }; }")]
    [InlineData("#define IGNORE struct SPIRV_Cross_Input { float4 v : TEXCOORD0; };")]
    public void RejectsEmptyOrNonGlobalVertexDefinitions(string definition)
    {
        string source = Source.Replace("struct SPIRV_Cross_Input { float4 v : TEXCOORD0; };", definition);
        var error = Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Restore(source, Invocation));
        Assert.Contains("SPIRV_Cross_Input", error.Message);
    }

    [Fact]
    public void ChecksVertexTypeReferencedOnlyByGeometryHelper()
    {
        string source = Source.Replace("struct SPIRV_Cross_Input { float4 v : TEXCOORD0; };",
            "void geom_main(SPIRV_Cross_Input vertices[3]) {}")
            .Replace("triangle SPIRV_Cross_Input stage_input[3]", "triangle float4 v[3] : TEXCOORD0");
        var error = Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Restore(source, Invocation));
        Assert.Contains("SPIRV_Cross_Input", error.Message);
    }

    [Theory]
    [InlineData(" /* end */,")]
    [InlineData(", , uint other")]
    public void RejectsEmptyParameterSlots(string suffix)
    {
        string source = Source.Replace(" stream)", " stream" + suffix + ")");
        var error = Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Restore(source, Invocation));
        Assert.Contains("input parameters", error.Message);
    }

    [Theory]
    [InlineData("/* open")]
    [InlineData("}{")]
    [InlineData("{")]
    [InlineData("([)]")]
    public void RejectsUnbalancedSource(string suffix)
    {
        Assert.Throws<InvalidOperationException>(() => HlslGeometrySystemInputs.Restore(Source + suffix, Invocation));
    }

    [Fact]
    public void DirectivesAndLiteralsDoNotSupplyFakeDeclarations()
    {
        const string prefix = "#define FAKE \\\r\nvoid main(void) {}\r\n#line 1 \"[instance(8)]\"\r\n";
        string restored = HlslGeometrySystemInputs.Restore(prefix + Source.ReplaceLineEndings("\r\n"), Invocation);
        Assert.StartsWith(prefix, restored);
        Assert.Contains("[instance(4)]\r\n[maxvertexcount(3)]", restored);
    }
}
