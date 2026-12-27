using Ruri.ShaderTools.Pipeline;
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
        Assert.Matches(@"uint vrcr_gs_invocation_\d+_param : SV_GSInstanceID", source);
        Assert.Matches(@"vrcr_gs_invocation_\d+ = vrcr_gs_invocation_\d+_param;", source);

        // The temporary emission rewrite must leave the captured FinalSpirv untouched.
        SpirvModule finalModule = SpirvModule.Parse(result.FinalSpirv!);
        Assert.Contains(finalModule.Instructions, i =>
            i.OpCode == OpDecorate && i.WordCount == 4
            && i[2] == Decoration.BuiltIn && i[3] == (uint)BuiltIn.InvocationId);
    }

    [Fact]
    public void InstancedGeometryComposesWithPositionInputLoweringOnSm50()
    {
        using var decompiler = new ShaderDecompiler();
        DecompileResult result = decompiler.Decompile(InstancedGeometryWithPositionDxbc, new DecompileOptions
        {
            ShaderModel = 50,
            KeepIntermediates = true,
        });

        Assert.True(result.Success, result.ErrorMessage);
        string source = result.SourceCode!;
        Assert.Contains("[instance(4)]", source);
        Assert.Contains("[maxvertexcount(3)]", source);
        Assert.Contains(": SV_Position;", source);
        Assert.Matches(@"uint vrcr_gs_invocation_\d+_param : SV_GSInstanceID", source);
    }

    [Fact]
    public void SyntheticSignedInvocationIdOnSpirv13RemovesInterfaceEntryAndRestoresIntParameter()
    {
        byte[] spirv = BuildGeometrySpirv(version: 0x00010300u, signedness: 1, invocations: 2);
        (byte[] rewritten, HlslGeometryInvocationInput.Plan? plan) = HlslGeometryInvocationInput.Lower(spirv);

        Assert.NotNull(plan);
        Assert.Equal("int", plan!.HlslType);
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
        });
        Assert.True(result.Success, result.ErrorMessage);
        Assert.Contains("[instance(2)]", result.SourceCode!);
        Assert.Contains("int vrcr_gs_invocation_12_param : SV_GSInstanceID", result.SourceCode!);
    }

    [Fact]
    public void NonInstancedGeometryAndNonGeometryModulesPassThroughUnchanged()
    {
        byte[] noInvocation = BuildGeometrySpirv(version: 0x00010600u, signedness: 0, invocations: null, includeInvocationBuiltIn: false);
        (byte[] same1, HlslGeometryInvocationInput.Plan? plan1) = HlslGeometryInvocationInput.Lower(noInvocation);
        Assert.Same(noInvocation, same1);
        Assert.Null(plan1);

        byte[] vertex = BuildGeometrySpirv(version: 0x00010600u, signedness: 0, invocations: null, executionModel: (uint)ExecutionModel.Vertex);
        (byte[] same2, HlslGeometryInvocationInput.Plan? plan2) = HlslGeometryInvocationInput.Lower(vertex);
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

        Assert.Throws<InvalidOperationException>(() => HlslGeometryInvocationInput.Lower(spirv));
    }

    [Fact]
    public void RejectsMalformedSpirvAndMismatchedEmittedInstanceCount()
    {
        Assert.Throws<ArgumentException>(() => HlslGeometryInvocationInput.Lower([1, 2, 3]));

        const string mismatched = """
            static uint vrcr_gs_invocation_12 = 0u;
            [instance(8)]
            [maxvertexcount(3)]
            void main(triangle SPIRV_Cross_Input stage_input[3], inout TriangleStream<SPIRV_Cross_Output> geometry_stream)
            {
            }
            """;
        var plan = new HlslGeometryInvocationInput.Plan("vrcr_gs_invocation_12", "vrcr_gs_invocation_12_param", "uint", 4u);
        Assert.Throws<InvalidOperationException>(() => HlslGeometryInvocationInput.Restore(mismatched, plan));
    }

    private static byte[] BuildGeometrySpirv(
        uint version,
        uint signedness,
        uint? invocations,
        bool includeInvocationBuiltIn = true,
        uint executionModel = (uint)ExecutionModel.Geometry,
        bool extraStore = false,
        bool extraLocation = false,
        bool extraMemberBuiltIn = false)
    {
        var words = new List<uint> { SpirvModule.MagicNumber, version, 0, 32, 0 };
        void Op(ushort op, params uint[] ops)
        {
            words.Add(MakeInstructionWord(op, (ushort)(ops.Length + 1)));
            words.AddRange(ops);
        }

        Op(OpCapability, (uint)Capability.Shader);
        if (executionModel == (uint)ExecutionModel.Geometry)
            Op(OpCapability, (uint)Capability.Geometry);
        Op(OpMemoryModel, (uint)AddressingModel.Logical, (uint)MemoryModel.Glsl450);

        if (includeInvocationBuiltIn)
            Op(OpEntryPoint, executionModel, 4, 0x6E69616Du, 0u, 12, 16);
        else
            Op(OpEntryPoint, executionModel, 4, 0x6E69616Du, 0u, 16);

        if (executionModel == (uint)ExecutionModel.Geometry)
        {
            if (invocations is uint inv)
                Op(OpExecutionMode, 4, (uint)ExecutionMode.Invocations, inv);
            Op(OpExecutionMode, 4, (uint)ExecutionMode.Triangles);
            Op(OpExecutionMode, 4, (uint)ExecutionMode.OutputTriangleStrip);
            Op(OpExecutionMode, 4, (uint)ExecutionMode.OutputVertices, 3);
        }

        if (includeInvocationBuiltIn)
            Op(OpDecorate, 12, Decoration.BuiltIn, (uint)BuiltIn.InvocationId);
        if (extraLocation)
            Op(OpDecorate, 12, Decoration.Location, 5);
        if (extraMemberBuiltIn)
            Op(OpMemberDecorate, 25, 0, Decoration.BuiltIn, (uint)BuiltIn.InvocationId);
        Op(OpDecorate, 16, Decoration.BuiltIn, (uint)BuiltIn.Position);

        Op(OpTypeVoid, 1);
        Op((ushort)Silk.NET.SPIRV.Op.TypeFunction, 2, 1);
        Op(OpTypeInt, 5, 32, signedness);
        Op(OpTypeFloat, 6, 32);
        Op(OpTypeVector, 7, 6, 4);
        Op(OpTypePointer, 11, StorageClass.Input, 5);
        Op(OpTypePointer, 15, StorageClass.Output, 7);
        Op(OpConstant, 5, 19, 0);
        Op(OpConstant, 6, 20, 0);
        Op(OpVariable, 11, 12, StorageClass.Input);
        Op(OpVariable, 15, 16, StorageClass.Output);

        Op(OpFunction, 1, 4, 0, 2);
        Op(OpLabel, 3);
        if (includeInvocationBuiltIn)
        {
            Op(OpLoad, 5, 21, 12);
            if (extraStore)
                Op(OpStore, 12, 19);
            Op(signedness == 0 ? (ushort)112 : (ushort)111, 6, 22, 21); // ConvertUToF / ConvertSToF
            Op(OpCompositeConstruct, 7, 23, 22, 20, 20, 20);
            Op(OpStore, 16, 23);
        }
        else
        {
            Op(OpCompositeConstruct, 7, 23, 20, 20, 20, 20);
            Op(OpStore, 16, 23);
        }
        if (executionModel == (uint)ExecutionModel.Geometry)
        {
            Op(OpEmitVertex);
            Op(OpEndPrimitive);
        }
        Op(253); // OpReturn
        Op(OpFunctionEnd);

        byte[] bytes = new byte[words.Count * 4];
        Buffer.BlockCopy(words.ToArray(), 0, bytes, 0, bytes.Length);
        return bytes;
    }
}
