using Ruri.ShaderTools.Pipeline.Backend;
using Ruri.ShaderTools.Pipeline.Naming;
using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.SymbolInjection;
using Xunit;
using static Ruri.ShaderTools.Spirv.SpvOpCode;

namespace Ruri.ShaderTools.Tests;

public sealed class HlslInterfaceIdentifierTests
{
    // The user varying shares its spelling with a genuine built-in. The
    // geometry form receives the varying as an array of three vertices.
    private static byte[] Interface(bool geometry)
    {
        var words = new List<uint> { SpirvModule.MagicNumber, 0x10000, 0, 24, 0 };
        void Op(ushort code, params uint[] operands)
        {
            words.Add(MakeInstructionWord(code, (ushort)(operands.Length + 1)));
            words.AddRange(operands);
        }
        Op(OpCapability, 1);
        if (geometry) Op(OpCapability, 2);
        Op(OpMemoryModel, 0, 1);
        if (geometry)
        {
            Op(OpEntryPoint, 3, 12, 0x6e69616d, 0, 9, 10);
            Op(OpExecutionMode, 12, 22); // Triangles
            Op(OpExecutionMode, 12, 29); // OutputTriangleStrip
            Op(OpExecutionMode, 12, 26, 3);
        }
        else Op(OpEntryPoint, 0, 12, 0x6e69616d, 0, 9, 10);
        if (geometry) Op(OpDecorate, 9, Decoration.Location, 4);
        else Op(OpDecorate, 9, Decoration.BuiltIn, 43); // InstanceIndex
        Op(OpDecorate, 10, Decoration.Location, 5);
        Op(OpTypeVoid, 1);
        Op(33, 2, 1); // OpTypeFunction
        Op(OpTypeInt, 3, 32, 0);
        Op(OpConstant, 3, 4, 3);
        Op(OpConstant, 3, 5, 0);
        Op(OpTypeArray, 6, 3, 4);
        Op(OpTypePointer, 7, StorageClass.Input, 3);
        Op(OpTypePointer, 8, StorageClass.Output, 3);
        Op(OpTypePointer, 11, StorageClass.Input, 6);
        Op(OpVariable, geometry ? 11u : 7u, 9, StorageClass.Input);
        Op(OpVariable, 8, 10, StorageClass.Output);
        Op(OpFunction, 1, 12, 0, 2);
        Op(OpLabel, 13);
        if (geometry) Op(OpAccessChain, 7, 14, 9, 5);
        Op(OpLoad, 3, 15, geometry ? 14u : 9u);
        Op(OpStore, 10, 15);
        if (geometry) Op(OpEmitVertex);
        Op(253); // OpReturn
        Op(OpFunctionEnd);
        return DebugNameInjector.Inject(SpirvLiteral.WordsToBytes(words.ToArray()),
            [new(9, "SV_InstanceID"), new(10, geometry ? "sv_RenderTargetArrayIndex" : "SV_InstanceID")], []);
    }

    [Theory]
    [InlineData(50)]
    [InlineData(51)]
    [InlineData(60)]
    public void EmissionRenamesVaryingsButPreservesBuiltinsAndLocations(uint model)
    {
        foreach (bool geometry in new[] { false, true })
        {
            var input = Interface(geometry);
            byte[] original = input.ToArray();
            byte[] renamed = LegacyDx11UnityIdentifierNaming.ApplyForEmission(input);
            Assert.Equal(original, input);
            Assert.Same(renamed, LegacyDx11UnityIdentifierNaming.ApplyForEmission(renamed));
            static IEnumerable<uint> Code(byte[] bytes) => SpirvModule.Parse(bytes).Instructions
                .Where(i => i.OpCode != OpName).SelectMany(i => i.Words.ToArray());
            Assert.Equal(Code(original), Code(renamed));
            var driver = new SpirvCrossDriver();
            var source = driver.Emit(renamed, new EmissionPlan
            {
                Language = EmitLanguage.Hlsl, ShaderModel = model,
                EntryPoint = geometry ? new(PipelineStage.Geometry, "main", 3) : new(PipelineStage.Vertex, "main", 0),
            });
            Assert.True(source != null, driver.LastFailure);
            if (geometry)
            {
                Assert.Contains("static uint vrcr_io_9_SV_InstanceID[3]", source);
                Assert.Contains("vrcr_io_9_SV_InstanceID[i] = stage_input[i].vrcr_io_9_SV_InstanceID;", source);
                Assert.Contains("vrcr_io_10_sv_RenderTargetArrayIndex : TEXCOORD5", source);
            }
            else
            {
                Assert.Contains("gl_InstanceIndex : SV_InstanceID", source);
                Assert.Contains("vrcr_io_10_SV_InstanceID : TEXCOORD5", source);
                Assert.Contains("stage_output.vrcr_io_10_SV_InstanceID = vrcr_io_10_SV_InstanceID;", source);
            }
        }
    }

    [Fact]
    public void StructMemberBuiltinAndItsBlockNameSurviveVaryingRename()
    {
        var module = SpirvModule.Parse(Interface(false));
        SpirvInstruction Op(ushort code, params uint[] args) =>
            module.CreateInstruction(code, [MakeInstructionWord(code, (ushort)(args.Length + 1)), .. args]);
        module.AppendType(Op(OpTypeFloat, 16, 32));
        module.AppendType(Op(OpTypeVector, 17, 16, 4));
        module.AppendType(Op(OpTypeStruct, 18, 17));
        module.AppendType(Op(OpTypePointer, 19, StorageClass.Output, 18));
        module.Instructions.Insert(module.Instructions.FindIndex(i => i.OpCode == OpFunction),
            Op(OpVariable, 19, 20, StorageClass.Output));
        module.PrependDecorations([
            Op(OpDecorate, 18, Decoration.Block),
            Op(OpMemberDecorate, 18, 0, Decoration.BuiltIn, 0), // Position
        ]);
        var entry = module.Instructions.Single(i => i.OpCode == OpEntryPoint);
        entry.SetWords([MakeInstructionWord(OpEntryPoint, (ushort)(entry.WordCount + 1)), .. entry.Words[1..], 20]);
        byte[] input = DebugNameInjector.Inject(module.ToBytes(), [new(20, "SV_Block")], [new(18, 0, "SV_Position")]);
        byte[] result = LegacyDx11UnityIdentifierNaming.ApplyForEmission(input);
        var ops = SpirvModule.Parse(result).Instructions;
        string Name(uint id) => SpirvLiteral.ReadString(ops.Single(i => i.OpCode == OpName && i[1] == id).Words, 2);
        Assert.Equal("SV_InstanceID", Name(9));
        Assert.Equal("vrcr_io_10_SV_InstanceID", Name(10));
        Assert.Equal("SV_Block", Name(20));
        Assert.Equal("SV_Position", SpirvLiteral.ReadString(ops.Single(i => i.OpCode == OpMemberName).Words, 3));
        Assert.Contains(ops, i => i.OpCode == OpMemberDecorate && i[1] == 18 && i[3] == Decoration.BuiltIn && i[4] == 0);
        SpirvValidation.ValidateIfAvailable(result, "spv1.0");
    }

    [Fact]
    public void UniformNamesArePreservedAndGeneratedCollisionsFailClosed()
    {
        var module = SpirvModule.Parse(Interface(false));
        module.Instructions.Single(i => i.OpCode == OpVariable && i[2] == 10)[3] = StorageClass.Uniform;
        byte[] bytes = module.ToBytes();
        Assert.Same(bytes, LegacyDx11UnityIdentifierNaming.ApplyForEmission(bytes));
        var collision = DebugNameInjector.Inject(Interface(false), [new(15, "vrcr_io_10_SV_InstanceID")], []);
        Assert.Throws<InvalidOperationException>(() => LegacyDx11UnityIdentifierNaming.ApplyForEmission(collision));
    }
}
