using Ruri.ShaderTools.Spirv;
using Xunit;
using static Ruri.ShaderTools.Spirv.SpvOpCode;

namespace Ruri.ShaderTools.Tests;

public sealed class SpirvModuleNormalizerTests
{
    private const ushort Return = 253;

    private static SpirvModule Module(uint version = 0x10400)
    {
        var module = SpirvModule.Parse(SpirvLiteral.WordsToBytes([SpirvModule.MagicNumber, version, 0, 256, 0]));
        Add(module, OpCapability, 1);
        Add(module, OpMemoryModel, 0, 1);
        Add(module, OpEntryPoint, 0, 3, 0x6e69616d, 0);
        Add(module, OpTypeVoid, 1);
        Add(module, OpTypeFunction, 2, 1);
        Add(module, OpFunction, 1, 3, 0, 2);
        Add(module, OpLabel, 4);
        Add(module, Return);
        Add(module, OpFunctionEnd);
        return module;
    }

    private static SpirvInstruction Add(SpirvModule module, ushort op, params uint[] operands)
    {
        var instruction = module.CreateInstruction(op, [MakeInstructionWord(op, (ushort)(operands.Length + 1)), .. operands]);
        module.Instructions.Add(instruction);
        return instruction;
    }

    private static void Global(SpirvModule module, ushort op, params uint[] operands)
    {
        var i = Add(module, op, operands);
        module.Instructions.RemoveAt(module.Instructions.Count - 1);
        module.Instructions.Insert(module.Instructions.FindIndex(x => x.OpCode == OpFunction), i);
    }

    private static List<SpirvInstruction> Check(SpirvModule module, Dictionary<uint, uint>? aliases = null)
    {
        SpirvModuleNormalizer.Normalize(module, aliases);
        byte[] bytes = module.ToBytes();
        SpirvValidation.AssertValid(bytes, "Normalized module");
        Assert.Equal(bytes, SpirvModuleNormalizer.Normalize(bytes));
        return SpirvModule.Parse(bytes).Instructions;
    }

    private static void Reject(SpirvModule module)
    {
        Assert.False(SpirvModuleNormalizer.TryNormalize(module.ToBytes(), out var bytes));
        Assert.Empty(bytes);
    }

    [Theory]
    [InlineData(0u)]
    [InlineData(1u)] // OpTypeVoid
    [InlineData(4u)] // OpLabel
    [InlineData(90u)] // absent
    [InlineData(256u)] // outside the bound
    public void EveryEntryMustReferenceALiveFunction(uint id)
    {
        var m = Module();
        Global(m, OpEntryPoint, 0, id, 0x62);
        Reject(m);
    }

    [Fact]
    public void EntryCannotSurviveRemovalOfItsFunction()
    {
        var m = Module();
        m.Instructions.RemoveAll(i => i.OpCode is OpFunction or OpLabel or Return or OpFunctionEnd);
        Reject(m);
    }

    [Fact]
    public void AFunctionDeclarationWithoutABodyCannotBeAnEntry()
    {
        var m = Module();
        m.Instructions.RemoveAll(i => i.OpCode is OpLabel or Return);
        Reject(m);
    }

    [Fact]
    public void EntryOutsideThePrefixCannotBypassFunctionValidation()
    {
        var m = Module();
        Add(m, OpEntryPoint, 0, 90, 0x62);
        Reject(m);
    }

    [Fact]
    public void RemovesOnlyNopsOutsideFunctions()
    {
        var m = Module();
        Global(m, OpNop);
        Add(m, OpNop);
        Add(m, OpFunction, 1, 5, 0, 2);
        Add(m, OpLabel, 6);
        Add(m, OpNop);
        Add(m, Return);
        Add(m, OpFunctionEnd);
        Add(m, OpNop);
        var ops = Check(m);
        int index = ops.IndexOf(Assert.Single(ops, i => i.OpCode == OpNop));
        Assert.Equal(OpLabel, ops[index - 1].OpCode);
        Assert.Equal(Return, ops[index + 1].OpCode);
    }

    [Theory]
    [InlineData(0x10300u)]
    [InlineData(0x10400u)]
    [InlineData(0x10600u)]
    public void InterfacePreservesLiveGlobalsAndOrder(uint version)
    {
        var m = Module(version);
        Global(m, OpTypeFloat, 5, 32);
        Global(m, OpTypeStruct, 6, 5);
        Global(m, OpTypePointer, 7, StorageClass.Uniform, 6);
        Global(m, OpVariable, 7, 8, StorageClass.Uniform);
        Global(m, OpDecorate, 6, Decoration.Block);
        Global(m, OpMemberDecorate, 6, 0, Decoration.Offset, 0);
        Global(m, OpTypePointer, 9, StorageClass.Input, 5);
        Global(m, OpVariable, 9, 10, StorageClass.Input);
        Global(m, OpTypePointer, 11, StorageClass.Private, 5);
        Global(m, OpVariable, 11, 12, StorageClass.Private);
        var entry = m.Instructions.Single(i => i.OpCode == OpEntryPoint);
        entry.SetWords([MakeInstructionWord(OpEntryPoint, 14), .. entry.Words[1..], 8, 17, 10, 30, 8, 40, 12, 5, 10]);
        var result = Assert.Single(Check(m), i => i.OpCode == OpEntryPoint);
        Assert.Equal(version >= 0x10400 ? new uint[] { 8, 10, 12 } : [10u], result.Words[5..].ToArray());
    }

    [Fact]
    public void MergedUniformsFollowEachEntryCallTree()
    {
        var m = Module();
        Global(m, OpEntryPoint, 0, 12, 0x62, 17);
        Global(m, OpTypeFloat, 5, 32);
        Global(m, OpTypeStruct, 6, 5);
        Global(m, OpTypePointer, 7, StorageClass.Uniform, 6);
        Global(m, OpVariable, 7, 8, StorageClass.Uniform);
        Global(m, OpDecorate, 6, Decoration.Block);
        Global(m, OpMemberDecorate, 6, 0, Decoration.Offset, 0);
        Add(m, OpFunction, 1, 12, 0, 2);
        Add(m, OpLabel, 13);
        Add(m, OpFunctionCall, 1, 14, 15);
        Add(m, Return);
        Add(m, OpFunctionEnd);
        Add(m, OpFunction, 1, 15, 0, 2);
        Add(m, OpLabel, 16);
        Add(m, OpLoad, 6, 18, 8);
        Add(m, Return);
        Add(m, OpFunctionEnd);
        var entries = Check(m, new() { [17] = 8 }).Where(i => i.OpCode == OpEntryPoint).ToArray();
        Assert.Equal(5, entries[0].WordCount);
        Assert.Equal(new uint[] { 8 }, entries[1].Words[4..].ToArray());
    }

    [Fact]
    public void PrunesDanglingMetadataAndKeepsMemberLiterals()
    {
        var m = Module();
        Global(m, OpTypeFloat, 5, 32);
        Global(m, OpTypeStruct, 6, 5);
        Global(m, OpTypePointer, 7, StorageClass.Private, 5);
        Global(m, OpVariable, 7, 8, StorageClass.Private);
        Global(m, OpName, 8, 0x61);
        Global(m, OpMemberName, 6, 0, 0x62);
        Global(m, OpName, 90, 0x61);
        Global(m, OpMemberName, 90, 0, 0x61);
        Global(m, OpDecorate, 90, 0);
        Global(m, OpMemberDecorate, 90, 0, 0);
        Global(m, OpDecorateId, 8, 46, 90);
        Global(m, OpDecorateString, 90, 5635, 0x61);
        Global(m, OpMemberDecorateString, 90, 0, 5635, 0x61);
        Global(m, OpGroupDecorate, 20, 90, 8);
        Global(m, OpGroupMemberDecorate, 20, 90, 5, 6, 0);
        Global(m, OpDecorate, 20, 0);
        Global(m, OpDecorationGroup, 20);
        Global(m, OpDecorationGroup, 21);
        Global(m, OpDecorate, 21, 0);
        Global(m, OpName, 21, 0x61);
        Global(m, OpGroupDecorate, 21, 90);
        Global(m, OpGroupDecorate, 22, 8);
        var ops = Check(m);
        Assert.Single(ops, i => i.OpCode == OpName);
        Assert.Single(ops, i => i.OpCode == OpMemberName);
        Assert.Single(ops, i => i.OpCode == OpDecorationGroup);
        Assert.Equal(new uint[] { 20, 8 }, Assert.Single(ops, i => i.OpCode == OpGroupDecorate).Words[1..].ToArray());
        Assert.Equal(new uint[] { 20, 6, 0 }, Assert.Single(ops, i => i.OpCode == OpGroupMemberDecorate).Words[1..].ToArray());
        Assert.DoesNotContain(ops, i => i.OpCode is OpDecorateId or OpDecorateString or OpMemberDecorateString);
    }

    [Fact]
    public void OrdersDeclarationsAndKeepsDebugMarkersWithTheirTargets()
    {
        var m = Module();
        Global(m, OpModuleProcessed, 0x61);
        Global(m, OpName, 3, 0x62);
        Global(m, OpSource, 2, 450, 19, 0x61);
        Global(m, OpSourceContinued, 0x62);
        Global(m, OpString, 19, 0x63);
        Global(m, OpLine, 19, 1, 2);
        Global(m, OpVariable, 7, 8, StorageClass.Private, 9);
        Global(m, OpNoLine);
        Global(m, OpConstantNull, 6, 9);
        Global(m, OpTypePointer, 7, StorageClass.Private, 6);
        Global(m, OpTypeStruct, 6, 11);
        Global(m, OpTypeArray, 11, 12, 13);
        Global(m, OpTypeMatrix, 12, 14, 4);
        Global(m, OpTypeVector, 14, 5, 4);
        Global(m, OpConstant, 32, 13, 13);
        Global(m, OpTypeInt, 32, 32, 0);
        Global(m, OpTypeFloat, 5, 32);
        Global(m, OpTypeSampledImage, 21, 22);
        Global(m, OpTypeImage, 22, 5, 1, 0, 0, 0, 1, 0);
        Global(m, OpTypeRuntimeArray, 24, 25);
        Global(m, OpUndef, 25, 26);
        Global(m, OpTypeFunction, 27, 1, 25);
        Global(m, OpTypeBool, 25);
        var ops = Check(m);
        Assert.Equal(OpLine, ops[ops.FindIndex(i => i.OpCode == OpVariable) - 1].OpCode);
        Assert.Equal(OpNoLine, ops[ops.FindIndex(i => i.OpCode == OpConstantNull) - 1].OpCode);
        Assert.Equal(new ushort[] { OpString, OpSource, OpSourceContinued, OpName, OpModuleProcessed },
            ops.Skip(3).Take(5).Select(i => i.OpCode));
    }

    [Fact]
    public void MarkersCannotSkipPrefixSectionsOrRemovedTargets()
    {
        var m = Module();
        m.Instructions.Single(i => i.OpCode == OpEntryPoint)[1] = 4; // Fragment
        Global(m, OpExtension, SpirvLiteral.BytesToWords("SPV_KHR_storage_buffer_storage_class\0\0\0\0"u8));
        Global(m, OpExtInstImport, 8, 0x4c534c47, 0x6474732e, 0x3035342e, 0); // GLSL.std.450
        Global(m, OpExecutionMode, 3, 7);
        Global(m, OpString, 19, 0x61);
        Global(m, OpSource, 2, 450, 19, 0x61);
        Global(m, OpSourceContinued, 0x62);
        Global(m, OpName, 3, 0x66);
        Global(m, OpModuleProcessed, 0x61);
        Global(m, OpDecorationGroup, 20);
        Global(m, OpDecorate, 20, 0);
        Global(m, OpGroupDecorate, 20, 9);
        Global(m, OpTypeInt, 5, 32, 0);
        Global(m, OpConstant, 5, 9, 10);
        Check(m);

        // One target in every section before declarations, plus two targets
        // that would disappear during pruning. Only the marker is invalid.
        var targets = m.Instructions.TakeWhile(i => i.OpCode != OpTypeVoid).ToList();
        Global(m, OpName, 90, 0x62);
        Global(m, OpNop);
        targets.AddRange(m.Instructions.Where(i => i.OpCode == OpNop || i.OpCode == OpName && i[1] == 90));
        foreach (var target in targets)
        foreach (ushort marker in new[] { OpLine, OpNoLine })
        {
            var line = m.CreateInstruction(marker, marker == OpLine
                ? [MakeInstructionWord(OpLine, 4), 19, 1, 2] : [MakeInstructionWord(OpNoLine, 1)]);
            m.Instructions.Insert(m.Instructions.IndexOf(target), line);
            Assert.False(SpirvModuleNormalizer.TryNormalize(m.ToBytes(), out _), $"Accepted {marker} before {target.OpCode}");
            m.Instructions.Remove(line);
        }
    }

    [Fact]
    public void ConsecutiveMarkersStayWithDeclarationAndFirstFunction()
    {
        var m = Module();
        Global(m, OpString, 19, 0x61);
        Global(m, OpLine, 19, 1, 2);
        Global(m, OpNoLine);
        Global(m, OpTypeVector, 6, 5, 4);
        Global(m, OpTypeFloat, 5, 32);
        Global(m, OpNoLine);
        Global(m, OpLine, 19, 3, 4);
        var ops = Check(m);
        Assert.Equal(new ushort[] { OpTypeFloat, OpLine, OpNoLine, OpTypeVector, OpNoLine, OpLine, OpFunction },
            ops.SkipWhile(i => i.OpCode != OpTypeFloat).Take(7).Select(i => i.OpCode));
    }

    [Theory]
    [InlineData(OpLine)]
    [InlineData(OpNoLine)]
    public void LibraryCannotEndWithAnUnattachedMarker(ushort marker)
    {
        var m = Module();
        m.Instructions.RemoveAll(i => i.OpCode is OpEntryPoint or OpFunction or OpLabel or Return or OpFunctionEnd);
        Add(m, OpCapability, 5);
        Add(m, OpString, 19, 0x61);
        Add(m, marker, marker == OpLine ? [19, 1, 2] : []);
        Reject(m);
    }

    [Theory]
    [InlineData(OpLine)]
    [InlineData(OpNoLine)]
    public void MarkerAfterFunctionEndNeedsAnotherFunction(ushort marker)
    {
        var m = Module();
        Global(m, OpString, 19, 0x61);
        Add(m, marker, marker == OpLine ? [19, 1, 2] : []);
        Reject(m);
        Add(m, OpFunction, 1, 5, 0, 2);
        Add(m, OpLabel, 6);
        Add(m, Return);
        Add(m, OpFunctionEnd);
        var ops = Check(m);
        Assert.Equal(marker, ops[ops.FindLastIndex(i => i.OpCode == OpFunction) - 1].OpCode);
    }

    [Theory]
    [InlineData(OpLine, 1u, 2u)]
    [InlineData(OpLine, 1u, 2u, 3u)] // type instead of file
    [InlineData(OpLine, 90u, 2u, 3u)]
    [InlineData(OpNoLine, 1u)]
    public void RejectsMalformedPrefixMarkers(ushort marker, params uint[] operands)
    {
        var m = Module();
        Global(m, marker, operands);
        Reject(m);
    }

    [Theory]
    [InlineData(ushort.MaxValue)]
    [InlineData((ushort)SpvOperandLayoutOpcode.OpTypeCooperativeMatrixKHR)]
    [InlineData((ushort)SpvOperandLayoutOpcode.OpTypeCooperativeMatrixNV)]
    [InlineData((ushort)SpvOperandLayoutOpcode.OpConstantCompositeReplicateEXT)]
    public void UnknownDeclarationGrammarCannotBeSorted(ushort opcode)
    {
        var m = Module();
        Global(m, opcode, 5, 6, 7, 8, 9);
        // Even an extension with a known result type could have untracked ID operands.
        if (opcode == (ushort)SpvOperandLayoutOpcode.OpConstantCompositeReplicateEXT)
            Global(m, OpTypeInt, 5, 32, 0);
        Reject(m);
    }

    [Fact]
    public void UnknownSpecializationOpcodeCannotAssumeIdOperands()
    {
        var m = Module();
        Global(m, OpTypeInt, 5, 32, 0);
        Global(m, OpConstant, 5, 6, 1);
        Global(m, OpSpecConstantOp, 5, 7, ushort.MaxValue, 6);
        Reject(m);
    }

    [Fact]
    public void SpecializationOpcodesAndComponentIndicesAreLiterals()
    {
        var m = Module();
        Global(m, OpSpecConstantOp, 5, 81, OpCompositeExtract, 9, 0);
        Global(m, OpSpecConstantOp, 6, 9, OpCompositeInsert, 8, 10, 1);
        Global(m, OpSpecConstantOp, 6, 10, OpVectorShuffle, 11, 12, 0, 3);
        Global(m, OpSpecConstantComposite, 6, 11, 7, 8);
        Global(m, OpConstantComposite, 6, 12, 7, 7);
        Global(m, OpSpecConstantOp, 5, 8, OpIAdd, 7, 13);
        Global(m, OpSpecConstant, 5, 13, 13);
        Global(m, OpConstant, 5, 7, 81);
        Global(m, OpTypeVector, 6, 5, 2);
        Global(m, OpTypeInt, 5, 32, 0);
        Check(m);
    }

    [Fact]
    public void ExplicitForwardPointerBreaksRecursiveStructCycle()
    {
        var m = Module();
        Global(m, OpCapability, 4); // Addresses
        Global(m, OpTypePointer, 6, StorageClass.Private, 5);
        Global(m, OpTypeStruct, 5, 6);
        Global(m, OpTypeForwardPointer, 6, StorageClass.Private);
        var ops = Check(m);
        Assert.Equal(new ushort[] { OpTypeForwardPointer, OpTypeStruct, OpTypePointer },
            ops.Where(i => i.OpCode is OpTypeForwardPointer or OpTypeStruct or OpTypePointer).Select(i => i.OpCode));
    }

    [Fact]
    public void LibraryWithoutFunctionsUsesOriginalOrderForReadyDeclarations()
    {
        var m = Module();
        m.Instructions.RemoveAll(i => i.OpCode is OpEntryPoint or OpFunction or OpLabel or Return or OpFunctionEnd);
        Add(m, OpCapability, 5); // Linkage
        Add(m, OpConstant, 5, 6, 32);
        Add(m, OpTypeBool, 7);
        Add(m, OpTypeInt, 5, 32, 0);
        Add(m, OpTypeFloat, 32, 32);
        Add(m, OpNop);
        var ops = Check(m);
        Assert.Equal(new ushort[] { OpTypeBool, OpTypeInt, OpConstant, OpTypeFloat },
            ops.TakeLast(4).Select(i => i.OpCode));
    }

    [Fact]
    public void RejectsMalformedStreamsAndInvalidDependencies()
    {
        byte[] bytes = Module().ToBytes();
        Assert.False(SpirvModuleNormalizer.TryNormalize(bytes.AsSpan(0, 7), out _));
        Assert.False(SpirvModuleNormalizer.TryNormalize(bytes.AsSpan(0, bytes.Length - 1), out _));
        Assert.False(SpirvModuleNormalizer.TryNormalize([.. bytes, 0, 0, 0, 0], out _));
        Assert.False(SpirvModuleNormalizer.TryNormalize(bytes.AsSpan(0, bytes.Length - 4), out _));
        Assert.False(SpirvModuleNormalizer.TryNormalize([.. bytes, 0, 0, 2, 0], out _));
        var m = Module();
        Global(m, OpTypeStruct, 5, 6);
        Assert.False(SpirvModuleNormalizer.TryNormalize(m.ToBytes(), out _));
        Global(m, OpTypePointer, 6, StorageClass.Private, 5);
        Assert.False(SpirvModuleNormalizer.TryNormalize(m.ToBytes(), out _));
    }
}
