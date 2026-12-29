using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.Analysis;
using Ruri.ShaderTools.Spirv.ConstantBuffers;
using Xunit;
using static Ruri.ShaderTools.Spirv.SpvOpCode;
using static Ruri.ShaderTools.Tests.SpirvValidation;

namespace Ruri.ShaderTools.Tests;

public sealed partial class StereoBufferTests
{
    private static SpirvInstruction Instruction(SpirvModule module, ushort code, params uint[] operands)
        => module.CreateInstruction(code, [MakeInstructionWord(code, (ushort)(1 + operands.Length)), .. operands]);

    private static byte[] StructureStereo(SpirvModule module)
    {
        var symbols = Stereo();
        symbols.BufferBindingParameters = [new("UnityStereoGlobals", 0)];
        return new ConstantBufferStructurer().Rewrite(module.ToBytes(), symbols);
    }

    [Theory]
    [InlineData(0x70000000u, 0u, false, false)] // x = 4 wraps the product to zero
    [InlineData(0x30000000u, 0x40000000u, false, false)] // x = 3 wraps on addition
    [InlineData(0x30000000u, 0u, true, false)] // x = 2 sets the sign bit
    [InlineData(0x30000000u, 0u, false, true)]
    [InlineData(0x10000000u, 0u, true, true)]
    public void RightShiftRequiresFullIntermediateRange(uint mask, uint offset, bool arithmetic, bool folds)
    {
        // ((((x << 28) & mask) * 4) + offset) >> 28
        var module = SpirvModule.Parse(FlatVertex(offset, indexed: true, mask: mask, stride: 4, shiftBeforeMask: 28));
        var chain = module.Instructions.Single(i => i.OpCode == OpAccessChain);
        module.Instructions.Insert(module.Instructions.IndexOf(chain), Instruction(module,
            arithmetic ? OpShiftRightArithmetic : OpShiftRightLogical, 5, 26, 24, 29));
        chain[5] = 26;
        Assert.True(SlotExpressionDecomposer.TryParse(26, ConstantValueMap.Build(module),
            ResultIdTable.Build(module), out var slot));
        Assert.Equal(folds ? 22u : 26u, slot.DynamicIndexId);
        Assert.Equal(folds ? 4 : 1, slot.DynamicIndexStride);
        Assert.Equal(folds ? mask >> 28 : (uint?)null, slot.IndexMask);
        Assert.Equal(!folds, slot.IsOpaque);

        var symbols = Stereo();
        symbols.BufferBindingParameters = [new("UnityStereoGlobals", 0)];
        symbols.ConstantBufferParameters[0].MatrixParameters =
            [new("Views", ShaderParamType.Float, 0, 8, 4, 4)];
        var structurer = new ConstantBufferStructurer();
        var result = structurer.Rewrite(module.ToBytes(), symbols);
        var ops = SpirvModule.Parse(result).Instructions;
        Assert.Equal(folds, structurer.LastRewriteApplied);
        if (folds) Assert.Equal(4, ops.Count(i => i.OpCode == OpAccessChain));
        else Assert.Equal(26u, Assert.Single(ops, i => i.OpCode == OpAccessChain)[5]);
    }

    [Theory]
    [InlineData(0, 4u, 1, null)]
    [InlineData(2, 0u, 0, null)]
    [InlineData(30, 0x40000000u, 1073741824, 1u)]
    public void ShiftMaskBoundariesRespectStaticZeroAndPositiveStrides(uint shift, uint mask, int stride, uint? indexMask)
    {
        var module = SpirvModule.Parse(FlatVertex(24, indexed: true, mask: mask, shiftBeforeMask: shift));
        Assert.True(SlotExpressionDecomposer.TryParse(24, ConstantValueMap.Build(module),
            ResultIdTable.Build(module), out var slot));
        Assert.Equal(stride, slot.DynamicIndexStride);
        Assert.Equal(indexMask, slot.IndexMask);
        Assert.Equal(mask == 0, slot.IsStatic);
        Assert.Equal(24, slot.ConstantRegisterOffset);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void RetiredChainLoadAndBitcastLeaveNoDanglingMetadata(bool sharedGroup)
    {
        var module = SpirvModule.Parse(FlatVertex(24, indexed: true, mask: 4, lane: 0, shiftBeforeMask: 2));
        module.AppendType(Instruction(module, OpTypeVector, 35, 5, 4));
        var extract = module.Instructions.Single(i => i.OpCode == OpCompositeExtract);
        module.Instructions.Insert(module.Instructions.IndexOf(extract), Instruction(module, OpBitcast, 35, 36, 70));
        extract[1] = 5;
        extract[2] = 37;
        extract[3] = 36;
        module.Instructions.Insert(module.Instructions.IndexOf(extract) + 1, Instruction(module, OpBitcast, 3, 91, 37));
        uint[] retired = [60, 70, 36];
        module.InsertDebugNames(retired.Append(91u).Select(id =>
            SpirvDebugNames.CreateName(module, id, "value_" + id)).ToList());
        module.PrependDecorations([
            Instruction(module, OpDecorate, 36, 0), // RelaxedPrecision
            Instruction(module, OpDecorationGroup, 38),
            Instruction(module, OpDecorate, 38, 0),
            Instruction(module, OpGroupDecorate, sharedGroup ? [38, 70, 91] : [38, 70]),
        ]);
        ValidateIfAvailable(module.ToBytes(), "spv1.0");
        var result = StructureStereo(module);
        var rewritten = SpirvModule.Parse(result);
        var defs = ResultIdTable.Build(rewritten);
        Assert.All(retired, id => Assert.Null(defs.DefinitionOf(id)));
        Assert.DoesNotContain(rewritten.Instructions, i =>
            i.OpCode is OpName or OpDecorate && retired.Contains(i[1]));
        Assert.Contains(rewritten.Instructions, i => i.OpCode == OpName && i[1] == 91);
        var groups = rewritten.Instructions.Where(i => i.OpCode == OpGroupDecorate);
        if (sharedGroup) Assert.Equal(new uint[] { 38, 91 }, Assert.Single(groups).Words[1..].ToArray());
        else Assert.Empty(groups);
        ValidateIfAvailable(result, "spv1.0");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CaseLiteralsAndSpecializationOpcodesCannotKeepDeadAddressUsersAlive(bool wide)
    {
        var module = SpirvModule.Parse(FlatVertex(24, indexed: true, mask: 4, shiftBeforeMask: 2));
        module.Header[3] = 129;
        if (wide)
        {
            module.Instructions.Insert(1, Instruction(module, OpCapability, 11)); // Int64
            module.AppendType(Instruction(module, OpTypeInt, 43, 64, 0));
        }
        var spec = Instruction(module, 52, 5, 45, OpIAdd, 6, 8); // OpSpecConstantOp
        module.AppendType(spec);
        if (wide) module.AppendType(Instruction(module, OpConstant, 43, 44, 1, 0));
        uint selector = wide ? 44u : 22u;
        var chain = module.Instructions.Single(i => i.OpCode == OpAccessChain);
        module.Instructions.Insert(module.Instructions.IndexOf(chain), Instruction(module, OpIAdd, 5, 128, 23, 8));
        module.Instructions.InsertRange(module.Instructions.FindIndex(i => i.OpCode == 253), [
            Instruction(module, 247, 42, 0), // OpSelectionMerge
            Instruction(module, OpSwitch, wide ? [selector, 42, 23, 24, 41] : [selector, 42, 24, 41]),
            Instruction(module, OpLabel, 41),
            Instruction(module, OpBranch, 42),
            Instruction(module, OpLabel, 42),
        ]);
        ValidateIfAvailable(module.ToBytes(), "spv1.0");
        Assert.Equal(wide ? 1 : 2, LiveUseCounter.Build(module).ConsumerCount(selector));
        var result = StructureStereo(module);
        var rewritten = SpirvModule.Parse(result);
        var defs = ResultIdTable.Build(rewritten);
        Assert.Null(defs.DefinitionOf(128));
        Assert.Null(defs.DefinitionOf(24));
        Assert.Null(defs.DefinitionOf(23));
        Assert.Equal(spec.Words.ToArray(), defs.DefinitionOf(45)!.Words.ToArray());
        Assert.Equal(selector, Assert.Single(rewritten.Instructions, i => i.OpCode == OpSwitch)[1]);
        Assert.DoesNotContain(rewritten.Instructions.TakeWhile(i => i.OpCode != OpFunction), i => i.OpCode == OpNop);
        ValidateIfAvailable(result, "spv1.0");
    }

    [Fact]
    public void LoopPhiKeepsBothSharedAddressAndBackEdgeAlive()
    {
        var module = SpirvModule.Parse(FlatVertex(24, indexed: true, mask: 4, shiftBeforeMask: 2));
        module.AppendType(Instruction(module, OpTypeBool, 39));
        module.Instructions.InsertRange(module.Instructions.FindIndex(i => i.OpCode == 253), [
            Instruction(module, OpBranch, 42),
            Instruction(module, OpLabel, 42),
            Instruction(module, OpPhi, 5, 43, 23, 21, 44, 45),
            Instruction(module, 176, 39, 46, 43, 8), // OpULessThan
            Instruction(module, 246, 47, 45, 0), // OpLoopMerge
            Instruction(module, OpBranchConditional, 46, 45, 47),
            Instruction(module, OpLabel, 45),
            Instruction(module, OpIAdd, 5, 44, 43, 23),
            Instruction(module, OpBranch, 42),
            Instruction(module, OpLabel, 47),
        ]);
        ValidateIfAvailable(module.ToBytes(), "spv1.0");
        var result = StructureStereo(module);
        var defs = ResultIdTable.Build(SpirvModule.Parse(result));
        Assert.Null(defs.DefinitionOf(24));
        Assert.Equal(OpBitwiseAnd, defs.DefinitionOf(23)!.OpCode);
        Assert.Equal(OpIAdd, defs.DefinitionOf(44)!.OpCode);
        Assert.Equal(new uint[] { 23, 21, 44, 45 }, defs.DefinitionOf(43)!.Words[3..].ToArray());
        ValidateIfAvailable(result, "spv1.0");
    }

    [Fact]
    public void DuplicateSiblingIdCannotRedirectRetirementToAGlobalConstant()
    {
        var module = SpirvModule.Parse(FlatVertex(24, indexed: true, mask: 4, shiftBeforeMask: 2));
        var chain = module.Instructions.Single(i => i.OpCode == OpAccessChain);
        module.Instructions.Insert(module.Instructions.IndexOf(chain), Instruction(module, OpIAdd, 5, 34, 23, 8));
        module.Instructions.Add(Instruction(module, OpConstant, 5, 34, 1234567));
        var error = Assert.Throws<InvalidOperationException>(() => StructureStereo(module));
        Assert.Contains("result ID %34", error.ToString());
    }
}
