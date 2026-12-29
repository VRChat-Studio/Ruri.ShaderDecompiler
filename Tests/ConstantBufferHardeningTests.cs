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

    // FlatVertex defines %22 = index and %24 = index*stride + offset.
    private static SpirvModule ShiftedVertex(uint stride, uint offset, uint shift = 4, uint? mask = null)
    {
        var module = SpirvModule.Parse(FlatVertex(offset, indexed: true, stride: stride, mask: mask));
        var chain = module.Instructions.Single(i => i.OpCode == OpAccessChain);
        uint amount = new SpirvTypeInterner(module).InternUIntConstant(shift);
        module.Instructions.Insert(module.Instructions.IndexOf(chain),
            Instruction(module, OpShiftRightLogical, 5, 26, 24, amount));
        chain[5] = 26;
        return module;
    }

    private static void SplitScalarRead(SpirvModule module)
    {
        var types = new SpirvTypeInterner(module);
        uint two = types.InternUIntConstant(2), three = types.InternUIntConstant(3);
        uint pointer = types.InternUniformPointer(3);
        var chain = module.Instructions.Single(i => i.OpCode == OpAccessChain);
        var load = module.Instructions.Single(i => i.OpCode == OpLoad && i[3] == chain[2]);
        module.Instructions.InsertRange(module.Instructions.IndexOf(chain), [
            Instruction(module, OpShiftRightLogical, 5, 32, chain[5], two),
            Instruction(module, OpBitwiseAnd, 5, 33, chain[5], three),
        ]);
        chain.SetWords([MakeInstructionWord(OpAccessChain, 7), pointer, 60, 50, 6, 32, 33]);
        load.SetWords([MakeInstructionWord(OpLoad, 4), 3, 35, 60]);
        module.Instructions.Insert(module.Instructions.IndexOf(load) + 1,
            Instruction(module, OpCompositeConstruct, 4, 70, 35, 35, 35, 35));
    }

    private static SpirvModule SignedModularVertex(bool nested)
    {
        var module = ShiftedVertex(16, 128, 2);
        if (nested)
        {
            var chain = module.Instructions.Single(i => i.OpCode == OpAccessChain);
            var inner = module.Instructions.Single(i => i.OpCode == OpShiftRightLogical);
            uint outer = module.AllocateId();
            module.Instructions.Insert(module.Instructions.IndexOf(chain),
                Instruction(module, OpShiftRightLogical, 5, outer, inner[2], inner[4]));
            chain[5] = outer;
        }

        module.Instructions.Single(i => i.OpCode == OpTypeInt && i[1] == 5)[3] = 1;
        return module;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SignedModularShiftsCanonicalizeDerivedArithmeticToUInt32(bool nested)
    {
        var module = SignedModularVertex(nested);
        var symbols = nested
            ? Vectors("Lights", 256, new VectorParameter("Colors", ShaderParamType.Float, 128, 8, 4))
            : Vectors("Lights", 1024);
        if (!nested)
            symbols.ConstantBufferParameters[0].MatrixParameters =
                [new("Views", ShaderParamType.Float, 512, 2, 4, 4)];
        if (!nested)
        {
            module = ShiftedVertex(16, 128, 2);
            module.Instructions.Single(i => i.OpCode == OpTypeInt && i[1] == 5)[3] = 1;
        }
        var result = new ConstantBufferStructurer().Rewrite(module.ToBytes(), symbols);
        var rewritten = SpirvModule.Parse(result);
        var definitions = ResultIdTable.Build(rewritten);
        var constants = ConstantValueMap.Build(rewritten);
        var uintType = Assert.Single(rewritten.Instructions, i => i.OpCode == OpTypeInt && i[2] == 32 && i[3] == 0)[1];
        var chain = rewritten.Instructions.First(i => i.OpCode == OpAccessChain
            && definitions.DefinitionOf(i[5])?.OpCode == OpBitwiseAnd);
        var mask = definitions.DefinitionOf(chain[5])!;
        Assert.Equal(OpBitwiseAnd, mask.OpCode);
        Assert.Equal(uintType, mask[1]);
        Assert.Equal(uintType, definitions.DefinitionOf(mask[3])![1]);
        Assert.Equal(uintType, definitions.DefinitionOf(mask[4])![1]);
        var cast = definitions.DefinitionOf(mask[3])!;
        Assert.Equal(OpBitcast, cast.OpCode);
        Assert.Equal(22u, cast[3]);
        Assert.Equal(0x0fffffffu, constants.IdToValue[mask[4]]);
        Assert.DoesNotContain(rewritten.Instructions, i => i.OpCode == OpShiftRightLogical);
        ValidateIfAvailable(result, "spv1.0");
    }

    [Fact]
    public void UnboundedByteAddressRecoversVectorWithoutInventingAnIndexBound()
    {
        var module = ShiftedVertex(16, 128);
        var chain = module.Instructions.Single(i => i.OpCode == OpAccessChain);
        var constants = ConstantValueMap.Build(module);
        var defs = ResultIdTable.Build(module);
        Assert.True(SlotExpressionDecomposer.TryParse(26, constants, defs, out var ordinary));
        Assert.True(ordinary.IsOpaque);
        Assert.True(FlatAccessChainParser.TryParse(chain, constants, defs, out var path));
        Assert.Equal(22u, path.Slot.DynamicIndexId);
        Assert.Equal(8, path.Slot.ConstantRegisterOffset);
        Assert.Equal(1, path.Slot.DynamicIndexStride);
        Assert.Null(path.Slot.IndexMaximum);
        Assert.Null(path.Slot.IndexMask);
        Assert.Equal(1u << 28, path.Slot.RegisterModulus);

        var symbols = Vectors("Lights", 256, new VectorParameter("Colors", ShaderParamType.Float, 128, 8, 4));
        var result = EmitValidated(module.ToBytes(), symbols);
        Assert.Contains("using serialized size 256 bytes", result.StructuringLog);
        Assert.Matches(@"float4 Colors\[8u?\] : packoffset\(c8\)", result.SourceCode);
        var rewritten = SpirvModule.Parse(result.FinalSpirv!);
        var read = Assert.Single(rewritten.Instructions, i => i.OpCode == OpAccessChain);
        var and = ResultIdTable.Build(rewritten).DefinitionOf(read[5])!;
        Assert.Equal(OpBitwiseAnd, and.OpCode);
        Assert.Equal(22u, and[3]);
        Assert.Equal(0x0fffffffu, ConstantValueMap.Build(rewritten).IdToValue[and[4]]);
        ValidateIfAvailable(result.FinalSpirv!, "spv1.0");
    }

    [Theory]
    [InlineData(0, 3)]
    [InlineData(1, 0)]
    [InlineData(2, 1)]
    [InlineData(3, 2)]
    public void NestedByteAndScalarShiftsPreserveMatrixLaneAndWrappedIndex(uint lane, uint column)
    {
        uint offset = 384 + column * 16 + lane * 4;
        var module = ShiftedVertex(64, offset, 2);
        SplitScalarRead(module);
        var and = module.Instructions.Single(i => i.OpCode == OpBitwiseAnd);
        if (lane % 2 == 1) (and[3], and[4]) = (and[4], and[3]);
        var result = StructureStereo(module);
        var rewritten = SpirvModule.Parse(result);
        var constants = ConstantValueMap.Build(rewritten);
        var read = Assert.Single(rewritten.Instructions, i => i.OpCode == OpAccessChain);
        Assert.Equal(8, read.WordCount);
        Assert.Equal(lane, constants.IdToValue[read[6]]);
        Assert.Equal(column, constants.IdToValue[read[7]]);
        var eye = ResultIdTable.Build(rewritten).DefinitionOf(read[5])!;
        Assert.Equal(OpBitwiseAnd, eye.OpCode);
        Assert.Equal(22u, eye[3]);
        uint mask = constants.IdToValue[eye[4]];
        Assert.Equal(0x03ffffffu, mask);
        foreach (uint x in new uint[] { 0, 1, 1u << 26, (1u << 26) + 1, 0x80000001 })
            Assert.Equal(unchecked(64 * x + offset), 384 + (x & mask) * 64 + column * 16 + lane * 4);
        ValidateIfAvailable(result, "spv1.0");
    }

    [Theory]
    [InlineData(OpIAdd, 0)]
    [InlineData(OpBitwiseOr, 3)]
    public void ScalarizedRegisterRecoversOnlyTheSurvivingIndexBits(ushort combine, uint lane)
    {
        // j = (((i << 2) + 24) << 2) | lane
        var module = SpirvModule.Parse(FlatVertex(24, indexed: true, shiftBeforeMask: 2));
        var chain = module.Instructions.Single(i => i.OpCode == OpAccessChain);
        uint component = new SpirvTypeInterner(module).InternUIntConstant(lane);
        module.Instructions.InsertRange(module.Instructions.IndexOf(chain), [
            Instruction(module, OpShiftLeftLogical, 5, 25, 24, 29),
            Instruction(module, combine, 5, 26, 25, component),
        ]);
        chain[5] = 26;
        SplitScalarRead(module);
        var rewritten = SpirvModule.Parse(StructureStereo(module));
        var read = Assert.Single(rewritten.Instructions, i => i.OpCode == OpAccessChain);
        var constants = ConstantValueMap.Build(rewritten);
        var eye = ResultIdTable.Build(rewritten).DefinitionOf(read[5])!;
        Assert.Equal(OpBitwiseAnd, eye.OpCode);
        Assert.Equal(0x0fffffffu, constants.IdToValue[eye[4]]);
        Assert.Equal(lane, constants.IdToValue[read[6]]);
        Assert.Equal(0u, constants.IdToValue[read[7]]);
    }

    [Theory]
    [InlineData(0x40000000u, 28, false)]
    [InlineData(64u, 4, true)]
    [InlineData(63u, 4, false)]
    [InlineData(64u, 3, false)]
    public void UnprovenRegisterShiftsRemainOpaque(uint stride, uint shift, bool arithmetic)
    {
        var module = ShiftedVertex(stride, 0, shift);
        var op = module.Instructions.Single(i => i.OpCode == OpShiftRightLogical);
        if (arithmetic) module.Instructions[module.Instructions.IndexOf(op)] =
            Instruction(module, OpShiftRightArithmetic, 5, 26, 24, op[4]);
        var chain = module.Instructions.Single(i => i.OpCode == OpAccessChain);
        Assert.True(FlatAccessChainParser.TryParse(chain, ConstantValueMap.Build(module),
            ResultIdTable.Build(module), out var path));
        Assert.True(path.Slot.IsOpaque);
        Assert.Null(path.Slot.RegisterModulus);
        Assert.Equal(26u, path.Slot.DynamicIndexId);
    }

    [Theory]
    [InlineData(0x40000000u, 4u, 2u)]
    [InlineData(0x10000000u, 16u, 4u)]
    public void FailedMaskedRangeProofCannotRetryAsUnbounded(uint mask, uint stride, uint bits)
    {
        var module = ShiftedVertex(stride, 0, bits, mask);
        var chain = module.Instructions.Single(i => i.OpCode == OpAccessChain);
        Assert.True(FlatAccessChainParser.TryParse(chain, ConstantValueMap.Build(module),
            ResultIdTable.Build(module), out var path));
        Assert.True(path.Slot.IsOpaque);
        Assert.Null(path.Slot.RegisterModulus);
        Assert.Null(path.Slot.IndexMaximum);
        Assert.Equal(26u, path.Slot.DynamicIndexId);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SplitLaneRequiresTheSameScalarAndExactMask(bool otherScalar)
    {
        var module = ShiftedVertex(64, 388, 2);
        SplitScalarRead(module);
        var lane = module.Instructions.Single(i => i.OpCode == OpBitwiseAnd);
        if (otherScalar) lane[3] = 22;
        else lane[4] = new SpirvTypeInterner(module).InternUIntConstant(7);
        var chain = module.Instructions.Single(i => i.OpCode == OpAccessChain);
        Assert.False(FlatAccessChainParser.TryParse(chain, ConstantValueMap.Build(module),
            ResultIdTable.Build(module), out _));
    }

    [Theory]
    [InlineData("gap", 16)]
    [InlineData("struct", 16)]
    [InlineData("matrix3", 48)]
    public void ModularAddressRequiresAnAuthoredArrayWithStableColumn(string kind, uint stride)
    {
        var symbols = Vectors("Views", 192);
        var buffer = symbols.ConstantBufferParameters[0];
        if (kind == "gap") buffer.VectorParameters = [new("Tail", ShaderParamType.Float, 128, 4)];
        if (kind == "struct") buffer.StructParameters =
            [new("Props", 0, 2, 16, [new("Tint", ShaderParamType.Float, 0, 4)], [])];
        if (kind == "matrix3") buffer.MatrixParameters = [new("Views3", ShaderParamType.Float, 0, 4, 4, 3)];
        var structurer = new ConstantBufferStructurer();
        var result = structurer.Rewrite(ShiftedVertex(stride, 0).ToBytes(), symbols);
        Assert.False(structurer.LastRewriteApplied);
        Assert.Equal(26u, Assert.Single(SpirvModule.Parse(result).Instructions, i => i.OpCode == OpAccessChain)[5]);
    }

    [Theory]
    [InlineData(1, 1, 0)]
    [InlineData(2, 3, 0)]
    [InlineData(4, 0, 0)]
    [InlineData(2, 0, 1)] // Only odd registers can be reached, so c0 is harmless.
    public void ModularElementTruncatesAfterMultiplicationAndAddition(uint multiplier, uint addend, int start)
    {
        var symbols = Vectors("Lights", 65536,
            new VectorParameter("Data", ShaderParamType.Float, 16 * start, 4096 - start, 4));
        var input = ShiftedVertex(16 * multiplier, 16 * ((uint)start + addend));
        var result = new ConstantBufferStructurer().Rewrite(input.ToBytes(), symbols);
        var module = SpirvModule.Parse(result);
        var defs = ResultIdTable.Build(module);
        var constants = ConstantValueMap.Build(module);
        var read = Assert.Single(module.Instructions, i => i.OpCode == OpAccessChain);
        var mask = defs.DefinitionOf(read[5])!;
        Assert.Equal(OpBitwiseAnd, mask.OpCode);
        Assert.Equal(0x0fffffffu, constants.IdToValue[mask[4]]);
        uint value = mask[3];
        if (addend != 0)
        {
            var sum = defs.DefinitionOf(value)!;
            Assert.Equal(OpIAdd, sum.OpCode);
            Assert.Equal(addend, constants.IdToValue[sum[4]]);
            value = sum[3];
        }
        if (multiplier != 1)
        {
            var product = defs.DefinitionOf(value)!;
            Assert.Equal(OpIMul, product.OpCode);
            Assert.Equal(multiplier, constants.IdToValue[product[4]]);
            value = product[3];
        }
        Assert.Equal(22u, value);
        ValidateIfAvailable(result, "spv1.0");
    }

    [Theory]
    [InlineData(1, 1, false)]
    [InlineData(2, 0, false)]
    [InlineData(4, 1, false)]
    [InlineData(2, 1, true)] // The byte address can wrap into the header at c0.
    public void UnboundedModularStepCannotCrossMemberOrShortenBacking(uint multiplier, uint addend, bool header)
    {
        var symbols = header
            ? Vectors("Lights", 65536, new("Header", ShaderParamType.Float, 0, 4),
                new("Data", ShaderParamType.Float, 16, 4095, 4))
            : Vectors("Lights", 128, new("Colors", ShaderParamType.Float, 0, 4, 4),
                new("Positions", ShaderParamType.Float, 64, 4, 4));
        var input = ShiftedVertex(16 * multiplier, 16 * ((header ? 1u : 0u) + addend));
        var structurer = new ConstantBufferStructurer();
        var result = structurer.Rewrite(input.ToBytes(), symbols);
        Assert.False(structurer.LastRewriteApplied);
        Assert.DoesNotContain("using serialized size", structurer.LastRewriteSummary);
        Assert.Equal(26u, Assert.Single(SpirvModule.Parse(result).Instructions, i => i.OpCode == OpAccessChain)[5]);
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
