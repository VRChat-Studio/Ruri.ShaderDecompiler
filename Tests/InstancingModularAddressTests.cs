using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.Analysis;
using Ruri.ShaderTools.Spirv.ConstantBuffers;
using Xunit;
using Op = Silk.NET.SPIRV.Op;
using static Ruri.ShaderTools.Spirv.SpvOpCode;
using static Ruri.ShaderTools.Tests.SpirvValidation;

namespace Ruri.ShaderTools.Tests;

public sealed partial class StereoBufferTests
{
    private static SerializedProgramData InstanceSymbols(int stride, int arraySize = 2, int? serializedBytes = null)
    {
        var symbols = Vectors("Instances", serializedBytes ?? stride * 32);
        symbols.ConstantBufferParameters[0].StructParameters = stride == 7
            ? [new("Props", 0, arraySize, 112, Enumerable.Range(0, 7)
                .Select(i => new VectorParameter($"SH{i}", ShaderParamType.Float, i * 16, 4)).ToArray(), [])]
            : [new("Props", 0, arraySize, 128, [], [
                new("ObjectToWorld", ShaderParamType.Float, 0, 0, 4, 4),
                new("WorldToObject", ShaderParamType.Float, 64, 0, 4, 4)])];
        return symbols;
    }

    private static SerializedProgramData TwoPhysicalSymbols()
    {
        var symbols = InstanceSymbols(8);
        var second = InstanceSymbols(8);
        second.BufferBindingParameters[0] = new("Instances2", 1);
        second.ConstantBufferParameters[0].Name = "Instances2";
        symbols.BufferBindingParameters.Add(second.BufferBindingParameters[0]);
        symbols.ConstantBufferParameters.Add(second.ConstantBufferParameters[0]);
        return symbols;
    }

    // Vector and scalar aliases at b0. %27 is the sum of two independent
    // inputs. %32 and %33 are the vectorizer's register and lane, respectively.
    private static SpirvModule MixedInstanceVertex(int stride, bool bytes = true, uint field = 6,
        uint lane = 3, bool stereo = false)
    {
        var module = SpirvModule.Parse(FlatVertex(indexed: true, stride: (uint)stride, blocks: stereo ? 2u : 1u));
        var ops = module.Instructions;
        var types = new SpirvTypeInterner(module);
        uint C(uint value) => types.InternUIntConstant(value);
        uint pointer = types.InternUniformPointer(3);
        var entry = ops.Single(i => i.OpCode == OpEntryPoint);
        entry.SetWords([MakeInstructionWord(OpEntryPoint, 8), .. entry.Words[1..], 15]);
        ops.InsertRange(ops.IndexOf(entry) + 1, [
            Instruction(module, OpDecorate, 15, Decoration.Location, 0),
            Instruction(module, OpDecorate, 39, Decoration.DescriptorSet, 0),
            Instruction(module, OpDecorate, 39, Decoration.Binding, 0),
        ]);
        ops.InsertRange(ops.FindIndex(i => i.OpCode == OpFunction), [
            Instruction(module, OpVariable, 12, 15, StorageClass.Input),
            Instruction(module, OpVariable, 40, 39, StorageClass.Uniform),
        ]);
        var product = ops.Single(i => i.OpCode == OpIMul);
        product[3] = 27;
        ops.InsertRange(ops.IndexOf(product), [
            Instruction(module, OpLoad, 5, 26, 15),
            Instruction(module, OpIAdd, 5, 27, 22, 26),
        ]);

        uint scale = bytes ? 16u : 4u;
        var reads = new List<SpirvInstruction>
        {
            Instruction(module, OpIMul, 5, 34, C((uint)stride * scale), 27),
            Instruction(module, OpIAdd, 5, 35, 34, C(field * scale)),
            Instruction(module, OpIAdd, 5, 36, 35, C(lane * scale / 4)),
        };
        if (bytes) reads.Add(Instruction(module, OpShiftRightLogical, 5, 37, 36, C(2)));
        uint j = bytes ? 37u : 36u;
        var store = ops.Single(i => i.OpCode == OpStore);
        reads.AddRange([
            Instruction(module, OpShiftRightLogical, 5, 32, j, C(2)),
            Instruction(module, OpBitwiseAnd, 5, 33, j, C(3)),
            Instruction(module, OpAccessChain, pointer, 62, 39, 6, 32, 33),
            Instruction(module, OpLoad, 3, 72, 62),
            Instruction(module, OpCompositeConstruct, 4, 73, 72, 72, 72, 72),
            Instruction(module, (ushort)Op.FAdd, 4, 74, store[2], 73),
        ]);
        store[2] = 74;
        ops.InsertRange(ops.IndexOf(store), reads);
        if (stereo)
        {
            var chain = ops.Single(i => i.OpCode == OpAccessChain && i[3] == 51);
            uint two = C(2), vp = C(24);
            ops.InsertRange(ops.IndexOf(chain), [
                Instruction(module, OpShiftLeftLogical, 5, 75, 22, two),
                Instruction(module, OpIAdd, 5, 76, 75, vp),
            ]);
            chain[5] = 76;
        }
        return module;
    }

    [Theory]
    [InlineData(7, 50)]
    [InlineData(7, 51)]
    [InlineData(8, 50)]
    [InlineData(8, 51)]
    public void MixedInstanceViewsRecoverDenseStructWithoutShrinkingBacking(int stride, uint model)
    {
        var module = MixedInstanceVertex(stride);
        // Both aliases appear in the SPIR-V 1.4 entry interface.
        module.Header[1] = 0x10400;
        var entry = module.Instructions.Single(i => i.OpCode == OpEntryPoint);
        entry.SetWords([MakeInstructionWord(OpEntryPoint, 10), .. entry.Words[1..], 50, 39]);
        ValidateIfAvailable(module.ToBytes(), "spv1.4");
        var result = EmitValidated(module.ToBytes(), InstanceSymbols(stride), model);
        Assert.Contains("physical register dispatch", result.StructuringLog);
        Assert.DoesNotContain("using serialized size", result.StructuringLog);
        Assert.Matches(@"Props\[2u?\] : packoffset\(c0\)", result.SourceCode);
        Assert.Matches($@"Unmapped\[{4096 - 2 * stride}u?\] : packoffset\(c{2 * stride}\)", result.SourceCode);
        Assert.Contains(stride == 7 ? ".SH6" : ".WorldToObject", result.SourceCode);
        Assert.DoesNotMatch(@"\[4096u?\]", result.SourceCode);
        ValidateIfAvailable(result.FinalSpirv!, "spv1.4");
        var ops = SpirvModule.Parse(result.FinalSpirv!).Instructions;
        Assert.Single(ops.Where(i => i.OpCode == OpFunctionCall).Select(i => i[3]).Distinct());
        Assert.Equal(2, ops.Count(i => i.OpCode == OpFunctionCall));
        Assert.Single(ops, i => i.OpCode == OpSwitch);
        Assert.Single(ops, i => i.OpCode == OpVariable && i[3] == StorageClass.Uniform);
    }

    // Evaluate the generated helper's unsigned control flow. Return the actual
    // access-chain indices executed along that path. Zero results must have
    // executed no loads, even speculatively.
    private static uint[][] RegisterLoads(SpirvModule module, uint register)
    {
        var ops = module.Instructions;
        var values = ConstantValueMap.Build(module).IdToValue;
        var definitions = ResultIdTable.Build(module);
        var call = ops.First(i => i.OpCode == OpFunctionCall);
        int pc = ops.IndexOf(definitions.DefinitionOf(call[3])!) + 1;
        var paths = new Dictionary<uint, uint[]>();
        for (int steps = 0; steps < 100; steps++)
        {
            var op = ops[pc++];
            uint V(int i) => values[op[i]];
            switch (op.OpCode)
            {
                case OpFunctionParameter: values[op[2]] = register; break;
                case OpLabel or (ushort)Op.SelectionMerge or OpAccessChain or OpCompositeConstruct: break;
                case (ushort)Op.ULessThan: values[op[2]] = V(3) < V(4) ? 1u : 0u; break;
                case (ushort)Op.UDiv: values[op[2]] = V(3) / V(4); break;
                case (ushort)Op.UMod: values[op[2]] = V(3) % V(4); break;
                case OpISub: values[op[2]] = V(3) - V(4); break;
                case OpBranchConditional:
                    pc = ops.IndexOf(definitions.DefinitionOf(op[V(1) == 1 ? 2 : 3])!);
                    break;
                case OpSwitch:
                    uint target = op[2];
                    for (int i = 3; i < op.WordCount; i += 2)
                        if (op[i] == V(1)) target = op[i + 1];
                    pc = ops.IndexOf(definitions.DefinitionOf(target)!);
                    break;
                case OpLoad:
                    var chain = definitions.DefinitionOf(op[3])!;
                    Assert.Equal(Assert.Single(ops, i => i.OpCode == OpVariable && i[3] == StorageClass.Uniform)[2], chain[3]);
                    paths.Add(op[2], chain.Words[4..].ToArray().Select(id => values[id]).ToArray());
                    break;
                case OpReturnValue:
                    var value = definitions.DefinitionOf(op[1])!;
                    if (value.OpCode == OpConstantNull)
                    {
                        Assert.Empty(paths);
                        return [];
                    }
                    if (value.OpCode == OpLoad) return [Assert.Single(paths).Value];
                    Assert.Equal(OpCompositeConstruct, value.OpCode);
                    Assert.Equal(4, paths.Count);
                    return value.Words[3..].ToArray().Select(id => paths[id]).ToArray();
                default: throw new InvalidOperationException($"Unexpected reader opcode {op.OpCode}");
            }
        }
        throw new InvalidOperationException("Reader never returned.");
    }

    private static SpirvModule InstanceReader(int stride, bool bytes = true, uint field = 6, uint lane = 3)
    {
        var input = MixedInstanceVertex(stride, bytes, field, lane);
        var result = new ConstantBufferStructurer().Rewrite(input.ToBytes(), InstanceSymbols(stride));
        ValidateIfAvailable(result, "spv1.0");
        var module = SpirvModule.Parse(result);
        var extract = Assert.Single(module.Instructions, i => i.OpCode == OpVectorExtractDynamic);
        Assert.Equal(72u, extract[2]);
        Assert.Equal(33u, extract[4]);
        Assert.Contains(module.Instructions, i => i.OpCode == OpFunctionCall && i[2] == extract[3] && i[4] == 32);
        Assert.Contains(module.Instructions, i => i.OpCode == OpFunctionCall && i[2] == 70 && i[4] == 24);
        return module;
    }

    private static SpirvModule FullInstanceReader(int stride, int arraySize, int serializedRegisters)
    {
        var input = MixedInstanceVertex(stride);
        var symbols = InstanceSymbols(stride, arraySize, serializedRegisters * 16);
        var result = new ConstantBufferStructurer().Rewrite(input.ToBytes(), symbols);
        ValidateIfAvailable(result, "spv1.0");
        return SpirvModule.Parse(result);
    }

    private static void AssertReaderStructure(SpirvModule module)
    {
        var ops = module.Instructions;
        int firstFunction = ops.FindIndex(i => i.OpCode == OpFunction);
        Assert.True(firstFunction > 0);
        Assert.DoesNotContain(ops.Skip(firstFunction), i => i.OpCode is OpTypeArray or OpTypeStruct or OpTypeVector
            or OpTypeMatrix or OpTypePointer or (ushort)Op.TypeFunction or OpConstant or OpConstantNull);

        foreach (var merge in ops.Where(i => i.OpCode == (ushort)Op.SelectionMerge))
        {
            int index = ops.IndexOf(merge);
            Assert.True(index + 1 < ops.Count);
            Assert.Contains(ops[index + 1].OpCode, new[] { OpBranchConditional, OpSwitch });
        }

        var definitions = ResultIdTable.Build(module);
        foreach (var op in ops.Where(i => i.OpCode is (ushort)Op.UDiv or (ushort)Op.UMod or OpISub))
        {
            Assert.Equal(op[1], definitions.DefinitionOf(op[3])![1]);
            Assert.Equal(op[1], definitions.DefinitionOf(op[4])![1]);
        }
        foreach (var op in ops.Where(i => i.OpCode == (ushort)Op.ULessThan))
        {
            Assert.Equal(definitions.DefinitionOf(op[3])![1], definitions.DefinitionOf(op[4])![1]);
        }
    }

    [Fact]
    public void ZeroTailDenseArrayDispatchesWithoutAnEmptyArray()
    {
        var module = FullInstanceReader(8, 512, 4096);
        var source = module.Instructions;
        Assert.DoesNotContain(source, i => i.OpCode == OpTypeArray && ConstantValueMap.Build(module).TryGetValue(i[3], out uint length) && length == 0);
        Assert.DoesNotContain(source, i => i.OpCode == OpMemberName && SpirvLiteral.ReadString(i.Words, 3).Contains("Unmapped", StringComparison.Ordinal));
        AssertReaderStructure(module);
        var loads = RegisterLoads(module, 4095);
        Assert.Equal(4, loads.Length);
        for (uint row = 0; row < 4; row++)
            Assert.Equal(new uint[] { 0, 511, 1, row, 3 }, loads[row]);
    }

    [Fact]
    public void SingleRegisterTailUsesTheFloat4MemberDirectly()
    {
        var module = FullInstanceReader(7, 585, 4095);
        var loads = RegisterLoads(module, 4095);
        Assert.Equal(new uint[] { 1 }, Assert.Single(loads));
        AssertReaderStructure(module);
    }

    [Fact]
    public void TwoPhysicalReadersAndNestedEntryControlFlowRemainStructured()
    {
        var module = MixedInstanceVertex(8, stereo: true);
        var ops = module.Instructions;
        var secondVectorChain = ops.Single(i => i.OpCode == OpAccessChain && i[3] == 51);
        secondVectorChain[5] = 24;
        uint scalarPointer = ops.Single(i => i.OpCode == OpTypePointer && i[2] == StorageClass.Uniform && i[3] == 3)[1];
        var store = ops.Single(i => i.OpCode == OpStore);
        uint scalarChain = module.AllocateId(), scalarValue = module.AllocateId();
        uint scalarVector = module.AllocateId(), scalarSum = module.AllocateId();
        ops.InsertRange(ops.IndexOf(store), [
            Instruction(module, OpAccessChain, scalarPointer, scalarChain, 51, 6, 32, 33),
            Instruction(module, OpLoad, 3, scalarValue, scalarChain),
            Instruction(module, OpCompositeConstruct, 4, scalarVector, scalarValue, scalarValue, scalarValue, scalarValue),
            Instruction(module, (ushort)Op.FAdd, 4, scalarSum, store[2], scalarVector),
        ]);
        store[2] = scalarSum;

        uint boolType = module.AllocateId(), condition = module.AllocateId();
        uint body = module.AllocateId(), merge = module.AllocateId();
        module.AppendType(Instruction(module, OpTypeBool, boolType));
        module.AppendType(Instruction(module, OpConstantTrue, boolType, condition));
        ops.InsertRange(ops.IndexOf(ops.Single(i => i.WordCount >= 3 && i[2] == 62)), [
            Instruction(module, (ushort)Op.SelectionMerge, merge, 0),
            Instruction(module, OpBranchConditional, condition, body, merge),
            Instruction(module, OpLabel, body),
        ]);
        int storeIndex = ops.IndexOf(store);
        ops.InsertRange(storeIndex + 1, [Instruction(module, OpBranch, merge), Instruction(module, OpLabel, merge)]);

        var result = new ConstantBufferStructurer().Rewrite(module.ToBytes(), TwoPhysicalSymbols());
        ValidateIfAvailable(result, "spv1.0");
        var rewritten = SpirvModule.Parse(result);
        var calls = rewritten.Instructions.Where(i => i.OpCode == OpFunctionCall).ToArray();
        Assert.Equal(4, calls.Length);
        Assert.Equal(2, calls.Select(i => i[3]).Distinct().Count());
        AssertReaderStructure(rewritten);
    }

    [Fact]
    public void SevenRegisterByteWrapCanChangeTheSelectedField()
    {
        var module = InstanceReader(7);
        uint j = unchecked(112u * 38347922u + 108u) >> 2;
        Assert.Equal(3u, j & 3);
        Assert.Equal(new uint[] { 0, 0, 4 }, Assert.Single(RegisterLoads(module, j >> 2)));
    }

    [Fact]
    public void SevenRegisterScalarWrapPreservesRegisterAndLane()
    {
        var module = InstanceReader(7, bytes: false, field: 0);
        uint j = unchecked(28u * 153391690u + 3u);
        Assert.Equal(3u, j & 3);
        Assert.Equal(new uint[] { 0, 0, 6 }, Assert.Single(RegisterLoads(module, j >> 2)));
    }

    [Theory]
    [InlineData(1u << 25)]
    [InlineData(1u << 27)]
    public void EightRegisterByteAndScalarConversionsHaveDifferentPeriods(uint instance)
    {
        uint fromBytes = unchecked(128 * instance + 108) >> 4;
        uint fromScalars = unchecked(32 * instance + 27) >> 2;
        var first = RegisterLoads(InstanceReader(8), fromBytes);
        var second = RegisterLoads(InstanceReader(8, bytes: false), fromScalars);
        Assert.Equal(new uint[] { 0, 0, 1, 0, 2 }, first[0]);
        if (instance == 1u << 25) Assert.Empty(second);
        else Assert.Equal(first, second);
    }

    [Theory]
    [InlineData(7)]
    [InlineData(8)]
    public void InstanceRegisterDispatchPreservesAuthoredAndTailBoundaries(int stride)
    {
        var module = InstanceReader(stride);
        uint end = (uint)stride * 2;
        foreach (uint r in new uint[] { 0, 13, 14, 15, 16, 4095, 4096, uint.MaxValue })
        {
            var loads = RegisterLoads(module, r);
            if (r >= 4096) Assert.Empty(loads);
            else if (r >= end) Assert.Equal(new uint[] { 1, r - end }, Assert.Single(loads));
            else if (stride == 7) Assert.Equal(new uint[] { 0, r / 7, r % 7 }, Assert.Single(loads));
            else Assert.Equal(new uint[] { 0, r / 8, r % 8 / 4, 0, r % 4 }, loads[0]);
        }
    }

    [Fact]
    public void WrappedMatrixReadsPreserveColumnAndComponentOrder()
    {
        var module = InstanceReader(8);
        for (uint r = 0; r < 16; r++)
        {
            var loads = RegisterLoads(module, r);
            Assert.Equal(4, loads.Length);
            for (uint row = 0; row < 4; row++)
                Assert.Equal(new uint[] { 0, r / 8, r % 8 / 4, row, r % 4 }, loads[row]);
        }
    }

    [Theory]
    [InlineData("source")]
    [InlineData("mask")]
    [InlineData("arithmetic")]
    [InlineData("wide")]
    [InlineData("failed-bound")]
    public void InstanceFallbackRejectsUnprovenScalarSplits(string defect)
    {
        var module = MixedInstanceVertex(7);
        var ops = module.Instructions;
        var defs = ResultIdTable.Build(module);
        var types = new SpirvTypeInterner(module);
        switch (defect)
        {
            case "source": defs.DefinitionOf(33)![3] = 22; break;
            case "mask": defs.DefinitionOf(33)![4] = types.InternUIntConstant(7); break;
            case "arithmetic": defs.DefinitionOf(37)!.OpCode = OpShiftRightArithmetic; break;
            case "wide":
                module.AppendType(Instruction(module, OpTypeInt, 85, 64, 0));
                defs.DefinitionOf(32)![1] = 85;
                break;
            case "failed-bound":
                uint bound = types.InternUIntConstant(0x10000000);
                var product = defs.DefinitionOf(34)!;
                ops.Insert(ops.IndexOf(product), Instruction(module, OpBitwiseAnd, 5, 85, 27, bound));
                product[4] = 85;
                break;
        }
        AssertInstanceFallbackRejected(module, InstanceSymbols(7));
    }

    [Theory]
    [InlineData("hole")]
    [InlineData("overlap")]
    [InlineData("partial")]
    [InlineData("padding")]
    [InlineData("float1")]
    [InlineData("float2")]
    [InlineData("float3")]
    [InlineData("escape")]
    [InlineData("memory")]
    public void InstanceFallbackRejectsIncompleteLayoutsAndUnsafeUses(string defect)
    {
        var module = MixedInstanceVertex(7);
        var symbols = InstanceSymbols(7);
        var buffer = symbols.ConstantBufferParameters[0];
        var body = buffer.StructParameters[0];
        var ops = module.Instructions;
        switch (defect)
        {
            case "hole": body.VectorMembers = [body.VectorMembers[0], .. body.VectorMembers.Skip(2)]; break;
            case "overlap": body.VectorMembers[1].Index = 0; break;
            case "partial": buffer.IsPartialCB = true; break;
            case "padding": body.VectorMembers[6].RowCount = 3; break;
            case "float1": body.VectorMembers[0].RowCount = 1; break;
            case "float2": body.VectorMembers[0].RowCount = 2; break;
            case "float3": body.VectorMembers[0].RowCount = 3; break;
            case "escape":
                ops.Insert(ops.FindIndex(i => i.OpCode == OpStore), Instruction(module, OpCopyObject, 11, 85, 60));
                break;
            case "memory":
                var load = ops.Single(i => i.OpCode == OpLoad && i[2] == 72);
                load.SetWords([MakeInstructionWord(OpLoad, 5), .. load.Words[1..], 1]); // Volatile
                break;
        }
        AssertInstanceFallbackRejected(module, symbols);
    }

    private static void AssertInstanceFallbackRejected(SpirvModule module, SerializedProgramData symbols)
    {
        var structurer = new ConstantBufferStructurer();
        var result = structurer.Rewrite(module.ToBytes(), symbols);
        Assert.False(structurer.LastRewriteApplied);
        Assert.Contains("rewrite validation failed", structurer.LastRewriteSummary);
        var ops = SpirvModule.Parse(result).Instructions;
        Assert.DoesNotContain(ops, i => i.OpCode == OpFunctionCall);
        Assert.Contains(ops, i => i.OpCode == OpAccessChain && i[2] == 62 && i[5] == 32 && i[6] == 33);
    }

    [Theory]
    [InlineData(7, 50)]
    [InlineData(8, 51)]
    public void StereoGlobalsAndInstanceStructRecoverTogether(int stride, uint model)
    {
        var symbols = InstanceSymbols(stride);
        var stereo = Stereo().ConstantBufferParameters[0];
        stereo.VectorParameters = [
            new("unity_StereoWorldSpaceCameraPos", ShaderParamType.Float, 1024, 2, 3),
            new("unity_StereoScaleOffset", ShaderParamType.Float, 1056, 2, 4)];
        symbols.ConstantBufferParameters.Add(stereo);
        symbols.BufferBindingParameters.Add(new("UnityStereoGlobals", 1));
        var result = EmitValidated(MixedInstanceVertex(stride, stereo: true).ToBytes(), symbols, model);
        Assert.Contains("[UnityStereoGlobals] using serialized size 1088 bytes (68 registers)", result.StructuringLog);
        Assert.Matches(@"unity_StereoMatrixVP\[2u?\] : packoffset\(c24\)", result.SourceCode);
        Assert.Matches(@"float3 unity_StereoWorldSpaceCameraPos\[2u?\] : packoffset\(c64\)", result.SourceCode);
        Assert.Matches(@"float4 unity_StereoScaleOffset\[2u?\] : packoffset\(c66\)", result.SourceCode);
        Assert.Contains(stride == 7 ? ".SH6" : ".WorldToObject", result.SourceCode);
        Assert.DoesNotMatch(@"\[4096u?\]", result.SourceCode);
        ValidateIfAvailable(result.FinalSpirv!, "spv1.0");
    }
}
