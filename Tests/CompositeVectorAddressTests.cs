using Ruri.ShaderTools.Binding;
using Ruri.ShaderTools.Pipeline.Frontend;
using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.Analysis;
using Ruri.ShaderTools.Spirv.ConstantBuffers;
using Xunit;
using static Ruri.ShaderTools.Spirv.SpvOpCode;

namespace Ruri.ShaderTools.Tests;

public sealed partial class StereoBufferTests
{
    // Hidden/TerrainEngine/GenerateNormalmap, ps_4_0, dynamicIndexed cb0[13].
    private static readonly byte[] TerrainDxbc = Convert.FromBase64String("""
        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
        AwAAACMAAAwyABAAAAAAANYFEAADAAAAAkAAAAMAAAADAAAAAAAAAAAAAACGABAAAwAAADIAAAvyABAAAwAAAEYe
        EAABAAAARoQgAAAAAAACAAAA5o4gAAAAAAACAAAARQAACfIAEAAEAAAARgAQAAMAAABGfhAAAAAAAABgEAAAAAAA
        RQAACfIAEAADAAAA5goQAAMAAABGfhAAAAAAAABgEAAAAAAAMgAADyIAEAAAAAAACgAQAAMAAAAKgCAGAAAAAAQA
        AAAaABAAAAAAABqAIAYAAAAABAAAABoAEAAAAAAAMgAADxIAEAAAAAAACgAQAAQAAAAKgCAGAAAAAAQAAAAKABAA
        AAAAABqAIAYAAAAABAAAAAoAEAAAAAAAMgAAChIAEAAAAAAACgAQAAAAAAABQAAAAAAAwCoAEIBBAAAAAAAAAAAA
        AAgSABAAAAAAADoAEIBBAAAAAAAAAAoAEAAAAAAAAAAABxIAEAAAAAAACgAQAAEAAAAKABAAAAAAADIAAAkSABAA
        AAAAABoAEAAAAAAAAUAAAAAAAEAKABAAAAAAAAAAAAdCABAAAgAAABoAEAABAAAACgAQAAAAAAA4AAAIMgAQAAAA
        AACGABAAAgAAAOaKIAAAAAAAAwAAADYAAAZSABAAAAAAAAYBEIBBAAAAAAAAADYAAAUiABAAAAAAAAFAAAAAAABB
        EAAAByIAEAAAAAAARgIQAAAAAABGAhAAAAAAAEQAAAUiABAAAQAAABoAEAAAAAAAOAAAB1IAEAABAAAABgIQAAAA
        AABWBRAAAQAAADIAAA9yIBAAAAAAAEYCEAABAAAAAkAAAAAAAD8AAIBAAAAAPwAAAAACQAAAAAAAPwAAAD8AAAA/
        AAAAADYAAAWCIBAAAAAAAAFAAAAAAIA/PgAAAQ==
        """);

    private static SerializedProgramData TerrainSymbols()
    {
        var symbols = Vectors("$Globals", 208,
            new("_MainTex_ST", ShaderParamType.Float, 32, 4),
            new("_TerrainNormalmapGenSize", ShaderParamType.Float, 48, 4),
            new("_TerrainTilesScaleOffsets", ShaderParamType.Float, 64, 9, 4));
        symbols.ConstantBufferParameters[0].NameIndex = 0;
        symbols.ConstantBufferParameters[0].IsPartialCB = true;
        symbols.ConstantBufferParameters.Add(new() { Name = "$Globals", NameIndex = -1, Size = 208 });
        return symbols;
    }

    [Theory]
    [InlineData(50u)]
    [InlineData(51u)]
    public void TerrainNormalmapRecoversCompositeVectorArray(uint model)
    {
        var result = EmitValidated(TerrainDxbc, TerrainSymbols(), model);
        Assert.Contains("using DXBC declaration (13 registers)", result.StructuringLog);
        Assert.DoesNotContain("Unstructured", result.SourceCode);
        Assert.DoesNotMatch(@"\[(?:4096|4083)u?\]", result.SourceCode);
        Assert.Contains("_MainTex_ST : packoffset(c2)", result.SourceCode);
        Assert.Contains("_TerrainNormalmapGenSize : packoffset(c3)", result.SourceCode);
        Assert.Matches(@"_TerrainTilesScaleOffsets\[9u?\] : packoffset\(c4\)", result.SourceCode);

        var module = SpirvModule.Parse(result.FinalSpirv!);
        var layout = ModuleLayout.Read(module);
        var block = Assert.Single(layout.Blocks, b => b.Binding == 0 && b.StorageClass == StorageClass.Uniform);
        var members = layout.MembersOf(block.StructType);
        Assert.Equal(new uint?[] { 0, 32, 48, 64 }, members.Select(m => m.Offset));
        var defs = ResultIdTable.Build(module);
        var constants = ConstantValueMap.Build(module);
        foreach (var (member, length) in new[] { (0, 2u), (3, 9u) })
        {
            var array = defs.DefinitionOf(members[member].Type)!;
            Assert.Equal(OpTypeArray, array.OpCode);
            Assert.Equal(length, constants.IdToValue[array[3]]);
            Assert.Contains(module.Instructions, i => i.OpCode == OpDecorate && i[1] == array[1]
                && i[2] == Decoration.ArrayStride && i[3] == 16);
        }

        // Inspect both operands consumed by each scalar read, including their common SSA source.
        var lanes = new List<uint>();
        foreach (var extract in module.Instructions.Where(i => i.OpCode == OpVectorExtractDynamic))
        {
            var call = defs.DefinitionOf(extract[3])!;
            Assert.Equal(OpFunctionCall, call.OpCode);
            var shift = defs.DefinitionOf(call[4])!;
            var mask = defs.DefinitionOf(extract[4])!;
            if (shift.OpCode == OpConstant) continue;
            Assert.Equal(OpShiftRightLogical, shift.OpCode);
            Assert.Equal(2u, constants.IdToValue[shift[4]]);
            Assert.Equal(OpBitwiseAnd, mask.OpCode);
            Assert.Equal(shift[3], mask[3]);
            Assert.Equal(3u, constants.IdToValue[mask[4]]);
            var scalar = defs.DefinitionOf(shift[3])!;
            Assert.Equal(OpShiftRightLogical, scalar.OpCode);
            Assert.Equal(2u, constants.IdToValue[scalar[4]]);
            var add = defs.DefinitionOf(scalar[3])!;
            lanes.Add(constants.IdToValue[add[4]]);
        }
        Assert.Equal(Enumerable.Repeat(0u, 8).Concat(Enumerable.Repeat(4u, 8)), lanes.Order());

        foreach (uint idx in new uint[] { 0, 1, 8, 9, 4091, 4092, 0x0ffffffb, 0x0ffffffc, 0x0ffffffd,
                     0x0ffffffe, 0x0fffffff, 0x10000000, 0x10000008, 0xfffffffe, 0xffffffff })
        {
            uint r = unchecked(16u * idx + 64u) >> 4;
            var loads = RegisterLoads(module, r);
            if (r >= 13) Assert.Empty(loads);
            else Assert.Equal(r switch
            {
                0 or 1 => new uint[] { 0, r },
                2 or 3 => [r - 1],
                _ => [3, r - 4],
            }, Assert.Single(loads));
        }
    }

    private static SpirvModule CompositeVertex(uint lane = 1)
    {
        var module = ShiftedVertex(16, 64 + lane * 4, 2);
        var product = module.Instructions.Single(i => i.OpCode == OpIMul);
        uint three = new SpirvTypeInterner(module).InternUIntConstant(3);
        module.Instructions.InsertRange(module.Instructions.IndexOf(product), [
            Instruction(module, OpLoad, 5, 36, 18),
            Instruction(module, OpIMul, 5, 37, 36, three),
            Instruction(module, OpIAdd, 5, 38, 22, 37),
        ]);
        product[3] = 38;
        SplitScalarRead(module);
        return module;
    }

    [Theory]
    [InlineData(0u, null)]
    [InlineData(1u, 12)]
    [InlineData(2u, 14)]
    [InlineData(3u, null)]
    public void UnconfirmedVectorExtentKeepsPhysicalTail(uint lane, int? declaration)
    {
        var input = CompositeVertex(lane);
        var symbols = TerrainSymbols();
        if (lane % 2 == 0) symbols.ConstantBufferParameters.Reverse();
        var result = new ConstantBufferStructurer().Rewrite(input.ToBytes(), symbols,
            declaration.HasValue ? _ => declaration : null);
        SpirvValidation.AssertValid(result, "composite backing");
        var module = SpirvModule.Parse(result);
        Assert.Equal(new uint[] { 4, 0 }, Assert.Single(RegisterLoads(module, 13)));
        Assert.Equal(new uint[] { 4, 4082 }, Assert.Single(RegisterLoads(module, 4095)));
        Assert.Empty(RegisterLoads(module, 4096));
        Assert.Equal(33u, Assert.Single(module.Instructions, i => i.OpCode == OpVectorExtractDynamic)[4]);
    }

    [Theory]
    [InlineData("mask")]
    [InlineData("source")]
    [InlineData("arithmetic")]
    [InlineData("stride")]
    [InlineData("offset")]
    [InlineData("bound")]
    [InlineData("partial")]
    [InlineData("conflict")]
    [InlineData("overlap")]
    [InlineData("short")]
    [InlineData("memory")]
    [InlineData("escape")]
    public void CompositeVectorFallbackRejectsUnsafeReads(string defect)
    {
        var module = CompositeVertex();
        var symbols = TerrainSymbols();
        var buffer = symbols.ConstantBufferParameters[0];
        var ops = module.Instructions;
        var defs = ResultIdTable.Build(module);
        var types = new SpirvTypeInterner(module);
        switch (defect)
        {
            case "mask": defs.DefinitionOf(33)![4] = types.InternUIntConstant(7); break;
            case "source": defs.DefinitionOf(33)![3] = 22; break;
            case "arithmetic": defs.DefinitionOf(26)!.OpCode = OpShiftRightArithmetic; break;
            case "stride": defs.DefinitionOf(25)![4] = types.InternUIntConstant(32); break;
            case "offset": defs.DefinitionOf(24)![4] = types.InternUIntConstant(80); break;
            case "bound":
                uint mask = types.InternUIntConstant(0x10000000);
                var product = defs.DefinitionOf(25)!;
                ops.Insert(ops.IndexOf(product), Instruction(module, OpBitwiseAnd, 5, 39, 38, mask));
                product[3] = 39;
                break;
            case "partial": symbols.ConstantBufferParameters.RemoveAt(1); break;
            case "conflict": symbols.ConstantBufferParameters[1].Size = 192; break;
            case "overlap": buffer.VectorParameters[1].Index = 32; break;
            case "short": buffer.VectorParameters[0].RowCount = 3; break;
            case "memory": defs.DefinitionOf(35)!.SetWords([MakeInstructionWord(OpLoad, 5), 3, 35, 60, 1]); break;
            case "escape": ops.Insert(ops.FindIndex(i => i.OpCode == OpStore), Instruction(module, OpCopyObject, 11, 39, 60)); break;
        }
        var structurer = new ConstantBufferStructurer();
        var result = structurer.Rewrite(module.ToBytes(), symbols, _ => 13);
        Assert.False(structurer.LastRewriteApplied);
        Assert.DoesNotContain(SpirvModule.Parse(result).Instructions, i => i.OpCode == OpFunctionCall);
    }

    [Fact]
    public void OnlyAnUnambiguousDynamicDxbcDeclarationSuppliesExtent()
    {
        Assert.Equal(13, DxbcConstantBuffer.DynamicRegisterCount(TerrainDxbc, 0));
        Assert.Null(DxbcConstantBuffer.DynamicRegisterCount(TerrainDxbc, 1));
        var words = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(TerrainDxbc).ToArray();
        int declaration = Array.IndexOf(words, 0x04000859u);
        foreach (var (offset, value) in new (int, uint)[] { (0, 0x04000059), (0, 0x84000859),
                     (1, 0x00208e47), (3, 0), (3, 4097), (4, 0) })
        {
            var copy = words.ToArray();
            copy[declaration + offset] = value;
            Assert.Null(DxbcConstantBuffer.DynamicRegisterCount(SpirvLiteral.WordsToBytes(copy), 0));
        }
        Array.Copy(words, declaration, words, declaration + 7, 4);
        Assert.Null(DxbcConstantBuffer.DynamicRegisterCount(SpirvLiteral.WordsToBytes(words), 0));
    }
}
