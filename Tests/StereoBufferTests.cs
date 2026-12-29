using Ruri.ShaderTools.Binding;
using Ruri.ShaderTools.Pipeline.Backend;
using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.Analysis;
using Ruri.ShaderTools.Spirv.ConstantBuffers;
using Xunit;
using static Ruri.ShaderTools.Spirv.SpvOpCode;

namespace Ruri.ShaderTools.Tests;

public sealed partial class StereoBufferTests
{
    // FXC /T vs_5_0 /Qstrip_reflect /Qstrip_debug. Keep the actual dynamicIndexed
    // declaration and bfi instruction even on machines without the Windows SDK.
    // cbuffer UnityStereoGlobals : register(b3) {
    //     column_major float4x4 unity_StereoMatrixVP[2] : packoffset(c24);
    //     float4 tail[36] : packoffset(c32);
    // };
    // float4 main(uint id:SV_InstanceID, float4 pos:POSITION) : SV_Position {
    //     return mul(unity_StereoMatrixVP[id & 1], pos);
    // }
    private static readonly byte[] VertexDxbc = Convert.FromBase64String("""
        RFhCQxrJsYYeTjG0iOSXNkfoMikBAAAA+AEAAAMAAAAsAAAAhAAAALgAAABJU0dOUAAAAAIAAAAIAAAAOAAAAAAA
        AAAIAAAAAQAAAAAAAAABAQAARgAAAAAAAAAAAAAAAwAAAAEAAAAPDwAAU1ZfSW5zdGFuY2VJRABQT1NJVElPTgCr
        T1NHTiwAAAABAAAACAAAACAAAAAAAAAAAQAAAAMAAAAAAAAADwAAAFNWX1BPU0lUSU9OAFNIRVg4AQAAUAABAE4A
        AABqCAABWQgABEaOIAADAAAAIAAAAGAAAAQSEBAAAAAAAAgAAABfAAAD8hAQAAEAAABnAAAE8iAQAAAAAAABAAAA
        aAAAAgIAAACMAAALEgAQAAAAAAABQAAAAQAAAAFAAAACAAAAChAQAAAAAAABQAAAAAAAADgAAAryABAAAQAAAFYV
        EAABAAAARo4gBgMAAAAZAAAACgAQAAAAAAAyAAAM8gAQAAEAAABGjiAGAwAAABgAAAAKABAAAAAAAAYQEAABAAAA
        Rg4QAAEAAAAyAAAM8gAQAAEAAABGjiAGAwAAABoAAAAKABAAAAAAAKYaEAABAAAARg4QAAEAAAAyAAAM8iAQAAAA
        AABGjiAGAwAAABsAAAAKABAAAAAAAPYfEAABAAAARg4QAAEAAAA+AAAB
        """);

    private static SerializedProgramData Stereo(int size = 1088, bool partial = false) => new()
    {
        BufferBindingParameters = [new("UnityStereoGlobals", 3)],
        ConstantBufferParameters = [new()
        {
            Name = "UnityStereoGlobals", Size = size, IsPartialCB = partial,
            MatrixParameters = [new("unity_StereoMatrixVP", ShaderParamType.Float, 384, 2, 4, 4)],
        }],
    };

    private static DecompileResult Emit(byte[] binary, SerializedProgramData symbols, uint model = 50)
    {
        using var decompiler = new ShaderDecompiler();
        var result = decompiler.Decompile(binary, new DecompileOptions
        {
            Symbols = symbols, ShaderModel = model, KeepIntermediates = true,
        });
        Assert.True(result.Success, result.ErrorMessage);
        return result;
    }

    private static DecompileResult EmitValidated(byte[] binary, SerializedProgramData symbols, uint model = 50)
    {
        var result = SpirvValidation.RunWithEmission(binary, new DecompileOptions
        {
            Symbols = symbols, ShaderModel = model, KeepIntermediates = true,
        }, out _);
        Assert.True(result.Success, result.ErrorMessage);
        return result;
    }

    [Fact]
    public void DxbcRecoversTheStereoBindingMatrixAndMaskedEye()
    {
        var result = EmitValidated(VertexDxbc, Stereo());
        string source = result.SourceCode!;
        Assert.Contains("cbuffer UnityStereoGlobals : register(b3)", source);
        Assert.Matches(@"column_major float4x4 unity_StereoMatrixVP\[2u?\] : packoffset\(c24\)", source);
        Assert.Matches(@"unity_StereoMatrixVP\[\w+ & 1u\]", source);
        Assert.DoesNotContain("4064", source);
        Assert.DoesNotContain("4096", source);
        Assert.DoesNotContain("spvBitfieldInsert", source);
        Assert.Contains(": SV_InstanceID", source);
        Assert.DoesNotContain("SPIRV_Cross_VertexInfo", source);
        Assert.DoesNotContain("BaseInstance", source);

        var module = SpirvModule.Parse(result.FinalSpirv!);
        var layout = ModuleLayout.Read(module);
        var block = Assert.Single(layout.Blocks);
        Assert.Equal(3, block.Binding);
        var members = layout.MembersOf(block.StructType);
        Assert.Equal(new uint?[] { 0, 384, 512 }, members.Select(m => m.Offset));
        Assert.Equal("unity_StereoMatrixVP", members[1].Name);
        var definitions = ResultIdTable.Build(module);
        var constants = ConstantValueMap.Build(module);
        var arrays = members.Select(m => definitions.DefinitionOf(m.Type)!).ToArray();
        Assert.All(arrays, array => Assert.Equal(OpTypeArray, array.OpCode));
        Assert.Equal(new uint[] { 24, 2, 36 }, arrays.Select(a => constants.IdToValue[a[3]]));
        Assert.Equal(OpTypeMatrix, definitions.DefinitionOf(arrays[1][2])!.OpCode);
        Assert.Contains(module.Instructions, i => i.OpCode == OpDecorate && i[1] == arrays[1][1]
            && i[2] == Decoration.ArrayStride && i[3] == 64);
        Assert.Contains(module.Instructions, i => i.OpCode == OpMemberDecorate && i[1] == block.StructType
            && i[2] == 1 && i[3] == Decoration.MatrixStride && i[4] == 16);
    }

    [Theory]
    [InlineData(50)]
    [InlineData(51)]
    public void UniformEyeDxbcRecoversBothScalarAndVectorViewsOfStereoGlobals(uint model)
    {
        // Minimal vs_5_0 reproduction of the VertexLit aliasing pattern.
        // r = asuint(cb4[0].x) << 2
        // position = cb3[r+8] * cb3[r+16].yyyy + cb3[r+24]
        var dxbc = Convert.FromBase64String("""
            RFhCQwAAAAAAAAAAAAAAAAAAAAABAAAAOAEAAAMAAAAsAAAAPAAAAHAAAABJU0dOCAAAAAAAAAAIAAAAT1NHTiwA
            AAABAAAACAAAACAAAAAAAAAAAQAAAAMAAAAAAAAADwAAAFNWX1BPU0lUSU9OAFNIRVjAAAAAUAABADAAAABZCAAE
            Ro4gAAMAAAAgAAAAWQAABEaOIAAEAAAAAQAAAGcAAATyIBAAAAAAAAEAAABoAAACAgAAACkAAAgSABAAAAAAAAqA
            IAAEAAAAAAAAAAFAAAACAAAAOAAADfIAEAABAAAARo4gBgMAAAAIAAAACgAQAAAAAABWhSAGAwAAABAAAAAKABAA
            AAAAAAAAAAryIBAAAAAAAEYOEAABAAAARo4gBgMAAAAYAAAACgAQAAAAAAA+AAAB
            """);
        var symbols = Stereo();
        symbols.BufferBindingParameters.Add(new("UnityStereoEyeIndex", 4));
        symbols.ConstantBufferParameters.Add(new("UnityStereoEyeIndex", [],
            [new("unity_StereoEyeIndex", ShaderParamType.Int, 0, 1)], [], 16));
        symbols.ConstantBufferParameters[0].MatrixParameters =
        [
            new("unity_StereoMatrixV", ShaderParamType.Float, 128, 2, 4, 4),
            new("unity_StereoMatrixInvV", ShaderParamType.Float, 256, 2, 4, 4),
            .. symbols.ConstantBufferParameters[0].MatrixParameters,
        ];

        var result = EmitValidated(dxbc, symbols, model);
        Assert.Contains("[UnityStereoGlobals] using serialized size 1088 bytes (68 registers)", result.StructuringLog);
        Assert.Contains("int unity_StereoEyeIndex : packoffset(c0)", result.SourceCode);
        Assert.DoesNotContain("4096", result.SourceCode);
        var module = SpirvModule.Parse(result.FinalSpirv!);
        var layout = ModuleLayout.Read(module);
        var stereo = Assert.Single(layout.Blocks, b => b.Binding == 3);
        var members = layout.MembersOf(stereo.StructType);
        Assert.Equal(new uint?[] { 0, 128, 256, 384, 512 }, members.Select(m => m.Offset));
        var constants = ConstantValueMap.Build(module);
        var defs = ResultIdTable.Build(module);
        Assert.Equal(new uint[] { 8, 2, 2, 2, 36 },
            members.Select(m => constants.IdToValue[defs.DefinitionOf(m.Type)![3]]));
        foreach (var (matrix, slot) in new[] { ("V", 8), ("InvV", 16), ("VP", 24) })
            Assert.Matches($@"column_major float4x4 unity_StereoMatrix{matrix}\[2u?\] : packoffset\(c{slot}\)", result.SourceCode);
        Assert.Contains(module.Instructions, i => i.OpCode == OpBitwiseAnd && constants.IdToValue[i[4]] == 0x03ffffff);
        Assert.DoesNotContain(module.Instructions, i => i.OpCode == OpShiftRightLogical);
    }

    [Theory]
    [InlineData(3, 4, 50)]
    [InlineData(4, 3, 50)]
    [InlineData(2, 4, 50)]
    [InlineData(3, 3, 50)]
    [InlineData(4, 4, 51)]
    public void DynamicMatrixRegisterAndLaneRecoverTheSameBytes(int rows, int columns, uint model)
    {
        // Lane zero of the last register is M[0][columns-1]. A transposed
        // access is still in bounds on a square matrix, but reads different bytes.
        var symbols = Vectors("Views", (4 + 2 * columns) * 16);
        symbols.ConstantBufferParameters[0].MatrixParameters =
            [new("Transforms", ShaderParamType.Float, 64, 2, rows, columns)];
        var result = Emit(FlatVertex(slot: (uint)(4 + columns - 1), indexed: true, mask: 1,
            stride: (uint)columns, lane: 0), symbols, model);
        Assert.Contains($"column_major float{rows}x{columns} Transforms[2", result.SourceCode);

        var module = SpirvModule.Parse(result.FinalSpirv!);
        var definitions = ResultIdTable.Build(module);
        var constants = ConstantValueMap.Build(module);
        var matrix = Assert.Single(module.Instructions, i => i.OpCode == OpTypeMatrix);
        var array = Assert.Single(module.Instructions, i => i.OpCode == OpTypeArray && i[2] == matrix[1]);
        Assert.Contains(module.Instructions, i => i.OpCode == OpDecorate && i[1] == array[1]
            && i[2] == Decoration.ArrayStride && i[3] == (uint)columns * 16);
        Assert.Equal((uint)rows, matrix[3]);
        Assert.Equal((uint)columns, definitions.DefinitionOf(matrix[2])![3]);
        var chain = Assert.Single(module.Instructions, i => i.OpCode == OpAccessChain);
        Assert.Equal(8, chain.WordCount);
        Assert.Equal(OpBitwiseAnd, definitions.DefinitionOf(chain[5])!.OpCode);
        Assert.Equal(0u, constants.IdToValue[chain[6]]);
        Assert.Equal((uint)columns - 1, constants.IdToValue[chain[7]]);
    }

    [Theory]
    [InlineData(3, 50)]
    [InlineData(4, 51)]
    public void WholeRegisterGathersOneColumnInLaneOrder(int columns, uint model)
    {
        var symbols = Vectors("Views", (4 + 2 * columns) * 16);
        symbols.ConstantBufferParameters[0].MatrixParameters =
            [new("Transforms", ShaderParamType.Float, 64, 2, 4, columns)];
        var result = Emit(FlatVertex(slot: (uint)(4 + columns + 1)), symbols, model);
        var module = SpirvModule.Parse(result.FinalSpirv!);
        var definitions = ResultIdTable.Build(module);
        var constants = ConstantValueMap.Build(module);
        var output = Assert.Single(module.Instructions, i => i.OpCode == OpStore);
        var vector = definitions.DefinitionOf(output[2])!;
        Assert.Equal(OpCompositeConstruct, vector.OpCode);
        Assert.Equal(7, vector.WordCount);
        for (int lane = 0; lane < 4; lane++)
        {
            var load = definitions.DefinitionOf(vector[3 + lane])!;
            var read = definitions.DefinitionOf(load[3])!;
            Assert.Equal(OpAccessChain, read.OpCode);
            Assert.Equal(new uint[] { 1, 1, (uint)lane, 1 },
                read.Words[4..].ToArray().Select(id => constants.IdToValue[id]));
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void MatrixInOffsetStructArrayUsesElementRelativeRegisters(bool dynamic)
    {
        var symbols = Vectors("Views", 160);
        symbols.ConstantBufferParameters[0].StructParameters =
            [new("Items", 64, 2, 48, [], [new("Transform", ShaderParamType.Float, 64, 4, 3)])];
        var result = Emit(FlatVertex(slot: dynamic ? 6u : 9u, indexed: dynamic, mask: 1, stride: 3, lane: 1), symbols);
        Assert.Contains("column_major float4x3 Transform", result.SourceCode);
        var module = SpirvModule.Parse(result.FinalSpirv!);
        var constants = ConstantValueMap.Build(module);
        var read = Assert.Single(module.Instructions, i => i.OpCode == OpAccessChain);
        // Items[eye].Transform[1][2], where Items begins at c4.
        Assert.Equal(9, read.WordCount);
        Assert.Equal(1u, constants.IdToValue[read[4]]);
        if (dynamic) Assert.Equal(OpBitwiseAnd, ResultIdTable.Build(module).DefinitionOf(read[5])!.OpCode);
        else Assert.Equal(1u, constants.IdToValue[read[5]]);
        Assert.Equal(new uint[] { 0, 1, 2 }, read.Words[6..].ToArray().Select(id => constants.IdToValue[id]));
    }

    [Theory]
    [InlineData(50)]
    [InlineData(51)]
    [InlineData(60)]
    public void DxbcDrawIdsAreLoweredOnlyForEmission(uint model)
    {
        var result = SpirvValidation.RunWithEmission(VertexDxbc, new DecompileOptions
        {
            Symbols = Stereo(), ShaderModel = model, KeepIntermediates = true,
        }, out var emission);
        Assert.True(result.Success, result.ErrorMessage);
        Assert.DoesNotContain(SpirvModule.Parse(emission).Instructions, i => i.OpCode == OpDecorate &&
            i[2] == Decoration.BuiltIn && i[3] == (uint)Silk.NET.SPIRV.BuiltIn.BaseInstance);
        Assert.Contains(": SV_InstanceID", result.SourceCode);
        Assert.DoesNotContain("SPIRV_Cross_VertexInfo", result.SourceCode);
        Assert.DoesNotContain("BaseInstance", result.SourceCode);
        Assert.Equal(result.SpirvAfterSymbolInjection, result.FinalSpirv);
        var module = SpirvModule.Parse(result.FinalSpirv!);
        Assert.Contains(module.Instructions, i => i.OpCode == OpDecorate && i[2] == Decoration.BuiltIn
            && i[3] == (uint)Silk.NET.SPIRV.BuiltIn.BaseInstance);
        Assert.Contains(module.Instructions, i => i.OpCode == OpISub);

        var native = Emit(result.SpirvAfterFrontend!, Stereo(), model);
        Assert.Contains("SPIRV_Cross_VertexInfo", native.SourceCode);
        Assert.Contains(" - uint(gl_BaseInstance", native.SourceCode);
    }

    [Fact]
    public void DefaultOptionsLowerAutoDetectedDxbcDrawIds()
    {
        using var decompiler = new ShaderDecompiler();
        var result = decompiler.Decompile(VertexDxbc, new DecompileOptions());
        Assert.True(result.Success, result.ErrorMessage);
        Assert.Contains(": SV_InstanceID", result.SourceCode);
        Assert.DoesNotContain("SPIRV_Cross_VertexInfo", result.SourceCode);
        Assert.DoesNotContain("BaseInstance", result.SourceCode);
    }

    [Fact]
    public void MirroredLayerWriteRetiresOnlyTheLocationOutput()
    {
        var dxbc = VertexDxbc.ToArray();
        int output = dxbc.AsSpan().IndexOf("OSGN"u8) + 16;
        dxbc[output + 8] = 4;  // D3D_NAME_RENDER_TARGET_ARRAY_INDEX
        dxbc[output + 12] = 1; // uint
        dxbc[output + 20] = 1; // register 0, component x
        var module = SpirvLiteral.WordsToBytes([
            SpirvModule.MagicNumber, 0x10500, 0, 16, 0,
            MakeInstructionWord(OpCapability, 2), 1,
            MakeInstructionWord(OpCapability, 2), (uint)Silk.NET.SPIRV.Capability.ShaderLayer,
            MakeInstructionWord(OpMemoryModel, 3), 0, 1,
            MakeInstructionWord(OpEntryPoint, 7), 0, 3, 0x6e69616d, 0, 12, 13,
            MakeInstructionWord(OpName, 3), 13, 0x61,
            MakeInstructionWord(OpDecorate, 4), 12, Decoration.BuiltIn, (uint)Silk.NET.SPIRV.BuiltIn.Layer,
            MakeInstructionWord(OpDecorate, 4), 13, Decoration.Location, 0,
            MakeInstructionWord(OpTypeVoid, 2), 1,
            MakeInstructionWord(OpTypeFunction, 3), 2, 1,
            MakeInstructionWord(OpTypeInt, 4), 5, 32, 0,
            MakeInstructionWord(OpTypePointer, 4), 6, StorageClass.Output, 5,
            MakeInstructionWord(OpVariable, 4), 6, 12, StorageClass.Output,
            MakeInstructionWord(OpVariable, 4), 6, 13, StorageClass.Output,
            MakeInstructionWord(OpConstant, 4), 5, 8, 0,
            MakeInstructionWord(OpFunction, 5), 1, 3, 0, 2,
            MakeInstructionWord(OpLabel, 2), 4,
            MakeInstructionWord(OpStore, 3), 13, 8,
            MakeInstructionWord(OpStore, 3), 12, 8,
            MakeInstructionWord(253, 1),
            MakeInstructionWord(OpFunctionEnd, 1),
        ]);
        var lowered = LegacyDx11LayerOutputLowering.Apply(module, dxbc, tessellationVertex: true);
        SpirvValidation.AssertValid(lowered, "Layer output");
        var ops = SpirvModule.Parse(lowered).Instructions;
        Assert.Equal(12u, Assert.Single(ops, i => i.OpCode == OpVariable)[2]);
        Assert.Equal(12u, Assert.Single(ops, i => i.OpCode == OpStore)[1]);
        Assert.Single(ops, i => i.OpCode == OpNop);
    }

    [Fact]
    public void VertexIndexCompensationUsesTheVertexSignatureAndLeavesItsInputIntact()
    {
        var dxbc = VertexDxbc.ToArray();
        int input = dxbc.AsSpan().IndexOf("ISGN"u8) + 8 + 8;
        dxbc[input + 8] = 6; // D3D_NAME_VERTEX_ID
        "SV_VertexID\0"u8.CopyTo(dxbc.AsSpan(dxbc.AsSpan().IndexOf("SV_InstanceID"u8)));
        var module = SpirvModule.Parse(Emit(VertexDxbc, Stereo()).SpirvAfterFrontend!);
        foreach (var i in module.Instructions.Where(i => i.OpCode == OpDecorate && i[2] == Decoration.BuiltIn))
        {
            if (i[3] == (uint)Silk.NET.SPIRV.BuiltIn.InstanceIndex) i[3] = (uint)Silk.NET.SPIRV.BuiltIn.VertexIndex;
            if (i[3] == (uint)Silk.NET.SPIRV.BuiltIn.BaseInstance) i[3] = (uint)Silk.NET.SPIRV.BuiltIn.BaseVertex;
        }
        byte[] original = module.ToBytes();
        var lowered = SpirvModule.Parse(LegacyDx11DrawIdLowering.Apply(original, dxbc));
        Assert.Equal(module.ToBytes(), original);
        Assert.DoesNotContain(lowered.Instructions, i => i.OpCode == OpISub);
        Assert.DoesNotContain(lowered.Instructions, i => i.OpCode == OpDecorate && i[2] == Decoration.BuiltIn
            && i[3] == (uint)Silk.NET.SPIRV.BuiltIn.BaseVertex);
    }

    [Theory]
    [InlineData("second-use")]
    [InlineData("group-decoration")]
    [InlineData("unused-input")]
    [InlineData("reversed")]
    [InlineData("different-builtin")]
    [InlineData("no-signature")]
    [InlineData("sm51")]
    public void CompensationRequiresExactInputsAndExclusiveUse(string mutation)
    {
        var module = SpirvModule.Parse(Emit(VertexDxbc, Stereo()).SpirvAfterFrontend!);
        var sub = module.Instructions.Single(i => i.OpCode == OpISub);
        var dxbc = VertexDxbc;
        switch (mutation)
        {
            case "second-use":
                module.Instructions.Single(i => i.OpCode == OpBitFieldInsert)[4] = sub[4];
                break;
            case "group-decoration":
                uint group = module.AllocateId();
                module.PrependDecorations([
                    module.CreateInstruction(OpDecorationGroup, [MakeInstructionWord(OpDecorationGroup, 2), group]),
                    module.CreateInstruction(OpGroupDecorate, [MakeInstructionWord(OpGroupDecorate, 3), group, sub[4]]),
                ]);
                break;
            case "unused-input":
                dxbc = VertexDxbc.ToArray();
                // ISGN header, signature header, first input's ReadWriteMask.
                dxbc[dxbc.AsSpan().IndexOf("ISGN"u8) + 8 + 8 + 21] = 0;
                break;
            case "reversed":
                (sub[3], sub[4]) = (sub[4], sub[3]);
                break;
            case "different-builtin":
                module.Instructions.Single(i => i.OpCode == OpDecorate && i[2] == Decoration.BuiltIn && i[3] == 4425)[3] = 4424;
                break;
            case "no-signature":
                dxbc = VertexDxbc.ToArray();
                dxbc[dxbc.AsSpan().IndexOf("ISGN"u8)] = (byte)'X';
                break;
            case "sm51":
                dxbc = VertexDxbc.ToArray();
                dxbc[dxbc.AsSpan().IndexOf("SHEX"u8) + 8] = 0x51;
                break;
        }
        byte[] bytes = module.ToBytes();
        Assert.Same(bytes, LegacyDx11DrawIdLowering.Apply(bytes, dxbc));
    }

    [Theory]
    [InlineData(0, false)]
    [InlineData(-16, false)]
    [InlineData(1087, false)]
    [InlineData(496, false)] // Does not cover the second matrix.
    [InlineData(65536, false)]
    [InlineData(65552, false)]
    [InlineData(1088, true)]
    public void MissingContradictoryPartialOrFullSizeKeepsFlatExtent(int size, bool partial)
    {
        var result = Emit(VertexDxbc, Stereo(size, partial));
        Assert.Matches(@"Unmapped_at_512\[4064u?\] : packoffset\(c32\)", result.SourceCode);
        Assert.Contains("float4x4 unity_StereoMatrixVP", result.SourceCode);
    }

    [Fact]
    public void ExplicitFlatArrayAndPrefixedBindingSurviveTheSameDrawPattern()
    {
        // The same bfi and c24..c27 accesses can be produced by a real
        // 64 KiB vector array. Its name, type and extent come from metadata.
        const string name = "type_Views";
        var symbols = Vectors(name, 65536, new VectorParameter("Rows", ShaderParamType.Float, 0, 4096, 4));
        symbols.BufferBindingParameters = [new(name, 3)];
        var source = Emit(VertexDxbc, symbols).SourceCode!;
        Assert.Contains("cbuffer type_Views : register(b3)", source);
        Assert.Matches(@"float4 Rows\[4096u?\] : packoffset\(c0\)", source);
        Assert.DoesNotContain("float4x4 Rows", source);
        Assert.Contains("& 1u", source);
    }

    [Fact]
    public void ASizeConflictBetweenMetadataRecordsKeepsTheOriginalExtent()
    {
        var symbols = Stereo();
        symbols.ConstantBufferParameters.Add(new() { Name = "UnityStereoGlobals", Size = 512 });
        var result = Emit(VertexDxbc, symbols);
        Assert.Matches(@"Unmapped_at_512\[4064u?\] : packoffset\(c32\)", result.SourceCode);
    }

    [Theory]
    [InlineData(0, 2, 1, 24, 24, 4, 1u)]
    [InlineData(28, 2, 1, 1, 25, 4, 1u)] // bit 2 of base is overwritten
    [InlineData(0, 3, 2, 3, 3, 8, 3u)]
    [InlineData(0, 2, 0, 0, 0, 1, null)]
    [InlineData(0, 31, 2, 0, 0, 1, null)]
    [InlineData(0, 2, 32, 0, 0, 1, null)]
    [InlineData(0, 2, 1, 4, 0, 1, null)] // overlapping OR is not addition
    public void BitFieldInsertPreservesOnlyProvenBits(uint basis, uint shift, uint width, uint or,
        int expectedOffset, int expectedStride, uint? expectedMask)
    {
        var module = SpirvModule.Parse(SpirvLiteral.WordsToBytes([
            SpirvModule.MagicNumber, 0x10000, 0, 10, 0,
            MakeInstructionWord(OpTypeInt, 4), 1, 32, 0,
            MakeInstructionWord(OpUndef, 3), 1, 2,
            MakeInstructionWord(OpConstant, 4), 1, 3, basis,
            MakeInstructionWord(OpConstant, 4), 1, 4, shift,
            MakeInstructionWord(OpConstant, 4), 1, 5, width,
            MakeInstructionWord(OpConstant, 4), 1, 6, or,
            MakeInstructionWord(OpBitFieldInsert, 7), 1, 7, 3, 2, 4, 5,
            MakeInstructionWord(OpBitwiseOr, 5), 1, 8, 7, 6,
        ]));
        Assert.True(SlotExpressionDecomposer.TryParse(8, ConstantValueMap.Build(module),
            ResultIdTable.Build(module), out var slot));
        Assert.Equal(expectedOffset, slot.ConstantRegisterOffset);
        Assert.Equal(expectedStride, slot.DynamicIndexStride);
        Assert.Equal(expectedMask, slot.IndexMask);
        if (expectedMask.HasValue) Assert.Equal(2u, slot.DynamicIndexId);
    }

    [Theory]
    [InlineData(24, 50, false, 0u)]
    [InlineData(25, 51, true, 3u)]
    [InlineData(26, 60, false, null)]
    [InlineData(27, 51, true, null)]
    public void AlignedMaskAfterShiftRecoversStereoMatrix(uint slot, uint model, bool reverse, uint? lane)
    {
        var symbols = Stereo();
        symbols.BufferBindingParameters = [new("UnityStereoGlobals", 0)];
        var result = Emit(FlatVertex(slot, indexed: true, mask: 4, lane: lane,
            shiftBeforeMask: 2, reverseMask: reverse), symbols, model);
        Assert.Contains("using serialized size 1088 bytes (68 registers)", result.StructuringLog);
        Assert.Matches(@"cbuffer UnityStereoGlobals : register\(b0(?:, space0)?\)", result.SourceCode);
        Assert.Matches(@"column_major float4x4 unity_StereoMatrixVP\[2u?\] : packoffset\(c24\)", result.SourceCode);
        Assert.DoesNotContain("4096", result.SourceCode);
        var module = SpirvModule.Parse(result.FinalSpirv!);
        var constants = ConstantValueMap.Build(module);
        var definitions = ResultIdTable.Build(module);
        var chains = module.Instructions.Where(i => i.OpCode == OpAccessChain).ToList();
        Assert.Equal(lane.HasValue ? 1 : 4, chains.Count);
        Assert.DoesNotContain(module.Instructions, i => i.OpCode is OpShiftLeftLogical or OpIAdd);
        Assert.Null(definitions.DefinitionOf(23)); // original register mask
        foreach (var chain in chains)
        {
            var eye = definitions.DefinitionOf(chain[5])!;
            Assert.Equal(OpBitwiseAnd, eye.OpCode);
            Assert.Equal(22u, eye[3]);
            Assert.Equal(1u, constants.IdToValue[eye[4]]);
            Assert.Equal(slot - 24, constants.IdToValue[chain[7]]);
            if (lane.HasValue) Assert.Equal(lane.Value, constants.IdToValue[chain[6]]);
        }
    }

    [Theory]
    [InlineData(2, 5, false, false)] // low bits set
    [InlineData(2, 4, true, false)]  // variable shift
    [InlineData(2, 4, false, true)]  // variable mask
    [InlineData(31, 0x80000000u, false, false)]
    [InlineData(32, 4, false, false)]
    public void UnprovenShiftMasksDoNotEstablishMatrixStride(uint bits, uint mask, bool variableShift, bool variableMask)
    {
        var module = SpirvModule.Parse(FlatVertex(24, indexed: true, mask: mask, shiftBeforeMask: bits));
        if (variableShift) module.Instructions.Single(i => i.OpCode == OpShiftLeftLogical)[4] = 22;
        if (variableMask) module.Instructions.Single(i => i.OpCode == OpBitwiseAnd)[4] = 22;
        Assert.True(SlotExpressionDecomposer.TryParse(24, ConstantValueMap.Build(module),
            ResultIdTable.Build(module), out var slot));
        Assert.Equal(1, slot.DynamicIndexStride);
        Assert.Null(slot.IndexMask);
    }

    [Fact]
    public void NonUInt32ShiftMaskDoesNotEstablishMatrixStride()
    {
        var module = SpirvModule.Parse(FlatVertex(24, indexed: true, mask: 4, shiftBeforeMask: 2));
        module.Instructions.Single(i => i.OpCode == OpTypeInt)[3] = 1;
        Assert.True(SlotExpressionDecomposer.TryParse(24, ConstantValueMap.Build(module),
            ResultIdTable.Build(module), out var slot));
        Assert.Null(slot.IndexMask);
        Assert.Equal(1, slot.DynamicIndexStride);
    }

    [Fact]
    public void ShiftMaskSpanningFourElementsCannotIndexTwoMatrices()
    {
        var symbols = Stereo();
        symbols.BufferBindingParameters = [new("UnityStereoGlobals", 0)];
        var result = Emit(FlatVertex(24, indexed: true, mask: 12, shiftBeforeMask: 2), symbols);
        Assert.Contains("rewrite validation failed", result.StructuringLog);
        Assert.DoesNotContain("float4x4 unity_StereoMatrixVP", result.SourceCode);
    }

    [Fact]
    public void BitfieldSpanningFourElementsCannotIndexTwoMatrices()
    {
        var module = SpirvModule.Parse(Emit(VertexDxbc, Stereo()).SpirvAfterFrontend!);
        var insert = module.Instructions.Single(i => i.OpCode == OpBitFieldInsert);
        insert[6] = insert[5]; // width = offset = 2
        var result = Emit(module.ToBytes(), Stereo());
        Assert.Contains("rewrite validation failed", result.StructuringLog);
        Assert.DoesNotContain("float4x4 unity_StereoMatrixVP", result.SourceCode);
    }

    [Fact]
    public void DeadSiblingOffsetsDoNotKeepSharedMatrixBitfieldAlive()
    {
        var module = SpirvModule.Parse(Emit(VertexDxbc, Stereo()).SpirvAfterFrontend!);
        var insert = module.Instructions.Single(i => i.OpCode == OpBitFieldInsert);
        var types = new SpirvTypeInterner(module);
        var offsets = module.Instructions.Where(i => i.OpCode == OpIAdd && i[3] == insert[2]).ToList();
        Assert.Equal(4, offsets.Count);
        offsets[0][4] = types.InternUIntConstant(8);
        // The frontend produced four unused offsets in addition to the real reads.
        for (uint offset = 8; offset < 12; offset++)
        {
            var unused = module.CreateInstruction(OpIAdd, [MakeInstructionWord(OpIAdd, 5),
                insert[1], module.AllocateId(), insert[2], types.InternUIntConstant(offset)]);
            module.Instructions.Insert(module.Instructions.IndexOf(insert) + 1, unused);
        }
        var symbols = Stereo();
        var stereo = symbols.ConstantBufferParameters[0];
        stereo.MatrixParameters = [.. stereo.MatrixParameters, new("unity_StereoMatrixV", ShaderParamType.Float, 128, 2, 4, 4)];
        var result = Emit(module.ToBytes(), symbols);
        Assert.Contains("unity_StereoMatrixV[", result.SourceCode);
        Assert.Contains("unity_StereoMatrixVP[", result.SourceCode);
        Assert.DoesNotContain("spvBitfieldInsert", result.SourceCode);
        var ops = SpirvModule.Parse(result.FinalSpirv!).Instructions;
        Assert.DoesNotContain(ops, i => i.OpCode is OpBitFieldInsert or OpIAdd);
        Assert.DoesNotContain(ops.TakeWhile(i => i.OpCode != OpFunction), i => i.OpCode == OpNop);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SplitRegisterAndComponentRetireOnlyUnannotatedAddressArithmetic(bool named)
    {
        var module = SpirvModule.Parse(FlatVertex(24, indexed: true, mask: 4, shiftBeforeMask: 2));
        var types = new SpirvTypeInterner(module);
        uint three = types.InternUIntConstant(3);
        uint pointer = types.InternUniformPointer(3);
        var chain = module.Instructions.Single(i => i.OpCode == OpAccessChain);
        var load = module.Instructions.Single(i => i.OpCode == OpLoad && i[3] == chain[2]);
        // j = register << 2. The scalar vectorizer splits j into j >> 2 and j & 3.
        var split = new List<SpirvInstruction>();
        void Binary(ushort op, uint id, uint left, uint right) => split.Add(module.CreateInstruction(op,
            [MakeInstructionWord(op, 5), 5, id, left, right]));
        Binary(OpShiftLeftLogical, 31, 24, 29);
        Binary(OpShiftRightLogical, 32, 31, 29);
        Binary(OpBitwiseAnd, 33, 31, three);
        Binary(OpIAdd, 34, 22, three); // unrelated unused computation
        module.Instructions.InsertRange(module.Instructions.IndexOf(chain), split);
        chain.SetWords([MakeInstructionWord(OpAccessChain, 7), pointer, 60, 50, 6, 32, 33]);
        load.SetWords([MakeInstructionWord(OpLoad, 4), 3, 35, 60]);
        module.Instructions.Insert(module.Instructions.IndexOf(load) + 1, module.CreateInstruction(OpCompositeConstruct,
            [MakeInstructionWord(OpCompositeConstruct, 7), 4, 70, 35, 35, 35, 35]));
        if (named) module.InsertDebugNames([SpirvDebugNames.CreateName(module, 33, "lane")]);
        var symbols = Stereo();
        symbols.BufferBindingParameters = [new("UnityStereoGlobals", 0)];
        var result = Emit(module.ToBytes(), symbols);
        var definitions = ResultIdTable.Build(SpirvModule.Parse(result.FinalSpirv!));
        Assert.Null(definitions.DefinitionOf(32));
        Assert.Equal(named, definitions.DefinitionOf(33) != null);
        Assert.Equal(named, definitions.DefinitionOf(31) != null);
        Assert.NotNull(definitions.DefinitionOf(34));
    }

    [Fact]
    public void ASharedBitfieldValueIsNotPrunedOrReplacedAtNonBufferUses()
    {
        var module = SpirvModule.Parse(Emit(VertexDxbc, Stereo()).SpirvAfterFrontend!);
        var insert = module.Instructions.Single(i => i.OpCode == OpBitFieldInsert);
        uint id = module.AllocateId();
        var bitcast = module.CreateInstruction(OpBitcast, [
            MakeInstructionWord(OpBitcast, 4), module.Instructions.Single(i => i.OpCode == OpTypeFloat)[1], id, insert[2],
        ]);
        module.Instructions.Insert(module.Instructions.IndexOf(insert) + 1, bitcast);
        module.Instructions.First(i => i.OpCode == OpStore)[2] = id;
        var result = Emit(module.ToBytes(), Stereo());
        Assert.Contains("spvBitfieldInsert(0u,", result.SourceCode);
        Assert.Contains("float4x4 unity_StereoMatrixVP", result.SourceCode);
    }

    [Theory]
    [InlineData(3)]
    [InlineData(5)]
    [InlineData(6)]
    public void AVariableBaseOffsetOrWidthIsOpaque(int operand)
    {
        var module = SpirvModule.Parse(Emit(VertexDxbc, Stereo()).SpirvAfterFrontend!);
        var insert = module.Instructions.Single(i => i.OpCode == OpBitFieldInsert);
        insert[operand] = insert[4];
        Assert.True(SlotExpressionDecomposer.TryParse(insert[2], ConstantValueMap.Build(module),
            ResultIdTable.Build(module), out var slot));
        Assert.Equal(insert[2], slot.DynamicIndexId);
        Assert.Equal(1, slot.DynamicIndexStride);
        Assert.Null(slot.IndexMask);
    }

    [Theory]
    [InlineData("UnityStereoEyeIndex", "UnityStereoEyeIndex")]
    [InlineData("Long_Custom_Uniform_Buffer_Name", "Long_Custom_Uniform_Buffer_Name")]
    [InlineData("type_Authored", "type_Authored")]
    [InlineData("$Globals", "type_Globals")]
    [InlineData("123 bad-name", "type_123_bad_name")]
    [InlineData("register", "type_register")]
    [InlineData("float4x4", "type_float4x4")]
    [InlineData("Texture2D", "type_Texture2D")]
    public void FallbackBlockWithoutAuthoredMembersStillHasASafeName(string binding, string expected)
    {
        var symbols = new SerializedProgramData { BufferBindingParameters = [new(binding, 0)] };
        var result = Emit(FlatVertex(), symbols);
        Assert.Contains($"cbuffer {expected} : register(b0)", result.SourceCode);
    }

    [Fact]
    public void GeneratedAliasesDoNotDisplaceExternalNamesOrOtherBindings()
    {
        var symbols = new SerializedProgramData
        {
            BufferBindingParameters = [new("Data", 0), new("type_Data", 1), new("Data", 2), new("buffer_Data", 3)],
        };
        var result = Emit(FlatVertex(blocks: 4), symbols);
        Assert.Contains("cbuffer Data : register(b0)", result.SourceCode);
        Assert.Contains("cbuffer type_Data : register(b1)", result.SourceCode);
        Assert.Contains("cbuffer Data_b2 : register(b2)", result.SourceCode);
        Assert.Contains("cbuffer buffer_Data : register(b3)", result.SourceCode);
    }

    [Fact]
    public void SharedStructCannotInheritOneOfItsVariablesAsTheBlockName()
    {
        var symbols = new SerializedProgramData { BufferBindingParameters = [new("First", 0), new("Second", 1)] };
        var result = Emit(FlatVertex(blocks: 2, shared: true), symbols);
        // The shared type keeps its fallback alias. SPIRV-Cross uses the
        // second variable's own name to distinguish the second declaration.
        Assert.Contains("cbuffer type_First : register(b0)", result.SourceCode);
        Assert.Contains("cbuffer Second : register(b1)", result.SourceCode);
    }

    [Fact]
    public void RestoredMemberWinsOverCollidingBlockName()
    {
        var result = Emit(FlatVertex(), Vectors("Conflict", 16, new VectorParameter("Conflict", ShaderParamType.Float, 0, 4)));
        Assert.Contains("float4 Conflict : packoffset(c0)", result.SourceCode);
        Assert.DoesNotContain("cbuffer Conflict ", result.SourceCode);
    }

    [Fact]
    public void AGeneratedFlattenedNameCannotHideAnAuthoredGlobal()
    {
        var symbols = Vectors("Params", 64, new VectorParameter("buffer_Params_Unmapped", ShaderParamType.Float, 0, 4));
        var source = Emit(FlatVertex(), symbols).SourceCode;
        Assert.Contains("float4 buffer_Params_Unmapped : packoffset(c0)", source);
        Assert.Matches(@"float4 buffer_Params_\d+_Unmapped\[3u?\] : packoffset\(c1\)", source);
    }

    [Fact]
    public void GlobalsKeepTheirExternallyBoundMembers()
    {
        var symbols = Vectors("$Globals", 16, new VectorParameter("_Tint", ShaderParamType.Float, 0, 4));
        var source = Emit(FlatVertex(), symbols).SourceCode;
        Assert.Contains("cbuffer type_Globals : register(b0)", source);
        Assert.Contains("float4 _Tint : packoffset(c0)", source);
    }

    [Fact]
    public void HolesAndTailAreIndependentOfWhichFieldWasRead()
    {
        var symbols = Vectors("PerView", 160,
            new("Start", ShaderParamType.Float, 0, 4), new("End", ShaderParamType.Float, 96, 4));
        var source = Emit(FlatVertex(slot: 3), symbols).SourceCode;
        Assert.Contains("cbuffer PerView : register(b0)", source);
        Assert.Contains("float4 Start : packoffset(c0)", source);
        Assert.Matches(@"Unmapped\[5u?\] : packoffset\(c1\)", source);
        Assert.Contains("float4 End : packoffset(c6)", source);
        Assert.Matches(@"Unmapped_at_112\[3u?\] : packoffset\(c7\)", source);
    }

    [Theory]
    [InlineData(7, false, null, 7)] // Last valid register.
    [InlineData(8, false, null, 4095)] // Static read in the missing tail.
    [InlineData(4, true, 3, 7)]
    [InlineData(5, true, 3, 4095)] // Bounded but crosses the proposed end.
    [InlineData(1, true, null, 4095)] // Unknown dynamic index into a hole.
    public void SerializedSizeMustCoverEveryRead(int slot, bool indexed, int? mask, int tail)
    {
        var symbols = Vectors("Params", 128, new VectorParameter("Header", ShaderParamType.Float, 0, 4));
        var result = Emit(FlatVertex(slot: (uint)slot, indexed: indexed, mask: (uint?)mask), symbols);
        Assert.Matches($@"Unmapped\[{tail}u?\] : packoffset\(c1\)", result.SourceCode);
    }

    [Theory]
    [InlineData(uint.MaxValue, null)]
    [InlineData(0u, 2u)] // Non-contiguous low bits still supply an upper bound.
    [InlineData(1u, 1u)] // The constant term also counts.
    public void KnownOutOfRangeReadCannotBecomeAnIndexIntoTheFirstArray(uint slot, uint? mask)
    {
        var symbols = Vectors("Views", 32, new VectorParameter("Values", ShaderParamType.Float, 0, 2, 4));
        var result = Emit(FlatVertex(slot: slot, indexed: mask.HasValue, mask: mask), symbols);
        Assert.Contains("rewrite validation failed", result.StructuringLog);
        Assert.DoesNotContain("float4 Values[2]", result.SourceCode);
    }

    [Fact]
    public void AShortMatrixCannotSupplyThePaddingLane()
    {
        var symbols = Vectors("Views", 128);
        symbols.ConstantBufferParameters[0].MatrixParameters =
            [new("Transforms", ShaderParamType.Float, 0, 2, 3, 4)];
        var result = Emit(FlatVertex(slot: 3, indexed: true, mask: 1, stride: 4, lane: 3), symbols);
        Assert.Contains("rewrite validation failed", result.StructuringLog);
        Assert.DoesNotContain("float3x4 Transforms", result.SourceCode);
    }

    [Fact]
    public void AnIndependentVectorIndexUsesItsOwnDeclaredArray()
    {
        var symbols = Vectors("Views", 192, new VectorParameter("Origins", ShaderParamType.Float, 128, 2, 4));
        symbols.ConstantBufferParameters[0].MatrixParameters =
            [new("Transforms", ShaderParamType.Float, 0, 2, 4, 4)];
        var source = Emit(FlatVertex(slot: 8, indexed: true), symbols).SourceCode;
        Assert.Matches(@"float4 Origins\[2u?\] : packoffset\(c8\)", source);
        Assert.Matches(@"Unmapped\[2u?\] : packoffset\(c10\)", source);
    }

    [Theory]
    [InlineData(40)]
    [InlineData(50)]
    [InlineData(51)]
    public void IndependentMatrixAndVectorLoadsRetainTheTwoRegisterTail(uint model)
    {
        var symbols = Vectors("UnityStereoGlobals", 1088, new VectorParameter("Origins", ShaderParamType.Float, 1024, 2, 4));
        symbols.ConstantBufferParameters[0].MatrixParameters =
            [new("Transforms", ShaderParamType.Float, 384, 2, 4, 4)];
        var result = Emit(FlatVertex(slot: 24, indexed: true, stride: 4, secondSlot: 64), symbols, model);
        Assert.Matches(@"Unmapped_at_1056\[2u?\] : packoffset\(c66\)", result.SourceCode);
        var module = SpirvModule.Parse(result.FinalSpirv!);
        var reads = module.Instructions.Where(i => i.OpCode == OpAccessChain).ToArray();
        Assert.Contains(reads, i => i[5] == 22 && i.WordCount == 8);
        Assert.Contains(reads, i => i[5] == 27 && i.WordCount == 6);
    }

    [Theory]
    [InlineData("LightVolumeUniforms", 40)]
    [InlineData("UnityLighting", 50)]
    public void CompleteAndPartialRecordsWithTheSameSizeCanEstablishExtent(string name, uint model)
    {
        var symbols = Vectors(name, 64, new VectorParameter("Values", ShaderParamType.Float, 0, 2, 4));
        symbols.ConstantBufferParameters[0].IsPartialCB = true;
        symbols.ConstantBufferParameters.Add(new() { Name = name, Size = 64 });
        var result = Emit(FlatVertex(indexed: true), symbols, model);
        Assert.Matches(@"Unmapped\[2u?\] : packoffset\(c2\)", result.SourceCode);
    }

    [Theory]
    [InlineData(0, 2)]
    [InlineData(1, 1)]
    public void UnboundedScaledOrShiftedIndexKeepsBackingStorage(uint offset, uint stride)
    {
        var symbols = Vectors("Values", 32, new VectorParameter("Colors", ShaderParamType.Float, 0, 2, 4));
        var result = Emit(FlatVertex(slot: offset, indexed: true, stride: stride), symbols);
        Assert.Matches(@"Unmapped\[4094u?\] : packoffset\(c2\)", result.SourceCode);
    }

    [Theory]
    [InlineData("affine", 23u, 2, 1, false)]
    [InlineData("opaque", 26u, 1, 0, true)]
    [InlineData("float", 28u, 1, 0, false)]
    [InlineData("float-add", 28u, 1, 0, true)]
    public void BitcastOfTheActualRegisterExpressionPreservesItsSource(string kind, uint id, int stride, int offset, bool opaque)
    {
        bool affine = kind == "affine";
        var bytes = FlatVertex(slot: affine ? 1u : 0, indexed: true, mask: affine ? 1u : null,
            stride: affine ? 2u : 1, cast: kind);
        var module = SpirvModule.Parse(bytes);
        var chain = Assert.Single(module.Instructions, i => i.OpCode == OpAccessChain);
        Assert.Equal(28u, chain[5]);
        Assert.True(FlatAccessChainParser.TryParse(chain, ConstantValueMap.Build(module), ResultIdTable.Build(module), out var path));
        Assert.Equal(id, path.Slot.DynamicIndexId);
        Assert.Equal(opaque, path.Slot.IsOpaque);
        Assert.Null(path.Slot.IndexMask);
        Assert.Equal(affine ? 1u : (uint?)null, path.Slot.IndexMaximum);
        Assert.Equal(stride, path.Slot.DynamicIndexStride);
        Assert.Equal(offset, path.Slot.ConstantRegisterOffset);

        int length = affine ? 4 : 2;
        var symbols = Vectors("Views", length * 16, new VectorParameter("Colors", ShaderParamType.Float, 0, length, 4));
        var result = Emit(bytes, symbols);
        if (opaque) Assert.Matches(@"Unmapped\[4094u?\] : packoffset\(c2\)", result.SourceCode);
        else Assert.DoesNotContain("Unmapped", result.SourceCode);
        var rewritten = SpirvModule.Parse(result.FinalSpirv!);
        var read = Assert.Single(rewritten.Instructions, i => i.OpCode == OpAccessChain);
        if (!affine) Assert.Equal(id, read[5]);
        else
        {
            var definitions = ResultIdTable.Build(rewritten);
            var add = definitions.DefinitionOf(read[5])!;
            Assert.Equal(OpIAdd, add.OpCode);
            var multiply = definitions.DefinitionOf(add[3])!;
            Assert.Equal(OpIMul, multiply.OpCode);
            Assert.Equal(id, multiply[3]);
            Assert.Single(rewritten.Instructions, i => i.OpCode == OpBitwiseAnd);
        }
    }

    [Theory]
    [InlineData(3, 32)]
    [InlineData(4, 64)]
    public void TruncatedOrWideBitcastsCannotSupplyAnIndexBound(int words, uint bits)
    {
        var module = SpirvModule.Parse(FlatVertex(indexed: true, mask: 1, cast: "affine"));
        var cast = module.Instructions.Single(i => i.OpCode == OpBitcast);
        module.Instructions.Single(i => i.OpCode == OpTypeInt && i[1] == cast[1])[2] = bits;
        if (words == 3) cast.SetWords([MakeInstructionWord(OpBitcast, 3), cast[1], cast[2]]);
        var chain = module.Instructions.Single(i => i.OpCode == OpAccessChain);
        Assert.True(FlatAccessChainParser.TryParse(chain, ConstantValueMap.Build(module), ResultIdTable.Build(module), out var path));
        Assert.Equal(cast[2], path.Slot.DynamicIndexId);
        Assert.True(path.Slot.IsOpaque);
        Assert.Null(path.Slot.IndexMaximum);
        Assert.Null(path.Slot.IndexMask);
    }

    [Theory]
    [InlineData(false, false, true)]
    [InlineData(true, false, false)]
    [InlineData(false, true, false)]
    public void GuardedVolumeIndicesRequireBothTheLoopLimitAndANonzeroCount(bool reverseGuard, bool allowZero, bool shrinks)
    {
        // for (i = 0; i < min(count, 32); ++i) read Values[6*i+4].
        // On exit a select chooses count-1 over a sentinel from the other arm.
        var module = SpirvModule.Parse(FlatVertex(indexed: true, stride: 6, slot: 4));
        var ops = module.Instructions;
        SpirvInstruction Op(ushort code, params uint[] operands) => module.CreateInstruction(code,
            [MakeInstructionWord(code, (ushort)(operands.Length + 1)), .. operands]);
        ops.Insert(1, Op(OpExtInstImport, 31, 0x4c534c47, 0x6474732e, 0x3035342e, 0)); // GLSL.std.450
        ops.InsertRange(ops.FindIndex(i => i.OpCode == OpFunction), [
            Op(OpTypeBool, 32), Op(OpConstant, 5, 33, 32), Op(OpConstant, 5, 34, 1),
            Op(OpConstant, 5, 35, uint.MaxValue), Op(OpConstantTrue, 32, 36), Op(OpConstantFalse, 32, 37),
        ]);
        var mul = ops.Single(i => i.OpCode == OpIMul);
        mul[3] = 42;
        ops.InsertRange(ops.IndexOf(mul), [
            Op(OpExtInst, 5, 38, 31, 38, 22, 33), // UMin
            Op(171, 32, 39, 38, 6), // count != 0
            Op(247, 58, 0), Op(OpBranchConditional, allowZero ? 36u : 39u, 48, 58),
            Op(OpLabel, 48), Op(OpBranch, 41),
            Op(OpLabel, 41), Op(OpPhi, 5, 42, 6, 48, 43, 46),
            Op(178, 32, 44, 38, 42), // count <= i
            Op(246, 47, 46, 0), Op(OpBranchConditional, 44, reverseGuard ? 45u : 47u, reverseGuard ? 47u : 45u),
            Op(OpLabel, 45),
        ]);
        ops.InsertRange(ops.FindIndex(i => i.OpCode == 253), [
            Op(OpBranch, 46), Op(OpLabel, 46), Op(OpIAdd, 5, 43, 42, 34), Op(OpBranch, 41),
            Op(OpLabel, 47), Op(247, 53, 0), Op(OpBranchConditional, 44, 51, 52),
            Op(OpLabel, 51), Op(OpBranch, 53), Op(OpLabel, 52), Op(OpBranch, 53),
            Op(OpLabel, 53), Op(OpPhi, 32, 54, 36, 51, 37, 52), Op(OpPhi, 5, 55, 35, 51, 34, 52),
            Op(OpISub, 5, 56, 38, 34), Op(OpSelect, 5, 57, 54, 56, 55),
            Op(OpIMul, 5, 61, 57, 14), Op(OpAccessChain, 11, 62, 50, 6, 61),
            Op(OpLoad, 4, 63, 62), Op(OpStore, 19, 63), Op(OpBranch, 58), Op(OpLabel, 58),
        ]);
        var symbols = Vectors("LightVolumeUniforms", 3072, new VectorParameter("Values", ShaderParamType.Float, 0, 192, 4));
        var result = Emit(module.ToBytes(), symbols);
        if (shrinks) Assert.Contains("using serialized size 3072 bytes", result.StructuringLog);
        else Assert.Matches(@"Unmapped\[3904u?\] : packoffset\(c192\)", result.SourceCode);
    }

    [Fact]
    public void StructArrayCannotUseAnOversizedRecoveredBitField()
    {
        var symbols = Vectors("Instances", 32);
        symbols.ConstantBufferParameters[0].StructParameters =
            [new("Props", 0, 2, 16, [new("Tint", ShaderParamType.Float, 0, 4)], [])];
        var module = SpirvModule.Parse(FlatVertex(indexed: true, mask: 2));
        module.Instructions.Single(i => i.OpCode == OpBitwiseAnd).SetWords(
            [MakeInstructionWord(OpBitFieldInsert, 7), 5, 23, 6, 22, 6, 9]);
        var result = Emit(module.ToBytes(), symbols);
        Assert.Contains("rewrite validation failed", result.StructuringLog);
        Assert.DoesNotContain(".Tint", result.SourceCode);
    }

    [Fact]
    public void DerivedConstantsAreDeclaredOnlyAfterResolvingTheLayout()
    {
        // The source constants are 24 and 36. Resolving a matrix array at c8
        // produces multiplier 6 and addend 7, neither present in the input.
        var symbols = Vectors("Views", 1024);
        symbols.ConstantBufferParameters[0].MatrixParameters = [new("Transforms", ShaderParamType.Float, 128, 14, 4, 4)];
        var bytes = FlatVertex(slot: 36, indexed: true, stride: 24, mask: 1);
        var input = SpirvModule.Parse(bytes);
        var constants = ConstantValueMap.Build(input);
        Assert.False(constants.TryGetId(6, out _));
        Assert.False(constants.TryGetId(7, out _));
        var result = Emit(bytes, symbols);
        Assert.Contains("using serialized size 1024 bytes", result.StructuringLog);
        var module = SpirvModule.Parse(result.FinalSpirv!);
        var values = ConstantValueMap.Build(module);
        Assert.True(values.TryGetId(6, out _));
        Assert.True(values.TryGetId(7, out _));
        Assert.Single(module.Instructions, i => i.OpCode == OpBitwiseAnd);
    }

    [Fact]
    public void SparseConstantsIncludeHighLocalElementsWithoutDeclaringTheRange()
    {
        var symbols = Vectors("Views", 65536, new VectorParameter("Colors", ShaderParamType.Float, 32, 4094, 4));
        var result = Emit(FlatVertex(slot: 4095, lane: 2), symbols);
        var module = SpirvModule.Parse(result.FinalSpirv!);
        var read = Assert.Single(module.Instructions, i => i.OpCode == OpAccessChain);
        var constants = ConstantValueMap.Build(module);
        Assert.Equal(4093u, constants.IdToValue[read[5]]);
        Assert.Equal(2u, constants.IdToValue[read[6]]);
        Assert.InRange(constants.IdToValue.Count, 1, 16);
    }

    [Fact]
    public void OversizedDeclarationsCannotWrapIntoSmallLayouts()
    {
        var symbol = new ConstantBufferParameter { Name = "Views", Size = 65536 };
        var block = new FlatBlockView { ArrayLength = 4096, ArrayStride = 16, Symbol = symbol };
        Assert.Equal(4096, BlockLayoutBuilder.Build(block)!.SerializedRegisterCount);
        symbol.VectorParameters = [new("Colors", ShaderParamType.Float, 0, int.MaxValue, 4)];
        Assert.Null(BlockLayoutBuilder.Build(block));
        symbol.VectorParameters = [];
        symbol.MatrixParameters = [new("Transforms", ShaderParamType.Float, 16, int.MaxValue, 4, 4)];
        Assert.Null(BlockLayoutBuilder.Build(block));
        symbol.MatrixParameters = [];
        symbol.StructParameters = [new("Props", 16, int.MaxValue, int.MaxValue, [new("Tint", ShaderParamType.Float, 16, 4)], [])];
        Assert.Null(BlockLayoutBuilder.Build(block));
        symbol.StructParameters = [new("Props", 65520, 2, 16, [new("Tint", ShaderParamType.Float, 65520, 4)], [])];
        Assert.Null(BlockLayoutBuilder.Build(block));
        block.ArrayLength = int.MaxValue;
        Assert.Null(BlockLayoutBuilder.Build(block));
        var shape = new MemberShape { Kind = MemberShapeKind.Struct, StructByteSize = int.MaxValue, ArrayLength = 2 };
        Assert.Equal(1L << 31, shape.StructElementStride);
        Assert.Equal(1L << 32, new BlockMemberLayout { Shape = shape }.SpanBytes);
    }

    [Fact]
    public void SizeAloneCanBoundAStaticFallbackBlock()
    {
        var result = Emit(FlatVertex(slot: 3), Vectors("Recovered", 64));
        Assert.Contains("cbuffer Recovered : register(b0)", result.SourceCode);
        Assert.Matches(@"buffer_Recovered_Unmapped\[4u?\] : packoffset\(c0\)", result.SourceCode);
    }

    [Fact]
    public void TrailingMatrixWithTrimmedUnusedRowPreservesEngineMemberNames()
    {
        // UnityPerDraw in lit vertex shaders reads c0..c3 (unity_ObjectToWorld)
        // and only rows 0..2 of unity_WorldToObject (c4..c6) for normal transform,
        // so FXC declares dcl_constantbuffer cb[7] (112 bytes) even though
        // unity_WorldToObject is a 4x4 matrix ending at byte 128.
        var symbols = new SerializedProgramData
        {
            BufferBindingParameters = [new("UnityPerDraw", 0)],
            ConstantBufferParameters =
            [
                new(
                    "UnityPerDraw",
                    [
                        new("unity_ObjectToWorld", ShaderParamType.Float, 0, 1, 4, 4),
                        new("unity_WorldToObject", ShaderParamType.Float, 64, 1, 4, 4),
                    ],
                    [],
                    [],
                    336),
            ],
        };
        var bytes = FlatVertex(slot: 6);
        var module = SpirvModule.Parse(bytes);
        var arrayLenConst = module.Instructions.Single(i => i.OpCode == OpConstant && i[2] == 7u);
        arrayLenConst[3] = 7u;
        var result = Emit(module.ToBytes(), symbols);
        Assert.Contains("cbuffer UnityPerDraw : register(b0)", result.SourceCode);
        Assert.Contains("unity_ObjectToWorld : packoffset(c0);", result.SourceCode);
        Assert.Contains("unity_WorldToObject : packoffset(c4);", result.SourceCode);
        Assert.DoesNotContain("unity_ObjectToWorld_unity_WorldToObject", result.SourceCode);
    }

    [Fact]
    public void FlexibleStructIndexStillHasToFitTheBackingBuffer()
    {
        var symbols = Vectors("Instances", 32);
        symbols.ConstantBufferParameters[0].StructParameters =
            [new("Props", 0, 2, 16, [new("Tint", ShaderParamType.Float, 0, 4)], [])];
        var result = Emit(FlatVertex(indexed: true, mask: 8191), symbols);
        Assert.Contains("rewrite validation failed", result.StructuringLog);
        Assert.DoesNotContain(".Tint", result.SourceCode);
    }

    [Theory]
    [InlineData("UnityInstancing_PerDraw0", 8, 40)]
    [InlineData("UnityInstancing_PerDraw2", 7, 50)]
    [InlineData("UnityInstancing_PerDraw0", 8, 51)]
    public void InstancePlusBaseNeedsAnExplicitBoundToShrink(string name, int registers, uint model)
    {
        var symbols = Vectors(name, registers * 32);
        var fields = Enumerable.Range(0, registers)
            .Select(i => new VectorParameter($"Tint{i}", ShaderParamType.Float, i * 16, 4)).ToArray();
        symbols.ConstantBufferParameters[0].StructParameters = [new("Props", 0, 2, 16 * registers, fields, [])];
        foreach (bool bounded in new[] { false, true })
        {
            var module = SpirvModule.Parse(FlatVertex(indexed: true, mask: bounded ? 1u : null,
                stride: (uint)registers, slot: (uint)registers - 1));
            var ops = module.Instructions;
            var entry = ops.Single(i => i.OpCode == OpEntryPoint);
            entry.SetWords([MakeInstructionWord(OpEntryPoint, 8), .. entry.Words[1..], 15]);
            ops.Insert(ops.IndexOf(entry) + 1, module.CreateInstruction(OpDecorate,
                [MakeInstructionWord(OpDecorate, 4), 15, Decoration.Location, 0]));
            ops.Insert(ops.FindIndex(i => i.OpCode == OpFunction), module.CreateInstruction(OpVariable,
                [MakeInstructionWord(OpVariable, 4), 12, 15, StorageClass.Input]));
            var index = ops.Single(i => i.OpCode == (bounded ? OpBitwiseAnd : OpIMul));
            index[3] = 27;
            ops.InsertRange(ops.IndexOf(index), [
                module.CreateInstruction(OpLoad, [MakeInstructionWord(OpLoad, 4), 5, 26, 15]),
                module.CreateInstruction(OpIAdd, [MakeInstructionWord(OpIAdd, 5), 5, 27, 22, 26]),
            ]);
            var result = Emit(module.ToBytes(), symbols, model);
            Assert.Contains($".Tint{registers - 1}", result.SourceCode);
            if (bounded)
            {
                Assert.Contains($"using serialized size {registers * 32} bytes", result.StructuringLog);
                Assert.DoesNotContain("Unmapped", result.SourceCode);
            }
            else
            {
                Assert.Matches($@"Unmapped\[{4096 - registers * 2}u?\] : packoffset\(c{registers * 2}\)", result.SourceCode);
            }
        }
    }

    [Theory]
    [InlineData(null)]
    [InlineData(255u)]
    public void FlexibleStructArrayRetainsItsElementTypeLengthAndBackingSpan(uint? mask)
    {
        var symbols = Vectors("Instances", 32);
        symbols.ConstantBufferParameters[0].StructParameters =
            [new("Props", 0, 2, 16, [new("Tint", ShaderParamType.Float, 0, 4)], [])];
        var result = Emit(FlatVertex(indexed: true, mask: mask), symbols);
        Assert.Contains("cbuffer Instances : register(b0)", result.SourceCode);
        Assert.Matches(@"type_Props Props\[2u?\] : packoffset\(c0\)", result.SourceCode);
        Assert.Contains(".Tint", result.SourceCode);
        Assert.Matches(@"Unmapped\[4094u?\] : packoffset\(c2\)", result.SourceCode);
    }

    private static SerializedProgramData Vectors(string name, int size, params VectorParameter[] vectors) => new()
    {
        BufferBindingParameters = [new(name, 0)],
        ConstantBufferParameters = [new(name, [], vectors, [], size)],
    };

    // Vertex position = sum of blocks[b].registers[slot + (InstanceIndex & mask) * stride], optionally splat a lane.
    // Give every buffer a separate type unless explicitly testing a shared wrapper.
    private static byte[] FlatVertex(uint slot = 0, bool indexed = false, uint? mask = null,
        uint blocks = 1, bool shared = false, uint stride = 1, uint? lane = null,
        uint? secondSlot = null, string? cast = null, uint? shiftBeforeMask = null, bool reverseMask = false)
    {
        var words = new List<uint> { SpirvModule.MagicNumber, 0x10000, 0, 100, 0 };
        void Op(ushort code, params uint[] args)
        {
            words.Add(MakeInstructionWord(code, (ushort)(1 + args.Length)));
            words.AddRange(args);
        }
        Op(OpCapability, 1);
        Op(OpMemoryModel, 0, 1);
        Op(OpEntryPoint, 0, 20, 0x6e69616d, 0, 18, 19);
        if (cast is "float" or "float-add") Op(OpDecorate, 18, Decoration.Location, 0);
        else Op(OpDecorate, 18, Decoration.BuiltIn, 43); // InstanceIndex
        Op(OpDecorate, 19, Decoration.BuiltIn, 0); // Position
        Op(OpDecorate, 10, Decoration.ArrayStride, 16);
        for (uint b = 0; b < blocks; b++)
        {
            if (!shared || b == 0)
            {
                Op(OpDecorate, 30 + b, Decoration.Block);
                Op(OpMemberDecorate, 30 + b, 0, Decoration.Offset, 0);
            }
            Op(OpDecorate, 50 + b, Decoration.DescriptorSet, 0);
            Op(OpDecorate, 50 + b, Decoration.Binding, b);
        }
        Op(OpTypeVoid, 1);
        Op(33, 2, 1); // OpTypeFunction
        Op(OpTypeFloat, 3, 32);
        Op(OpTypeVector, 4, 3, 4);
        Op(OpTypeInt, 5, 32, 0);
        Op(OpConstant, 5, 6, 0);
        Op(OpConstant, 5, 7, 4096);
        Op(OpConstant, 5, 8, slot);
        Op(OpConstant, 5, 9, mask ?? 0);
        if (stride != 1) Op(OpConstant, 5, 14, stride);
        if (secondSlot.HasValue) Op(OpConstant, 5, 15, secondSlot.Value);
        if (shiftBeforeMask.HasValue) Op(OpConstant, 5, 29, shiftBeforeMask.Value);
        if (cast != null) Op(OpTypeInt, 16, 32, 1);
        Op(OpTypeArray, 10, 4, 7);
        Op(OpTypePointer, 11, StorageClass.Uniform, 4);
        bool rawFloat = cast is "float" or "float-add";
        Op(OpTypePointer, 12, StorageClass.Input, rawFloat ? 3u : 5u);
        Op(OpTypePointer, 13, StorageClass.Output, 4);
        Op(OpVariable, 12, 18, StorageClass.Input);
        Op(OpVariable, 13, 19, StorageClass.Output);
        for (uint b = 0; b < blocks; b++)
        {
            if (!shared || b == 0)
            {
                Op(OpTypeStruct, 30 + b, 10);
                Op(OpTypePointer, 40 + b, StorageClass.Uniform, 30 + b);
            }
            Op(OpVariable, shared ? 40 : 40 + b, 50 + b, StorageClass.Uniform);
        }
        Op(OpFunction, 1, 20, 0, 2);
        Op(OpLabel, 21);
        if (indexed && rawFloat)
        {
            Op(OpLoad, 3, 22, 18);
            if (cast == "float-add") Op(129, 3, 26, 22, 22); // OpFAdd
            Op(OpBitcast, 5, 28, cast == "float" ? 22u : 26u);
        }
        else if (indexed)
        {
            Op(OpLoad, 5, 22, 18);
            uint index = 22;
            if (shiftBeforeMask.HasValue)
            {
                Op(OpShiftLeftLogical, 5, 27, index, 29);
                index = 27;
            }
            if (mask.HasValue)
            {
                Op(OpBitwiseAnd, 5, 23, reverseMask ? 9 : index, reverseMask ? index : 9);
                index = 23;
            }
            if (stride != 1)
            {
                Op(OpIMul, 5, 25, index, 14);
                index = 25;
            }
            Op(OpIAdd, 5, 24, index, 8);
            if (cast == "opaque") Op(OpIAdd, 5, 26, 22, 22);
            if (cast != null) Op(OpBitcast, 16, 28, cast == "opaque" ? 26u : 24u);
        }
        uint sum = 70;
        for (uint b = 0; b < blocks; b++)
        {
            Op(OpAccessChain, 11, 60 + b, 50 + b, 6, cast != null ? 28u : indexed ? 24u : 8u);
            Op(OpLoad, 4, 70 + b, 60 + b);
            if (b == 0) continue;
            Op(129, 4, 80 + b, sum, 70 + b); // OpFAdd
            sum = 80 + b;
        }
        if (secondSlot.HasValue)
        {
            Op(OpLoad, 5, 27, 18);
            Op(OpIAdd, 5, 28, 27, 15);
            Op(OpAccessChain, 11, 61, 50, 6, 28);
            Op(OpLoad, 4, 71, 61);
            Op(129, 4, 81, sum, 71);
            sum = 81;
        }
        if (lane is uint component)
        {
            Op(OpCompositeExtract, 3, 91, sum, component);
            Op(OpCompositeConstruct, 4, 92, 91, 91, 91, 91);
            sum = 92;
        }
        Op(OpStore, 19, sum);
        Op(253); // OpReturn
        Op(OpFunctionEnd);
        return SpirvLiteral.WordsToBytes(words.ToArray());
    }
}
