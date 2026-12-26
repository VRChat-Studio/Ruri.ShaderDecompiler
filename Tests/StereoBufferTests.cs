using Ruri.ShaderTools.Binding;
using Ruri.ShaderTools.Pipeline.Backend;
using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.Analysis;
using Ruri.ShaderTools.Spirv.ConstantBuffers;
using Xunit;
using static Ruri.ShaderTools.Spirv.SpvOpCode;

namespace Ruri.ShaderTools.Tests;

public sealed class StereoBufferTests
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

    [Fact]
    public void DxbcRecoversTheStereoBindingMatrixAndMaskedEye()
    {
        var result = Emit(VertexDxbc, Stereo());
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

    [Fact]
    public void NativeSpirvAndOtherTargetsKeepBaseInstance()
    {
        var frontend = Emit(VertexDxbc, Stereo()).SpirvAfterFrontend!;
        foreach (var result in new[] { Emit(frontend, Stereo()), Emit(VertexDxbc, Stereo(), 51) })
        {
            Assert.Contains("SPIRV_Cross_VertexInfo", result.SourceCode);
            Assert.Contains(" - uint(gl_BaseInstance", result.SourceCode);
        }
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
    public void AnUnboundedVectorIndexCannotBorrowAnUnusedMatrixArrayBound()
    {
        var symbols = Vectors("Views", 192, new VectorParameter("Origins", ShaderParamType.Float, 128, 2, 4));
        symbols.ConstantBufferParameters[0].MatrixParameters =
            [new("Transforms", ShaderParamType.Float, 0, 2, 4, 4)];
        var source = Emit(FlatVertex(slot: 8, indexed: true), symbols).SourceCode;
        Assert.Matches(@"float4 Origins\[2u?\] : packoffset\(c8\)", source);
        Assert.Matches(@"Unmapped\[4086u?\] : packoffset\(c10\)", source);
    }

    [Fact]
    public void SizeAloneCanBoundAStaticFallbackBlock()
    {
        var result = Emit(FlatVertex(slot: 3), Vectors("Recovered", 64));
        Assert.Contains("cbuffer Recovered : register(b0)", result.SourceCode);
        Assert.Matches(@"buffer_Recovered_Unmapped\[4u?\] : packoffset\(c0\)", result.SourceCode);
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
        uint blocks = 1, bool shared = false, uint stride = 1, uint? lane = null)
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
        Op(OpDecorate, 18, Decoration.BuiltIn, 43); // InstanceIndex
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
        Op(OpTypeArray, 10, 4, 7);
        Op(OpTypePointer, 11, StorageClass.Uniform, 4);
        Op(OpTypePointer, 12, StorageClass.Input, 5);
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
        if (indexed)
        {
            Op(OpLoad, 5, 22, 18);
            if (mask.HasValue) Op(OpBitwiseAnd, 5, 23, 22, 9);
            uint index = mask.HasValue ? 23u : 22u;
            if (stride != 1)
            {
                Op(OpIMul, 5, 25, index, 14);
                index = 25;
            }
            Op(OpIAdd, 5, 24, index, 8);
        }
        uint sum = 70;
        for (uint b = 0; b < blocks; b++)
        {
            Op(OpAccessChain, 11, 60 + b, 50 + b, 6, indexed ? 24u : 8u);
            Op(OpLoad, 4, 70 + b, 60 + b);
            if (b == 0) continue;
            Op(129, 4, 80 + b, sum, 70 + b); // OpFAdd
            sum = 80 + b;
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
