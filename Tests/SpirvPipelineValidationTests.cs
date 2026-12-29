using Ruri.ShaderTools.Binding;
using Ruri.ShaderTools.Pipeline;
using Ruri.ShaderTools.Pipeline.Backend;
using Ruri.ShaderTools.Pipeline.Frontend;
using Ruri.ShaderTools.Spirv;
using Xunit;
using static Ruri.ShaderTools.Spirv.SpvOpCode;

namespace Ruri.ShaderTools.Tests;

public sealed class SpirvPipelineValidationTests
{
    private sealed class SelectVertex : IModuleSymbolBinder
    {
        public void Bind(ModuleLayout layout, SerializedProgramData symbols, ICollection<BoundMemberName> names)
            => symbols.EntryPoint = "vs";
    }

    // %7 is a vertex varying and a fragment target. Its final location depends on
    // the binder. Include a forward type use, a retired ID and module-scope Nops.
    private static byte[] SharedOutput() => SpirvLiteral.WordsToBytes([
        SpirvModule.MagicNumber, 0x10400, 0, 16, 0,
        MakeInstructionWord(OpCapability, 2), 1,
        MakeInstructionWord(OpMemoryModel, 3), 0, 1,
        MakeInstructionWord(OpEntryPoint, 6), 0, 3, 0x7376, 7, 15,
        MakeInstructionWord(OpEntryPoint, 5), 4, 10, 0x7370, 7,
        MakeInstructionWord(OpExecutionMode, 3), 10, 7, // OriginUpperLeft
        MakeInstructionWord(OpNop, 1),
        MakeInstructionWord(OpDecorate, 4), 7, Decoration.Location, 1,
        MakeInstructionWord(OpTypeVoid, 2), 1,
        MakeInstructionWord(OpTypeFunction, 3), 2, 1,
        MakeInstructionWord(OpConstantNull, 3), 5, 9,
        MakeInstructionWord(OpTypeFloat, 3), 5, 32,
        MakeInstructionWord(OpTypePointer, 4), 6, StorageClass.Output, 5,
        MakeInstructionWord(OpVariable, 4), 6, 7, StorageClass.Output,
        MakeInstructionWord(OpFunction, 5), 1, 3, 0, 2,
        MakeInstructionWord(OpLabel, 2), 4,
        MakeInstructionWord(OpStore, 3), 7, 9,
        MakeInstructionWord(253, 1),
        MakeInstructionWord(OpFunctionEnd, 1),
        MakeInstructionWord(OpNop, 1),
        MakeInstructionWord(OpFunction, 5), 1, 10, 0, 2,
        MakeInstructionWord(OpLabel, 2), 11,
        MakeInstructionWord(OpStore, 3), 7, 9,
        MakeInstructionWord(253, 1),
        MakeInstructionWord(OpFunctionEnd, 1),
        MakeInstructionWord(OpNop, 1),
    ]);

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void DeferredSelectionFinalizesBothSnapshotsAndEmission(bool keep)
    {
        var binary = SharedOutput();
        var original = binary.ToArray();
        var result = SpirvValidation.RunWithEmission(binary, new DecompileOptions
        {
            Symbols = new() { EntryPoint = "ps" },
            SymbolBinders = [new SelectVertex()],
            KeepIntermediates = keep,
            ShaderModel = 51,
        }, out var emission);
        Assert.True(result.Success, result.ErrorMessage);
        Assert.Equal(original, binary);
        Assert.Equal(PipelineStage.Vertex, result.Stage);
        Assert.Contains("TEXCOORD4", result.SourceCode);
        AssertLocation(emission);
        foreach (var snapshot in new[] { result.SpirvAfterFrontend, result.SpirvAfterStructuring,
            result.SpirvAfterSymbolInjection, result.FinalSpirv })
        {
            if (keep) AssertLocation(Assert.IsType<byte[]>(snapshot));
            else Assert.Null(snapshot);
        }

        static void AssertLocation(byte[] bytes)
        {
            var ops = SpirvModule.Parse(bytes).Instructions;
            Assert.DoesNotContain(ops, i => i.OpCode == OpNop);
            Assert.Equal(4u, Assert.Single(ops, i => i.OpCode == OpDecorate && i[2] == Decoration.Location)[3]);
        }
    }

    [Fact]
    public void DumpOnlyFailureWritesNormalizedStagesWithoutRetainingThem()
    {
        var directory = Directory.CreateTempSubdirectory();
        try
        {
            // Fail after all captures, before SPIRV-Cross parses the temporary copy.
            var pipeline = new DecompilePipeline { EmissionObserver = _ => throw new InvalidOperationException("stop emission") };
            var result = pipeline.Run(SharedOutput(), new DecompileOptions
            {
                DebugDumpDirectory = directory.FullName, DebugDumpStem = "stages", KeepIntermediates = false,
            });
            Assert.False(result.Success);
            Assert.Equal(DecompileStage.SourceEmission, result.FailedStage);
            Assert.Contains("stop emission", result.ErrorMessage);
            Assert.Null(result.SpirvAfterFrontend);
            Assert.Null(result.SpirvAfterStructuring);
            Assert.Null(result.SpirvAfterSymbolInjection);
            Assert.Null(result.FinalSpirv);
            foreach (string name in new[] { "01.after-frontend", "02.after-structuring", "03.after-symbol-injection" })
                SpirvValidation.AssertValid(File.ReadAllBytes(Path.Combine(directory.FullName, $"stages.{name}.spv")), name);
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    [Fact]
    public void NativeTessellationAndVertexCarrierBothReachTheDriverWithValidModules()
    {
        byte[] domain = SpirvLiteral.WordsToBytes([
            SpirvModule.MagicNumber, 0x10400, 0, 10, 0,
            MakeInstructionWord(OpCapability, 2), 1,
            MakeInstructionWord(OpCapability, 2), 3, // Tessellation
            MakeInstructionWord(OpMemoryModel, 3), 0, 1,
            MakeInstructionWord(OpEntryPoint, 6), 2, 3, 0x6e69616d, 0, 7,
            MakeInstructionWord(OpExecutionMode, 3), 3, 22, // Triangles
            MakeInstructionWord(OpExecutionMode, 3), 3, 1, // SpacingEqual
            MakeInstructionWord(OpExecutionMode, 3), 3, 5, // VertexOrderCcw
            MakeInstructionWord(OpDecorate, 4), 7, Decoration.Location, 0,
            MakeInstructionWord(OpTypeVoid, 2), 1,
            MakeInstructionWord(OpTypeFunction, 3), 2, 1,
            MakeInstructionWord(OpTypeFloat, 3), 5, 32,
            MakeInstructionWord(OpTypePointer, 4), 6, StorageClass.Output, 5,
            MakeInstructionWord(OpVariable, 4), 6, 7, StorageClass.Output,
            MakeInstructionWord(OpConstantNull, 3), 5, 8,
            MakeInstructionWord(OpFunction, 5), 1, 3, 0, 2,
            MakeInstructionWord(OpLabel, 2), 4,
            MakeInstructionWord(OpStore, 3), 7, 8,
            MakeInstructionWord(253, 1),
            MakeInstructionWord(OpFunctionEnd, 1),
        ]);
        var result = SpirvValidation.RunWithEmission(domain, new DecompileOptions { KeepIntermediates = true }, out _);
        Assert.True(result.Success, result.ErrorMessage);
        Assert.Equal("glsl", result.SourceLanguage);

        var lowered = LegacyDx11TessellationModule.Lower(result.FinalSpirv!, new DxbcTessellation(
            PipelineStage.TessEvaluation, DxbcTessellationDomain.Triangle, 3, 0, default, default, null));
        SpirvValidation.AssertValid(lowered.Bytes, "Tessellation carrier");
        var module = SpirvModule.Parse(lowered.Bytes);
        module.Instructions.Add(module.CreateInstruction(OpNop, [MakeInstructionWord(OpNop, 1)]));
        byte[]? observed = null;
        var driver = new SpirvCrossDriver { EmissionObserver = bytes => observed = bytes.ToArray() };
        var source = driver.Emit(module.ToBytes(), new EmissionPlan { ShaderModel = 50, EntryPoint = lowered.Entry });
        Assert.True(source != null, driver.LastFailure);
        SpirvValidation.AssertValid(observed, "Tessellation emission");
        Assert.Equal(lowered.Bytes, observed);
        Assert.Equal(domain, result.FinalSpirv);
    }

    [Fact]
    public void TruncatedInstructionReachesNativeParserUnchanged()
    {
        byte[] broken = SpirvLiteral.WordsToBytes([
            SpirvModule.MagicNumber, 0x10000, 0, 10, 0,
            MakeInstructionWord(OpCapability, 2), 1,
            MakeInstructionWord(OpMemoryModel, 3), 0,
        ]);
        byte[]? observed = null;
        var driver = new SpirvCrossDriver { EmissionObserver = bytes => observed = bytes.ToArray() };
        Assert.Null(driver.Emit(broken, new EmissionPlan { ShaderModel = 50 }));
        Assert.Equal(broken, observed);
        Assert.Contains("spirv-cross", driver.LastFailure);
    }
}
