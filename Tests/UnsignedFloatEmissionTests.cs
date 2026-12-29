using Ruri.ShaderTools.Pipeline;
using Ruri.ShaderTools.Pipeline.Frontend;
using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.SymbolInjection;
using Silk.NET.SPIRV;
using Xunit;
using static Ruri.ShaderTools.Spirv.SpvOpCode;

namespace Ruri.ShaderTools.Tests;

public sealed class UnsignedFloatEmissionTests
{
    // Stripped ps_5_0 capture 07447. A structured-buffer uint feeds utof.
    private static readonly byte[] PixelDxbc = Convert.FromBase64String("""
        RFhCQ50VEgTL02M2PQH1Xppf3ogBAAAANAIAAAMAAAAsAAAAtAAAAOgAAABJU0dOgAAAAAQAAAAIAAAAaAAAAAAA
        AAABAAAAAwAAAAAAAAAPAAAAdAAAAAAAAAAAAAAAAwAAAAEAAAADAwAAdAAAAAEAAAAAAAAAAwAAAAEAAAAEBAAA
        dAAAAAIAAAAAAAAAAwAAAAEAAAAIAAAAU1ZfUE9TSVRJT04AVEVYQ09PUkQAq6urT1NHTiwAAAABAAAACAAAACAA
        AAAAAAAAAAAAAAMAAAAAAAAADwAAAFNWX1RhcmdldACrq1NIRVhEAQAAUAAAAFEAAABqCAABogAABABwEAAAAAAA
        BAAAAGIQAAMyEBAAAQAAAGIQAANCEBAAAQAAAGUAAAPyIBAAAAAAAGgAAAIBAAAAOAAABxIAEAAAAAAAChAQAAEA
        AAABQAAAAAAAQ0AAAAUSABAAAAAAAAoAEAAAAAAAHAAABRIAEAAAAAAACgAQAAAAAACnAACLAiMAgIOZGQASABAA
        AAAAAAoAEAAAAAAAAUAAAAAAAAAGcBAAAAAAAFYAAAUSABAAAAAAAAoAEAAAAAAAOCAABxIAEAAAAAAACgAQAAAA
        AAAqEBAAAQAAAB0AAAcSABAAAAAAAAoAEAAAAAAAGhAQAAEAAAABAAAKciAQAAAAAAAGABAAAAAAAAJAAAAAAEA/
        AABAPwAAQD8AAAAANgAABYIgEAAAAAAAAUAAAAAAgD8+AAAB
        """);

    [Fact]
    public void Sm51FoldsOnlyForDxbcEmission()
    {
        static DecompileResult Run(byte[] input, uint model, out byte[] emission) =>
            SpirvValidation.RunWithEmission(input,
                new DecompileOptions { ShaderModel = model, KeepIntermediates = true }, out emission);
        var reference = Run(PixelDxbc, 60, out _);
        Assert.True(reference.Success, reference.ErrorMessage);
        Assert.Contains("uint64_t", reference.SourceCode);

        var result = Run(PixelDxbc, 51, out var emission);
        Assert.DoesNotContain(SpirvModule.Parse(emission).Instructions, i => i.OpCode == (ushort)Op.UConvert);
        Assert.True(result.Success, result.ErrorMessage);
        Assert.Equal(PipelineStage.Fragment, result.Stage);
        Assert.DoesNotContain("uint64_t", result.SourceCode);
        Assert.Equal(reference.SpirvAfterFrontend, result.SpirvAfterFrontend);
        Assert.Equal(reference.SpirvAfterStructuring, result.SpirvAfterStructuring);
        Assert.Equal(reference.SpirvAfterSymbolInjection, result.SpirvAfterSymbolInjection);
        Assert.Equal(reference.FinalSpirv, result.FinalSpirv);
        var ops = SpirvModule.Parse(result.FinalSpirv!).Instructions;
        uint wide = Assert.Single(ops, i => i.OpCode == (ushort)Op.UConvert)[2];
        Assert.Contains(ops, i => i.OpCode == (ushort)Op.ConvertUToF && i[3] == wide);

        // Identical instructions supplied as raw SPIR-V must still reach the driver intact.
        var raw = new SpirvFrontend().Convert(ShaderBinaryFormat.Dxbc, PixelDxbc, 51).Spirv;
        var native = Run(raw, 51, out _);
        Assert.False(native.Success);
        Assert.Equal(DecompileStage.SourceEmission, native.FailedStage);
        Assert.Contains("64-bit integers", native.NativeToolDiagnostics);
        Assert.Equal(reference.FinalSpirv, native.FinalSpirv);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void EmissionDeletesOnlyExclusiveWideningAndItsDebugName(bool wideMath)
    {
        using var decompiler = new ShaderDecompiler();
        var result = decompiler.Decompile(PixelDxbc, new DecompileOptions { ShaderModel = 60, KeepIntermediates = true });
        Assert.True(result.Success, result.ErrorMessage);
        var module = SpirvModule.Parse(result.FinalSpirv!);
        var wide = Assert.Single(module.Instructions, i => i.OpCode == (ushort)Op.UConvert);
        if (wideMath)
            module.Instructions.Insert(module.Instructions.IndexOf(wide) + 1, module.CreateInstruction(OpIAdd,
                [MakeInstructionWord(OpIAdd, 5), wide[1], module.AllocateId(), wide[2], wide[2]]));
        byte[] input = DebugNameInjector.Inject(module.ToBytes(), [new(wide[2], "wide")], []);
        byte[] original = input.ToArray();
        byte[] lowered = LegacyDx11UnsignedFloatLowering.ApplyForEmission(input);
        Assert.Equal(original, input);
        if (wideMath) Assert.Same(input, lowered);
        var ops = SpirvModule.Parse(lowered).Instructions;
        Assert.DoesNotContain(ops.TakeWhile(i => i.OpCode != OpFunction), i => i.OpCode == OpNop);
        Assert.Equal(wideMath, ops.Any(i => i.OpCode == OpName && i[1] == wide[2]));
        Assert.Equal(wideMath, ops.Any(i => i.OpCode == (ushort)Op.UConvert));
        Assert.Contains(ops, i => i.OpCode == (ushort)Op.ConvertUToF && i[3] == (wideMath ? wide[2] : wide[3]));
    }
}
