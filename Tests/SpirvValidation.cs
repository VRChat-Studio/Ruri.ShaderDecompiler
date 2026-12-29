using Ruri.ShaderTools.Pipeline;
using Xunit;

namespace Ruri.ShaderTools.Tests;

internal static class SpirvValidation
{
    // Observe the bytes at the native call, including changes that never enter FinalSpirv.
    internal static DecompileResult RunWithEmission(byte[] binary, DecompileOptions options, out byte[] emission)
    {
        var observed = new List<byte[]>();
        var pipeline = new DecompilePipeline { EmissionObserver = bytes => observed.Add(bytes.ToArray()) };
        var result = pipeline.Run(binary, options);
        Assert.True(observed.Count == 1, result.ErrorMessage ?? $"Expected one emission, saw {observed.Count}.");
        emission = observed[0];
        AssertValid(emission, "SPIRV-Cross emission");
        if (options.KeepIntermediates) AssertCapturedStages(result);
        return result;
    }

    internal static void AssertCapturedStages(DecompileResult result)
    {
        AssertValid(result.SpirvAfterFrontend, nameof(result.SpirvAfterFrontend));
        AssertValid(result.SpirvAfterStructuring, nameof(result.SpirvAfterStructuring));
        AssertValid(result.SpirvAfterSymbolInjection, nameof(result.SpirvAfterSymbolInjection));
        AssertValid(result.FinalSpirv, nameof(result.FinalSpirv));
        Assert.Equal(result.SpirvAfterSymbolInjection, result.FinalSpirv);
    }

    internal static void AssertValid(byte[]? bytes, string stage)
    {
        const string tool = "/usr/bin/spirv-val";
        Assert.True(bytes is { Length: >= 20 }, $"{stage} has no complete SPIR-V header.");
        Assert.True(File.Exists(tool), $"Required validator {tool} is missing.");
        Validate(bytes, tool, "-", stage);
    }

    internal static bool ToolAvailable(string tool)
    {
        if ((Environment.GetEnvironmentVariable("PATH") ?? "").Split(Path.PathSeparator)
            .Any(dir => File.Exists(Path.Combine(dir, tool)))) return true;
        Console.WriteLine($"Skipping optional validation because {tool} is unavailable.");
        return false;
    }

    internal static void ValidateIfAvailable(byte[] bytes, string environment)
    {
        string tool = OperatingSystem.IsWindows() ? "spirv-val.exe" : "spirv-val";
        if (!ToolAvailable(tool)) return;
        Validate(bytes, tool, $"--target-env {environment} -", environment);
    }

    private static void Validate(byte[] bytes, string tool, string arguments, string stage)
    {
        using var validator = System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(
            tool, arguments) { RedirectStandardInput = true, RedirectStandardError = true })!;
        var diagnostics = validator.StandardError.ReadToEndAsync();
        validator.StandardInput.BaseStream.Write(bytes);
        validator.StandardInput.Close();
        validator.WaitForExit();
        string error = diagnostics.GetAwaiter().GetResult();
        Assert.True(validator.ExitCode == 0,
            $"{stage} ({bytes.Length} bytes, version 0x{BitConverter.ToUInt32(bytes, 4):X}) {error}");
    }
}
