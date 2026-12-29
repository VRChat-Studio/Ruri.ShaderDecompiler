using Xunit;

namespace Ruri.ShaderTools.Tests;

internal static class SpirvValidation
{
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
        using var validator = System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(
            tool, $"--target-env {environment} -") { RedirectStandardInput = true, RedirectStandardError = true })!;
        validator.StandardInput.BaseStream.Write(bytes);
        validator.StandardInput.Close();
        string error = validator.StandardError.ReadToEnd();
        validator.WaitForExit();
        Assert.True(validator.ExitCode == 0, error);
    }
}
