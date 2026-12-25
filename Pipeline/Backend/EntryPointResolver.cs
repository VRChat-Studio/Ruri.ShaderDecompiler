using Ruri.ShaderTools.Spirv;

namespace Ruri.ShaderTools.Pipeline.Backend;

/// <summary>Which entry point to emit, and what it is.</summary>
internal readonly record struct EntryPointSelection(PipelineStage Stage, string? Name, uint ExecutionModel);

/// <summary>
/// Picks the entry point to hand the source backend.
///
/// Prefers the name the engine symbols asked for; falls back to the module's
/// first entry point. The RAW execution model travels with the selection because
/// the backend needs it to disambiguate entry points — the friendly stage name is
/// not enough when a module carries several.
/// </summary>
internal static class EntryPointResolver
{
    public static EntryPointSelection Resolve(byte[] spirv, string? preferredName)
    {
        var entry = SpirvModule.FindEntryPoint(spirv, preferredName, out string? name);
        if (entry.IsEmpty) return new EntryPointSelection(PipelineStage.Unknown, preferredName, 0u);
        uint model = entry[1];
        return new EntryPointSelection(ShaderStageClassifier.FromExecutionModel(model), name, model);
    }
}
