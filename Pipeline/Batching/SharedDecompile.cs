namespace Ruri.ShaderTools.Pipeline.Batching;

/// <summary>
/// A worker encountering a duplicate in flight leaves it for the worker running the
/// pipeline. The lock protects the handoff only. No worker waits for another decompile.
/// </summary>
internal sealed class SharedDecompile
{
    private readonly Lock _lock = new();
    private bool _running;
    private List<BatchRequest>? _waiting;
    private BatchSource? _source;

    public bool TryDefer(BatchRequest request, out BatchSource? source)
    {
        lock (_lock)
        {
            source = _source;
            if (_running)
            {
                (_waiting ??= []).Add(request);
                return true;
            }
            _running = source is null;
            return false;
        }
    }

    public List<BatchRequest>? Complete(BatchSource? source)
    {
        lock (_lock)
        {
            _source = source;
            _running = false;
            var waiting = _waiting;
            _waiting = null;
            return waiting;
        }
    }
}

internal sealed record BatchSource(string Code, string Language, string Extension, PipelineStage Stage)
{
    // Together with the 256 KiB input limit this bounds the 32-slot window to
    // 24 MiB of payload, in addition to the queue and work already in flight.
    private const int MaxSourceBytes = 512 * 1024;

    public static BatchSource? Capture(DecompileResult result) =>
        result is { Success: true, SourceCode: { Length: <= MaxSourceBytes / sizeof(char) } code }
            ? new(code, result.SourceLanguage, result.SourceFileExtension, result.Stage)
            : null;

    public DecompileResult For(DecompileOptions options) => new()
    {
        Success = true,
        FailedStage = DecompileStage.Completed,
        SourceCode = Code,
        SourceLanguage = Language,
        SourceFileExtension = Extension,
        Stage = Stage,
        FinalSymbols = options.Symbols ?? new SerializedProgramData(),
        FinalUnityMetadata = options.UnityMetadata,
    };
}
