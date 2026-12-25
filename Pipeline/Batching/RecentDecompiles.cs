namespace Ruri.ShaderTools.Pipeline.Batching;

/// <summary>
/// Only the feeder touches the window. A hit moves to the current input position, so a
/// run of duplicates stays hot and even an ineligible request ages earlier entries.
/// Workers never need access to these comparison keys.
/// </summary>
internal sealed class RecentDecompiles
{
    private const int WindowSize = 32;
    private const int MaxKeyBytes = 256 * 1024;
    private readonly Entry?[] _window = new Entry[WindowSize];
    private readonly BatchOptionWriter _writer = new(MaxKeyBytes);

    private sealed record Entry(byte[] Binary, byte[] Options, SharedDecompile Work);

    public SharedDecompile? Register(int index, byte[] binary, DecompileOptions options)
    {
        int slot = index % WindowSize;
        try
        {
            var entry = FindOrAdd(binary, options);
            _window[slot] = entry;
            return entry?.Work;
        }
        catch (Exception exception) when (exception is not OutOfMemoryException)
        {
            // Oversized keys and malformed host data both belong on the normal path,
            // where a failure gets a per-request diagnostic.
            _window[slot] = null;
            return null;
        }
    }

    private Entry? FindOrAdd(byte[] binary, DecompileOptions options)
    {
        if (binary is not { Length: > 0 and <= MaxKeyBytes } ||
            options is not { KeepIntermediates: false } ||
            !string.IsNullOrWhiteSpace(options.DebugDumpDirectory)) return null;

        // Key construction runs on the producer thread. Do not touch Count or an
        // indexer supplied by an arbitrary IReadOnlyList: the host may implement
        // those members with blocking or side-effecting code. The pipeline remains
        // responsible for reading an ineligible collection on its worker thread.
        if (!BatchOptionWriter.IsKnownCollection(options.VertexInputs) ||
            !BatchOptionWriter.IsKnownCollection(options.SymbolBinders) ||
            options.SymbolBinders is null || options.SymbolBinders.Count != 0)
            return null;

        ReadOnlySpan<byte> key = default;
        for (int i = 0; i < _window.Length; i++)
        {
            Entry? previous = _window[i];
            if (previous is null || !binary.AsSpan().SequenceEqual(previous.Binary)) continue;
            if (key.IsEmpty) key = _writer.Encode(options);
            if (!key.SequenceEqual(previous.Options)) continue;
            _window[i] = null;
            return previous;
        }

        // Snapshot even a miss before enqueueing. A callback may immediately recycle
        // the binary or mutate FinalSymbols while the feeder is reading the next input.
        if (key.IsEmpty) key = _writer.Encode(options);
        if (binary.Length + key.Length > MaxKeyBytes) return null;
        return new Entry(binary.ToArray(), key.ToArray(), new SharedDecompile());
    }
}
