using System.Collections.Concurrent;
using System.Runtime.ExceptionServices;

namespace Ruri.ShaderTools.Pipeline.Batching;

internal readonly record struct BatchRequest(int Index, byte[] Binary, DecompileOptions Options, SharedDecompile? Shared);

/// <summary>
/// Runs many decompiles across a worker pool.
///
/// Each worker owns its OWN <see cref="ShaderDecompiler"/>. That is not
/// defensive: a decompiler carries per-call state (the structuring log, the last
/// native diagnostic, resolved block names), so sharing one across threads
/// silently cross-contaminates diagnostics between shaders. A private instance
/// per worker costs nothing — construction resolves no resources.
///
/// Work is pulled from one queue rather than partitioned up front, because
/// per-shader cost varies by orders of magnitude and a static split leaves most
/// workers idle behind one pathological shader.
///
/// The queue is fed from the caller's sequence while the workers drain it, and never holds
/// more than a couple of requests per worker, so a sequence that prepares each request as it
/// is read runs ahead of the workers by exactly that much. Equivalent requests keep their
/// own queue positions and callbacks, sharing only a bounded window of successful sources.
/// </summary>
internal static class ShaderDecompileBatch
{
    /// <summary>How many requests wait in the queue per worker, so none of them starves while the sequence prepares the next.</summary>
    private const int QueuedPerWorker = 2;

    /// <returns>The number of actual pipeline calls, excluding reused results.</returns>
    public static int Run(
        IEnumerable<(byte[] Binary, DecompileOptions Options)> requests,
        Action<int, DecompileResult> onResult,
        int maxConcurrency,
        int cpuUsageCapPercent,
        CancellationToken cancellationToken,
        bool reuse = true)
    {
        cancellationToken.ThrowIfCancellationRequested();
        // Decompiling is compute from end to end; a worker per core is the whole machine, and two
        // per core only made them take turns.
        int workerCount = maxConcurrency > 0 ? maxConcurrency : Math.Max(1, Environment.ProcessorCount);

        // A deferred duplicate leaves the queue but still consumes its place in the
        // original bound (queued + running) until the worker has delivered it.
        using var outstanding = reuse ? new SemaphoreSlim(workerCount * (QueuedPerWorker + 1)) : null;
        using var queue = new BlockingCollection<BatchRequest>(workerCount * QueuedPerWorker);
        using var gate = new CpuAdmissionGate(workerCount, cpuUsageCapPercent, cancellationToken);
        using var halt = CancellationTokenSource.CreateLinkedTokenSource(gate.MonitorToken);

        var workers = new Task<int>[workerCount];
        for (int i = 0; i < workerCount; i++)
        {
            workers[i] = Task.Run(() => Work(queue, outstanding, gate, onResult, halt), CancellationToken.None);
        }

        ExceptionDispatchInfo? feedFailure = Feed(requests, queue, outstanding, halt, reuse ? new RecentDecompiles() : null);
        int[] executions = Task.WhenAll(workers).GetAwaiter().GetResult();
        feedFailure?.Throw();
        cancellationToken.ThrowIfCancellationRequested();
        return executions.Sum();
    }

    /// <summary>
    /// The caller's sequence into the queue, in order, on the calling thread. A sequence that
    /// throws stops the workers and is rethrown once they are gone; a worker that throws stops
    /// the sequence, and the wait for the workers reports it.
    /// </summary>
    private static ExceptionDispatchInfo? Feed(
        IEnumerable<(byte[] Binary, DecompileOptions Options)> requests,
        BlockingCollection<BatchRequest> queue,
        SemaphoreSlim? outstanding,
        CancellationTokenSource halt,
        RecentDecompiles? recent)
    {
        try
        {
            int index = 0;
            foreach ((byte[] binary, DecompileOptions options) in requests)
            {
                outstanding?.Wait(halt.Token);
                var shared = recent?.Register(index, binary, options);
                queue.Add(new BatchRequest(index++, binary, options, shared), halt.Token);
            }
            return null;
        }
        catch (OperationCanceledException) when (halt.IsCancellationRequested)
        {
            return null;
        }
        catch (Exception exception)
        {
            halt.Cancel();
            return ExceptionDispatchInfo.Capture(exception);
        }
        finally
        {
            queue.CompleteAdding();
        }
    }

    private static int Work(
        BlockingCollection<BatchRequest> queue,
        SemaphoreSlim? outstanding,
        CpuAdmissionGate gate,
        Action<int, DecompileResult> onResult,
        CancellationTokenSource halt)
    {
        int executions = 0;
        try
        {
            using var decompiler = new ShaderDecompiler();
            foreach (var request in queue.GetConsumingEnumerable(halt.Token))
            {
                BatchSource? source = null;
                if (request.Shared?.TryDefer(request, out source) == true) continue;

                var result = source?.For(request.Options) ?? Execute(request);
                List<BatchRequest>? waiting = null;
                if (source is null && request.Shared is not null)
                {
                    source = BatchSource.Capture(result);
                    waiting = request.Shared.Complete(source);
                }
                Deliver(request, result);
                if (waiting is null) continue;
                foreach (var duplicate in waiting)
                {
                    // A failure or an oversized source requires an independent run.
                    Deliver(duplicate, source?.For(duplicate.Options) ?? Execute(duplicate));
                }
            }

            void Deliver(BatchRequest request, DecompileResult result)
            {
                halt.Token.ThrowIfCancellationRequested();
                onResult(request.Index, result);
                outstanding?.Release();
            }

            DecompileResult Execute(BatchRequest request)
            {
                if (!gate.Acquire(halt.Token)) throw new OperationCanceledException(halt.Token);
                try
                {
                    executions++;
                    return decompiler.Decompile(request.Binary, request.Options);
                }
                catch (Exception exception) when (exception is not OutOfMemoryException)
                {
                    // A broken shader is a result, not a batch failure.
                    return new DecompileResult
                    {
                        Success = false,
                        ErrorMessage = $"Worker exception: {exception}",
                        FailedStage = DecompileStage.NotStarted,
                    };
                }
                finally
                {
                    gate.Release();
                }
            }
        }
        catch (OperationCanceledException) when (halt.IsCancellationRequested)
        {
        }
        catch
        {
            halt.Cancel();
            throw;
        }
        return executions;
    }
}
