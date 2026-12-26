using Ruri.ShaderTools;
using Ruri.ShaderTools.Binding;
using Ruri.ShaderTools.Pipeline.Batching;
using Ruri.ShaderTools.Unity;
using Request = (byte[] Binary, Ruri.ShaderTools.DecompileOptions Options);

if (args is ["--scalar-bench", var captures, var snapshot])
{
    ScalarLayoutBenchmark.Run(captures, snapshot);
    return;
}

if (args is ["--compare", var root])
{
    BatchComparison.Run(root);
    return;
}

byte[] module = File.ReadAllBytes(args.Single());
using var decompiler = new ShaderDecompiler();
CheckEquivalence();
CheckOwnership();
CheckInFlight();
CheckP1Regressions();
CheckBypassesAndFailures();
CheckWindow();
CheckStreaming();
Console.WriteLine("Batch regressions passed");

static void Check(bool condition, string message)
{
    if (!condition) throw new Exception(message);
}

DecompileResult[] Run(Request[] batch, int expectedCalls, int workers = 4)
{
    var results = new DecompileResult[batch.Length];
    int calls = ShaderDecompileBatch.Run(batch, (i, r) =>
    {
        Check(Interlocked.CompareExchange(ref results[i], r, null) is null, $"Repeated callback {i}");
    }, workers, 100, default);
    Check(calls == expectedCalls, $"Expected {expectedCalls} executions, got {calls}");
    Check(results.Distinct(ReferenceEqualityComparer.Instance).Count() == batch.Length, "Shared result");
    for (int i = 0; i < batch.Length; i++)
    {
        var result = results[i];
        Check(result is not null, $"Missing callback {i}");
        Check(result!.FinalUnityMetadata == batch[i].Options.UnityMetadata, $"Wrong metadata {i}");
        if (batch[i].Options.Symbols is { } symbols)
            Check(result.FinalSymbols == symbols, $"Wrong symbols {i}");
    }
    return results;
}

static SerializedProgramData Symbols() => new()
{
    ConstantBufferParameters = [new()
    {
        Name = "UnityPerCamera", Size = 144,
        StructParameters = [new() { VectorMembers = [new() { Name = "member" }] }],
    }],
    BufferParameters = [new("a", 0), new("b", 1)],
    DescriptorSetParameters = [new() { Bindings = [new() { PackedInfo = 4 }] }],
    SamplerParameters = [new() { InlineState = InlineSamplerState.FromUnityFlags(1) }],
    UsedMaterials = ["first", "second"],
};

void CheckEquivalence()
{
    var alternate = module.ToArray();
    alternate[8] ^= 1; // generator word only, same size and same emitted source
    var inputs = new VertexInputBinding[] { new(3, "NORMAL"), new(4, "COLOR") };
    Request[] variants =
    [
        (module, new()), (alternate, new()), (module, new() { Format = ShaderBinaryFormat.SpirV }),
        (module, new() { ShaderModel = 50 }), (module, new() { TessellationVertex = true }),
        (module, new() { VertexInputs = inputs }), (module, new() { VertexInputs = inputs.Reverse().ToArray() }),
        (module, new() { VertexInputs = [new(3, "TEXCOORD"), inputs[1]] }),
        (module, new() { VertexInputs = [new(5, "NORMAL"), inputs[1]] }),
        (module, new() { Symbols = new() { EntryPoint = "vs" } }), (module, new() { Symbols = new() }),
    ];
    var different = Run(variants, variants.Length);
    Check(different.All(r => r.Success) && different[^2].Stage == PipelineStage.Vertex &&
        different[^1].Stage == PipelineStage.Fragment, "Entry selection changed");

    Action<SerializedProgramData>[] changes =
    [
        s => s.ConstantBufferParameters[0].Size = 128, // pair-conflict cases 6 and 8
        s => s.ConstantBufferParameters[0].StructParameters[0].VectorMembers[0].ColumnCount++,
        s => s.VectorParameters.Add(new() { NameIndex = 7 }),
        s => s.MatrixParameters.Add(new() { Type = ShaderParamType.Half }),
        s => s.TextureParameters.Add(new() { MultiSampled = true }),
        s => s.BufferBindingParameters.Add(new("UnityPerCamera", 1)),
        s => s.UAVParameters.Add(new() { OriginalIndex = 2 }),
        s => s.DescriptorSetParameters[0].Bindings[0].PackedInfo++,
        s => s.SamplerParameters[0].InlineState = InlineSamplerState.FromUnityFlags(2),
        s => s.BufferParameters.Reverse(),
        s => s.UsedMaterials.Reverse(),
        s => s.EntryPoint = "vs",
    ];
    var options = new DecompileOptions { Symbols = Symbols(), VertexInputs = inputs };
    var batch = new List<Request> { (module, options) };
    foreach (var change in changes)
    {
        var symbols = Symbols();
        change(symbols);
        batch.Add((module, new() { Symbols = symbols, VertexInputs = inputs }));
    }
    var copy = Symbols();
    copy.DebugName = "different diagnostic label";
    batch.Add((module.ToArray(), new() { Symbols = copy, VertexInputs = inputs.ToList() }));
    var results = Run(batch.ToArray(), batch.Count - 1);
    Check(results.All(r => r.Success), "Invalid symbol fixture");
    Check(ReferenceEquals(results[0].SourceCode, results[^1].SourceCode), "Equal inputs did not share source");
}

void CheckOwnership()
{
    var batch = Enumerable.Range(0, 128).Select(i => (module.ToArray(), new DecompileOptions
    {
        Symbols = new() { DebugName = $"shader-{i}" },
        UnityMetadata = new() { Name = $"asset-{i}" },
    })).ToArray();
    var results = Run(batch, 1, 8);
    Check(results.All(r => r.Success && r.FailedStage == DecompileStage.Completed &&
        ReferenceEquals(r.SourceCode, results[0].SourceCode)), "Concurrent reuse failed");

    var repeated = decompiler.Decompile([(module, new()), (module, new())], maxConcurrency: 1);
    Check(repeated[0].FinalSymbols != repeated[1].FinalSymbols, "Shared fallback symbols");
    Check(ReferenceEquals(repeated[0].SourceCode, repeated[1].SourceCode), "Array API skipped reuse");
    Check(!ReferenceEquals(results[0].SourceCode, repeated[0].SourceCode), "Reuse across batches");

    using var handed = new ManualResetEventSlim();
    var first = module.ToArray();
    IEnumerable<Request> Recycled()
    {
        yield return (first, new() { Symbols = new() });
        Check(handed.Wait(TimeSpan.FromSeconds(10)), "Sequence was read ahead of delivery");
        yield return (module, new() { Symbols = new() });
        yield return (first, new() { Symbols = new() { EntryPoint = "vs" } });
    }
    string? original = null;
    decompiler.DecompileEach(Recycled(), (index, result) =>
    {
        if (index == 0)
        {
            original = result.SourceCode;
            result.SourceCode = "caller mutation";
            result.FinalSymbols!.EntryPoint = "vs";
            first[8] ^= 1;
            handed.Set();
        }
        else if (index == 1)
            Check(original is not null && ReferenceEquals(result.SourceCode, original), "Snapshot changed");
        else
            Check(result.Stage == PipelineStage.Vertex, "Stale lookup after recycling inputs");
    }, maxConcurrency: 1);
}

void CheckBypassesAndFailures()
{
    var binder = new CountingBinder();
    var directory = Directory.CreateTempSubdirectory();
    try
    {
        var bound = new DecompileOptions { SymbolBinders = [binder] };
        var keep = new DecompileOptions { KeepIntermediates = true };
        var dump = new DecompileOptions { DebugDumpDirectory = directory.FullName };
        var large = new DecompileOptions { Symbols = new() { UsedMaterials = [new string('x', 200_000)] } };
        var results = Run([(module, bound), (module, bound), (module, keep), (module, keep),
            (module, dump), (module, dump), (module, large), (module, large)], 8);
        Check(results.All(r => r.Success) && binder.Count == 2, "Side-effecting request skipped");
        Check(results[2].FinalSpirv is not null && results[3].FinalSpirv is not null, "Missing snapshots");

        byte[] bad = [1, 2, 3];
        var failures = Run(Enumerable.Range(0, 32).Select(i => (bad, new DecompileOptions
            { Symbols = new() { DebugName = i.ToString() }, UnityMetadata = new() })).ToArray(), 32);
        Check(failures.All(r => !r.Success && r.FailedStage == DecompileStage.FrontendConversion &&
            !string.IsNullOrEmpty(r.ErrorMessage)), "Missing failure diagnostics");
        var dumps = Run(Enumerable.Range(0, 2).Select(i => (bad, new DecompileOptions
            { DebugDumpDirectory = directory.FullName, DebugDumpStem = $"failure-{i}" })).ToArray(), 2);
        for (int i = 0; i < dumps.Length; i++)
            Check(File.Exists(Path.Combine(directory.FullName, $"failure-{i}.error.txt")), "Missing failure dump");
    }
    finally
    {
        directory.Delete(recursive: true);
    }
}

void CheckInFlight()
{
    // Hold the first callback. With two workers the other one must be able to
    // pass four duplicates and deliver the independent fragment request. The
    // synchronization is deliberately outside VertexInputs so the collection is
    // still an ordinary array eligible for reuse.
    using var release = new ManualResetEventSlim();
    var inputs = new[] { new VertexInputBinding(3, "NORMAL") };
    var batch = Enumerable.Range(0, 5).Select(i => (module, new DecompileOptions
    {
        Symbols = new() { EntryPoint = "vs", DebugName = i.ToString() },
        VertexInputs = inputs,
    })).Append((module, new DecompileOptions())).ToArray();
    var seen = new int[batch.Length];
    int calls = ShaderDecompileBatch.Run(batch, (i, r) =>
    {
        Check(r.Success && Interlocked.Increment(ref seen[i]) == 1, $"In-flight delivery {i}: {r.ErrorMessage}");
        if (i == 0) Check(release.Wait(TimeSpan.FromSeconds(10)), "First callback blocked on a duplicate");
        if (i == 5) release.Set();
    }, 2, 100, default);
    Check(calls == 2 && seen.All(n => n == 1), "In-flight requests occupied both workers");
}

void CheckP1Regressions()
{
    CheckCustomVertexInputsAreNotReused();
    CheckCustomCollectionsAreNotReadByTheFeeder();
    CheckDiagnosticsArePerRequest();
}

void CheckCustomVertexInputsAreNotReused()
{
    var first = new DecompileOptions
    {
        Symbols = new() { EntryPoint = "vs" },
        VertexInputs = new[] { new VertexInputBinding(3, "NORMAL") },
    };
    var second = new DecompileOptions
    {
        Symbols = new() { EntryPoint = "vs" },
        VertexInputs = new ThrowingEnumerationInputs(),
    };
    var results = new DecompileResult[2];

    int calls = ShaderDecompileBatch.Run([(module, first), (module, second)],
        (index, result) => results[index] = result, 1, 100, default);

    Check(calls == 2, "Custom vertex inputs were reused");
    Check(results[0].Success, "Standard vertex input request failed");
    Check(!results[1].Success && results[1].FailedStage == DecompileStage.SourceEmission,
        "Custom vertex input enumeration failure was hidden");
    Check(results[1].NativeToolDiagnostics is null, "Custom vertex input failure inherited native diagnostics");
}

void CheckCustomCollectionsAreNotReadByTheFeeder()
{
    int ownerThread = Environment.CurrentManagedThreadId;
    var binders = new OwnerThrowingBinders(ownerThread);
    var binderOptions = new DecompileOptions { SymbolBinders = binders };
    var binderResult = (DecompileResult?)null;

    int calls = ShaderDecompileBatch.Run([(module, binderOptions)], (_, value) => binderResult = value,
        1, 100, default);

    Check(calls == 1 && binderResult?.Success == true, "Custom binder collection request failed");
    Check(!binders.ReadByOwner, "Feeder read a custom binder collection");

    var inputs = new ThrowingIndexerInputs();
    var inputOptions = new DecompileOptions { VertexInputs = inputs };
    var inputResult = (DecompileResult?)null;
    calls = ShaderDecompileBatch.Run([(module, inputOptions)], (_, value) => inputResult = value,
        1, 100, default);

    Check(calls == 1 && inputResult?.Success == true, "Custom vertex collection request failed");
    Check(!inputs.ReadByProducer, "Feeder indexed a custom vertex collection");
}

void CheckDiagnosticsArePerRequest()
{
    byte[] noEntryPoint = module[..40];
    byte[] invalid = [1, 2, 3];
    var batch = new Request[]
    {
        (module, new()),
        (noEntryPoint, new()),
        (module, new()),
        (invalid, new()),
    };
    var results = Run(batch, 3, workers: 1);

    Check(!results[1].Success && results[1].FailedStage == DecompileStage.SourceEmission &&
        results[1].NativeToolDiagnostics?.Contains("spirv-cross", StringComparison.Ordinal) == true,
        "Missing the no-entry-point native diagnostic");
    Check(!results[3].Success && results[3].FailedStage == DecompileStage.FrontendConversion &&
        results[3].NativeToolDiagnostics is null,
        "Frontend failure inherited a prior request diagnostic");
}

void CheckWindow()
{
    Request regular = (module, new());
    Request bypass = (module, new() { KeepIntermediates = true });
    var gap = Enumerable.Repeat(bypass, 31);
    Run([regular, .. gap, regular, .. gap, regular], 63);
    Run([regular, .. gap, bypass, regular], 34);
    var unique = Enumerable.Range(0, 100).Select(i => (module, new DecompileOptions
        { Symbols = new() { UsedMaterials = [i.ToString()] } })).ToArray();
    Run(unique, unique.Length);

    var recent = new RecentDecompiles();
    Check(recent.Register(0, new byte[256 * 1024 + 1], new()) is null, "Oversized binary cached");
    var result = new DecompileResult { Success = true, SourceCode = new string('x', 256 * 1024) };
    Check(BatchSource.Capture(result) is not null, "Source at byte limit skipped");
    result.SourceCode += "x";
    Check(BatchSource.Capture(result) is null, "Oversized source cached");
}

void CheckStreaming()
{
    const int count = 100_000;
    int delivered = 0;
    int caller = Environment.CurrentManagedThreadId;
    IEnumerable<Request> Stream()
    {
        var options = new DecompileOptions();
        for (int i = 0; i < count; i++)
        {
            Check(Environment.CurrentManagedThreadId == caller, "Enumerator switched threads");
            Check(i - Volatile.Read(ref delivered) <= 3, "Unbounded prefetch");
            yield return (module, options);
        }
    }
    int calls = ShaderDecompileBatch.Run(Stream(), (i, result) =>
    {
        Check(Environment.CurrentManagedThreadId != caller && result.Success, "Incorrect worker delivery");
        Check(Interlocked.Increment(ref delivered) == i + 1, "Missing, duplicated or reordered index");
    }, 1, 100, default);
    Check(calls == 1 && delivered == count, "Long duplicate stream");

    using var stop = new CancellationTokenSource();
    delivered = 0;
    try
    {
        decompiler.DecompileEach(Stream(), (_, _) =>
        {
            if (Interlocked.Increment(ref delivered) == 5) stop.Cancel();
        }, maxConcurrency: 1, cancellationToken: stop.Token);
        throw new Exception("Cancellation swallowed");
    }
    catch (OperationCanceledException ex) when (ex.CancellationToken == stop.Token) { }
    Check(delivered == 5, "Callback after cancellation");

    var failure = new Exception("callback failed");
    delivered = 0;
    try
    {
        decompiler.DecompileEach(Stream(), (_, _) =>
        {
            if (Interlocked.Increment(ref delivered) == 5) throw failure;
        }, maxConcurrency: 1);
        throw new Exception("Callback exception swallowed");
    }
    catch (Exception ex) when (ex == failure) { }
    Check(delivered == 5, "Callback after failure");

    var feedFailure = new Exception("enumeration failed");
    IEnumerable<Request> BrokenFeed()
    {
        yield return (module, new());
        throw feedFailure;
    }
    try
    {
        decompiler.DecompileEach(BrokenFeed(), (_, _) => { }, maxConcurrency: 2);
        throw new Exception("Enumerator exception swallowed");
    }
    catch (Exception ex) when (ex == feedFailure) { }
}

sealed class ThrowingEnumerationInputs : IReadOnlyList<VertexInputBinding>
{
    public int Count => 1;
    public VertexInputBinding this[int i] => new(3, "NORMAL");
    public IEnumerator<VertexInputBinding> GetEnumerator() => throw new InvalidOperationException("enumerator failure");

    System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
}

sealed class ThrowingIndexerInputs : IReadOnlyList<VertexInputBinding>
{
    public bool ReadByProducer { get; private set; }
    public int Count => 1;
    public VertexInputBinding this[int i]
    {
        get
        {
            ReadByProducer = true;
            throw new InvalidOperationException("producer must not index this collection");
        }
    }

    public IEnumerator<VertexInputBinding> GetEnumerator() => Array.Empty<VertexInputBinding>().AsEnumerable().GetEnumerator();
    System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
}

sealed class OwnerThrowingBinders(int ownerThread) : IReadOnlyList<IModuleSymbolBinder>
{
    public bool ReadByOwner { get; private set; }
    public int Count
    {
        get
        {
            if (Environment.CurrentManagedThreadId == ownerThread)
            {
                ReadByOwner = true;
                throw new InvalidOperationException("producer must not read this collection");
            }

            return 0;
        }
    }

    public IModuleSymbolBinder this[int i] => throw new InvalidOperationException("producer must not index this collection");
    public IEnumerator<IModuleSymbolBinder> GetEnumerator() => Array.Empty<IModuleSymbolBinder>().AsEnumerable().GetEnumerator();
    System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
}

sealed class CountingBinder : IModuleSymbolBinder
{
    public int Count;
    public void Bind(ModuleLayout layout, SerializedProgramData symbols, ICollection<BoundMemberName> names)
        => Interlocked.Increment(ref Count);
}
