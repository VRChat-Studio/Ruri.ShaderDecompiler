using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using Ruri.ShaderTools;
using Ruri.ShaderTools.Pipeline.Batching;
using Ruri.ShaderTools.Unity;
using Request = (byte[] Binary, Ruri.ShaderTools.DecompileOptions Options);

// dotnet run -c Release --project Tests -- --compare <output/unity-implementation>
internal static class BatchComparison
{
    private static readonly (string Capture, int Shader, int Total, int Unique)[] Cases =
    [
        ("constant-buffer", 0, 240, 149),
        ("pair-conflict", 0, 12, 9),
        ("pair-conflict", 1, 183, 123),
        ("pair-conflict", 2, 264, 154),
        ("unity-macro", 0, 72, 40),
    ];

    public static void Run(string root)
    {
        var (all, unique) = Load(root);
        Console.WriteLine($".NET {Environment.Version}, Server GC {System.Runtime.GCSettings.IsServerGC}, SM 5.0, 8 workers, CPU cap 100%");
        Measure(all, "ABBAABBA");
        Measure(unique, "ABBA");
    }

    internal static (List<Request[]> All, List<Request[]> Unique) Load(string root, bool keepIntermediates = false)
    {
        var all = new List<Request[]>();
        var unique = new List<Request[]>();
        foreach (var (capture, shader, total, count) in Cases)
        {
            string dir = Path.Combine(root, capture + "-capture", "capture-01", $"shader-{shader:00}");
            var programs = JsonNode.Parse(File.ReadAllBytes(Path.Combine(dir, "programs.json")))!["Programs"]!.AsArray();
            var originals = new List<Request>();
            var singles = new List<Request>();
            var seen = new HashSet<(string Binary, string Stage, string Symbols)>();
            foreach (var program in programs)
            {
                byte[] binary = File.ReadAllBytes(Path.Combine(dir, (string)program!["BinaryFile"]!));
                var symbols = program["Symbols"]!.AsObject();
                Request request = (binary, new DecompileOptions
                {
                    ShaderModel = 50,
                    KeepIntermediates = keepIntermediates,
                    Symbols = symbols.Deserialize<SerializedProgramData>()!,
                    UnityMetadata = new UnityShaderMetadata { Name = (string)program["BinaryFile"]! },
                });
                originals.Add(request);
                // Independent oracle based on the full captured data, outside the timed region.
                symbols.Remove("DebugName");
                if (seen.Add((Convert.ToBase64String(binary), (string)program["Stage"]!, symbols.ToJsonString())))
                    singles.Add(request);
            }
            if (originals.Count != total || singles.Count != count)
                throw new Exception($"Unexpected fixture {dir}: {originals.Count} inputs, {singles.Count} unique");
            all.Add(originals.ToArray());
            unique.Add(singles.ToArray());
        }

        return (all, unique);
    }

    private static void Measure(List<Request[]> batches, string order)
    {
        var expected = batches.Select(batch => Execute(batch, false).Results).ToArray();
        var samples = new List<(char Mode, double Seconds, double MiB)>();
        Console.WriteLine($"{batches.Sum(batch => batch.Length)} inputs");
        foreach (char mode in "B" + order) // warm up both paths before recording
        {
            double seconds = 0;
            long bytes = 0;
            var calls = new List<int>();
            for (int b = 0; b < batches.Count; b++)
            {
                var batch = batches[b];
                var run = Execute(batch, mode == 'B');
                seconds += run.Seconds;
                bytes += run.Bytes;
                calls.Add(run.Calls);
                if (run.Calls != (mode == 'B' ? Cases[b].Unique : batch.Length))
                    throw new Exception($"Unexpected {mode} execution count in {Cases[b]}: {run.Calls}");
                if (Cases[b] is ("pair-conflict", 0, _, _) && batch.Length == 12)
                {
                    // The binaries agree but the second UnityPerCamera has a different size.
                    if (!batch[6].Binary.AsSpan().SequenceEqual(batch[8].Binary) ||
                        ReferenceEquals(run.Results[6].SourceCode, run.Results[8].SourceCode))
                        throw new Exception("Expected separate emissions for pair-conflict cases 6 and 8");
                }
                for (int i = 0; i < batch.Length; i++)
                {
                    var a = expected[b][i];
                    var r = run.Results[i];
                    if (!r.Success || !a.Success || r.SourceCode != a.SourceCode ||
                        r.SourceLanguage != a.SourceLanguage || r.SourceFileExtension != a.SourceFileExtension ||
                        r.Stage != a.Stage || r.FailedStage != a.FailedStage || r.ErrorMessage != a.ErrorMessage ||
                        r.FinalSymbols != batch[i].Options.Symbols || r.FinalUnityMetadata != batch[i].Options.UnityMetadata)
                        throw new Exception($"Difference in {Cases[b]} at {i}: {a.ErrorMessage} / {r.ErrorMessage}");
                }
            }
            double mib = bytes / 1048576.0;
            string label = samples.Count == 0 ? "warm-up" : mode.ToString();
            Console.WriteLine($"{label} {string.Join("/", calls)} = {calls.Sum()} calls, {seconds:F3}s, {mib:F1} MiB");
            samples.Add((mode, seconds, mib));
        }
        foreach (var group in samples.Skip(1).GroupBy(s => s.Mode))
            Console.WriteLine($"{group.Key} median {Median(group.Select(s => s.Seconds)):F3}s, {Median(group.Select(s => s.MiB)):F1} MiB");
    }

    private static double Median(IEnumerable<double> values)
    {
        var sorted = values.Order().ToArray();
        return (sorted[(sorted.Length - 1) / 2] + sorted[sorted.Length / 2]) / 2;
    }

    internal static (DecompileResult[] Results, int Calls, double Seconds, long Bytes) Execute(Request[] batch, bool reuse)
    {
        var results = new DecompileResult[batch.Length];
        long allocated = GC.GetTotalAllocatedBytes(true);
        long start = Stopwatch.GetTimestamp();
        int calls = ShaderDecompileBatch.Run(batch, (i, result) =>
        {
            if (Interlocked.CompareExchange(ref results[i], result, null) is not null)
                throw new Exception($"Repeated callback {i}");
        }, 8, 100, default, reuse);
        double seconds = Stopwatch.GetElapsedTime(start).TotalSeconds;
        long bytes = GC.GetTotalAllocatedBytes(true) - allocated;
        if (results.Contains(null!) || results.Distinct(ReferenceEqualityComparer.Instance).Count() != batch.Length)
            throw new Exception("Missing or aliased results");
        return (results, calls, seconds, bytes);
    }
}
