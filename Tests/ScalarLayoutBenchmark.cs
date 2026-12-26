using System.Diagnostics;
using Ruri.ShaderTools;
using Ruri.ShaderTools.Pipeline.Frontend;
using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.ScalarLayout;

// Run once per build. Compare the two length-prefixed snapshots byte for byte.
internal static class ScalarLayoutBenchmark
{
    public static void Run(string root, string snapshot)
    {
        var batches = BatchComparison.Load(root, keepIntermediates: true).All;
        using var decompiler = new ShaderDecompiler();
        var frontend = new SpirvFrontend();
        var modules = batches.SelectMany(b => b).Select(r =>
        {
            var format = ShaderBinaryFormatDetector.Detect(r.Options.Format, r.Binary);
            return frontend.Convert(format, r.Binary, r.Options.ShaderModel).Spirv;
        }).ToArray();
        var misses = modules.Where(NoScalarStride).ToArray();
        Console.WriteLine($".NET {Environment.Version}, {modules.Length} inputs, {misses.Length} without ArrayStride 4");

        // One warm-up and three measured passes, with no batch reuse.
        var results = new List<DecompileResult>(modules.Length);
        for (int pass = 0; pass <= 3; pass++)
        {
            results.Clear();
            double seconds = 0;
            long bytes = 0;
            foreach (var batch in batches)
            {
                var run = BatchComparison.Execute(batch, reuse: false);
                if (run.Calls != batch.Length) throw new Exception("Unexpected batch reuse");
                seconds += run.Seconds;
                bytes += run.Bytes;
                results.AddRange(run.Results);
            }
            foreach (var r in results)
                if (!r.Success) throw new Exception(r.ErrorMessage);
            if (pass > 0) Console.WriteLine($"pipeline {seconds * 1000:F3} ms, {bytes} bytes");
            Measure(modules, "vectorize", pass);
            if (misses.Length > 0) Measure(misses, "no stride", pass);
        }
        using var process = Process.GetCurrentProcess();
        Console.WriteLine($"peak working set {process.PeakWorkingSet64} bytes");

        using var writer = new BinaryWriter(File.Create(snapshot));
        for (int i = 0; i < modules.Length; i++)
        {
            var r = results[i];
            writer.Write((int)r.Stage);
            writer.Write((int)r.FailedStage);
            writer.Write(r.SourceLanguage);
            writer.Write(r.SourceFileExtension);
            writer.Write(r.SourceCode!);
            writer.Write(r.StructuringLog ?? "");
            Write(ScalarBlockVectorizer.Vectorize(modules[i]));
            Write(r.SpirvAfterFrontend!);
            Write(r.SpirvAfterStructuring!);
            Write(r.SpirvAfterSymbolInjection!);
            Write(r.FinalSpirv!);
        }

        void Write(byte[] data)
        {
            writer.Write(data.Length);
            writer.Write(data);
        }
    }

    private static bool NoScalarStride(byte[] module)
    {
        var reader = new SpirvModule.InstructionReader(SpirvModule.ReadWords(module));
        while (reader.MoveNext())
            if (reader.Current is [_, _, Decoration.ArrayStride, 4, ..] && reader.OpCode == SpvOpCode.OpDecorate)
                return false;
        return reader.AtEnd;
    }

    private static void Measure(byte[][] inputs, string label, int pass)
    {
        long allocated = GC.GetTotalAllocatedBytes(true);
        long start = Stopwatch.GetTimestamp();
        int unchanged = 0;
        foreach (var input in inputs)
            if (ReferenceEquals(input, ScalarBlockVectorizer.Vectorize(input))) unchanged++;
        double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        long bytes = GC.GetTotalAllocatedBytes(true) - allocated;
        if (pass > 0) Console.WriteLine($"{label} {ms:F3} ms, {bytes} bytes, {unchanged}/{inputs.Length} unchanged");
    }
}
