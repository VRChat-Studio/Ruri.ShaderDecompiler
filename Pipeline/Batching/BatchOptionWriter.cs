using System.Buffers;
using System.Runtime.InteropServices;

namespace Ruri.ShaderTools.Pipeline.Batching;

internal sealed class BatchOptionWriter(int byteLimit, bool requireCompleteCollections = false)
{
    private readonly ArrayBufferWriter<byte> _scratch = new();

    // Reading Count and the indexer is part of key construction on the feeder
    // thread. Only these two concrete collections have the ordinary, immediate
    // read behavior the batch can rely on. An arbitrary IReadOnlyList may block,
    // throw, or produce different values when it is enumerated by the pipeline.
    internal static bool IsKnownCollection<T>(IReadOnlyList<T>? values)
        => values is null || values.GetType() == typeof(T[]) || values.GetType() == typeof(List<T>);

    // Fixed-width values and length-prefixed strings/lists in input order. Keep this
    // in sync with the stored symbol fields. DebugName labels diagnostics and
    // UnityMetadata is pass-through only. Computed getters just repeat stored fields.
    public ReadOnlySpan<byte> Encode(DecompileOptions options)
    {
        _scratch.ResetWrittenCount();
        Write(options.Format);
        Write(options.ShaderModel);
        Write(options.TessellationVertex);
        Write(options.VertexInputs, static (w, input) => { w.Write(input.Location); w.Write(input.Semantic); });
        if (options.Symbols is { } symbols) WriteSymbols(symbols);
        return _scratch.WrittenSpan;
    }

    // Like Encode, the returned view is valid only until the next call on this writer.
    internal ReadOnlySpan<byte> EncodeSymbols(SerializedProgramData symbols)
    {
        _scratch.ResetWrittenCount();
        WriteSymbols(symbols);
        return _scratch.WrittenSpan;
    }

    private void WriteSymbols(SerializedProgramData symbols)
    {
        Write(symbols.EntryPoint);
        Write(symbols.VectorParameters, Numeric);
        Write(symbols.MatrixParameters, Numeric);
        Write(symbols.TextureParameters, static (w, t) =>
        {
            w.Write(t.Name); w.Write(t.NameIndex); w.Write(t.Index);
            w.Write(t.SamplerIndex); w.Write(t.MultiSampled); w.Write(t.Dim);
        });
        Write(symbols.BufferParameters, Buffer);
        Write(symbols.ConstantBufferParameters, static (w, cb) =>
        {
            w.Write(cb.Name); w.Write(cb.NameIndex); w.Write(cb.Size); w.Write(cb.IsPartialCB);
            w.Write(cb.MatrixParameters, Numeric);
            w.Write(cb.VectorParameters, Numeric);
            w.Write(cb.StructParameters, static (w, s) =>
            {
                w.Write(s.Name); w.Write(s.NameIndex); w.Write(s.Index); w.Write(s.ArraySize); w.Write(s.StructSize);
                w.Write(s.VectorMembers, Numeric);
                w.Write(s.MatrixMembers, Numeric);
            });
        });
        Write(symbols.BufferBindingParameters, Buffer);
        Write(symbols.UAVParameters, static (w, u) =>
        {
            w.Write(u.Name); w.Write(u.NameIndex); w.Write(u.Index); w.Write(u.OriginalIndex);
        });
        Write(symbols.SamplerParameters, static (w, s) =>
        {
            w.Write(s.Sampler); w.Write(s.BindPoint); w.Write(s.Name);
            w.Write(s.InlineState is not null);
            if (s.InlineState is not { } state) return;
            w.Write(state.Filter); w.Write(state.WrapU); w.Write(state.WrapV); w.Write(state.WrapW);
            w.Write(state.Compare); w.Write(state.Anisotropy);
        });
        Write(symbols.DescriptorSetParameters, static (w, set) =>
        {
            w.Write(set.Name); w.Write(set.NameIndex); w.Write(set.SetId); w.Write(set.MaxBindingIndex);
            w.Write(set.Bindings, static (w, b) =>
            {
                w.Write(b.Name); w.Write(b.NameIndex); w.Write(b.BindingIndex);
                w.Write(b.DescriptorType); w.Write(b.PackedBinding); w.Write(b.PackedInfo);
            });
        });
        Write(symbols.UsedMaterials, static (w, name) => w.Write(name));
    }

    private static void Numeric(BatchOptionWriter w, NumericShaderParameter n)
    {
        w.Write(n.Name); w.Write(n.NameIndex); w.Write(n.Index); w.Write(n.ArraySize);
        w.Write(n.Type); w.Write(n.RowCount); w.Write(n.ColumnCount); w.Write(n.IsMatrix);
    }

    private static void Buffer(BatchOptionWriter w, BufferBindingParameter b)
    {
        w.Write(b.Name); w.Write(b.NameIndex); w.Write(b.Index); w.Write(b.ArraySize);
    }

    private void Write<T>(IReadOnlyList<T>? values, Action<BatchOptionWriter, T> write)
    {
        if (requireCompleteCollections && values is null)
            throw new NotSupportedException("Missing shader parameter collection.");
        if (!IsKnownCollection(values))
            throw new NotSupportedException("Batch reuse requires an array or List<T> option collection.");

        int count = values?.Count ?? -1;
        Write(count);
        for (int i = 0; i < count; i++) write(this, values![i]);
    }

    private void Write(string? value)
    {
        Write(value?.Length ?? -1);
        Append(MemoryMarshal.AsBytes(value.AsSpan()));
    }

    private void Write<T>(T value) where T : unmanaged
        => Append(MemoryMarshal.AsBytes(new ReadOnlySpan<T>(in value)));

    private void Append(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length > byteLimit - _scratch.WrittenCount) throw new NotSupportedException("Batch key too large.");
        _scratch.Write(bytes);
    }
}
