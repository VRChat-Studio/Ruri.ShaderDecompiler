using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;

namespace Ruri.ShaderTools.Spirv;

// ============================================================================
// The SPIR-V "world": a data-oriented module representation.
//
// Storage model — chunked word arena + instruction handles:
//
//   chunk 0 : the parsed module's words, verbatim (one allocation, one copy)
//   chunk n : bump-allocated overflow for instructions whose word count grew
//
//   SpirvInstruction is a HANDLE — (chunk, start, length) plus the opcode.
//   It owns no array. Reading operands is a `Span<uint>` over the chunk, so a
//   full module walk allocates nothing at all.
//
// Why chunks and not one growable array: a `Span<uint>` handed out by
// `SpirvInstruction.Words` must stay valid while other instructions are
// resized. A single array would have to be reallocated on growth, silently
// invalidating every live span. Chunks are append-only and never moved, so a
// span obtained before an unrelated edit still points at live storage.
//
// What this replaces: the previous design gave every instruction its own
// `uint[]`, produced by `words.Skip(offset).Take(wordCount).ToArray()` during
// parse. A 10k-instruction module cost 10k arrays + 20k LINQ enumerators
// before a single transform ran. Now it costs one array and one memcpy.
//
// Mutation model:
//   * `Nop()`      — shrinks in place (length 1). Free, never touches the arena.
//   * `SetWords()` — same length rewrites in place; a longer instruction takes
//                    a fresh arena slice. Old storage is abandoned (arena is
//                    bump-only); serialization walks the instruction table, so
//                    abandoned words are never emitted.
//   * inserts      — plain `List<SpirvInstruction>` inserts at the three
//                    section anchors below.
//
// Byte-exactness contract: `ToBytes` writes the header followed by every
// instruction in table order, recomputing word 0 from (OpCode, word count) —
// including OpNop placeholders. Insertion order affects the emitted bytes:
// decoration batches prepend in reverse call order and debug names append in
// call order, after the module preamble and any source records.
// ============================================================================
public sealed class SpirvModule
{
    /// <summary>SPIR-V module magic number (word 0).</summary>
    public const uint MagicNumber = 0x07230203;

    /// <summary>Magic, version, generator, id bound, reserved.</summary>
    public const int HeaderWordCount = 5;

    /// <summary>Word 3 of the header: the exclusive upper bound on result ids.</summary>
    private const int IdBoundWord = 3;

    // Overflow chunks are sized so a typical rewrite never needs more than a
    // couple of them, while a pathological one-instruction-per-chunk case still
    // costs O(1) allocations per oversized instruction.
    private const int DefaultChunkWords = 8192;

    private readonly List<uint[]> _chunks = new(2);
    private int _tailChunk;
    private int _tailUsed;
    private uint _maxResultId;

    public uint[] Header { get; private set; } = Array.Empty<uint>();
    public List<SpirvInstruction> Instructions { get; } = new();

    private SpirvModule() { }

    internal ref struct InstructionReader
    {
        private readonly ReadOnlySpan<uint> _words;
        private int _next;

        public InstructionReader(ReadOnlySpan<uint> words)
        {
            _words = words;
            _next = HeaderWordCount;
        }

        public int Offset { get; private set; }
        public ReadOnlySpan<uint> Current { get; private set; }
        public ushort OpCode => SpvOpCode.GetOpCode(Current[0]);
        public bool AtEnd => _next == _words.Length;

        public bool MoveNext()
        {
            if (_next >= _words.Length) return false;
            int length = SpvOpCode.GetWordCount(_words[_next]);
            if (length == 0 || length > _words.Length - _next) return false;
            Offset = _next;
            Current = _words.Slice(Offset, length);
            _next += length;
            return true;
        }

        public bool ReadToEnd()
        {
            while (MoveNext()) { }
            return AtEnd;
        }
    }

    // ---- parse / serialize -------------------------------------------------

    public static SpirvModule Parse(byte[] bytes) => Parse((ReadOnlySpan<byte>)bytes);

    internal static ReadOnlySpan<uint> ReadWords(ReadOnlySpan<byte> bytes)
    {
        var words = MemoryMarshal.Cast<byte, uint>(bytes);
        if (words.Length < HeaderWordCount || words[0] != MagicNumber)
        {
            throw new ArgumentException("Invalid SPIR-V binary.");
        }
        return words;
    }

    /// <summary>Return the named OpEntryPoint, or the first declaration on a miss.
    /// Slot assignment needs its interface IDs and emission needs the same name and model.</summary>
    internal static ReadOnlySpan<uint> FindEntryPoint(byte[] spirv, string? preferredName, out string? name)
    {
        var reader = new InstructionReader(ReadWords(spirv));
        ReadOnlySpan<uint> first = [];
        name = null;
        while (reader.MoveNext())
        {
            var entry = reader.Current;
            if (reader.OpCode != SpvOpCode.OpEntryPoint) continue;

            string candidate = Encoding.UTF8.GetString(SpirvLiteral.EntryPointName(entry, out _));
            if (first.IsEmpty)
            {
                first = entry;
                name = candidate;
                if (string.IsNullOrWhiteSpace(preferredName)) break;
            }
            if (string.Equals(candidate, preferredName, StringComparison.Ordinal))
            {
                name = candidate;
                return entry;
            }
        }
        return first;
    }

    public static SpirvModule Parse(ReadOnlySpan<byte> bytes)
    {
        uint[] words = ReadWords(bytes).ToArray();
        var module = new SpirvModule();
        module._chunks.Add(words);
        module._tailChunk = 0;
        module._tailUsed = words.Length;   // chunk 0 is fully occupied by the parse
        module.Header = words.AsSpan(0, HeaderWordCount).ToArray();

        var reader = new InstructionReader(words);
        while (reader.MoveNext())
        {
            var instruction = new SpirvInstruction(module, reader.OpCode, chunk: 0,
                start: reader.Offset, length: reader.Current.Length, offset: reader.Offset);
            module.Instructions.Add(instruction);
            module.ObserveResultId(instruction);
        }

        return module;
    }

    public byte[] ToBytes()
    {
        int total = Header.Length;
        List<SpirvInstruction> instructions = Instructions;
        for (int i = 0; i < instructions.Count; i++)
        {
            total += instructions[i].Length;
        }

        byte[] bytes = new byte[total * 4];
        Span<uint> output = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(bytes.AsSpan());
        Header.CopyTo(output);

        int cursor = Header.Length;
        for (int i = 0; i < instructions.Count; i++)
        {
            SpirvInstruction instruction = instructions[i];
            Span<uint> source = instruction.Words;
            // Word 0 is authoritative-by-reconstruction: the opcode field and the
            // handle's length win over whatever the slot happens to hold, so an
            // in-place shrink (Nop) or a SetWords never leaves a stale header.
            source[0] = SpvOpCode.MakeInstructionWord(instruction.OpCode, (ushort)instruction.Length);
            source.CopyTo(output[cursor..]);
            cursor += source.Length;
        }

        return bytes;
    }

    // ---- id allocation -----------------------------------------------------

    // Reserve space for the new exclusive bound before changing either counter.
    public uint AllocateId()
    {
        uint bound = (uint)IdBound;
        if (bound == MaxIdBound || _maxResultId >= MaxIdBound - 1)
            throw new InvalidOperationException("SPIR-V ID bound exhausted.");
        uint nextId = Math.Max(bound, _maxResultId + 1);
        Header[IdBoundWord] = nextId + 1;
        _maxResultId = nextId;
        return nextId;
    }

    /// <summary>Exclusive upper bound on result ids — the sizing input for every
    /// id-indexed analysis table.</summary>
    public int IdBound => Header[IdBoundWord] is > 0 and <= MaxIdBound
        ? (int)Header[IdBoundWord]
        : throw new ArgumentException("Invalid SPIR-V ID bound.");

    // SPIRV-Tools default universal limit. Check before sizing ID-indexed tables.
    internal const uint MaxIdBound = 0x3fffff;

    internal void ObserveResultId(SpirvInstruction instruction)
    {
        int? resultIndex = SpvInstructionTraits.GetResultIdIndex(instruction);
        if (resultIndex.HasValue)
        {
            uint id = instruction[resultIndex.Value];
            if (id > _maxResultId)
            {
                _maxResultId = id;
            }
        }
    }

    // ---- arena -------------------------------------------------------------

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal Span<uint> Slice(int chunk, int start, int length) => _chunks[chunk].AsSpan(start, length);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal uint WordAt(int chunk, int index) => _chunks[chunk][index];

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal void SetWordAt(int chunk, int index, uint value) => _chunks[chunk][index] = value;

    // Reserve `length` contiguous words. Never moves previously handed-out
    // storage, so live spans stay valid across unrelated edits.
    private void Reserve(int length, out int chunk, out int start)
    {
        if (_chunks.Count == 0 || _tailUsed + length > _chunks[_tailChunk].Length)
        {
            int size = Math.Max(DefaultChunkWords, length);
            _chunks.Add(new uint[size]);
            _tailChunk = _chunks.Count - 1;
            _tailUsed = 0;
        }

        chunk = _tailChunk;
        start = _tailUsed;
        _tailUsed += length;
    }

    internal void Rewrite(SpirvInstruction instruction, ReadOnlySpan<uint> words)
    {
        if (words.Length <= instruction.Length)
        {
            // Fits (or shrinks) in place — the common case for Nop and for
            // access-chain retargeting that keeps its operand count.
            words.CopyTo(Slice(instruction.Chunk, instruction.Start, words.Length));
            instruction.Length = words.Length;
        }
        else
        {
            Reserve(words.Length, out int chunk, out int start);
            words.CopyTo(Slice(chunk, start, words.Length));
            instruction.Chunk = chunk;
            instruction.Start = start;
            instruction.Length = words.Length;
        }

        instruction.OpCode = SpvOpCode.GetOpCode(words[0]);
        ObserveResultId(instruction);
    }

    // Materialise a brand-new instruction. `Offset` stays 0 — diagnostics
    // distinguish parsed instructions (real stream offset) from synthesized
    // ones exactly as before.
    public SpirvInstruction CreateInstruction(ushort opCode, ReadOnlySpan<uint> words)
    {
        Reserve(words.Length, out int chunk, out int start);
        words.CopyTo(Slice(chunk, start, words.Length));
        var instruction = new SpirvInstruction(this, opCode, chunk, start, words.Length, offset: 0);
        ObserveResultId(instruction);
        return instruction;
    }

    // ---- section anchors ---------------------------------------------------
    //
    // SPIR-V's logical layout gives three insertion regions the transforms use.
    // Recompute each anchor after edits so later inserts see the new layout.
    //
    //   [header][caps/ext/memory/entry/exec/source][DEBUG NAMES][DECORATIONS][TYPES…][functions]
    //                                                ^append       ^prepend     ^append

    // First OpType* instruction (opcode range OpTypeVoid..OpTypePointer).
    public int FindFirstTypeInstructionIndex()
    {
        List<SpirvInstruction> instructions = Instructions;
        for (int i = 0; i < instructions.Count; i++)
        {
            if (SpvOpCode.IsTypeDeclaration(instructions[i].OpCode))
            {
                return i;
            }
        }
        return instructions.Count;
    }

    // One past the LAST OpType* instruction. Note this can sit before trailing
    // constants / global variables — that is the original behaviour and the
    // reason newly emitted constants land where they do.
    public int FindTypeSectionEndIndex()
    {
        List<SpirvInstruction> instructions = Instructions;
        int lastTypeIndex = -1;
        for (int i = 0; i < instructions.Count; i++)
        {
            if (SpvOpCode.IsTypeDeclaration(instructions[i].OpCode))
            {
                lastTypeIndex = i;
            }
        }
        return lastTypeIndex >= 0 ? lastTypeIndex + 1 : instructions.Count;
    }

    // Names follow every execution mode and source/string record, even when
    // replacing the last old name. OpModuleProcessed starts the next section.
    public int FindDebugInsertionIndex()
    {
        int index = 0;
        while (index < Instructions.Count && Instructions[index].OpCode is
            SpvOpCode.OpCapability or SpvOpCode.OpExtension or SpvOpCode.OpExtInstImport or
            SpvOpCode.OpMemoryModel or SpvOpCode.OpEntryPoint or SpvOpCode.OpExecutionMode or
            SpvOpCode.OpExecutionModeId or SpvOpCode.OpSourceContinued or SpvOpCode.OpSource or
            SpvOpCode.OpSourceExtension or SpvOpCode.OpString or SpvOpCode.OpName or
            SpvOpCode.OpMemberName or SpvOpCode.OpNop)
            index++;
        return index;
    }

    /// <summary>Append <paramref name="instruction"/> at the end of the type
    /// section — where every newly synthesized type / constant belongs.</summary>
    public void AppendType(SpirvInstruction instruction) => Instructions.Insert(FindTypeSectionEndIndex(), instruction);

    /// <summary>
    /// What <see cref="AppendType"/> does called once per constant, in the order
    /// given, as one insertion. A constant is no type, so the anchor does not move
    /// past it: each lands where the one before it landed, ahead of it, and the
    /// run ends up in reverse order. One call per constant moved every instruction
    /// after the types — the function bodies — once per constant.
    /// </summary>
    public void AppendConstants(IReadOnlyList<SpirvInstruction> constants)
    {
        SpirvInstruction[] reversed = new SpirvInstruction[constants.Count];
        for (int i = 0; i < constants.Count; i++)
        {
            if (SpvOpCode.IsTypeDeclaration(constants[i].OpCode))
            {
                throw new ArgumentException($"{nameof(AppendConstants)} was handed a type declaration (opcode {constants[i].OpCode}), which moves the anchor it relies on.", nameof(constants));
            }

            reversed[constants.Count - 1 - i] = constants[i];
        }

        Instructions.InsertRange(FindTypeSectionEndIndex(), reversed);
    }

    /// <summary>Insert at the head of the decoration run preceding the type
    /// section. Consecutive calls land in REVERSE call order; that ordering is
    /// part of the emitted byte layout, so do not "fix" it.</summary>
    public void PrependDecoration(SpirvInstruction instruction) => Instructions.Insert(FindDecorationInsertIndex(), instruction);

    /// <inheritdoc cref="PrependDecoration(SpirvInstruction)"/>
    public void PrependDecorations(IEnumerable<SpirvInstruction> instructions) => Instructions.InsertRange(FindDecorationInsertIndex(), instructions);

    // Start of the decoration run that immediately precedes the type section.
    // Consecutive inserts here land in REVERSE call order (each new decoration
    // extends the run backwards) — preserved deliberately.
    public int FindDecorationInsertIndex()
    {
        int index = FindFirstTypeInstructionIndex();
        while (index > 0)
        {
            ushort op = Instructions[index - 1].OpCode;
            if (op != SpvOpCode.OpDecorate && op != SpvOpCode.OpMemberDecorate)
            {
                break;
            }
            index--;
        }
        return index;
    }

    public void InsertDebugName(uint id, string name)
    {
        if (string.IsNullOrWhiteSpace(name))
        {
            return;
        }

        Instructions.Insert(FindDebugInsertionIndex(), SpirvDebugNames.CreateName(this, id, name));
    }

    public void InsertDebugMemberName(uint typeId, uint memberIndex, string name)
    {
        if (string.IsNullOrWhiteSpace(name))
        {
            return;
        }

        Instructions.Insert(FindDebugInsertionIndex(), SpirvDebugNames.CreateMemberName(this, typeId, memberIndex, name));
    }

    /// <summary>
    /// What <see cref="InsertDebugName"/> and <see cref="InsertDebugMemberName"/>
    /// do called once per name, in the order given, as one insertion. A name moves
    /// the debug anchor past itself, so consecutive names land in call order right
    /// where the first one lands. One call per name moved every instruction after
    /// the names — decorations, types, function bodies — once per member.
    /// </summary>
    public void InsertDebugNames(IReadOnlyList<SpirvInstruction> names)
    {
        foreach (SpirvInstruction name in names)
        {
            if (name.OpCode != SpvOpCode.OpName && name.OpCode != SpvOpCode.OpMemberName)
            {
                throw new ArgumentException($"{nameof(InsertDebugNames)} was handed opcode {name.OpCode}, which does not move the debug anchor it relies on.", nameof(names));
            }
        }

        Instructions.InsertRange(FindDebugInsertionIndex(), names);
    }
}

// One instruction, as a handle into its module's word arena.
//
// Reference identity is part of the contract: transforms track instructions
// across insertions (`RewrittenLoadInfo.Instruction`, the processed-bitcast
// map, the vectorizer's per-instruction edit plan) precisely because a handle
// stays valid while the surrounding `List<SpirvInstruction>` shifts. Index-
// based tracking would go stale on the first insert.
//
// ⚠ `Words` is a live view. Do not hold one across a `SetWords` on the SAME
// instruction (the slice may move to a fresh chunk). Holding one across edits
// to OTHER instructions is safe — chunks are never reallocated.
public sealed class SpirvInstruction
{
    private readonly SpirvModule _module;

    internal int Chunk;
    internal int Start;
    internal int Length;

    internal SpirvInstruction(SpirvModule module, ushort opCode, int chunk, int start, int length, int offset)
    {
        _module = module;
        OpCode = opCode;
        Chunk = chunk;
        Start = start;
        Length = length;
        Offset = offset;
    }

    public ushort OpCode { get; set; }

    /// Word offset of this instruction in the ORIGINAL parsed stream; 0 for
    /// instructions synthesized by a transform. Diagnostic only.
    public int Offset { get; }

    public int WordCount => Length;

    public Span<uint> Words
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => _module.Slice(Chunk, Start, Length);
    }

    public uint this[int index]
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => _module.WordAt(Chunk, Start + index);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        set => _module.SetWordAt(Chunk, Start + index, value);
    }

    public void SetWords(ReadOnlySpan<uint> words) => _module.Rewrite(this, words);

    /// Collapse to a 1-word OpNop in place. Emitted (not elided) by
    /// serialization, exactly like the previous implementation.
    public void MakeNop()
    {
        OpCode = SpvOpCode.OpNop;
        Length = 1;
        this[0] = SpvOpCode.MakeInstructionWord(SpvOpCode.OpNop, 1);
    }

    /// Comma-joined raw words, for failure diagnostics. Cold path only.
    public string FormatWords()
    {
        Span<uint> words = Words;
        var builder = new System.Text.StringBuilder(words.Length * 6);
        for (int i = 0; i < words.Length; i++)
        {
            if (i > 0) builder.Append(',');
            builder.Append(words[i]);
        }
        return builder.ToString();
    }
}
