using System.Runtime.InteropServices;
using Ruri.ShaderTools.Spirv.Analysis;
using Ruri.ShaderTools.Spirv.Interstage;
using static Ruri.ShaderTools.Spirv.SpvOpCode;
using LayoutOp = Ruri.ShaderTools.Spirv.SpvOperandLayoutOpcode;

namespace Ruri.ShaderTools.Spirv;

/// <summary>Finish module-wide edits without renumbering IDs or rewriting function bodies.</summary>
internal static class SpirvModuleNormalizer
{
    internal static byte[] Normalize(ReadOnlySpan<byte> spirv)
    {
        // Parse stops at a broken instruction. Never serialize just the readable prefix.
        var reader = new SpirvModule.InstructionReader(SpirvModule.ReadWords(spirv));
        if (spirv.Length % sizeof(uint) != 0 || !reader.ReadToEnd())
            throw new ArgumentException("Malformed SPIR-V instruction stream.");
        var module = SpirvModule.Parse(spirv);
        Normalize(module);
        return module.ToBytes();
    }

    internal static bool TryNormalize(ReadOnlySpan<byte> spirv, out byte[] normalized)
    {
        try
        {
            normalized = Normalize(spirv);
            return true;
        }
        catch (Exception e) when (e is ArgumentException or InvalidOperationException or InvalidDataException or OverflowException)
        {
            normalized = [];
            return false;
        }
    }

    internal static void Normalize(SpirvModule module, IReadOnlyDictionary<uint, uint>? mergedUniforms = null)
    {
        var ops = module.Instructions;
        var definitions = ResultIdTable.Build(module, validateIds: true);
        var globals = ScanModule(ops, definitions);
        int end = ops.FindIndex(i => i.OpCode == OpFunction);
        if (end < 0) end = ops.Count;
        var prefix = ops.GetRange(0, end);
        NormalizeEntryPoints(module, prefix, globals, mergedUniforms);
        PruneMetadata(prefix, definitions);
        OrderPrefix(prefix);
        ops.RemoveRange(0, end);
        ops.InsertRange(0, prefix);
    }

    private static Dictionary<uint, uint> ScanModule(List<SpirvInstruction> ops, ResultIdTable definitions)
    {
        var globals = new Dictionary<uint, uint>();
        var entriesWithoutBody = new HashSet<uint>();
        uint function = 0;
        bool seenFunction = false, pendingLine = false;
        ops.RemoveAll(i =>
        {
            if (i.OpCode == OpEntryPoint)
            {
                if (seenFunction || i.WordCount < 4 || definitions.DefinitionOf(i[2]) is not { OpCode: OpFunction, WordCount: 5 })
                    throw new InvalidOperationException("Invalid SPIR-V entry point function.");
                entriesWithoutBody.Add(i[2]);
            }
            if (i.OpCode is OpFunction or OpFunctionEnd)
            {
                if ((function != 0) == (i.OpCode == OpFunction))
                    throw new InvalidOperationException("Unbalanced SPIR-V function boundaries.");
                function = i.OpCode == OpFunction ? i[2] : 0;
                seenFunction = true;
                pendingLine = false;
                return false;
            }
            if (function != 0)
            {
                // An imported function declaration has no basic block.
                if (i.OpCode == OpLabel) entriesWithoutBody.Remove(function);
                return false;
            }

            // Check the original target before removing NOPs or pruning metadata.
            // Between functions a marker can only precede another OpFunction.
            if (i.OpCode is OpLine or OpNoLine)
            {
                if (i.OpCode == OpLine
                    ? i.WordCount != 4 || definitions.DefinitionOf(i[1])?.OpCode != OpString
                    : i.WordCount != 1)
                    throw new InvalidOperationException("Malformed SPIR-V line marker.");
                pendingLine = true;
                return false;
            }
            if (pendingLine && (seenFunction || i.OpCode == OpNop || Section(i.OpCode) != GlobalSection))
                throw new InvalidOperationException($"Invalid SPIR-V line marker target {i.OpCode}.");
            pendingLine = false;
            if (i.OpCode == OpVariable && i.WordCount >= 4 && i[3] != StorageClass.Function)
                globals[i[2]] = i[3];
            return i.OpCode == OpNop;
        });
        if (function != 0) throw new InvalidOperationException("Unterminated SPIR-V function.");
        if (entriesWithoutBody.Count != 0) throw new InvalidOperationException("SPIR-V entry point has no function body.");
        if (pendingLine) throw new InvalidOperationException("SPIR-V line marker without a target.");
        return globals;
    }

    private static void NormalizeEntryPoints(SpirvModule module, List<SpirvInstruction> prefix,
        Dictionary<uint, uint> globals, IReadOnlyDictionary<uint, uint>? merged)
    {
        bool allStorage = module.Header[1] >= 0x10400;
        var usage = allStorage && merged is { Count: > 0 } ? new InterfaceUsage(module, globals) : null;
        foreach (var entry in prefix)
        {
            if (entry.OpCode != OpEntryPoint) continue;
            SpirvLiteral.EntryPointName(entry.Words, out int start);
            var ids = new List<uint>();
            var seen = new HashSet<uint>();
            foreach (uint id in entry.Words[start..])
                if (globals.TryGetValue(id, out uint storage) &&
                    (allStorage || storage is StorageClass.Input or StorageClass.Output) && seen.Add(id))
                    ids.Add(id);

            // A retired alias may only occur in an unreachable helper. Preserve the
            // entry's existing order and append only missing, reachable survivors.
            if (usage != null)
            {
                var referenced = usage.ReferencedVariables(entry[2]);
                foreach (uint id in merged!.Values)
                    if (globals.GetValueOrDefault(id) == StorageClass.Uniform && referenced.Contains(id) && seen.Add(id))
                        ids.Add(id);
            }
            if (entry.Words[start..].SequenceEqual(CollectionsMarshal.AsSpan(ids))) continue;
            uint[] words = [.. entry.Words[..start], .. ids];
            words[0] = MakeInstructionWord(OpEntryPoint, checked((ushort)words.Length));
            entry.SetWords(words);
        }
    }

    private static void PruneMetadata(List<SpirvInstruction> prefix, ResultIdTable definitions)
    {
        var applied = new HashSet<uint>();
        prefix.RemoveAll(i =>
        {
            if (i.OpCode is not (OpGroupDecorate or OpGroupMemberDecorate)) return false;
            int stride = i.OpCode == OpGroupDecorate ? 1 : 2;
            if (i.WordCount < 2 || (i.WordCount - 2) % stride != 0)
                throw new InvalidOperationException("Malformed SPIR-V group decoration.");
            if (definitions.DefinitionOf(i[1])?.OpCode != OpDecorationGroup) return true;
            var words = i.Words;
            int end = 2;
            for (int n = 2; n < words.Length; n += stride)
            {
                if (definitions.DefinitionOf(words[n]) is null or { OpCode: OpDecorationGroup }) continue;
                words[end++] = words[n];
                if (stride == 2) words[end++] = words[n + 1];
            }
            if (end == 2) return true;
            applied.Add(i[1]);
            if (end != words.Length)
            {
                words[0] = MakeInstructionWord(i.OpCode, (ushort)end);
                i.SetWords(words[..end]);
            }
            return false;
        });

        bool Live(uint id) => definitions.DefinitionOf(id) is { } def &&
            (def.OpCode != OpDecorationGroup || applied.Contains(id));
        prefix.RemoveAll(i =>
        {
            if (i.OpCode is not (OpName or OpMemberName or OpDecorate or OpMemberDecorate or
                OpDecorationGroup or OpDecorateId or OpDecorateString or OpMemberDecorateString)) return false;
            if (i.WordCount < 2 || !Live(i[1])) return true;
            if (i.OpCode == OpDecorateId)
            {
                if (i.WordCount < 3) throw new InvalidOperationException("Malformed OpDecorateId.");
                foreach (uint id in i.Words[3..])
                    if (!Live(id)) return true;
            }
            return false;
        });
    }

    private const int GlobalSection = 13;

    // SPIR-V 2.4. Keep each source continuation with its source. Group definitions
    // precede the decorations on them, which precede applications to targets.
    private static int Section(ushort op) => op switch
    {
        OpCapability => 0,
        OpExtension => 1,
        OpExtInstImport => 2,
        OpMemoryModel => 3,
        OpEntryPoint => 4,
        OpExecutionMode or OpExecutionModeId => 5,
        OpString => 6,
        OpSourceExtension or OpSource or OpSourceContinued => 7,
        OpName or OpMemberName => 8,
        OpModuleProcessed => 9,
        OpDecorationGroup => 10,
        OpDecorate or OpMemberDecorate or OpDecorateId or OpDecorateString or OpMemberDecorateString => 11,
        OpGroupDecorate or OpGroupMemberDecorate => 12,
        _ => GlobalSection,
    };

    private static void OrderPrefix(List<SpirvInstruction> prefix)
    {
        var sections = new List<SpirvInstruction>[GlobalSection + 1];
        var lines = new Dictionary<SpirvInstruction, List<SpirvInstruction>>();
        List<SpirvInstruction>? pending = null;
        foreach (var i in prefix)
        {
            if (i.OpCode is OpLine or OpNoLine)
            {
                (pending ??= []).Add(i);
                continue;
            }
            int section = Section(i.OpCode);
            (sections[section] ??= []).Add(i);
            if (pending != null)
            {
                lines.Add(i, pending);
                pending = null;
            }
        }
        if (sections[GlobalSection] is { } declarations) OrderDeclarations(declarations);
        prefix.Clear();
        foreach (var section in sections)
        {
            if (section == null) continue;
            foreach (var i in section)
            {
                if (lines.TryGetValue(i, out var markers)) prefix.AddRange(markers);
                prefix.Add(i);
            }
        }
        if (pending != null) prefix.AddRange(pending); // Before the first OpFunction.
    }

    private static void OrderDeclarations(List<SpirvInstruction> declarations)
    {
        var definitions = new Dictionary<uint, int>();
        var forward = new Dictionary<uint, int>();
        for (int n = 0; n < declarations.Count; n++)
        {
            var i = declarations[n];
            if (SpvInstructionTraits.GetResultIdIndex(i) is int slot) definitions.Add(i[slot], n);
            if (i.OpCode == OpTypeForwardPointer && i.WordCount == 3) forward.Add(i[1], n);
        }
        var uses = new List<int>[declarations.Count];
        var degree = new int[declarations.Count];
        var dependencies = new HashSet<uint>();
        bool ordered = true;
        for (int n = 0; n < declarations.Count; n++)
        {
            var i = declarations[n];
            dependencies.Clear();
            CollectDeclarationDependencies(i, dependencies);
            foreach (uint id in dependencies)
            {
                if (!definitions.TryGetValue(id, out int parent))
                    throw new InvalidOperationException($"Undefined SPIR-V declaration dependency %{id} for opcode {i.OpCode}.");
                if (i.OpCode == OpTypeStruct && forward.TryGetValue(id, out int pointer)) parent = pointer;
                Edge(parent, n);
            }
            if (i.OpCode == OpTypeForwardPointer)
            {
                if (!definitions.TryGetValue(i[1], out int target) ||
                    declarations[target] is not { OpCode: OpTypePointer, WordCount: 4 } type || type[2] != i[2])
                    throw new InvalidOperationException($"Invalid SPIR-V forward pointer %{i[1]}.");
                Edge(n, target);
            }
        }
        if (ordered) return;

        // Original list positions are unique even for synthesized instructions (Offset == 0).
        var ready = new PriorityQueue<int, int>();
        for (int n = 0; n < degree.Length; n++)
            if (degree[n] == 0) ready.Enqueue(n, n);
        var result = new List<SpirvInstruction>(declarations.Count);
        while (ready.TryDequeue(out int n, out _))
        {
            result.Add(declarations[n]);
            if (uses[n] == null) continue;
            foreach (int child in uses[n])
                if (--degree[child] == 0) ready.Enqueue(child, child);
        }
        if (result.Count != declarations.Count)
            throw new InvalidOperationException("Cyclic SPIR-V declaration dependency.");
        declarations.Clear();
        declarations.AddRange(result);

        void Edge(int parent, int child)
        {
            ordered &= parent < child;
            (uses[parent] ??= []).Add(child);
            degree[child]++;
        }
    }

    private static void CollectDeclarationDependencies(SpirvInstruction i, HashSet<uint> ids)
    {
        var w = i.Words;
        // A known result layout says nothing about the other ID operands.
        // Admit only declarations whose full dependency grammar is handled below.
        int minimum = i.OpCode switch
        {
            OpTypeVoid or OpTypeBool or OpTypeSampler or OpTypeStruct or
                (ushort)LayoutOp.OpTypeEvent or (ushort)LayoutOp.OpTypeDeviceEvent or
                (ushort)LayoutOp.OpTypeReserveId or (ushort)LayoutOp.OpTypeQueue or
                (ushort)LayoutOp.OpTypePipeStorage or (ushort)LayoutOp.OpTypeNamedBarrier => 2,
            OpTypeRuntimeArray or OpTypeSampledImage or OpTypeFunction or OpTypeFloat or OpTypeForwardPointer or
                OpTypeOpaque or (ushort)LayoutOp.OpTypePipe or OpUndef or OpConstantTrue or OpConstantFalse or
                OpConstantNull or OpSpecConstantTrue or OpSpecConstantFalse or
                OpConstantComposite or OpSpecConstantComposite => 3,
            OpTypeVector or OpTypeMatrix or OpTypeArray or OpTypePointer or OpTypeInt or
                OpVariable or OpConstant or OpSpecConstant => 4,
            OpSpecConstantOp => 5,
            OpConstantSampler or (ushort)LayoutOp.OpConstantPipeStorage => 6,
            OpTypeImage => 9,
            _ => throw new InvalidOperationException($"Unsupported SPIR-V declaration opcode {i.OpCode}.")
        };
        if (w.Length < minimum) throw new InvalidOperationException($"Malformed SPIR-V declaration opcode {i.OpCode}.");
        if (SpvInstructionTraits.GetResultTypeIdIndex(i) is int type) ids.Add(w[type]);
        switch (i.OpCode)
        {
            case OpTypeVector or OpTypeMatrix or OpTypeRuntimeArray or OpTypeImage or OpTypeSampledImage:
                ids.Add(w[2]);
                break;
            case OpTypeArray:
                ids.Add(w[2]);
                ids.Add(w[3]); // Array length is an ID, unlike vector width.
                break;
            case OpTypeStruct or OpTypeFunction:
                foreach (uint id in w[2..]) ids.Add(id);
                break;
            case OpTypePointer:
                ids.Add(w[3]);
                break;
            case OpVariable when w.Length >= 5:
                ids.Add(w[4]);
                break;
            case OpConstantComposite or OpSpecConstantComposite:
                foreach (uint id in w[3..]) ids.Add(id);
                break;
            case OpSpecConstantOp:
                // Embedded opcode and trailing component indices are literals.
                int end = w[3] switch
                {
                    OpCompositeExtract or (ushort)LayoutOp.OpGenericCastToPtrExplicit => 5,
                    OpCompositeInsert or OpVectorShuffle => 6,
                    // Core casts, arithmetic, logical/comparison and bit operations
                    // in these ranges take only IDs, as do the access chains.
                    >= (ushort)LayoutOp.OpConvertFToU and <= (ushort)LayoutOp.OpGenericCastToPtr or OpBitcast or
                    >= (ushort)LayoutOp.OpSNegate and <= (ushort)LayoutOp.OpFMod or
                    >= (ushort)LayoutOp.OpLogicalEqual and <= (ushort)LayoutOp.OpSLessThanEqual or
                    >= OpShiftRightLogical and <= (ushort)LayoutOp.OpNot or
                    OpAccessChain or OpInBoundsAccessChain or OpPtrAccessChain or OpInBoundsPtrAccessChain => w.Length,
                    _ => throw new InvalidOperationException($"Unsupported specialization opcode {w[3]}.")
                };
                if (w.Length < end) throw new InvalidOperationException("Malformed specialization operation.");
                foreach (uint id in w[4..end]) ids.Add(id);
                break;
        }
    }
}
