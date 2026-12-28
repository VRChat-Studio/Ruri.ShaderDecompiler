using System.Runtime.InteropServices;
using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.Analysis;

namespace Ruri.ShaderTools.Pipeline;

internal static class LegacyDx11UnsignedFloatLowering
{
    private const ushort ConvertUToF = 112, UConvert = 113;

    // Most DXBC modules have no Int64 capability. Avoid allocating a module and
    // definition table for those on the default batch emission path.
    public static byte[] ApplyForEmission(byte[] bytes)
    {
        var reader = new SpirvModule.InstructionReader(SpirvModule.ReadWords(bytes));
        while (reader.MoveNext() && reader.OpCode == SpvOpCode.OpCapability)
            if (reader.Current is [_, (uint)Silk.NET.SPIRV.Capability.Int64])
                return Apply(bytes, preserveSnapshotLayout: false);
        return bytes;
    }

    public static byte[] Apply(byte[] bytes) => Apply(bytes, preserveSnapshotLayout: true);

    private static byte[] Apply(byte[] bytes, bool preserveSnapshotLayout)
    {
        // SpirvModule.Parse stops at malformed tails; do not normalize such input.
        var words = MemoryMarshal.Cast<byte, uint>(bytes.AsSpan());
        if (words.Length < SpirvModule.HeaderWordCount || bytes.Length % sizeof(uint) != 0)
            throw new ArgumentException("Malformed SPIR-V byte length.");
        var reader = new SpirvModule.InstructionReader(words);
        if (!reader.ReadToEnd())
            throw new ArgumentException("Malformed SPIR-V instruction length.");
        SpirvModule module = SpirvModule.Parse(bytes);
        var definitions = new Dictionary<uint, SpirvInstruction>();
        foreach (SpirvInstruction instruction in module.Instructions)
        {
            int? slot = SpvInstructionTraits.GetResultIdIndex(instruction);
            if (slot.HasValue)
            {
                if (slot.Value >= instruction.WordCount || !definitions.TryAdd(instruction[slot.Value], instruction))
                    throw new ArgumentException("Malformed SPIR-V result id.");
            }
        }
        LiveUseCounter? uses = null;
        bool changed = false;
        foreach (SpirvInstruction conversion in module.Instructions)
        {
            if (conversion.OpCode != ConvertUToF || conversion.WordCount != 4
                || !definitions.TryGetValue(conversion[3], out SpirvInstruction? widening)
                || widening.OpCode != UConvert || widening.WordCount != 4
                || !definitions.TryGetValue(widening[3], out SpirvInstruction? original))
                continue;
            int? typeSlot = SpvInstructionTraits.GetResultTypeIdIndex(original);
            if (!typeSlot.HasValue || typeSlot.Value >= original.WordCount)
                continue;
            int lanes = Shape(definitions, original[typeSlot.Value], 21, 32, 0);
            if (lanes == 0 || Shape(definitions, widening[1], 21, 64, 0) != lanes
                || Shape(definitions, conversion[1], 22, 32, 0) != lanes)
                continue;
            uint wideId = widening[2];
            if (wideId == 0 || wideId >= module.IdBound) continue;
            // Unknown semantic annotations are not ours to discard or reinterpret.
            if (module.Instructions.Any(i => IsAnnotated(i, wideId)))
                continue;
            // Rewiring only adds uses of uint32 values, never another uint64 candidate.
            uses ??= LiveUseCounter.Build(module);
            int consumers = uses.ConsumerCount(wideId);
            if (consumers != 1 && consumers != 1 + SwitchLiteralCount(module, definitions, wideId))
                continue;
            conversion[3] = widening[3];
            uses.Retire(widening);
            changed = true;
        }
        if (!changed) return bytes;

        // Preserve the historical SM 50 snapshot layout. In an emission copy
        // delete retired debug names outright, since OpNop requires a block.
        module.Instructions.RemoveAll(i =>
        {
            if (i.OpCode != SpvOpCode.OpName || i.WordCount < 2 ||
                definitions.GetValueOrDefault(i[1])?.OpCode != SpvOpCode.OpNop) return false;
            if (!preserveSnapshotLayout) return true;
            i.MakeNop();
            return false;
        });
        // Unused Int64 type/capability declarations are left intact. Never prune true64.
        return module.ToBytes();
    }

    // The shared counter includes all OpSwitch operands. Discount only proven
    // literal words, leaving the selector, default and case labels counted.
    private static int SwitchLiteralCount(SpirvModule module, Dictionary<uint, SpirvInstruction> definitions, uint id)
    {
        int count = 0;
        foreach (var op in module.Instructions)
        {
            if (op.OpCode != SpvOpCode.OpSwitch || op.WordCount < 3 ||
                !definitions.TryGetValue(op[1], out var selector) ||
                SpvInstructionTraits.GetResultTypeIdIndex(selector) is not int slot ||
                definitions.GetValueOrDefault(selector[slot]) is not { OpCode: SpvOpCode.OpTypeInt, WordCount: 4 } type ||
                type[2] is not (8 or 16 or 32 or 64)) continue;
            int stride = type[2] == 64 ? 3 : 2;
            if ((op.WordCount - 3) % stride != 0) continue;
            for (int i = 3; i < op.WordCount; i += stride)
                for (int j = 0; j < stride - 1; j++)
                    if (op[i + j] == id) count++;
        }
        return count;
    }

    private static bool IsAnnotated(SpirvInstruction instruction, uint id)
    {
        if (instruction.WordCount < 2) return false;
        return instruction.OpCode switch
        {
            71 or 72 or 73 or 5632 or 5633 => instruction[1] == id,
            74 => ContainsRange(instruction, 1, 1, id),
            75 => instruction[1] == id || ContainsRange(instruction, 2, 2, id),
            332 => instruction[1] == id || ContainsRange(instruction, 3, 1, id),
            _ => false,
        };
    }

    private static bool ContainsRange(SpirvInstruction instruction, int start, int step, uint id)
    {
        for (int i = start; i < instruction.WordCount; i += step)
            if (instruction[i] == id) return true;
        return false;
    }

    private static int Shape(Dictionary<uint, SpirvInstruction> definitions, uint id, ushort opcode, uint width, uint sign)
    {
        if (!definitions.TryGetValue(id, out SpirvInstruction? type)) return 0;
        int lanes = 1;
        if (type.OpCode == 23 && type.WordCount == 4)
        {
            lanes = (int)type[3];
            if (lanes < 2 || lanes > 4 || !definitions.TryGetValue(type[2], out type)) return 0;
        }
        return type.OpCode == opcode && type.WordCount == (opcode == 21 ? 4 : 3)
            && type[2] == width && (opcode != 21 || type[3] == sign) ? lanes : 0;
    }
}
