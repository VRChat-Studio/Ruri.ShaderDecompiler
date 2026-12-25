using System.Runtime.InteropServices;

namespace Ruri.ShaderTools.Spirv.Interstage;

/// <summary>
/// Gives every interstage variable a location of its own.
///
/// A D3D signature packs several semantics into one register — two
/// <c>float2</c> varyings share a register as <c>.xy</c> and <c>.zw</c> — and the
/// translator carries that faithfully as one SPIR-V <c>Location</c> with a
/// <c>Component</c> offset. The HLSL backend spells a location as a semantic and
/// ignores the component, so both varyings come out as <c>TEXCOORD2</c>, which
/// HLSL rejects as an overlap.
///
/// The rewrite is the bijection <c>location × 4 + component</c>: a scalar slot
/// index in the signature's own model. It is computed from each variable's own
/// decorations alone, so a vertex stage and the fragment stage that consumes it —
/// decompiled separately, possibly with different subsets of the varyings alive —
/// arrive at identical numbering without ever seeing each other.
///
/// Only interstage variables are touched: vertex INPUTS keep their location,
/// which is the join key to the container's input signature, and fragment
/// OUTPUTS keep theirs, which is the render target index.
/// </summary>
internal static class InterstageSlotAssigner
{
    internal const uint ComponentsPerRegister = 4;

    private const uint VertexExecutionModel = 0;
    private const uint FragmentExecutionModel = 4;

    internal static ulong ScalarLocation(uint register, uint component)
        => (ulong)register * ComponentsPerRegister + component;

    public static byte[] Assign(byte[] spirv, string? preferredName, bool deferShared,
        out Dictionary<uint, uint>? deferred)
    {
        SpirvModule module = SpirvModule.Parse(spirv);
        HashSet<uint> interstage = CollectInterstageVariables(module, out deferred, out bool repaired);
        // Entry selection (including after binding) and SPIRV-Cross must see
        // the same interfaces, even if there are no locations to rewrite.
        if (repaired) spirv = module.ToBytes();
        if (deferred is not null && !deferShared)
        {
            interstage.UnionWith(SelectSharedVariables(spirv, preferredName, deferred));
            deferred = null;
        }

        return Rewrite(spirv, module, interstage);
    }

    public static HashSet<uint> SelectSharedVariables(byte[] spirv, string? preferredName, Dictionary<uint, uint> shared)
    {
        var entry = SpirvModule.FindEntryPoint(spirv, preferredName, out _);
        var ids = new HashSet<uint>();
        int start = InterfaceStart(entry);
        if (start < 0) return ids;
        foreach (uint id in entry[start..])
        {
            if (shared.TryGetValue(id, out uint storage) && IsInterstage(storage, entry[1]))
                ids.Add(id);
        }
        return ids;
    }

    public static byte[] Rewrite(byte[] spirv, HashSet<uint> interstage)
        => interstage.Count == 0 ? spirv : Rewrite(spirv, SpirvModule.Parse(spirv), interstage);

    private static byte[] Rewrite(byte[] spirv, SpirvModule module, HashSet<uint> interstage)
    {
        if (interstage.Count == 0)
        {
            return spirv;
        }

        var componentById = new Dictionary<uint, uint>();
        var locationDecorations = new List<SpirvInstruction>();

        foreach (SpirvInstruction instruction in module.Instructions)
        {
            if (instruction.OpCode != SpvOpCode.OpDecorate || instruction.WordCount < 4 || !interstage.Contains(instruction[1]))
            {
                continue;
            }

            switch (instruction[2])
            {
                case Decoration.Component:
                    componentById[instruction[1]] = instruction[3];
                    break;
                case Decoration.Location:
                    locationDecorations.Add(instruction);
                    break;
            }
        }

        if (locationDecorations.Count == 0)
        {
            return spirv;
        }

        foreach (SpirvInstruction location in locationDecorations)
        {
            uint component = componentById.TryGetValue(location[1], out uint value) ? value : 0;
            location[3] = (uint)ScalarLocation(location[3], component);
        }

        // OpNop is only valid inside a block, never in the annotation section.
        if (componentById.Count != 0)
        {
            module.Instructions.RemoveAll(i => i.OpCode == SpvOpCode.OpDecorate && i.WordCount >= 4
                && i[2] == Decoration.Component && componentById.ContainsKey(i[1]));
        }

        return module.ToBytes();
    }

    private static bool IsInterstage(uint storageClass, uint executionModel)
        => (storageClass == StorageClass.Output && executionModel != FragmentExecutionModel)
        || (storageClass == StorageClass.Input && executionModel != VertexExecutionModel);

    // Single-entry modules keep the storage-class rule, even with an incomplete interface list.
    private static HashSet<uint> CollectInterstageVariables(SpirvModule module, out Dictionary<uint, uint>? shared,
        out bool repaired)
    {
        shared = null;
        repaired = false;
        uint? model = null;
        var interstage = new HashSet<uint>();
        foreach (SpirvInstruction instruction in module.Instructions)
        {
            if (instruction.OpCode == SpvOpCode.OpEntryPoint && instruction.WordCount >= 3)
            {
                if (model.HasValue)
                    return CollectInterfaces(module, out shared, out repaired);
                model = instruction[1];
            }
            else if (instruction.OpCode == SpvOpCode.OpVariable && instruction.WordCount >= 4
                && model.HasValue && IsInterstage(instruction[3], model.Value))
            {
                interstage.Add(instruction[2]);
            }
        }

        return interstage;
    }

    private static HashSet<uint> CollectInterfaces(SpirvModule module, out Dictionary<uint, uint>? shared,
        out bool repaired)
    {
        var storageById = new Dictionary<uint, uint>();
        foreach (SpirvInstruction variable in module.Instructions)
        {
            if (variable.OpCode == SpvOpCode.OpVariable && variable.WordCount >= 4
                && variable[3] is StorageClass.Input or StorageClass.Output)
                storageById[variable[2]] = variable[3];
        }

        var usage = new InterfaceUsage(module, storageById);
        repaired = false;
        var interstage = new HashSet<uint>();
        var preserved = new HashSet<uint>();
        foreach (SpirvInstruction entry in module.Instructions)
        {
            if (entry.OpCode != SpvOpCode.OpEntryPoint) continue;
            int start = InterfaceStart(entry.Words);
            if (start < 0) continue;
            if (usage.AppendMissing(entry, start)) repaired = true;
            foreach (uint id in entry.Words[start..])
            {
                if (!storageById.TryGetValue(id, out uint storage)) continue;
                if (IsInterstage(storage, entry[1])) interstage.Add(id);
                else preserved.Add(id);
            }
        }

        // Only IDs with conflicting roles depend on the selected entry. Leave
        // them intact unless that entry uses them as interstage variables.
        shared = null;
        foreach (uint id in preserved)
        {
            if (interstage.Remove(id))
                (shared ??= new())[id] = storageById[id];
        }
        return interstage;
    }

    private static int InterfaceStart(ReadOnlySpan<uint> entry)
    {
        // The NUL terminator and padding occupy the rest of the name's last word.
        if (entry.Length < 4) return -1;
        int terminator = MemoryMarshal.AsBytes(entry[3..]).IndexOf((byte)0);
        return terminator < 0 ? -1 : 4 + terminator / sizeof(uint);
    }
}
