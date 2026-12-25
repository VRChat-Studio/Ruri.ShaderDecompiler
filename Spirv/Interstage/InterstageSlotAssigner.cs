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
/// For the selected entry, vertex INPUTS keep their location,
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
        out SharedSlots? deferred)
    {
        SpirvModule module = SpirvModule.Parse(spirv);
        HashSet<uint> interstage = CollectInterstageVariables(module, out var shared, out bool repaired);
        // Entry selection (including after binding) and SPIRV-Cross must see
        // the same interfaces, even if there are no locations to rewrite.
        if (repaired) spirv = module.ToBytes();
        // Even an unshared ID may have to stay in place to avoid a shared
        // location. Keep the original decorations until the binder has chosen.
        deferred = deferShared ? shared : null;
        if (deferred is not null) return spirv;
        if (shared is not null) interstage = shared.Select(spirv, preferredName);

        return Rewrite(spirv, module, interstage);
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
    private static HashSet<uint> CollectInterstageVariables(SpirvModule module, out SharedSlots? shared,
        out bool repaired)
    {
        shared = null;
        repaired = false;
        SpirvInstruction? entry = null;
        int start = 0;
        bool incomplete = false;
        var interstage = new HashSet<uint>();
        foreach (SpirvInstruction instruction in module.Instructions)
        {
            if (instruction.OpCode == SpvOpCode.OpEntryPoint)
            {
                if (entry is not null)
                    return CollectInterfaces(module, out shared, out repaired);
                SpirvLiteral.EntryPointName(instruction.Words, out start);
                entry = instruction;
            }
            else if (entry is not null && instruction.OpCode == SpvOpCode.OpVariable && instruction.WordCount >= 4
                && instruction[3] is StorageClass.Input or StorageClass.Output)
            {
                incomplete = incomplete || !entry.Words[start..].Contains(instruction[2]);
                if (IsInterstage(instruction[3], entry[1])) interstage.Add(instruction[2]);
            }
        }

        // Avoid building a call graph for complete single-entry modules.
        if (incomplete && entry is not null)
            repaired = new InterfaceUsage(module, InterfaceStorage(module)).AppendMissing(entry, start);
        return interstage;
    }

    private static Dictionary<uint, uint> InterfaceStorage(SpirvModule module)
    {
        var storageById = new Dictionary<uint, uint>();
        foreach (SpirvInstruction variable in module.Instructions)
        {
            if (variable.OpCode == SpvOpCode.OpVariable && variable.WordCount >= 4
                && variable[3] is StorageClass.Input or StorageClass.Output)
                storageById[variable[2]] = variable[3];
        }

        return storageById;
    }

    private static HashSet<uint> CollectInterfaces(SpirvModule module, out SharedSlots? shared,
        out bool repaired)
    {
        var storageById = InterfaceStorage(module);
        var usage = new InterfaceUsage(module, storageById);
        repaired = false;
        var interstage = new HashSet<uint>();
        var preserved = new HashSet<uint>();
        foreach (SpirvInstruction entry in module.Instructions)
        {
            if (entry.OpCode != SpvOpCode.OpEntryPoint) continue;
            SpirvLiteral.EntryPointName(entry.Words, out int start);
            if (usage.AppendMissing(entry, start)) repaired = true;
            foreach (uint id in entry.Words[start..])
            {
                if (!storageById.TryGetValue(id, out uint storage)) continue;
                if (IsInterstage(storage, entry[1])) interstage.Add(id);
                else preserved.Add(id);
            }
        }

        shared = null;
        if (interstage.Overlaps(preserved))
        {
            interstage.ExceptWith(preserved);
            shared = new SharedSlots(module, storageById, interstage);
        }
        return interstage;
    }

    // Decorations belong to IDs, not entries. If moving A would occupy B's
    // original location in any one interface, we cannot move A and leave B.
    // Plan those dependencies before rewriting either stage snapshot.
    internal sealed class SharedSlots
    {
        private readonly Dictionary<uint, uint> _storage;
        private readonly HashSet<uint> _interstage;
        private readonly List<(uint Moving, uint Stationary)> _conflicts = [];

        public SharedSlots(SpirvModule module, Dictionary<uint, uint> storage, HashSet<uint> interstage)
        {
            _storage = storage;
            _interstage = interstage;
            var locations = new Dictionary<uint, uint>();
            var components = new Dictionary<uint, uint>();
            var singleLocation = new HashSet<uint>();
            foreach (var i in module.Instructions)
            {
                switch (i.OpCode)
                {
                    case SpvOpCode.OpDecorate when i.WordCount >= 4 && storage.ContainsKey(i[1]):
                        if (i[2] == Decoration.Location) locations[i[1]] = i[3];
                        if (i[2] == Decoration.Component) components[i[1]] = i[3];
                        break;
                    case SpvOpCode.OpTypeFloat or SpvOpCode.OpTypeInt when i.WordCount >= 3 && i[2] <= 32:
                    case SpvOpCode.OpTypeVector when i.WordCount >= 4 && singleLocation.Contains(i[2]) && i[3] <= 4:
                    case SpvOpCode.OpTypePointer when i.WordCount >= 4 && singleLocation.Contains(i[3]):
                        singleLocation.Add(i[1]);
                        break;
                    case SpvOpCode.OpVariable when i.WordCount >= 4 && singleLocation.Contains(i[1]):
                        singleLocation.Add(i[2]);
                        break;
                }
            }

            foreach (var entry in module.Instructions)
            {
                if (entry.OpCode != SpvOpCode.OpEntryPoint) continue;
                SpirvLiteral.EntryPointName(entry.Words, out int start);
                var ids = entry.Words[start..].ToArray().Where(locations.ContainsKey).GroupBy(id => storage[id]);
                foreach (var group in ids)
                {
                    // An array, matrix or wide vector may overlap even when its
                    // base is free. Keep that side of the interface in one layout.
                    if (!group.All(singleLocation.Contains))
                    {
                        uint first = group.First();
                        foreach (uint id in group.Skip(1))
                        {
                            _conflicts.Add((first, id));
                            _conflicts.Add((id, first));
                        }
                        continue;
                    }

                    var original = group.ToLookup(id => locations[id]);
                    foreach (uint id in group)
                    {
                        uint slot = (uint)ScalarLocation(locations[id], components.GetValueOrDefault(id));
                        foreach (uint other in original[slot])
                            if (id != other) _conflicts.Add((id, other));
                    }
                }
            }
        }

        public HashSet<uint> Select(byte[] spirv, string? preferredName)
        {
            var entry = SpirvModule.FindEntryPoint(spirv, preferredName, out _);
            if (entry.IsEmpty) return [];
            SpirvLiteral.EntryPointName(entry, out int start);
            var ids = new HashSet<uint>();
            foreach (uint id in entry[start..])
            {
                if (_storage.TryGetValue(id, out uint storage) && IsInterstage(storage, entry[1]))
                    ids.Add(id);
            }

            // First satisfy all moves required by the selected interface. Then
            // allow unrelated varyings to move only if they leave preserved
            // inputs and targets alone. Each pass changes an ID at most once.
            Resolve(ids, expand: true);
            ids.UnionWith(_interstage);
            Resolve(ids, expand: false);
            return ids;
        }

        private void Resolve(HashSet<uint> ids, bool expand)
        {
            bool changed;
            do
            {
                changed = false;
                foreach (var (moving, stationary) in _conflicts)
                {
                    if (!ids.Contains(moving) || ids.Contains(stationary)) continue;
                    if (expand) ids.Add(stationary);
                    else ids.Remove(moving);
                    changed = true;
                }
            } while (changed);
        }
    }
}
