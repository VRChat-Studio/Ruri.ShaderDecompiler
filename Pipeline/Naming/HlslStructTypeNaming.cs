using Ruri.ShaderTools.Pipeline.Backend;
using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.SymbolInjection;

namespace Ruri.ShaderTools.Pipeline.Naming;

internal static class HlslStructTypeNaming
{
    public static byte[] Disambiguate(byte[] spirv, IReadOnlyList<FlattenedBlock> blocks)
    {
        if (blocks.Count == 0) return spirv;

        var restored = blocks.SelectMany(block => block.AuthoredMembers.Select(member => (block.StructTypeId, member))).ToHashSet();
        var occupied = new HashSet<string>(StringComparer.Ordinal);
        var globals = new HashSet<string>(StringComparer.Ordinal);
        var structs = new HashSet<uint>();
        var pointees = new Dictionary<uint, uint>();
        var variables = new Dictionary<uint, uint>();
        var bufferTypes = new HashSet<uint>();
        var members = new Dictionary<uint, List<string>>();
        var names = new Dictionary<uint, string>();

        foreach (SpirvInstruction instruction in SpirvModule.Parse(spirv).Instructions)
        {
            switch (instruction.OpCode)
            {
                case SpvOpCode.OpTypeStruct:
                    structs.Add(instruction[1]);
                    break;
                case SpvOpCode.OpTypePointer:
                    pointees[instruction[1]] = instruction[3];
                    break;
                case SpvOpCode.OpVariable:
                    variables.Add(instruction[2], instruction[1]);
                    break;
                case SpvOpCode.OpDecorate when instruction[2] is Decoration.Block or Decoration.BufferBlock:
                    bufferTypes.Add(instruction[1]);
                    break;
                case SpvOpCode.OpName:
                    string name = SpirvLiteral.ReadString(instruction.Words, 2);
                    if (name.Length == 0) break;
                    occupied.Add(HlslIdentifier.Sanitize(name));
                    names[instruction[1]] = name;
                    break;
                case SpvOpCode.OpMemberName:
                    string member = HlslIdentifier.Sanitize(SpirvLiteral.ReadString(instruction.Words, 3));
                    occupied.Add(member);
                    if (!members.TryGetValue(instruction[1], out var fields))
                        members.Add(instruction[1], fields = new());
                    fields.Add(member);
                    if (restored.Contains((instruction[1], instruction[2]))) globals.Add(member);
                    break;
            }
        }

        // Include variables without symbols and pointers added after their
        // variables by structuring. A shared type has no unique binding name.
        var owners = new Dictionary<uint, uint>();
        foreach ((uint id, uint pointer) in variables)
            if (pointees.TryGetValue(pointer, out uint type) && !owners.TryAdd(type, id)) owners[type] = 0;

        // Release both halves of every movable pair together. For example
        // Foo's temporary type.Foo alias must not displace a real type_Foo.
        var candidates = blocks.Where(block => bufferTypes.Contains(block.StructTypeId)
            && owners.GetValueOrDefault(block.StructTypeId) == block.VariableId
            && names.TryGetValue(block.VariableId, out string? name) && HlslIdentifier.CanNameGlobal(name))
            .ToArray();
        var moving = candidates.SelectMany(block => new[] { block.VariableId, block.StructTypeId }).ToHashSet();
        var fixedNames = new HashSet<string>(globals, StringComparer.Ordinal);
        var patches = new List<NamePatch>();
        foreach ((uint id, string raw) in names)
        {
            if (moving.Contains(id)) continue;
            string name = HlslIdentifier.Sanitize(raw);
            if (structs.Contains(id) && globals.Contains(name))
                patches.Add(new NamePatch(id, ReserveAlias("type_" + name, id, occupied)));
            else
                fixedNames.Add(name);
        }

        // SPIRV-Cross emits the type as the cbuffer and prefixes members
        // with the variable. Only the latter is private to the backend.
        foreach (FlattenedBlock block in candidates)
        {
            string name = names[block.VariableId];
            string alias = fixedNames.Add(name) ? name : ReserveAlias("type_" + name, block.StructTypeId, occupied);
            string variable = ReserveAlias("buffer_" + name, block.VariableId, occupied, members.GetValueOrDefault(block.StructTypeId));
            patches.Add(new NamePatch(block.VariableId, variable));
            patches.Add(new NamePatch(block.StructTypeId, alias));
        }
        return DebugNameInjector.Inject(spirv, patches, Array.Empty<MemberNamePatch>());
    }

    private static string ReserveAlias(string stem, uint id, HashSet<string> occupied, List<string>? fields = null)
    {
        stem = HlslIdentifier.CollapseUnderscores(stem);
        string alias = stem;
        // A collision with a flattened token would let RestoreAuthoredMembers
        // rename an unrelated global or leave two declarations of one name.
        string Flatten(string field) => HlslIdentifier.CollapseUnderscores(alias + "_" + field);
        for (uint suffix = id; occupied.Contains(alias) || fields?.Any(field => occupied.Contains(Flatten(field))) == true; suffix++)
            alias = $"{stem.TrimEnd('_')}_{suffix}";
        occupied.Add(alias);
        if (fields is not null)
            foreach (string field in fields) occupied.Add(Flatten(field));
        return alias;
    }
}
