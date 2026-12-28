using System.Text;
using System.Text.RegularExpressions;
using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.Analysis;
using static Ruri.ShaderTools.Spirv.SpvOpCode;
using BuiltIn = Silk.NET.SPIRV.BuiltIn;
using ExecutionModel = Silk.NET.SPIRV.ExecutionModel;

namespace Ruri.ShaderTools.Pipeline;

/// <summary>
/// SPIRV-Cross cannot emit a geometry Input BuiltIn Position in HLSL. Give
/// the vertex array a free location in the emission copy and restore its
/// semantic inside SPIRV_Cross_Input after compilation.
/// </summary>
internal static class LegacyDx11GeometryPositionInput
{
    public static (byte[] Spirv, uint? SentinelLocation) Lower(byte[] bytes, string? entryName = null)
    {
        if (bytes.Length % sizeof(uint) != 0)
            throw new ArgumentException("Malformed SPIR-V byte length.");
        var reader = new SpirvModule.InstructionReader(SpirvModule.ReadWords(bytes));
        if (!reader.ReadToEnd())
            throw new ArgumentException("Malformed SPIR-V instruction length.");

        var module = SpirvModule.Parse(bytes);
        var ops = module.Instructions;
        var entries = ops.Where(i => i.OpCode == OpEntryPoint).ToList();
        var entry = entries.FirstOrDefault(i => i.WordCount >= 4 && i[1] == (uint)ExecutionModel.Geometry &&
            (entryName == null || Encoding.UTF8.GetString(SpirvLiteral.EntryPointName(i.Words, out _)) == entryName));
        if (entry == null) return (bytes, null);

        // InterstageSlotAssigner already repaired missing references from the call tree.
        // Ignore globals outside this interface, including other entries' input blocks.
        SpirvLiteral.EntryPointName(entry.Words, out int start);
        var selected = entry.Words[start..].ToArray().ToHashSet();
        var definitions = ResultIdTable.Build(module);
        var inputs = new Dictionary<uint, uint>();
        foreach (uint id in selected)
        {
            if (definitions.DefinitionOf(id) is not { OpCode: OpVariable, WordCount: >= 4 } variable ||
                variable[3] != StorageClass.Input) continue;
            if (definitions.DefinitionOf(variable[1]) is not { OpCode: OpTypePointer, WordCount: 4 } ptr ||
                ptr[2] != StorageClass.Input)
                throw new InvalidOperationException("Geometry Input OpVariable does not reference an Input OpTypePointer.");
            inputs.Add(id, ptr[3]);
        }

        // Only the outermost array is indexed by the vertex number. Inner arrays
        // consume consecutive locations just like matrix columns.
        uint Element(uint type) => definitions.DefinitionOf(type) is { OpCode: OpTypeArray, WordCount: 4 } array
            ? array[2] : type;
        var elements = inputs.Values.Select(Element).ToHashSet();
        var inputGroups = new HashSet<uint>();
        foreach (var group in ops)
        {
            if (group.OpCode is not (OpGroupDecorate or OpGroupMemberDecorate)) continue;
            bool member = group.OpCode == OpGroupMemberDecorate;
            int step = member ? 2 : 1;
            if (group.WordCount < 2 + step || group.WordCount % step != 0 ||
                definitions.DefinitionOf(group[1])?.OpCode != OpDecorationGroup)
                throw new InvalidOperationException("Invalid geometry decoration group.");
            for (int i = 2; i < group.WordCount; i += step)
                if (member ? elements.Contains(group[i]) : inputs.ContainsKey(group[i]))
                    inputGroups.Add(group[1]);
        }
        if (ops.Any(i => i.OpCode == OpDecorate && i.WordCount == 4 && inputGroups.Contains(i[1]) &&
            i[2] == Decoration.BuiltIn && i[3] == (uint)BuiltIn.Position))
            throw new InvalidOperationException("Unsupported grouped geometry Input BuiltIn Position.");
        if (ops.Any(i => i.OpCode == OpMemberDecorate && i.WordCount == 5 && elements.Contains(i[1]) &&
            i[3] == Decoration.BuiltIn && i[4] == (uint)BuiltIn.Position))
            throw new InvalidOperationException("Unsupported geometry Input struct block carrying BuiltIn Position.");

        var positions = ops.Where(i => i.OpCode == OpDecorate && i.WordCount == 4 && inputs.ContainsKey(i[1]) &&
            i[2] == Decoration.BuiltIn && i[3] == (uint)BuiltIn.Position).ToList();
        if (positions.Count == 0) return (bytes, null);
        if (entries.Count != 1)
            throw new InvalidOperationException("Single-entry geometry module required for BuiltIn Position input lowering.");
        if (positions.Count != 1)
            throw new InvalidOperationException("Multiple geometry Input BuiltIn Position variables are not supported.");

        var match = positions[0];
        if (definitions.DefinitionOf(inputs[match[1]]) is not { OpCode: OpTypeArray, WordCount: 4 } array ||
            definitions.DefinitionOf(array[2]) is not { OpCode: OpTypeVector, WordCount: 4 } vector || vector[3] != 4 ||
            definitions.DefinitionOf(vector[2]) is not { OpCode: OpTypeFloat, WordCount: 3 } scalar || scalar[2] != 32)
            throw new InvalidOperationException("Geometry Input BuiltIn Position variable must have array-of-float4 pointee type.");

        var topology = GeometryVertexInput.Topology(module, entry[2]);
        foreach (uint type in inputs.Values)
            if (definitions.DefinitionOf(type) is { OpCode: OpTypeArray, WordCount: 4 } outer &&
                GeometryVertexInput.ArrayLength(definitions.DefinitionOf(outer[3]), definitions.DefinitionOf) != topology.Count)
                throw new InvalidOperationException("Geometry input array length does not match topology.");

        var spans = new LocationSpans(definitions);
        var ranges = new List<(uint Start, uint End)>();
        // Component-packed inputs can legitimately share a location.
        bool packed = ops.Any(i => i.OpCode == OpDecorate && i.WordCount >= 3 &&
            i[2] == Decoration.Component && (inputs.ContainsKey(i[1]) || inputGroups.Contains(i[1])) ||
            i.OpCode == OpMemberDecorate && i.WordCount >= 4 && i[3] == Decoration.Component && elements.Contains(i[1]));
        uint next = 0;
        void Reserve(uint location, uint type)
        {
            uint end = checked(location + spans.Count(type));
            ranges.Add((location, end));
            next = Math.Max(next, end);
        }

        foreach (var op in ops)
        {
            if (op.OpCode == OpDecorate && op.WordCount == 4 && op[2] == Decoration.Location)
            {
                if (op[1] == match[1])
                    throw new InvalidOperationException("Geometry Input BuiltIn Position variable already carries a Location decoration.");
                if (inputs.TryGetValue(op[1], out uint type))
                    Reserve(op[3], Element(type));
                else if (inputGroups.Contains(op[1]))
                    throw new InvalidOperationException("Unsupported grouped geometry Location decoration.");
            }
            else if (op.OpCode == OpMemberDecorate && op.WordCount == 5 &&
                op[3] == Decoration.Location && elements.Contains(op[1]))
            {
                var block = definitions.DefinitionOf(op[1]);
                if (block is not { OpCode: OpTypeStruct } || op[2] >= block.WordCount - 2)
                    throw new InvalidOperationException("Invalid geometry input member Location.");
                Reserve(op[4], block[2 + (int)op[2]]);
            }
        }

        if (!packed)
        {
            ranges.Sort();
            for (int i = 1; i < ranges.Count; i++)
                if (ranges[i].Start < ranges[i - 1].End)
                    throw new InvalidOperationException("Overlapping geometry input Locations.");
        }

        match[2] = Decoration.Location;
        match[3] = next;
        return (module.ToBytes(), next);
    }

    private sealed class LocationSpans(ResultIdTable definitions)
    {
        private readonly Dictionary<uint, uint> _counts = new();
        private readonly HashSet<uint> _visiting = new();

        public uint Count(uint type)
        {
            if (_counts.TryGetValue(type, out uint cached)) return cached;
            if (!_visiting.Add(type) || _visiting.Count > 65 || !definitions.TryGetDefinition(type, out var t))
                throw new InvalidOperationException("Cyclic or invalid geometry input type dependency.");
            uint count = Measure(t);
            _visiting.Remove(type);
            return _counts[type] = count;
        }

        private static bool IsScalar(SpirvInstruction? t) =>
            t is { OpCode: OpTypeFloat, WordCount: 3 } && t[2] is 16 or 32 or 64 ||
            t is { OpCode: OpTypeInt, WordCount: 4 } && t[2] is 8 or 16 or 32 or 64 && t[3] <= 1;

        private uint Measure(SpirvInstruction t)
        {
            checked
            {
                switch (t.OpCode)
                {
                    case OpTypeInt or OpTypeFloat when IsScalar(t):
                        return 1;
                    case OpTypeVector when t.WordCount == 4 && t[3] is >= 2 and <= 4 &&
                        definitions.DefinitionOf(t[2]) is { } component && IsScalar(component):
                        return component[2] == 64 && t[3] > 2 ? 2u : 1u;
                    case OpTypeMatrix when t.WordCount == 4 && t[3] is >= 2 and <= 4 &&
                        definitions.DefinitionOf(t[2]) is { OpCode: OpTypeVector, WordCount: 4 } column &&
                        definitions.DefinitionOf(column[2])?.OpCode == OpTypeFloat:
                        return t[3] * Count(t[2]);
                    case OpTypeArray when t.WordCount == 4:
                        return GeometryVertexInput.ArrayLength(definitions.DefinitionOf(t[3]), definitions.DefinitionOf) * Count(t[2]);
                    case OpTypeStruct when t.WordCount > 2:
                        uint count = 0;
                        foreach (uint member in t.Words[2..]) count += Count(member);
                        return count;
                    default:
                        throw new InvalidOperationException("Cannot determine geometry input Location span.");
                }
            }
        }
    }

    public static string RestoreSemantic(string source, uint sentinelLocation)
    {
        string mask = HlslGeometrySystemInputs.Mask(source);
        var structs = Regex.Matches(mask, @"\bstruct\s+SPIRV_Cross_Input\s*\{(?<body>[^{}]*)\}\s*;");
        if (structs.Count != 1 || !HlslGeometrySystemInputs.AtTopLevel(mask, structs[0].Index) ||
            Regex.Matches(mask, @"\bstruct\s+SPIRV_Cross_Input\b").Count != 1)
            throw new InvalidOperationException("Expected one top-level SPIRV_Cross_Input definition.");

        Group body = structs[0].Groups["body"];
        const RegexOptions options = RegexOptions.IgnoreCase | RegexOptions.CultureInvariant;
        if (Regex.IsMatch(body.Value, @":\s*SV_Position[0-9]*\b", options))
            throw new InvalidOperationException("Geometry input already declares SV_Position.");
        var fields = Regex.Matches(body.Value, $@":\s*(?<semantic>TEXCOORD{sentinelLocation})\s*;", options);
        if (fields.Count != 1)
            throw new InvalidOperationException($"Expected one TEXCOORD{sentinelLocation} geometry input.");
        Group token = fields[0].Groups["semantic"];
        int offset = body.Index + token.Index;
        return source.Remove(offset, token.Length).Insert(offset, "SV_Position");
    }

    // SPIRV-Cross emits unindexed copies for GS input blocks, even though
    // both the block variable and the main parameter are vertex arrays.
    public static string RestoreBlockCopies(string source)
    {
        if (!source.Contains("= stage_input.", StringComparison.Ordinal)) return source;
        string mask = HlslGeometrySystemInputs.Mask(source);
        var main = Regex.Match(mask, @"\bvoid\s+main\s*\(\s*\w+\s+SPIRV_Cross_Input\s+stage_input\s*\[(?<n>[12346])\][^{};]*\)\s*\{");
        if (!main.Success || !HlslGeometrySystemInputs.AtTopLevel(mask, main.Index))
            throw new InvalidOperationException("Expected a geometry vertex array in main.");
        int count = main.Groups["n"].Value[0] - '0';
        int start = main.Index + main.Length;
        var copies = Regex.Matches(GeometryVertexInput.FunctionBody(mask, main),
            @"(?m)^[ \t]*(?<block>\w+)\.\w+ = (?<input>stage_input)\.\w+;");
        string newline = source.Contains("\r\n", StringComparison.Ordinal) ? "\r\n" : "\n";
        foreach (Match copy in copies.Reverse())
        {
            string block = copy.Groups["block"].Value;
            if (!Regex.IsMatch(mask[..main.Index], $@"(?m)^static\s+\w+\s+{block}\[{count}\];"))
                throw new InvalidOperationException("Expected a matching geometry input block array.");
            string line = source.Substring(start + copy.Index, copy.Length);
            int Offset(string name) => copy.Groups[name].Index + copy.Groups[name].Length - copy.Index;
            string indexed = string.Join(newline, Enumerable.Range(0, count).Select(i =>
                line.Insert(Offset("input"), $"[{i}]").Insert(Offset("block"), $"[{i}]")));
            source = source.Remove(start + copy.Index, copy.Length).Insert(start + copy.Index, indexed);
        }
        return source;
    }
}
