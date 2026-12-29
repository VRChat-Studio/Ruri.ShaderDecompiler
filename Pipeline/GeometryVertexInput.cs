using System.Numerics;
using System.Text.RegularExpressions;
using Ruri.ShaderTools.Pipeline.Frontend;
using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.Interstage;
using Silk.NET.SPIRV;
using StorageClass = Ruri.ShaderTools.Spirv.StorageClass;
using static Ruri.ShaderTools.Spirv.SpvOpCode;

namespace Ruri.ShaderTools.Pipeline;

/// <summary>Geometry input topology and the corresponding HLSL vertex array.</summary>
internal sealed record GeometryVertexInput(string Primitive, int Count)
{
    public static Dictionary<uint, uint> InputTypes(IEnumerable<uint> selected,
        Dictionary<uint, SpirvInstruction> definitions, HashSet<uint> memberBlocks)
    {
        var types = new Dictionary<uint, uint>();
        foreach (uint id in selected)
        {
            // Missing IDs are checked separately against the Uniform merge map.
            if (!definitions.TryGetValue(id, out var variable)) continue;
            if (variable.OpCode != OpVariable || variable.WordCount < 4 ||
                definitions.GetValueOrDefault(variable[1]) is not { OpCode: OpTypePointer, WordCount: 4 } ptr ||
                ptr[2] != variable[3])
                throw new InvalidOperationException("Invalid geometry interface variable or pointer storage class.");
            if (variable[3] != StorageClass.Input) continue;
            if (variable.WordCount != 4)
                throw new InvalidOperationException("Unexpected geometry Input initializer.");
            uint type = ptr[3];
            uint element = definitions.GetValueOrDefault(type) is { OpCode: OpTypeArray, WordCount: 4 } array
                ? array[2] : type;
            if (memberBlocks.Contains(element))
                throw new InvalidOperationException("Unsupported geometry Input struct block carrying a geometry system value.");
            types.Add(id, type);
        }
        return types;
    }

    public static GeometryVertexInput Topology(SpirvModule module, uint entryId)
    {
        GeometryVertexInput? topology = null;
        foreach (var mode in module.Instructions)
        {
            if (mode.OpCode is not (OpExecutionMode or OpExecutionModeId) || mode.WordCount < 3 || mode[1] != entryId)
                continue;
            GeometryVertexInput? input = (ExecutionMode)mode[2] switch
            {
                ExecutionMode.InputPoints => new("point", 1),
                ExecutionMode.InputLines => new("line", 2),
                ExecutionMode.Triangles => new("triangle", 3),
                ExecutionMode.InputLinesAdjacency => new("lineadj", 4),
                ExecutionMode.InputTrianglesAdjacency => new("triangleadj", 6),
                _ => null,
            };
            if (input == null) continue;
            if (topology != null || mode.WordCount != 3 || mode.OpCode != OpExecutionMode)
                throw new InvalidOperationException("Malformed or duplicate geometry input topology.");
            topology = input;
        }
        return topology ?? throw new InvalidOperationException("Missing geometry input topology.");
    }

    public static uint ArrayLength(SpirvInstruction? length, Func<uint, SpirvInstruction?> definition)
    {
        if (length is not { OpCode: OpConstant, WordCount: 4 or 5 } ||
            definition(length[1]) is not { OpCode: OpTypeInt, WordCount: 4 } integer ||
            integer[3] > 1 || integer[2] is not (8 or 16 or 32 or 64) ||
            length.WordCount != (integer[2] == 64 ? 5 : 4) ||
            length[3] == 0 || length.WordCount == 5 && length[4] != 0 ||
            (ulong)length[3] >= 1UL << (int)Math.Min(32u, integer[2] - integer[3]))
            throw new InvalidOperationException("Invalid geometry input array length.");
        return length[3];
    }

    public static GeometryVertexInput Analyze(SpirvModule module, uint entryId,
        Dictionary<uint, uint> inputTypes, Dictionary<uint, SpirvInstruction> definitions, IEnumerable<uint> systemIds)
    {
        var topology = Topology(module, entryId);
        foreach (uint id in inputTypes.Keys.Except(systemIds))
        {
            if (definitions.GetValueOrDefault(inputTypes[id]) is not { OpCode: OpTypeArray, WordCount: 4 } array
                || !definitions.ContainsKey(array[2])
                || ArrayLength(definitions.GetValueOrDefault(array[3]), id => definitions.GetValueOrDefault(id)) != topology.Count)
                throw new InvalidOperationException("Invalid geometry vertex input array or topology.");
        }
        return topology;
    }

    private static IEnumerable<string> Fields(byte[]? dxbc, bool hasPrimitiveId, string mask)
    {
        const string name = "_ruri_geometry_unused";
        var semantics = new HashSet<string>();
        var masks = new byte[32];
        bool primitiveSeen = false;
        if (dxbc != null)
        {
            foreach (var field in DxbcSignature.Read(dxbc, DxbcSignatureKind.Input))
            {
                if (field.SystemValue == 7)
                {
                    if (primitiveSeen || field.Register != uint.MaxValue || field.SemanticIndex != 0 ||
                        field.ComponentType != 1 || field.Mask != 1 || field.Stream != 0 || field.MinPrecision != 0 ||
                        field.UsedMask > 1 || field.UsedMask != 0 && !hasPrimitiveId ||
                        !field.SemanticName.Equals("SV_PrimitiveID", StringComparison.OrdinalIgnoreCase))
                        throw new InvalidOperationException("Invalid DXBC geometry PrimitiveID input.");
                    primitiveSeen = true;
                    continue;
                }
                uint lane = (uint)BitOperations.TrailingZeroCount((uint)field.Mask);
                ulong slot = InterstageSlotAssigner.ScalarLocation(field.Register, lane);
                if (field.UsedMask != 0 || field.Stream != 0 || field.Register >= 32 || field.Mask is 0 or > 15
                    || (field.Mask >> (int)lane) is not (1 or 3 or 7 or 15) || (masks[field.Register] & field.Mask) != 0)
                    throw new InvalidOperationException("Invalid or live DXBC geometry vertex input.");
                masks[field.Register] |= field.Mask;
                string type = field.ComponentType switch
                {
                    1 => "uint", 2 => "int", 3 => "float",
                    _ => throw new InvalidOperationException("Unknown DXBC geometry input type."),
                };
                int width = BitOperations.PopCount((uint)field.Mask);
                if (width > 1) type += width;
                string semantic = field.SystemValue switch
                {
                    0 when !field.SemanticName.StartsWith("SV_", StringComparison.OrdinalIgnoreCase) => $"TEXCOORD{slot}",
                    1 when type == "float4" && field.SemanticIndex == 0 && field.MinPrecision == 0 &&
                        field.SemanticName.Equals("SV_Position", StringComparison.OrdinalIgnoreCase) => "SV_Position",
                    _ => throw new InvalidOperationException("Unsupported DXBC geometry input semantic."),
                };
                if (!semantics.Add(semantic))
                    throw new InvalidOperationException("Duplicate DXBC geometry input semantic.");
                string member = semantics.Count == 1 ? name : $"{name}_{slot}";
                yield return Declaration(member, type, semantic);
            }
        }
        if (semantics.Count == 0) yield return Declaration(name, "float4", "TEXCOORD0");

        string Declaration(string member, string type, string semantic)
        {
            if (Regex.IsMatch(mask, $@"\b{member}\b"))
                throw new InvalidOperationException($"Geometry vertex field '{member}' collides with an existing symbol.");
            return $"{type} {member} : {semantic};";
        }
    }

    public static void ValidateParameters(string mask, Match entry, GeometryVertexInput topology, bool stripped)
    {
        string parameters = entry.Groups["params"].Value;
        var (primitive, count) = topology;
        if (!Regex.IsMatch(parameters, $@"\A\s*{primitive}\s+SPIRV_Cross_Input\s+stage_input\s*\[\s*{count}\s*\]\s*(?:,|\z)"))
            throw new InvalidOperationException("Expected SPIRV_Cross_Input primitive parameter matching the geometry topology.");
        if (!stripped) return;

        // The empty array may only be forwarded to the backend helper. Reject
        // reads, including via a renamed formal or a parenthesized subscript.
        string body = FunctionBody(mask, entry);
        var helpers = Regex.Matches(mask, @"\bvoid\s+geom_main\s*\((?<params>[^(){};]*)\)\s*\{");
        if (helpers.Count == 0)
        {
            if (Regex.IsMatch(mask, @"\bgeom_main\s*\(") || Regex.IsMatch(body, @"\bstage_input\b"))
                throw new InvalidOperationException("Unexpected geometry vertex input use.");
            return;
        }
        if (helpers.Count != 1 || !HlslGeometrySystemInputs.AtTopLevel(mask, helpers[0].Index))
            throw new InvalidOperationException("Expected one top-level geometry helper.");
        var formal = Regex.Match(helpers[0].Groups["params"].Value,
            $@"\A\s*(?:{primitive}\s+)?SPIRV_Cross_Input\s+(?<name>[A-Za-z_]\w*)\s*\[\s*{count}\s*\]\s*(?:,|\z)");
        if (!formal.Success || Regex.IsMatch(FunctionBody(mask, helpers[0]), $@"\b{formal.Groups["name"].Value}\b"))
            throw new InvalidOperationException("Unexpected geometry helper parameter or vertex read.");
        const string stream = @"\A\s*inout\s+(?<kind>(?:Triangle|Line|Point)Stream)\s*<\s*SPIRV_Cross_Output\s*>\s+(?<name>[A-Za-z_]\w*)\s*\z";
        string[] actuals = parameters.Split(','), formals = helpers[0].Groups["params"].Value.Split(',');
        if (actuals.Length != formals.Length || actuals.Length > 2)
            throw new InvalidOperationException("Mismatched geometry helper parameter count.");
        string forwarded = "";
        if (actuals.Length == 2)
        {
            var output = Regex.Match(actuals[1], stream);
            var sink = Regex.Match(formals[1], stream);
            if (!output.Success || !sink.Success || output.Groups["kind"].Value != sink.Groups["kind"].Value)
                throw new InvalidOperationException("Mismatched geometry helper stream.");
            forwarded = $@"\s*,\s*{output.Groups["name"].Value}";
        }
        if (!Regex.IsMatch(body, $@"\bgeom_main\s*\(\s*stage_input{forwarded}\s*\)\s*;") ||
            Regex.Matches(body, @"\bstage_input\b").Count != 1 || Regex.Matches(mask, @"\bgeom_main\s*\(").Count != 2)
            throw new InvalidOperationException("Expected geometry helper to receive the primitive array from main.");
    }

    internal static string FunctionBody(string mask, Match definition)
    {
        int start = definition.Index + definition.Length, depth = 1;
        for (int i = start; i < mask.Length; i++)
        {
            if (mask[i] == '{') depth++;
            if (mask[i] == '}' && --depth == 0) return mask[start..i];
        }
        throw new InvalidOperationException("Unterminated geometry function.");
    }

    public static string Restore(string source, string mask, byte[]? dxbc, bool hasPrimitiveId, bool stripped)
    {
        const string type = "SPIRV_Cross_Input";
        var structs = Regex.Matches(mask, @"\bstruct\s+SPIRV_Cross_Input\s*\{(?<body>[^{}]*)\}\s*;");
        if (structs.Count > 1 || Regex.Matches(mask, @"\bstruct\s+SPIRV_Cross_Input\b").Count != structs.Count)
            throw new InvalidOperationException("Malformed or duplicate SPIRV_Cross_Input definition.");
        if (structs.Count == 1 && (!HlslGeometrySystemInputs.AtTopLevel(mask, structs[0].Index)
            || structs[0].Index > Regex.Match(mask, @"\bSPIRV_Cross_Input\b").Index))
            throw new InvalidOperationException("Expected a top-level SPIRV_Cross_Input before its first use.");
        if (!stripped)
        {
            if (structs.Count != 1 || !Regex.IsMatch(structs[0].Groups["body"].Value, @"[\w\]]\s*;"))
                throw new InvalidOperationException("Expected one nonempty top-level definition of struct SPIRV_Cross_Input.");
            return source;
        }

        string newline = source.Contains("\r\n", StringComparison.Ordinal) ? "\r\n" : "\n";
        string fields = newline + "    " + string.Join(newline + "    ", Fields(dxbc, hasPrimitiveId, mask)) + newline;
        if (structs.Count == 0) return $"struct {type}{newline}{{{fields}}};{newline}{newline}" + source;
        var body = structs[0].Groups["body"];
        if (!string.IsNullOrWhiteSpace(body.Value))
            throw new InvalidOperationException("Unexpected SPIRV_Cross_Input definition.");
        return source.Insert(body.Index, fields);
    }
}
