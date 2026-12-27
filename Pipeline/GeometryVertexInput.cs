using System.Numerics;
using System.Text.RegularExpressions;
using Ruri.ShaderTools.Pipeline.Frontend;
using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.Interstage;
using Silk.NET.SPIRV;
using StorageClass = Ruri.ShaderTools.Spirv.StorageClass;
using static Ruri.ShaderTools.Spirv.SpvOpCode;

namespace Ruri.ShaderTools.Pipeline;

/// <summary>A proven geometry primitive whose vertex attributes were all stripped.</summary>
internal sealed record GeometryVertexInput(string Primitive, int Count)
{
    public static GeometryVertexInput? Analyze(SpirvModule module, uint entryId, uint[] ids,
        Dictionary<uint, SpirvInstruction> definitions, IEnumerable<uint> systemIds)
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
        if (topology == null) throw new InvalidOperationException("Missing geometry input topology.");

        bool hasVertices = false;
        if (ids.Distinct().Count() != ids.Length || ids.Any(id => definitions.GetValueOrDefault(id) is not
            { OpCode: OpVariable, WordCount: >= 4 }))
            throw new InvalidOperationException("Invalid geometry entry interface.");
        foreach (var variable in definitions.Values)
        {
            if (variable.OpCode != OpVariable || variable.WordCount < 4 || variable[3] != StorageClass.Input
                || systemIds.Contains(variable[2])) continue;
            if (!ids.Contains(variable[2]) || variable.WordCount != 4
                || definitions.GetValueOrDefault(variable[1]) is not { OpCode: OpTypePointer, WordCount: 4 } ptr
                || ptr[2] != StorageClass.Input
                || definitions.GetValueOrDefault(ptr[3]) is not { OpCode: OpTypeArray, WordCount: 4 } array
                || definitions.GetValueOrDefault(array[3]) is not { OpCode: OpConstant, WordCount: 4 } length
                || length[3] != topology.Count)
                throw new InvalidOperationException("Invalid geometry vertex input array or topology.");
            hasVertices = true;
        }
        return hasVertices ? null : topology;
    }

    private static IEnumerable<string> Fields(byte[]? dxbc)
    {
        const string name = "_ruri_geometry_unused";
        var semantics = new HashSet<string>();
        var masks = new byte[32];
        if (dxbc != null)
        {
            foreach (var field in DxbcSignature.Read(dxbc, DxbcSignatureKind.Input))
            {
                if (field.SystemValue == 7 && field.Register == uint.MaxValue
                    && field.SemanticName.Equals("SV_PrimitiveID", StringComparison.OrdinalIgnoreCase)) continue;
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
                    0 => $"TEXCOORD{slot}",
                    1 when type == "float4" => "SV_Position",
                    _ => throw new InvalidOperationException("Unsupported DXBC geometry input semantic."),
                };
                if (!semantics.Add(semantic))
                    throw new InvalidOperationException("Duplicate DXBC geometry input semantic.");
                yield return $"{type} {name}{(semantics.Count == 1 ? "" : "_" + slot)} : {semantic};";
            }
        }
        if (semantics.Count == 0) yield return $"float4 {name} : TEXCOORD0;";
    }

    public string Restore(string source, string mask, byte[]? dxbc)
    {
        const string type = "SPIRV_Cross_Input";
        string newline = source.Contains("\r\n", StringComparison.Ordinal) ? "\r\n" : "\n";
        string fields = newline + "    " + string.Join(newline + "    ", Fields(dxbc)) + newline;
        var structs = Regex.Matches(mask, @"\bstruct\s+SPIRV_Cross_Input\s*\{(?<body>[^{}]*)\}\s*;");
        if (structs.Count > 1 || Regex.Matches(mask, @"\bstruct\s+SPIRV_Cross_Input\b").Count != structs.Count
            || Regex.IsMatch(mask, @"\b_ruri_geometry_unused\w*\b|\bstage_input\s*(?:\[[^\]]*\]\s*)?\."))
            throw new InvalidOperationException("Unexpected geometry vertex input use or collision.");
        string array = $@"{Primitive}\s+{type}\s+stage_input\s*\[\s*{Count}\s*\]";
        if (!Regex.IsMatch(mask, $@"\bvoid\s+main\s*\(\s*{array}\s*[,)]"))
            throw new InvalidOperationException("Geometry primitive parameter disagrees with input topology.");
        if (structs.Count == 1)
        {
            var body = structs[0].Groups["body"];
            if (!HlslGeometrySystemInputs.AtTopLevel(mask, structs[0].Index) || !string.IsNullOrWhiteSpace(body.Value))
                throw new InvalidOperationException("Unexpected SPIRV_Cross_Input definition.");
            return source.Insert(body.Index, fields);
        }
        return $"struct {type}{newline}{{{fields}}};{newline}{newline}" + source;
    }
}
