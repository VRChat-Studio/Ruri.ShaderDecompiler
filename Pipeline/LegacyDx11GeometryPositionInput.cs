using System.Text;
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
            definitions.DefinitionOf(vector[2]) is not { OpCode: OpTypeFloat, WordCount: >= 3 } scalar || scalar[2] != 32)
            throw new InvalidOperationException("Geometry Input BuiltIn Position variable must have array-of-float4 pointee type.");

        uint next = 0;
        foreach (var op in ops)
        {
            if (op.OpCode == OpDecorate && op.WordCount == 4 && op[2] == Decoration.Location)
            {
                if (op[1] == match[1])
                    throw new InvalidOperationException("Geometry Input BuiltIn Position variable already carries a Location decoration.");
                if (inputs.TryGetValue(op[1], out uint type))
                    next = Math.Max(next, checked(op[3] + LocationCount(definitions, Element(type))));
                else if (definitions.DefinitionOf(op[1])?.OpCode == OpDecorationGroup)
                    throw new InvalidOperationException("Unsupported grouped geometry Location decoration.");
            }
            else if (op.OpCode == OpMemberDecorate && op.WordCount == 5 &&
                op[3] == Decoration.Location && elements.Contains(op[1]))
            {
                var block = definitions.DefinitionOf(op[1]);
                if (block is not { OpCode: OpTypeStruct } || op[2] >= block.WordCount - 2)
                    throw new InvalidOperationException("Invalid geometry input member Location.");
                next = Math.Max(next, checked(op[4] + LocationCount(definitions, block[2 + (int)op[2]])));
            }
        }

        match[2] = Decoration.Location;
        match[3] = next;
        return (module.ToBytes(), next);
    }

    private static uint LocationCount(ResultIdTable definitions, uint type, int depth = 0)
    {
        if (depth > 64 || !definitions.TryGetDefinition(type, out var t))
            throw new InvalidOperationException("Invalid geometry input type dependency.");
        uint SpanOf(uint id) => LocationCount(definitions, id, depth + 1);
        checked
        {
            switch (t.OpCode)
            {
                case OpTypeInt or OpTypeFloat when t.WordCount >= 3 && t[2] is 8 or 16 or 32 or 64:
                    return 1;
                case OpTypeVector when t.WordCount == 4 && t[3] is >= 2 and <= 4 &&
                    definitions.DefinitionOf(t[2]) is { OpCode: OpTypeInt or OpTypeFloat, WordCount: >= 3 } component:
                    return component[2] == 64 && t[3] > 2 ? 2u : 1u;
                case OpTypeMatrix when t.WordCount == 4 && t[3] is >= 2 and <= 4:
                    return t[3] * SpanOf(t[2]);
                case OpTypeArray when t.WordCount == 4 &&
                    definitions.DefinitionOf(t[3]) is { OpCode: OpConstant, WordCount: 4 or 5 } length &&
                    length[3] != 0 && (length.WordCount == 4 || length[4] == 0):
                    return length[3] * SpanOf(t[2]);
                case OpTypeStruct when t.WordCount > 2:
                    uint count = 0;
                    foreach (uint member in t.Words[2..]) count += SpanOf(member);
                    return count;
                default:
                    throw new InvalidOperationException("Cannot determine geometry input Location span.");
            }
        }
    }

    public static string RestoreSemantic(string source, uint sentinelLocation)
    {
        int structIdx = FindSingleStruct(source, "struct SPIRV_Cross_Input");
        int openBrace = source.IndexOf('{', structIdx);
        if (openBrace < 0)
            throw new InvalidOperationException("Missing opening brace for struct SPIRV_Cross_Input.");
        int closeBrace = source.IndexOf("};", openBrace + 1, StringComparison.Ordinal);
        if (closeBrace < 0)
            throw new InvalidOperationException("Missing closing brace for struct SPIRV_Cross_Input.");

        string body = source.Substring(openBrace, closeBrace - openBrace);
        string sentinelSemantic = $": TEXCOORD{sentinelLocation};";
        int first = body.IndexOf(sentinelSemantic, StringComparison.Ordinal);
        if (first < 0)
            throw new InvalidOperationException($"Emitted struct SPIRV_Cross_Input missing expected {sentinelSemantic} semantic.");
        if (body.IndexOf(sentinelSemantic, first + sentinelSemantic.Length, StringComparison.Ordinal) >= 0)
            throw new InvalidOperationException($"Emitted struct SPIRV_Cross_Input has duplicate {sentinelSemantic} semantic.");

        string updatedBody = body.Substring(0, first) + ": SV_Position;" + body.Substring(first + sentinelSemantic.Length);
        return source.Substring(0, openBrace) + updatedBody + source.Substring(closeBrace);
    }

    private static int FindSingleStruct(string source, string marker)
    {
        int found = -1;
        int searchFrom = 0;
        while (true)
        {
            int idx = source.IndexOf(marker, searchFrom, StringComparison.Ordinal);
            if (idx < 0) break;
            int end = idx + marker.Length;
            bool startOk = idx == 0 || source[idx - 1] is '\n' or '\r';
            bool endOk = end < source.Length && source[end] is ' ' or '\t' or '\r' or '\n' or '{';
            if (startOk && endOk)
            {
                if (found >= 0)
                    throw new InvalidOperationException($"Emitted HLSL has multiple {marker} declarations.");
                found = idx;
            }
            searchFrom = end;
        }
        if (found < 0)
            throw new InvalidOperationException($"Emitted HLSL missing {marker}.");
        return found;
    }
}
