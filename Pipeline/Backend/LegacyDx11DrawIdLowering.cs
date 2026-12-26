using Ruri.ShaderTools.Pipeline.Frontend;
using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.Analysis;
using BuiltIn = Silk.NET.SPIRV.BuiltIn;
using static Ruri.ShaderTools.Spirv.SpvOpCode;

namespace Ruri.ShaderTools.Pipeline.Backend;

internal static class LegacyDx11DrawIdLowering
{
    // dxil-spirv translates each D3D11 draw ID into two uint loads and
    // Index - Base. SPIRV-Cross already supplies the D3D system value for
    // Index. Validate each pair separately, including all uses of Base.
    public static byte[] Apply(byte[] spirv, byte[] dxbc)
    {
        // SHEX / SHDR version token. A D3D12 SM5.1 container can also be
        // marked DXBC and requested with a 5.0 output target.
        var code = DxbcContainer.FindChunk(dxbc, [0x58454853, 0x52444853], out _);
        if (code.Length < 4 || DxbcContainer.ReadWord(code) is not (0x10040 or 0x10041 or 0x10050))
            return spirv;

        var signature = DxbcSignature.Read(dxbc, DxbcSignatureKind.Input);
        bool HasId(uint value, string semantic) => signature.Any(field =>
            field.SystemValue == value && field.SemanticIndex == 0
            && field.ComponentType == DxbcSignature.Unsigned32BitComponent
            && field.Mask is 1 or 2 or 4 or 8 && field.UsedMask == field.Mask
            && field.SemanticName.Equals(semantic, StringComparison.OrdinalIgnoreCase));
        bool instance = HasId(8, "SV_InstanceID");
        bool vertex = HasId(6, "SV_VertexID");
        if (!instance && !vertex) return spirv;

        SpirvModule module = SpirvModule.Parse(spirv);
        bool changed = instance && TryLower(module, BuiltIn.InstanceIndex, BuiltIn.BaseInstance);
        changed |= vertex && TryLower(module, BuiltIn.VertexIndex, BuiltIn.BaseVertex);
        return changed ? module.ToBytes() : spirv;
    }

    private static bool TryLower(SpirvModule module, BuiltIn indexKind, BuiltIn baseKind)
    {
        SpirvInstruction? entry = null;
        uint index = 0, drawBase = 0;
        foreach (var instruction in module.Instructions)
        {
            if (instruction.OpCode == OpEntryPoint)
            {
                if (entry is not null || instruction[1] != (uint)Silk.NET.SPIRV.ExecutionModel.Vertex) return false;
                entry = instruction;
            }
            if (instruction.OpCode != OpDecorate || instruction.WordCount != 4 || instruction[2] != Decoration.BuiltIn)
                continue;
            if (instruction[3] == (uint)indexKind)
            {
                if (index != 0) return false;
                index = instruction[1];
            }
            if (instruction[3] == (uint)baseKind)
            {
                if (drawBase != 0) return false;
                drawBase = instruction[1];
            }
        }
        if (entry is null || index == 0 || drawBase == 0 || index == drawBase) return false;
        SpirvLiteral.EntryPointName(entry.Words, out int start);
        var inputs = entry.Words[start..];
        if (!inputs.Contains(index) || !inputs.Contains(drawBase)) return false;

        var definitions = ResultIdTable.Build(module);
        var live = LiveUseCounter.Build(module);
        if (!definitions.TryGetDefinition(drawBase, out var variable) || variable.OpCode != OpVariable
            || variable[3] != StorageClass.Input || !definitions.TryGetDefinition(index, out var indexVariable)
            || indexVariable.OpCode != OpVariable || indexVariable[3] != StorageClass.Input || indexVariable[1] != variable[1]
            || !definitions.TryGetDefinition(variable[1], out var pointer) || pointer.OpCode != OpTypePointer
            || pointer.WordCount != 4 || pointer[2] != StorageClass.Input
            || !definitions.TryGetDefinition(pointer[3], out var type) || type.OpCode != OpTypeInt
            || type[2] != 32 || type[3] != 0) return false;

        bool IsLoad(uint id, uint source) => definitions.TryGetDefinition(id, out var load)
            && load.OpCode == OpLoad && load.WordCount == 4 && load[1] == type[1] && load[3] == source;

        var subtractions = module.Instructions.Where(i => i.OpCode == OpISub && i.WordCount == 5
            && i[1] == type[1] && IsLoad(i[3], index) && IsLoad(i[4], drawBase)).ToArray();
        var baseLoads = subtractions.GroupBy(i => i[4]).ToArray();
        if (baseLoads.Length == 0 || baseLoads.Length != live.ConsumerCount(drawBase)
            || baseLoads.Any(group => group.Count() != live.ConsumerCount(group.Key))) return false;

        // Removing an id referenced by an annotation group would leave a
        // dangling target. Keep the original draw parameters in that case.
        var removed = baseLoads.Select(group => group.Key).Append(drawBase).ToHashSet();
        foreach (var instruction in module.Instructions)
            if (instruction.OpCode == OpGroupDecorate)
                foreach (uint target in instruction.Words[2..])
                    if (removed.Contains(target)) return false;

        foreach (var sub in subtractions)
            sub.SetWords([MakeInstructionWord(OpCopyObject, 4), sub[1], sub[2], sub[3]]);

        module.Instructions.RemoveAll(i => i.OpCode switch
        {
            OpVariable or OpLoad => removed.Contains(i[2]),
            OpName or OpDecorate => removed.Contains(i[1]),
            _ => false,
        });
        uint[] words = entry.Words[..start].ToArray().Concat(inputs.ToArray().Where(id => id != drawBase)).ToArray();
        words[0] = MakeInstructionWord(OpEntryPoint, (ushort)words.Length);
        entry.SetWords(words);
        return true;
    }
}
