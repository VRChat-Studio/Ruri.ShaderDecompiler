using System.Numerics;
using System.Runtime.InteropServices;
using Ruri.ShaderTools.Pipeline.Frontend;
using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.Interstage;
using Silk.NET.SPIRV;
using Decoration = Silk.NET.SPIRV.Decoration;
using StorageClass = Ruri.ShaderTools.Spirv.StorageClass;
using static Ruri.ShaderTools.Spirv.SpvOpCode;

namespace Ruri.ShaderTools.Pipeline.Backend;

internal static class LegacyDx11LayerOutputLowering
{
    public static byte[] Apply(byte[] spirv, byte[] dxbc, bool tessellationVertex)
    {
        var layerFields = DxbcSignature.Read(dxbc, DxbcSignatureKind.Output)
            .Where(field => field.SystemValue == DxbcSignature.RenderTargetArrayIndex).ToArray();
        if (layerFields.Length != 1 || layerFields[0] is not { ComponentType: DxbcSignature.Unsigned32BitComponent, Stream: 0 })
            return spirv;
        var field = layerFields[0];
        uint component = (uint)BitOperations.TrailingZeroCount((uint)field.Mask);
        if (!BitOperations.IsPow2((uint)field.Mask) || component >= InterstageSlotAssigner.ComponentsPerRegister)
            return spirv;
        uint location = checked((uint)InterstageSlotAssigner.ScalarLocation(field.Register, component));
        var module = SpirvModule.Parse(spirv);
        var outputs = module.Instructions.Where(i => i.OpCode == OpVariable && i[3] == StorageClass.Output)
            .ToDictionary(i => i[2]);
        var decorations = module.Instructions.Where(i => i.OpCode == OpDecorate && outputs.ContainsKey(i[1])).ToArray();
        var layer = decorations.Where(i => i[2] == (uint)Decoration.BuiltIn && i[3] == (uint)BuiltIn.Layer).ToArray();
        var locationMatches = decorations.Where(i => i[2] == (uint)Decoration.Location && i[3] == location).ToArray();
        if (layer.Length != 1 || locationMatches.Length != 1)
            return spirv;
        uint keep = layer[0][1], duplicate = locationMatches[0][1];
        if (keep == duplicate || outputs[keep].WordCount != 4 || outputs[duplicate].WordCount != 4)
            return spirv;

        var entries = module.Instructions.Where(i => i.OpCode == OpEntryPoint).ToArray();
        if (entries.Length != 1 ||
            ((ExecutionModel)entries[0][1] != ExecutionModel.TessellationEvaluation &&
                (!tessellationVertex || (ExecutionModel)entries[0][1] != ExecutionModel.Vertex)))
            return spirv;
        var entry = entries[0];
        int terminator = MemoryMarshal.AsBytes((ReadOnlySpan<uint>)entry.Words[3..]).IndexOf((byte)0);
        if (terminator < 0) return spirv;
        int interfaceStart = 4 + terminator / sizeof(uint);
        var entryIds = entry.Words[interfaceStart..];
        if (!entryIds.Contains(keep) || !entryIds.Contains(duplicate)) return spirv;

        // The translator emits both a location and a built-in for one DXBC field.
        // Elide the location only if its writes are immediately mirrored with no other uses.
        var redundant = new List<SpirvInstruction>();
        bool awaitingMirror = false;
        uint value = 0;
        foreach (var instruction in module.Instructions)
        {
            if (instruction.OpCode is OpNop or OpLine || instruction == entry) continue;
            if (awaitingMirror)
            {
                if (instruction.OpCode != OpStore || instruction.WordCount != 3 ||
                    instruction[1] != keep || instruction[2] != value) return spirv;
                awaitingMirror = false;
                continue;
            }

            if (instruction.OpCode == OpStore && instruction.WordCount == 3 && instruction[1] == duplicate)
            {
                value = instruction[2];
                awaitingMirror = true;
                redundant.Add(instruction);
            }
            else if (instruction == outputs[duplicate] || instruction.OpCode is OpName or OpDecorate && instruction[1] == duplicate)
                redundant.Add(instruction);
            else if (instruction != outputs[keep] && !(instruction.OpCode is OpName or OpDecorate && instruction[1] == keep) &&
                (instruction.Words[1..].Contains(keep) || instruction.Words[1..].Contains(duplicate)))
                return spirv;
        }
        if (awaitingMirror || !redundant.Any(i => i.OpCode == OpStore)) return spirv;

        uint[] words = entry.Words[..interfaceStart].ToArray().Concat(entryIds.ToArray().Where(id => id != duplicate)).ToArray();
        words[0] = MakeInstructionWord(OpEntryPoint, checked((ushort)words.Length));
        entry.SetWords(words);
        foreach (var instruction in redundant) instruction.MakeNop();
        return module.ToBytes();
    }
}
