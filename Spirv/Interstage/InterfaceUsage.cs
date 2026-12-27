using static Ruri.ShaderTools.Spirv.SpvOpCode;

namespace Ruri.ShaderTools.Spirv.Interstage;

/// <summary>
/// Recover omitted Input/Output operands from each entry's static call tree.
/// A module-wide storage class alone cannot distinguish a vertex varying from
/// a fragment render target, and an ID may be listed by only one of its users.
/// </summary>
internal sealed class InterfaceUsage
{
    private sealed class Function
    {
        public readonly HashSet<uint> Variables = [];
        public readonly List<uint> Calls = [];
    }

    private readonly Dictionary<uint, Function> _functions = [];

    public InterfaceUsage(SpirvModule module, Dictionary<uint, uint> storageById)
    {
        var glsl = new GlslStd450();
        Function? function = null;
        foreach (var instruction in module.Instructions)
        {
            var words = instruction.Words;
            if (instruction.OpCode == OpExtInstImport) glsl.Import(words);
            if (instruction.OpCode == OpFunction)
            {
                function = _functions[instruction[2]] = new Function();
                continue;
            }
            if (instruction.OpCode == OpFunctionEnd) function = null;
            if (function is null) continue;

            if (instruction.OpCode == OpFunctionCall && words.Length >= 4)
                function.Calls.Add(words[3]);

            // Inspect pointer operands only. A literal (e.g. a line number or
            // shuffle index) equal to another entry's ID must not import it.
            ReadOnlySpan<uint> pointers = instruction.OpCode switch
            {
                OpStore when words.Length >= 3 => words[1..2],
                OpCopyMemory or OpCopyMemorySized when words.Length >= 3 => words[1..3],
                OpLoad or OpAccessChain or OpInBoundsAccessChain or OpPtrAccessChain or
                    OpInBoundsPtrAccessChain or OpCopyObject or OpBitcast when words.Length >= 4 => words[3..4],
                OpFunctionCall or OpSelect when words.Length >= 4 => words[4..],
                OpPhi when words.Length >= 3 => words[3..],
                OpExtInst when words.Length >= 6 => glsl.Instruction(words) switch
                {
                    GlslStd450.Modf or GlslStd450.Frexp when words.Length >= 7 => words[6..7],
                    GlslStd450.InterpolateAtCentroid or GlslStd450.InterpolateAtSample or
                        GlslStd450.InterpolateAtOffset => words[5..6],
                    _ => [],
                },
                _ => [],
            };
            foreach (uint id in pointers)
            {
                if (storageById.ContainsKey(id)) function.Variables.Add(id);
            }
        }
    }

    public HashSet<uint> ReferencedVariables(uint entryId)
    {
        var pending = new Stack<uint>();
        var visited = new HashSet<uint>();
        var referenced = new HashSet<uint>();
        pending.Push(entryId);
        while (pending.TryPop(out uint functionId))
        {
            if (!visited.Add(functionId) || !_functions.TryGetValue(functionId, out var function)) continue;
            referenced.UnionWith(function.Variables);
            foreach (uint callee in function.Calls) pending.Push(callee);
        }

        return referenced;
    }

    public bool AppendMissing(SpirvInstruction entry, int interfaceStart)
    {
        var missing = ReferencedVariables(entry[2]);
        foreach (uint id in entry.Words[interfaceStart..]) missing.Remove(id);
        if (missing.Count == 0) return false;

        // Retain the original list (including unused and non-I/O IDs) verbatim.
        ushort length = checked((ushort)(entry.WordCount + missing.Count));
        var words = new uint[length];
        entry.Words.CopyTo(words);
        missing.CopyTo(words, entry.WordCount);
        words[0] = MakeInstructionWord(OpEntryPoint, length);
        entry.SetWords(words);
        return true;
    }
}
