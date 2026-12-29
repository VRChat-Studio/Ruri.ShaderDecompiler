using Ruri.ShaderTools.Spirv.Analysis;
using static Ruri.ShaderTools.Spirv.SpvOpCode;

namespace Ruri.ShaderTools.Spirv.ConstantBuffers;

internal static class BufferDeclarations
{
    // The two views of an instance buffer can be interleaved with declarations
    // for other bindings. Widening may reuse a later array, and rewritten
    // variables now refer to freshly appended pointer types. Restore the
    // declaration order before the reader functions use those globals.
    public static void PrepareReaders(StructuringContext context)
    {
        var module = context.Module;
        var ops = module.Instructions;
        var rewritten = context.Plans.Select(p => p.Block.VariableId).ToHashSet();
        var globals = new List<SpirvInstruction>();
        bool inFunctions = false;
        ops.RemoveAll(op =>
        {
            if (op.OpCode == OpFunction) inFunctions = true;
            if (inFunctions) return false;
            if (op.OpCode == OpEntryPoint && module.Header[1] >= 0x10400 && context.MergedUniforms is { } merged)
            {
                // From SPIR-V 1.4 the entry interface includes Uniforms, even
                // when the only remaining use is inside a called function.
                SpirvLiteral.EntryPointName(op.Words, out int start);
                var ids = op.Words[start..].ToArray().Select(id => merged.GetValueOrDefault(id, id)).Distinct();
                uint[] words = [.. op.Words[..start], .. ids];
                words[0] = MakeInstructionWord(OpEntryPoint, (ushort)words.Length);
                op.SetWords(words);
            }
            if (op.OpCode == OpNop) return true;
            if (op.OpCode != OpVariable || !rewritten.Contains(op[2])) return false;
            globals.Add(op);
            return true;
        });
        ops.InsertRange(ops.FindIndex(i => i.OpCode == OpFunction), globals);
        Order(module, ResultIdTable.Build(module).DefinitionOf);
    }

    // Emit each declaration at its first use. An array can already precede
    // the struct while its length constant still follows both declarations.
    public static void Order(SpirvModule module, Func<uint, SpirvInstruction?> definitionOf)
    {
        var ordered = new List<SpirvInstruction>(module.Instructions.Count);
        var emitted = new HashSet<SpirvInstruction>();
        var visiting = new HashSet<SpirvInstruction>();
        // Function bodies cannot contain declarations that need sorting.
        int end = module.Instructions.FindIndex(i => i.OpCode == OpFunction);
        for (int index = 0; index < end; index++)
        {
            var inst = module.Instructions[index];
            if (inst.OpCode is OpTypeArray or OpTypeStruct or OpTypeVector or OpTypeMatrix or OpConstant or OpSpecConstant)
                EmitType(inst);
            else if (emitted.Add(inst))
                ordered.Add(inst);
        }
        if (ordered.Count != end)
            throw new InvalidOperationException("Buffer type dependency outside the declaration section.");
        for (int index = 0; index < end; index++) module.Instructions[index] = ordered[index];

        void Dependency(uint id)
        {
            if (definitionOf(id) is not { } dependency)
                throw new InvalidOperationException($"Undefined buffer dependency %{id}.");
            EmitType(dependency);
        }

        void EmitType(SpirvInstruction type)
        {
            if (emitted.Contains(type)) return;
            if (!visiting.Add(type) || visiting.Count > 256)
                throw new InvalidOperationException("Cyclic or excessively nested buffer type dependency.");
            switch (type.OpCode)
            {
                case OpTypeStruct:
                    foreach (uint member in type.Words[2..])
                    {
                        // Forward pointer declarations can legally break a recursive struct cycle.
                        if (definitionOf(member)?.OpCode != OpTypePointer) Dependency(member);
                    }
                    break;
                case OpTypeArray when type.WordCount == 4:
                    Dependency(type[2]);
                    Dependency(type[3]);
                    break;
                case OpTypeVector or OpTypeMatrix when type.WordCount == 4:
                    Dependency(type[2]);
                    break;
                case OpConstant or OpSpecConstant when type.WordCount >= 4:
                    Dependency(type[1]);
                    break;
                case OpTypeFloat when type.WordCount is 3 or 4:
                case OpTypeInt when type.WordCount == 4:
                case OpTypeBool when type.WordCount == 2:
                    break;
                default: throw new InvalidOperationException("Malformed or unsupported forward buffer type dependency.");
            }
            visiting.Remove(type);
            emitted.Add(type);
            ordered.Add(type);
        }
    }
}
