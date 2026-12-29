using Ruri.ShaderTools.Spirv;

namespace Ruri.ShaderTools.Spirv.ConstantBuffers.Stages;

/// <summary>
/// Points each rewritten variable at its new block type and retargets every
/// access chain into it.
///
/// Rewrite direct reads in place. For a register consumed only by extracts,
/// remember the original path. For a whole matrix column, prepare its array
/// index once and let each load gather its lanes. Both cases leave the old
/// chain for the prune stage after all reads have been lowered.
///
/// All pointer types are minted BEFORE the instruction walk, because minting one
/// inserts into the module and the walk must iterate a stable list. Pointer types
/// are pre-registered for members, array elements and scalar components,
/// including those in nested structs.
/// </summary>
internal static class AccessRetargetStage
{
    public static void Run(StructuringContext context)
    {
        if (context.Plans.Count == 0)
        {
            return;
        }

        // Two plans CAN name the same variable: a symbol table may list two
        // differently named constant buffers at one descriptor slot (alternative
        // fillings of the same slot). Which one the module means is not knowable
        // here, and a variable can only be rewritten once — so keep the first
        // deterministically rather than failing the whole shader over a naming
        // ambiguity that costs at most one wrong label.
        var planByVariable = new Dictionary<uint, BlockRewritePlan>();
        foreach (BlockRewritePlan plan in context.Plans)
        {
            planByVariable.TryAdd(plan.Block.VariableId, plan);
        }

        var pointerTypes = new Dictionary<uint, uint>();
        foreach (BlockRewritePlan plan in context.Plans)
        {
            foreach (uint memberTypeId in plan.MemberTypeIds)
            {
                EnsurePointerType(context, pointerTypes, memberTypeId);
            }

            foreach (BlockMemberLayout member in plan.Layout.Members)
            {
                EnsurePointerType(context, pointerTypes, member.ScalarTypeId);
                EnsurePointerType(context, pointerTypes, member.ArrayElementTypeId);

                if (member.Shape.StructMembers is null)
                {
                    continue;
                }

                foreach (BlockMemberLayout child in member.Shape.StructMembers)
                {
                    EnsurePointerType(context, pointerTypes, child.ResolvedTypeId);
                    EnsurePointerType(context, pointerTypes, child.ScalarTypeId);
                    EnsurePointerType(context, pointerTypes, child.ArrayElementTypeId);
                }
            }
        }

        var retargeted = new Dictionary<uint, RetargetedChain>();
        List<SpirvInstruction> instructions = context.Module.Instructions;

        for (int i = 0; i < instructions.Count; i++)
        {
            SpirvInstruction instruction = instructions[i];

            if (instruction.OpCode == SpvOpCode.OpVariable)
            {
                if (instruction.WordCount >= 4 && planByVariable.TryGetValue(instruction[2], out BlockRewritePlan? owner))
                {
                    instruction[1] = owner.NewPointerTypeId;
                }
                continue;
            }

            if ((instruction.OpCode != SpvOpCode.OpAccessChain && instruction.OpCode != SpvOpCode.OpInBoundsAccessChain)
                || instruction.WordCount < 4)
            {
                continue;
            }

            if (!planByVariable.TryGetValue(instruction[3], out BlockRewritePlan? plan)) continue;

            FlatAccessPath path;
            AccessTranslation? translation = null;
            if (plan.RegisterReaderId != 0)
            {
                path = new FlatAccessPath
                {
                    RegisterId = instruction[5],
                    ComponentId = instruction.WordCount == 7 ? instruction[6] : 0,
                };
            }
            else if (!FlatAccessChainParser.TryParse(instruction, context.Constants, context.Definitions, out path))
            {
                throw new InvalidOperationException("Admitted constant-buffer access no longer parses.");
            }
            else if (!plan.ComponentReads.Contains(instruction[2]))
            {
                translation = AccessTranslator.Translate(plan.Layout, path, context.Constants)
                    ?? throw new InvalidOperationException("Admitted constant-buffer access no longer translates.");
                i += DerivedIndexEmitter.Emit(context, instructions, i, translation);
                if (translation.MatrixColumn is null)
                    WriteChain(instruction, pointerTypes[translation.MemberTypeId], translation.Indices);
            }

            retargeted[instruction[2]] = new RetargetedChain
            {
                AccessChainResultId = instruction[2],
                BaseVariableId = instruction[3],
                InstructionOpCode = instruction.OpCode,
                Plan = plan,
                OriginalAccessPath = path.Clone(),
                Translation = translation,
            };
        }

        context.RetargetedChains = retargeted;
        context.UniformPointerTypes = pointerTypes;

        // Append the readers only after the walk. Their typed chains already
        // index the new block and must never enter the flat-access parser.
        foreach (var plan in planByVariable.Values)
            if (plan.RegisterReaderId != 0) PhysicalRegisterReader.Emit(context, plan);
        if (context.Plans.Any(p => p.RegisterReaderId != 0)) BufferDeclarations.PrepareReaders(context);
    }

    private static void EnsurePointerType(StructuringContext context, Dictionary<uint, uint> cache, uint typeId)
    {
        if (typeId == 0 || cache.ContainsKey(typeId))
        {
            return;
        }

        cache[typeId] = context.Types.InternUniformPointer(typeId);
    }

    private static void WriteChain(SpirvInstruction instruction, uint pointerTypeId, List<uint> indices)
    {
        int wordCount = 4 + indices.Count;
        Span<uint> words = wordCount <= 64 ? stackalloc uint[wordCount] : new uint[wordCount];

        words[0] = SpvOpCode.MakeInstructionWord(instruction.OpCode, (ushort)wordCount);
        words[1] = pointerTypeId;
        words[2] = instruction[2];
        words[3] = instruction[3];
        for (int i = 0; i < indices.Count; i++)
        {
            words[4 + i] = indices[i];
        }

        instruction.SetWords(words);
    }
}
