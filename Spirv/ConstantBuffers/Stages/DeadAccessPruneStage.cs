using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.Analysis;

namespace Ruri.ShaderTools.Spirv.ConstantBuffers.Stages;

/// <summary>
/// Retires the instructions the lowering stage made redundant: bitcasts, then
/// the loads that fed them, then the access chains that fed those.
///
/// This is NOT housekeeping — it is a correctness requirement. The retarget stage
/// changed each rewritten variable's pointer type to the new block. An old
/// flat-array access chain against that variable indexes a layout that no longer
/// exists, and leaving one behind makes source emission fail with "Cannot
/// subdivide a scalar value" pointing nowhere useful. Once nothing live consumes
/// it, removing it is the only safe option.
///
/// Cascade order matters: bitcasts first (their readers were already retired
/// during lowering), then loads (their readers were those bitcasts), then chains
/// (their readers were those loads). Each retirement immediately decrements the
/// live-use counts, so the next cascade sees the freed dependency without any
/// rescan.
/// </summary>
internal static class DeadAccessPruneStage
{
    public static void Run(StructuringContext context)
    {
        if (context.RetargetedChains.Count == 0)
        {
            return;
        }

        // Both snapshots are taken here, after every insertion the lowering stage
        // made, and the counter is maintained through each retirement below.
        LiveUseCounter live = LiveUseCounter.Build(context.Module);
        // The worklist re-resolves block-local candidates by ID. Require one
        // unambiguous definition per ID before retiring any instructions.
        ResultIdTable definitions = ResultIdTable.Build(context.Module, validateIds: true);
        var retired = new HashSet<uint>();

        foreach (KeyValuePair<uint, SpirvInstruction> entry in context.ProcessedBitcasts)
        {
            if (entry.Value.OpCode == SpvOpCode.OpBitcast && !live.HasLiveConsumer(entry.Key))
            {
                retired.Add(entry.Key);
                live.Retire(entry.Value);
            }
        }

        foreach (TrackedLoad load in context.TrackedLoads.Values)
        {
            SpirvInstruction instruction = load.Instruction;
            if (instruction.OpCode == SpvOpCode.OpLoad && instruction.WordCount >= 4 && !live.HasLiveConsumer(load.ResultId))
            {
                retired.Add(load.ResultId);
                live.Retire(instruction);
            }
        }

        foreach (uint accessChainId in context.RetargetedChains.Keys)
        {
            if (live.HasLiveConsumer(accessChainId))
            {
                continue;
            }

            SpirvInstruction? chain = definitions.DefinitionOf(accessChainId);
            if (chain is not null
                && (chain.OpCode == SpvOpCode.OpAccessChain || chain.OpCode == SpvOpCode.OpInBoundsAccessChain))
            {
                retired.Add(accessChainId);
                live.Retire(chain);
            }
        }

        if (retired.Count != 0) RemoveRetiredMetadata(context.Module, retired);
        PruneAddressArithmetic(context, definitions, live);
    }

    // These definitions have no surviving value uses. A superseded flat chain
    // cannot stay just to carry metadata against the old buffer layout.
    private static void RemoveRetiredMetadata(SpirvModule module, HashSet<uint> retired)
    {
        module.Instructions.RemoveAll(op =>
        {
            if (op.OpCode is SpvOpCode.OpName or SpvOpCode.OpDecorate)
                return retired.Contains(op[1]);
            if (op.OpCode != SpvOpCode.OpGroupDecorate) return false;

            var words = op.Words;
            int end = 2;
            for (int i = 2; i < words.Length; i++)
                if (!retired.Contains(words[i])) words[end++] = words[i];
            if (end == 2) return true;
            if (end != words.Length)
            {
                words[0] = SpvOpCode.MakeInstructionWord(op.OpCode, (ushort)end);
                op.SetWords(words[..end]);
            }
            return false;
        });
    }

    private static bool IsAddressArithmetic(SpirvInstruction op) => op.OpCode switch
    {
        SpvOpCode.OpBitcast => op.WordCount == 4,
        SpvOpCode.OpBitFieldInsert => op.WordCount == 7,
        SpvOpCode.OpIAdd or SpvOpCode.OpISub or SpvOpCode.OpBitwiseOr or SpvOpCode.OpBitwiseAnd
            or SpvOpCode.OpIMul or SpvOpCode.OpShiftLeftLogical or SpvOpCode.OpShiftRightLogical
            or SpvOpCode.OpShiftRightArithmetic => op.WordCount == 5,
        _ => false,
    };

    private static void PruneAddressArithmetic(StructuringContext context, ResultIdTable definitions, LiveUseCounter live)
    {
        // Trace the original register and lane computations, stopping at the
        // index still used by the new chains (often the draw ID itself).
        var address = new HashSet<uint>();
        var pending = new Stack<uint>();
        foreach (var chain in context.RetargetedChains.Values)
        {
            var path = chain.OriginalAccessPath;
            pending.Push(path.RegisterId);
            if (path.ComponentId != 0) pending.Push(path.ComponentId);
            while (pending.TryPop(out uint id))
            {
                if (id == path.Slot.DynamicIndexId || !definitions.TryGetDefinition(id, out var op)
                    || !IsAddressArithmetic(op) || !address.Add(id)) continue;
                foreach (uint operand in op.Words[3..]) pending.Push(operand);
            }
        }
        if (address.Count == 0) return;

        // The frontend can leave unused sibling offsets (e.g. BFI + 8)
        // that never fed a chain. Include their arithmetic users in SSA order.
        // Only function-block instructions may be replaced with OpNop.
        var candidates = new HashSet<uint>();
        bool inFunction = false, inBlock = false;
        foreach (var op in context.Module.Instructions)
        {
            switch (op.OpCode)
            {
                case SpvOpCode.OpFunction: inFunction = true; break;
                case SpvOpCode.OpFunctionEnd: inFunction = inBlock = false; break;
                case SpvOpCode.OpLabel: inBlock = inFunction; break;
                case >= SpvOpCode.OpBranch and <= (ushort)Silk.NET.SPIRV.Op.Unreachable: inBlock = false; break;
            }
            if (!inBlock || !IsAddressArithmetic(op) || !SlotExpressionDecomposer.IsInt32(definitions, op[1])) continue;
            if (!address.Contains(op[2]))
            {
                foreach (uint operand in op.Words[3..])
                    if (address.Contains(operand)) { address.Add(op[2]); break; }
            }
            if (address.Contains(op[2])) candidates.Add(op[2]);
        }
        foreach (var op in context.Module.Instructions)
        {
            if (op.OpCode is SpvOpCode.OpName or SpvOpCode.OpDecorate) candidates.Remove(op[1]);
            if (op.OpCode == SpvOpCode.OpGroupDecorate)
                foreach (uint id in op.Words[2..]) candidates.Remove(id);
        }
        foreach (uint id in candidates)
            if (!live.HasLiveConsumer(id)) pending.Push(id);
        while (pending.TryPop(out uint id))
        {
            if (live.HasLiveConsumer(id) || !candidates.Remove(id)) continue;
            var op = definitions.DefinitionOf(id)!;
            foreach (uint operand in op.Words[3..])
                if (candidates.Contains(operand)) pending.Push(operand);
            live.Retire(op);
        }
    }
}
