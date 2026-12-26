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
        ResultIdTable definitions = ResultIdTable.Build(context.Module);

        foreach (KeyValuePair<uint, SpirvInstruction> entry in context.ProcessedBitcasts)
        {
            if (entry.Value.OpCode == SpvOpCode.OpBitcast && !live.HasLiveConsumer(entry.Key))
            {
                live.Retire(entry.Value);
            }
        }

        foreach (TrackedLoad load in context.TrackedLoads.Values)
        {
            SpirvInstruction instruction = load.Instruction;
            if (instruction.OpCode == SpvOpCode.OpLoad && instruction.WordCount >= 4 && !live.HasLiveConsumer(load.ResultId))
            {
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
                live.Retire(chain);
            }
        }

        PruneReplacedBitFields(context, definitions, live);
    }

    // A single insert often feeds four register offsets. Leaving the dead
    // arithmetic in the module makes SPIRV-Cross emit a call and all four
    // spvBitfieldInsert overloads. Stop at a shared use or the insert itself.
    private static void PruneReplacedBitFields(StructuringContext context, ResultIdTable definitions, LiveUseCounter live)
    {
        var pending = new Stack<uint>();
        foreach (var chain in context.RetargetedChains.Values)
        {
            var path = chain.OriginalAccessPath;
            if (path.Slot.IndexMask.HasValue) pending.Push(path.RegisterId);
        }
        if (pending.Count == 0) return;

        var annotated = new HashSet<uint>();
        foreach (var instruction in context.Module.Instructions)
        {
            if (instruction.OpCode is SpvOpCode.OpName or SpvOpCode.OpDecorate)
                annotated.Add(instruction[1]);
            if (instruction.OpCode == SpvOpCode.OpGroupDecorate)
                foreach (uint id in instruction.Words[2..]) annotated.Add(id);
        }
        while (pending.TryPop(out uint id))
        {
            if (live.HasLiveConsumer(id) || annotated.Contains(id) || !definitions.TryGetDefinition(id, out var op))
                continue;
            if (op.OpCode is SpvOpCode.OpIAdd or SpvOpCode.OpISub or SpvOpCode.OpBitwiseOr
                or SpvOpCode.OpIMul or SpvOpCode.OpShiftLeftLogical or SpvOpCode.OpShiftRightLogical
                or SpvOpCode.OpShiftRightArithmetic)
            {
                pending.Push(op[3]);
                pending.Push(op[4]);
            }
            else if (op.OpCode != SpvOpCode.OpBitFieldInsert) continue;
            live.Retire(op);
        }
    }
}
