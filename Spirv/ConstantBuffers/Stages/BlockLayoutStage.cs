using Ruri.ShaderTools.Spirv.Analysis;

namespace Ruri.ShaderTools.Spirv.ConstantBuffers.Stages;

/// <summary>
/// Turns each matched buffer into a rewrite plan carrying its symbol-derived
/// member layout.
///
/// Keep all declared members, including those unused by this permutation.
/// Only the synthetic tail can shrink, after checking the serialized span
/// against every read.
/// </summary>
internal static class BlockLayoutStage
{
    public static void Run(StructuringContext context)
    {
        OperandUseIndex? uses = null;
        LiveUseCounter? live = null;
        GuardedIndexBounds? bounds = null;
        foreach (FlatBlockView block in context.Blocks)
        {
            BlockLayout? layout = BlockLayoutBuilder.Build(block);
            if (layout is null)
            {
                context.Note(block, "layout build failed");
                continue;
            }

            // Dynamic indexing can cause dxil-spirv to declare the entire
            // 4096-register address space. A declaration alone does not prove
            // that all those registers are part of the original buffer.
            int registers = block.ArrayLength;
            if (layout.SerializedRegisterCount is int candidate
                // Merging sets IsPartialCB if ANY record is partial. An agreeing
                // complete record can still establish the serialized extent.
                && context.Symbols.ConstantBufferParameters.Any(cb => cb.Name == block.Symbol.Name && !cb.IsPartialCB)
                && !context.Symbols.ConstantBufferParameters.Any(cb => cb.Name == block.Symbol.Name && cb.Size != block.Symbol.Size)
                && !context.Blocks.Any(other => other.VariableId == block.VariableId && other.Symbol.Name != block.Symbol.Name)
                && CoversReads(context, block, layout, candidate, ref bounds,
                    uses ??= OperandUseIndex.Build(context.Module), live ??= LiveUseCounter.Build(context.Module)))
            {
                registers = candidate;
                context.Note(block, $"using serialized size {registers * 16} bytes ({registers} registers)");
            }
            else if (layout.Members.Count == 0)
            {
                // Size was our only evidence. Keep the original flat block.
                continue;
            }

            LayoutGapFiller.FillTail(layout, registers);
            if (!FitsFlatBuffer(block, layout))
            {
                context.Note(block, $"layout does not fit flat buffer: stride={block.ArrayStride}, arrayLength={block.ArrayLength}, requiredRegisters={layout.RequiredRegisterCount}");
                continue;
            }

            context.Plans.Add(new BlockRewritePlan { Block = block, Layout = layout });
        }
    }

    private static bool CoversReads(StructuringContext context, FlatBlockView block, BlockLayout layout,
        int registers, ref GuardedIndexBounds? bounds, OperandUseIndex uses, LiveUseCounter live)
    {
        int chains = 0;
        // Resolve against the proposed tail as well. Static and bounded reads
        // can legitimately land in it. Keep the original layout for fallback.
        var candidate = new BlockLayout
        {
            Members = [.. layout.Members],
            RequiredRegisterCount = layout.RequiredRegisterCount,
        };
        LayoutGapFiller.FillTail(candidate, registers);
        foreach (var instruction in uses.UsersOf(block.VariableId))
        {
            if (instruction.OpCode is not (SpvOpCode.OpAccessChain or SpvOpCode.OpInBoundsAccessChain)
                || instruction.WordCount < 6 || instruction[3] != block.VariableId) continue;
            chains++;
            if (!FlatAccessChainParser.TryParse(instruction, context.Constants, context.Definitions, out var path)) return false;
            var slot = path.Slot;
            if (!slot.IsStatic && !slot.IndexMaximum.HasValue
                && context.Definitions.DefinitionOf(slot.DynamicIndexId)?.OpCode is SpvOpCode.OpPhi or SpvOpCode.OpSelect
                && (bounds ??= new GuardedIndexBounds(context)).Maximum(instruction[2], slot.DynamicIndexId) is uint maximum)
                path.Slot = slot with { IndexMaximum = maximum };
            if (AccessTranslator.Resolve(candidate, path, validateExtent: true) is null) return false;
        }
        return chains > 0 && chains == live.ConsumerCount(block.VariableId);
    }

    private static bool FitsFlatBuffer(FlatBlockView block, BlockLayout layout)
    {
        long flatBytes = block.ArrayLength * 16L;
        return block.ArrayStride == 16 && layout.Members.Count > 0
            && layout.Members.All(member => member.IsSynthesized
                || (member.ByteOffset >= 0 && member.ByteOffset < flatBytes
                    && (long)member.ByteOffset + member.SpanBytes <= BlockLayoutBuilder.MaxCBufferBytes));
    }
}
