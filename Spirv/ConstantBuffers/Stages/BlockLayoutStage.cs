using Ruri.ShaderTools.Spirv.Analysis;

namespace Ruri.ShaderTools.Spirv.ConstantBuffers.Stages;

/// <summary>
/// Turns each matched buffer into a rewrite plan carrying its symbol-derived
/// member layout.
///
/// The fit check is intentionally strict. A stride other than 16 means the
/// SPIR-V buffer was never compiled as a constant buffer at all, and a layout
/// whose members all sit past the flat array would produce out-of-bounds reads
/// in the rewritten module. Either way the buffer is dropped rather than
/// rewritten into something plausible-looking.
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
                // GetConstantBufferByName merges same-named records using the
                // largest size. Conflicting records cannot establish an extent.
                && !context.Symbols.ConstantBufferParameters.Any(cb => cb.Name == block.Symbol.Name && cb.Size != block.Symbol.Size)
                && !context.Blocks.Any(other => other.VariableId == block.VariableId && other.Symbol.Name != block.Symbol.Name)
                && CoversReads(context, block, layout, candidate,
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
        int registers, OperandUseIndex uses, LiveUseCounter live)
    {
        int chains = 0;
        HashSet<(uint Index, int Length)>? matrixIndices = null;
        HashSet<(uint Index, int Length)>? vectorIndices = null;
        foreach (var instruction in uses.UsersOf(block.VariableId))
        {
            if (instruction.OpCode is not (SpvOpCode.OpAccessChain or SpvOpCode.OpInBoundsAccessChain)
                || instruction.WordCount < 6 || instruction[3] != block.VariableId) continue;
            chains++;
            if (!FlatAccessChainParser.TryParse(instruction, context.Constants, context.Definitions, out var path))
                return false;

            SlotExpression slot = path.Slot;
            int offset = slot.ConstantRegisterOffset;
            if (offset < 0 || offset >= registers) return false;
            if (slot.IsStatic) continue;
            if (slot.IndexMaximum is uint maximum)
            {
                if (offset + (long)maximum * slot.DynamicIndexStride >= registers) return false;
                continue;
            }

            // An external index may select a matrix and a companion vector
            // (e.g. a per-view transform and scale). Only transfer the matrix
            // array bound to the identical SSA index and exact array length.
            // A synthesized gap or flexible instance array supplies no bound.
            var member = layout.Members.FirstOrDefault(m => m.Metadata != null
                && m.Shape.Kind is MemberShapeKind.Matrix or MemberShapeKind.Vector
                && m.Shape.ArrayLength > 1 && m.Shape.Columns == slot.DynamicIndexStride
                && offset >= m.RegisterOffset && offset - m.RegisterOffset < m.Shape.Columns);
            if (member is null) return false;
            var access = (slot.DynamicIndexId, member.Shape.ArrayLength);
            if (member.Shape.Kind == MemberShapeKind.Matrix)
                (matrixIndices ??= []).Add(access);
            else
                (vectorIndices ??= []).Add(access);
        }
        return chains > 0 && chains == live.ConsumerCount(block.VariableId)
            && (vectorIndices is null || matrixIndices is not null && vectorIndices.IsSubsetOf(matrixIndices));
    }

    private static bool FitsFlatBuffer(FlatBlockView block, BlockLayout layout)
    {
        if (block.ArrayStride != 16)
        {
            return false;
        }

        if (layout.Members.Count == 0)
        {
            return false;
        }

        foreach (BlockMemberLayout member in layout.Members)
        {
            if (member.RegisterOffset < block.ArrayLength)
            {
                return true;
            }
        }

        return false;
    }
}
