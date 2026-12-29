using Ruri.ShaderTools.Pipeline;
using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.Analysis;

namespace Ruri.ShaderTools.Spirv.ConstantBuffers.Stages;

/// <summary>
/// Gate: can EVERY access chain into this buffer be rewritten?
///
/// All-or-nothing by design. A partial rewrite leaves the variable's pointer
/// type describing the new block while some access chain still indexes the old
/// flat array — an invalid module that fails much later, deep inside source
/// emission, with an error that points nowhere near the real cause.
///
/// A chain must resolve directly, through every downstream component
/// extract, or through plain vector loads of an entire matrix column.
///
/// Failure lines carry the raw instruction words on purpose: that is enough to
/// disassemble the dumped module and see exactly which access pattern needs
/// support, without having to reproduce the shader.
/// </summary>
internal static class AccessAdmissionStage
{
    public static StageVerdict Run(StructuringContext context)
    {
        // One index for the whole stage. Admission only reads — it never mutates —
        // so a single snapshot serves every plan.
        OperandUseIndex uses = OperandUseIndex.Build(context.Module);
        LiveUseCounter live = LiveUseCounter.Build(context.Module);
        ResultIdTable definitions = ResultIdTable.Build(context.Module);

        var survived = new List<BlockRewritePlan>(context.Plans.Count);
        foreach (BlockRewritePlan plan in context.Plans)
        {
            if (!AllChainsRewritable(context, uses, live, definitions, plan, out string? failure))
            {
                if (!PhysicalRegisterAdmission.CanDispatch(context, plan, uses, live, definitions))
                {
                    context.Note(plan, $"rewrite validation failed: {failure}");
                    continue;
                }

                plan.ComponentReads.Clear();
                plan.RegisterReaderId = context.Module.AllocateId();
                if (plan.Block.Symbol.StructParameters.Length == 0)
                {
                    PhysicalRegisterAdmission.ApplyDeclaredExtent(context, plan);
                    context.Note(plan, "using physical register dispatch for composite vector reads");
                }
                else context.Note(plan, "using physical register dispatch for mixed instance reads");
            }

            survived.Add(plan);
        }

        context.Plans = survived;

        // Silent halt — every dropped plan already logged its own reason.
        return context.Plans.Count == 0 ? StageVerdict.Halt : StageVerdict.Continue;
    }

    private static bool AllChainsRewritable(
        StructuringContext context,
        OperandUseIndex uses,
        LiveUseCounter live,
        ResultIdTable definitions,
        BlockRewritePlan plan,
        out string? failure)
    {
        failure = null;
        int chainCount = 0;

        foreach (SpirvInstruction instruction in uses.UsersOf(plan.Block.VariableId))
        {
            if ((instruction.OpCode != SpvOpCode.OpAccessChain && instruction.OpCode != SpvOpCode.OpInBoundsAccessChain)
                || instruction.WordCount < 4
                || instruction[3] != plan.Block.VariableId)
            {
                continue;
            }

            chainCount++;

            if (!FlatAccessChainParser.TryParse(instruction, context.Constants, context.Definitions, out FlatAccessPath path))
            {
                failure = $"unsupported access chain parse for resultId={instruction[2]} op={instruction.OpCode} words=[{instruction.FormatWords()}]";
                return false;
            }

            var translation = AccessTranslator.Translate(plan.Layout, path, context.Constants);
            if (translation is { MatrixColumn: null }
                && (LegacyDx11ConstantBufferSafety.PointerElementMatches(definitions, instruction, translation.MemberTypeId)
                    || LegacyDx11ConstantBufferSafety.CanReadScalarDirect(uses, live, definitions, instruction, translation.MemberTypeId)))
            {
                continue;
            }

            if (LegacyDx11ConstantBufferSafety.CanLowerAllReads(context, uses, live, definitions, instruction[2], plan.Layout, path))
            {
                plan.ComponentReads.Add(instruction[2]);
                continue;
            }

            // Whole matrix registers need one scalar read per lane. A
            // pointer escape or memory operands cannot be split safely.
            if (translation is { MatrixColumn: not null }
                && LegacyDx11ConstantBufferSafety.PointerElementMatches(definitions, instruction, translation.MemberTypeId)
                && LegacyDx11ConstantBufferSafety.OnlyPlainLoads(uses, live, instruction[2], translation.MemberTypeId))
            {
                continue;
            }

            failure = $"unsupported access translation for resultId={instruction[2]} " +
                      $"slotConst={path.Slot.ConstantRegisterOffset} slotDynamic={path.Slot.DynamicIndexId} " +
                      $"stride={path.Slot.DynamicIndexStride} extra=[{string.Join(",", path.ExtraIndices)}] " +
                      $"op={instruction.OpCode} words=[{instruction.FormatWords()}]";
            return false;
        }

        if (chainCount == 0)
        {
            failure = "no access chains found for variable";
            return false;
        }

        return true;
    }
}
