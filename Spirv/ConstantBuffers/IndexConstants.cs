using Ruri.ShaderTools.Spirv.Analysis;

namespace Ruri.ShaderTools.Spirv.ConstantBuffers;

/// <summary>
/// Declare only the indices that can occur in rewritten chains. Even a large
/// register array needs a single constant for a single static element read.
/// </summary>
internal static class IndexConstants
{
    public static void Declare(StructuringContext context, BlockRewritePlan plan, OperandUseIndex uses)
    {
        // Component lowering can fork any register read into up to four lanes.
        HashSet<uint> values = [0, 1, 2, 3];
        AddMemberIndices(plan.Layout.Members, values);
        foreach (var instruction in uses.UsersOf(plan.Block.VariableId))
        {
            if (instruction.OpCode is not (SpvOpCode.OpAccessChain or SpvOpCode.OpInBoundsAccessChain)
                || instruction.WordCount < 5 || instruction[3] != plan.Block.VariableId
                || !FlatAccessChainParser.TryParse(instruction, context.Constants, context.Definitions, out var path)) continue;

            var location = AccessTranslator.Resolve(plan.Layout, path);
            if (location is null) continue;
            values.UnionWith(location.Indices);
            if (location.MatrixColumn is uint column) values.Add(column);
            if (location.Dynamic is { } element)
            {
                values.Add((uint)element.Multiplier);
                values.Add((uint)element.Addend);
                if (element.Mask is uint mask) values.Add(mask);
            }
        }

        foreach (uint value in values.Order())
            context.Constants.Register(context.Types.InternUIntConstant(value), value);
    }

    private static void AddMemberIndices(List<BlockMemberLayout> members, HashSet<uint> values)
    {
        for (int i = 0; i < members.Count; i++)
        {
            values.Add((uint)i);
            if (members[i].Shape.StructMembers is { } children) AddMemberIndices(children, values);
        }
    }
}
