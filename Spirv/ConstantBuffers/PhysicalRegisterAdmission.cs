using Ruri.ShaderTools.Spirv.Analysis;
using static Ruri.ShaderTools.Spirv.SpvOpCode;

namespace Ruri.ShaderTools.Spirv.ConstantBuffers;

/// <summary>
/// A mixed scalar/vector instance buffer can still be read by physical register
/// when the affine proof fails. Require an exact partition of the original
/// storage and account for every use before changing any pointers.
/// </summary>
internal static class PhysicalRegisterAdmission
{
    public static bool CanDispatch(StructuringContext context, BlockRewritePlan plan,
        OperandUseIndex uses, LiveUseCounter live, ResultIdTable definitions)
    {
        if (!DenseLayout(plan, out int stride)
            || context.Blocks.Count(b => b.VariableId == plan.Block.VariableId) != 1
            || context.Symbols.ConstantBufferParameters.Count(b => b.Name == plan.Name) != 1)
            return false;

        uint variable = plan.Block.VariableId;
        uint vector = plan.Block.ElementTypeId;
        uint scalar = context.Types.FloatTypeId;
        if (definitions.DefinitionOf(vector) is not { OpCode: OpTypeVector, WordCount: 4 } type
            || type[2] != scalar || type[3] != 4)
            return false;

        int vectors = 0, splits = 0;
        foreach (var chain in uses.UsersOf(variable))
        {
            if (chain.OpCode is not (OpAccessChain or OpInBoundsAccessChain)
                || chain.WordCount < 4 || chain[3] != variable) continue;
            if (chain.WordCount is not (6 or 7) || !Literal(chain[4], 0)
                || definitions.DefinitionOf(chain[1]) is not { OpCode: OpTypePointer, WordCount: 4 } pointer
                || pointer[2] != StorageClass.Uniform || pointer[3] != (chain.WordCount == 6 ? vector : scalar)
                || !LegacyDx11ConstantBufferSafety.OnlyPlainLoads(uses, live, chain[2], pointer[3]))
                return false;

            uint address = chain[5];
            int units = 1;
            if (chain.WordCount == 7)
            {
                // ScalarBlockVectorizer splits one uint j into (j >> 2, j & 3).
                // The frontend may already have converted a byte address to j.
                if (!ShiftByTwo(address, out uint j)
                    || definitions.DefinitionOf(chain[6]) is not { OpCode: OpBitwiseAnd, WordCount: 5 } mask
                    || mask[1] != context.Types.UIntTypeId
                    || !(mask[3] == j && Literal(mask[4], 3) || mask[4] == j && Literal(mask[3], 3)))
                    return false;
                units = ShiftByTwo(j, out uint bytes) ? 16 : 4;
                address = units == 16 ? bytes : j;
                splits++;
            }
            else vectors++;

            // Recognise the stride BEFORE any address conversion. This is only
            // a shape check. Neither the affine term nor a bound derived from it
            // will be used as an index. Never retry a failed masked proof.
            if (definitions.DefinitionOf(address) is not { WordCount: >= 3 } source
                || source[1] != context.Types.UIntTypeId
                || !SlotExpressionDecomposer.TryParse(address, context.Constants, definitions, out var slot)
                || slot.IndexMaximum.HasValue || slot.IndexMask.HasValue
                || slot.DynamicIndexStride != stride * units
                || (uint)slot.ConstantRegisterOffset >= (uint)(stride * units)
                || definitions.DefinitionOf(slot.DynamicIndexId) is not { OpCode: OpIAdd, WordCount: 5 } sum
                || sum[1] != context.Types.UIntTypeId)
                return false;
        }
        return vectors > 0 && splits > 0 && vectors + splits == live.ConsumerCount(variable);

        bool Literal(uint id, uint value)
            => definitions.DefinitionOf(id) is { OpCode: OpConstant, WordCount: 4 } constant
                && constant[1] == context.Types.UIntTypeId && constant[3] == value;

        bool ShiftByTwo(uint id, out uint input)
        {
            input = 0;
            if (definitions.DefinitionOf(id) is not { OpCode: OpShiftRightLogical, WordCount: 5 } shift
                || shift[1] != context.Types.UIntTypeId || !Literal(shift[4], 2)
                || definitions.DefinitionOf(shift[3]) is not { WordCount: >= 3 } operand
                || operand[1] != context.Types.UIntTypeId) return false;
            input = shift[3];
            return true;
        }
    }

    private static bool DenseLayout(BlockRewritePlan plan, out int stride)
    {
        stride = 0;
        var block = plan.Block;
        if (block.Symbol.IsPartialCB || block.Symbol.StructParameters is not [var declaration]
            || plan.Layout.Members.Count is < 1 or > 2)
            return false;

        BlockMemberLayout body = plan.Layout.Members[0];
        if (body.ByteOffset != 0
            || plan.Layout.Members[0].Shape.Kind != MemberShapeKind.Struct
            || body.Shape.StructMembers is not { } children || body.Shape.ArrayLength < 2
            || declaration.StructSize != body.Shape.StructByteSize
            || declaration.VectorMembers.Length + declaration.MatrixMembers.Length != children.Count
            || plan.Layout.SerializedRegisterCount != body.RegisterCount
            || plan.Layout.RequiredRegisterCount != block.ArrayLength
            || plan.Layout.Members.Count == 1 && body.RegisterCount != block.ArrayLength
            || plan.Layout.Members.Count == 2 && !ValidTail(plan.Layout.Members[1], body.RegisterCount, block.ArrayLength))
            return false;

        foreach (var child in children)
        {
            if (child.IsSynthesized || child.ByteOffset != stride * 16
                || child.Shape is not { ScalarKind: ScalarKind.Float, ArrayLength: 1, Rows: 4 }
                || child.Shape is not ({ Kind: MemberShapeKind.Vector, Columns: 1 }
                    or { Kind: MemberShapeKind.Matrix, Columns: 4 })) return false;
            stride += child.Shape.Columns;
        }
        return stride * 16 == declaration.StructSize;

        static bool ValidTail(BlockMemberLayout tail, int bodyRegisters, int bufferRegisters)
            => tail.IsSynthesized && tail.Shape is { Kind: MemberShapeKind.Vector, Rows: 4, Columns: 1 }
                && tail.RegisterOffset == bodyRegisters
                && tail.Shape.ArrayLength >= 1
                && tail.RegisterOffset + tail.Shape.ArrayLength == bufferRegisters;
    }
}
