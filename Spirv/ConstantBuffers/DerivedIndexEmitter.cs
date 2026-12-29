using Ruri.ShaderTools.Spirv;

namespace Ruri.ShaderTools.Spirv.ConstantBuffers;

/// <summary>
/// Builds the element index immediately before the chain in canonical uint32 arithmetic.
/// A recovered bitfield masks the input. An address conversion truncates the result.
/// </summary>
internal static class DerivedIndexEmitter
{
    /// <returns>How many instructions were inserted at <paramref name="position"/>.</returns>
    public static int Emit(StructuringContext context, List<SpirvInstruction> instructions, int position, AccessTranslation translation)
    {
        if (translation.Derived is not { } derived)
        {
            return 0;
        }

        SpirvInstruction definition = context.Definitions.DefinitionOf(derived.DynamicIndexId)
            ?? throw new InvalidOperationException($"derived index over %{derived.DynamicIndexId}, which no instruction defines");
        uint typeId = definition[1];
        uint value = derived.DynamicIndexId;
        int inserted = 0;

        // Index constants are declared as uint32. Canonicalise signed terms and
        // duplicate integer declarations before applying any derived operation,
        // otherwise SPIR-V sees mixed operand types in OpIAdd/OpIMul/OpBitwiseAnd.
        uint uintType = context.Types.UIntTypeId;
        if (uintType == 0)
            throw new InvalidOperationException("derived index emission requires a uint32 type");
        if (typeId != uintType)
        {
            if (!SlotExpressionDecomposer.IsInt32(context.Definitions, typeId))
                throw new InvalidOperationException($"derived index over %{derived.DynamicIndexId} is not a 32-bit integer");
            uint casted = context.Module.AllocateId();
            instructions.Insert(position + inserted, context.Module.CreateInstruction(SpvOpCode.OpBitcast,
            [
                SpvOpCode.MakeInstructionWord(SpvOpCode.OpBitcast, 4), uintType, casted, value,
            ]));
            inserted++;
            value = casted;
            typeId = uintType;
        }

        if (derived.MaskConstantId != 0 && !derived.MaskResult) Apply(SpvOpCode.OpBitwiseAnd, derived.MaskConstantId);
        if (derived.Multiplier != 1) Apply(SpvOpCode.OpIMul, derived.MultiplierConstantId);
        if (derived.Addend != 0) Apply(SpvOpCode.OpIAdd, derived.AddendConstantId);
        if (derived.MaskResult) Apply(SpvOpCode.OpBitwiseAnd, derived.MaskConstantId);

        translation.Indices[derived.Position] = value;
        return inserted;

        void Apply(ushort opcode, uint constant)
        {
            uint result = context.Module.AllocateId();
            instructions.Insert(position + inserted, context.Module.CreateInstruction(opcode,
            [
                SpvOpCode.MakeInstructionWord(opcode, 5), typeId, result, value, constant,
            ]));
            inserted++;
            value = result;
        }
    }
}
