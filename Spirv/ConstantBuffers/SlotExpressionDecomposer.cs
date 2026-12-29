using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.Analysis;

namespace Ruri.ShaderTools.Spirv.ConstantBuffers;

/// <summary>
/// Recognises a register-index expression as
/// <c>dynamicIndex * stride + constantOffset</c>.
///
/// Compilers spell strided array indexing several ways —
/// <c>(i &lt;&lt; 4) | 3</c>, <c>(i * 256) + 5</c>, nested combinations — and all
/// of them mean the same thing. Matching on the SHAPE rather than the spelling
/// is what makes dynamically indexed constant-buffer arrays rewritable.
///
/// <c>OpBitwiseOr</c> is treated as addition only for bit-disjoint operands,
/// e.g. <c>(i &lt;&lt; k) | c</c>
/// with <c>c &lt; 2^k</c>. Without that equivalence, instancing access patterns
/// simply do not parse.
///
/// FAILURE POLICY — the important part. An unrecognised expression falls through
/// to "the whole thing is an opaque dynamic index, stride 1", NOT to failure.
/// Returning false here would reject the entire constant buffer over one unusual
/// index; falling through means that single access finds no matching member and
/// takes the component-read path, while every other access in the buffer still
/// gets its names. The two halves of that used to disagree — dynamic+dynamic
/// hard-failed while an unknown opcode fell through — which meant a common
/// <c>m0[base + offset]</c> pattern sank buffers it had no business sinking.
///
/// No <c>checked</c> arithmetic anywhere: every cast, shift and sum that could
/// overflow is explicitly bounded and falls through on overflow. The previous
/// implementation relied on catching <c>OverflowException</c>, which raised a
/// first-chance exception on every shader containing a literal above
/// <c>int.MaxValue</c> — and <c>0xFFFFFFFF</c> is everywhere.
/// </summary>
internal static class SlotExpressionDecomposer
{
    private readonly record struct Term(uint Id, uint? Maximum = null, uint? Mask = null, bool IsOpaque = false);

    public static bool TryParse(uint operandId, ConstantValueMap constants, ResultIdTable definitions, out SlotExpression expression)
    {
        expression = null!;

        if (constants.TryGetValue(operandId, out uint constantValue))
        {
            // A known invalid register must never turn into an unbounded
            // dynamic index into the first member.
            if (constantValue > int.MaxValue) return false;
            expression = new SlotExpression { ConstantRegisterOffset = (int)constantValue };
            return true;
        }

        if (!TryDecompose(definitions, constants, operandId, out Term term, out int stride, out int offset))
        {
            return false;
        }

        expression = new SlotExpression
        {
            DynamicIndexId = term.Id,
            IndexMask = term.Mask,
            IndexMaximum = term.Maximum,
            IsOpaque = term.IsOpaque,
            DynamicIndexStride = stride,
            ConstantRegisterOffset = offset,
        };
        return true;
    }

    // Only the terminal conversion of a flat access can carry a modulus into
    // layout resolution. General arithmetic must still pass CanShiftRight.
    public static bool TryParseRegister(uint registerId, uint componentId, ConstantValueMap constants,
        ResultIdTable definitions, out SlotExpression expression, out int? splitLane)
    {
        splitLane = null;
        if (!TryParse(registerId, constants, definitions, out expression)) return false;
        if (!expression.IsOpaque || !TryAddressShift(registerId, out uint source, out int bits)) return true;

        // DXBC sometimes converts bytes to scalar indices before the vectorizer
        // splits the scalar into (j >> 2, j & 3). Combine consecutive shifts only.
        uint scalar = source;
        bool scalarSplit = bits == 2;
        if (scalarSplit && TryAddressShift(source, out uint bytes, out int inner) && inner == 2)
        {
            source = bytes;
            bits += inner;
        }

        // ((stride*x + offset) mod 2^32) >> k is affine modulo 2^(32-k)
        // if 2^k divides stride. Never retry a failed bound or sign proof.
        if (!TryDecompose(definitions, constants, source, out Term term, out int stride, out int offset)
            || term.Id == 0 || term.IsOpaque || term.Maximum.HasValue || term.Mask.HasValue
            || offset < 0 || stride <= 0 || stride % (1 << bits) != 0) return true;

        expression = new SlotExpression
        {
            DynamicIndexId = term.Id,
            DynamicIndexStride = stride >> bits,
            ConstantRegisterOffset = offset >> bits,
            RegisterModulus = 1u << (32 - bits),
        };

        // The low two bits of this exact scalar SSA value come entirely from
        // the offset, even if the byte address wrapped. Either AND order works.
        if (scalarSplit && componentId != 0
            && definitions.DefinitionOf(componentId) is { OpCode: SpvOpCode.OpBitwiseAnd, WordCount: 5 } lane
            && IsInt32(definitions, lane[1])
            && TryMaskOperands(lane, constants, out uint masked, out uint mask) && masked == scalar && mask == 3)
            splitLane = (offset >> (bits - 2)) & 3;
        return true;

        bool TryAddressShift(uint id, out uint input, out int amount)
        {
            input = 0;
            amount = 0;
            if (definitions.DefinitionOf(id) is not { OpCode: SpvOpCode.OpShiftRightLogical, WordCount: 5 } shift
                || !IsInt32(definitions, shift[1])
                || definitions.DefinitionOf(shift[3]) is not { WordCount: >= 3 } operand || !IsInt32(definitions, operand[1])
                || definitions.DefinitionOf(shift[4]) is not { OpCode: SpvOpCode.OpConstant, WordCount: 4 } literal
                || !IsInt32(definitions, literal[1]) || literal[3] is not (2 or 4)) return false;
            input = shift[3];
            amount = (int)literal[3];
            return true;
        }
    }

    private static bool TryDecompose(
        ResultIdTable definitions,
        ConstantValueMap constants,
        uint valueId,
        out Term term,
        out int dynamicStride,
        out int constantOffset)
    {
        term = default;
        dynamicStride = 0;
        constantOffset = 0;

        if (constants.TryGetValue(valueId, out uint literal) && literal <= int.MaxValue)
        {
            constantOffset = (int)literal;
            return true;
        }

        SpirvInstruction? definition = definitions.DefinitionOf(valueId);
        if (definition is null)
        {
            return false;
        }

        ushort opCode = definition.OpCode;

        // Signedness casts preserve the entire affine term, including its SSA id.
        // For raw float loads the integer cast itself is the index.
        if (opCode == SpvOpCode.OpBitcast && definition.WordCount >= 3
            && IsInt32(definitions, definition[1]) && definition.WordCount >= 4
            && definitions.TryGetDefinition(definition[3], out var operand) && operand.WordCount >= 3)
        {
            if (IsInt32(definitions, operand[1])
                && TryDecompose(definitions, constants, definition[3], out Term castTerm, out dynamicStride, out constantOffset))
            {
                term = castTerm;
                return true;
            }
            if (operand.OpCode == SpvOpCode.OpLoad && operand.WordCount >= 4
                && definitions.TryGetDefinition(operand[1], out var sourceType)
                && sourceType.OpCode == SpvOpCode.OpTypeFloat && sourceType.WordCount == 3 && sourceType[2] == 32)
            {
                term = new Term(valueId);
                dynamicStride = 1;
                constantOffset = 0;
                return true;
            }
        }

        // BFI(base, value, shift, width) replaces the field, including any
        // nonzero bits of base inside it. Never index by the unmasked value.
        if (opCode == SpvOpCode.OpBitFieldInsert && definition.WordCount == 7
            && IsUInt32(definitions, definition[1])
            && constants.TryGetValue(definition[3], out uint baseValue) && baseValue <= int.MaxValue
            && constants.TryGetValue(definition[5], out uint bit) && bit <= 30
            && constants.TryGetValue(definition[6], out uint width) && width > 0 && width <= 31 - bit)
        {
            uint field = (1u << (int)width) - 1;
            term = new Term(definition[4], field, field);
            dynamicStride = 1 << (int)bit;
            constantOffset = (int)(baseValue & ~(field << (int)bit));
            return true;
        }

        if ((opCode == SpvOpCode.OpIAdd || opCode == SpvOpCode.OpISub || opCode == SpvOpCode.OpBitwiseOr)
            && definition.WordCount >= 5)
        {
            uint left = definition[3];
            uint right = definition[4];

            if (constants.TryGetValue(right, out uint rightConst)
                && rightConst <= int.MaxValue
                && TryDecompose(definitions, constants, left, out term, out dynamicStride, out constantOffset)
                && (opCode != SpvOpCode.OpBitwiseOr || Disjoint(term, dynamicStride, constantOffset, rightConst)))
            {
                long combined = opCode == SpvOpCode.OpISub
                    ? (long)constantOffset - (int)rightConst
                    : (long)constantOffset + (int)rightConst;
                if (combined >= int.MinValue && combined <= int.MaxValue)
                {
                    constantOffset = (int)combined;
                    return true;
                }
            }

            if ((opCode == SpvOpCode.OpIAdd || opCode == SpvOpCode.OpBitwiseOr)
                && constants.TryGetValue(left, out uint leftConst)
                && leftConst <= int.MaxValue
                && TryDecompose(definitions, constants, right, out term, out dynamicStride, out constantOffset)
                && (opCode != SpvOpCode.OpBitwiseOr || Disjoint(term, dynamicStride, constantOffset, leftConst)))
            {
                long combined = (long)constantOffset + (int)leftConst;
                if (combined >= int.MinValue && combined <= int.MaxValue)
                {
                    constantOffset = (int)combined;
                    return true;
                }
            }

            // dynamic+dynamic, overflow, or an oversized literal: fall through.
        }

        // Byte addressing: `(i * 16 + base) >> 2` is a float index and `>> 2` of that
        // is the register. Divisibility protects the low bits. The upper bound
        // also has to exclude wraparound (and sign extension for arithmetic shifts).
        if ((opCode == SpvOpCode.OpShiftRightLogical || opCode == SpvOpCode.OpShiftRightArithmetic) && definition.WordCount >= 5
            && IsInt32(definitions, definition[1]) && constants.TryGetValue(definition[4], out uint shift) && shift <= 30
            && TryDecompose(definitions, constants, definition[3], out Term shiftedIndex, out int shiftedStride, out int shiftedOffset)
            && CanShiftRight(shiftedIndex, shiftedStride, shiftedOffset, shift, opCode))
        {
            term = shiftedIndex;
            dynamicStride = shiftedIndex.Id == 0 ? 0 : shiftedStride >> (int)shift;
            constantOffset = shiftedOffset >> (int)shift;
            return true;
        }

        // `float index & 3` is the component within the register. Masking with
        // 2^k - 1 keeps only the low k bits, which a stride that is a multiple of
        // 2^k never touches — the dynamic term vanishes and the result is constant.
        if (opCode == SpvOpCode.OpBitwiseAnd && definition.WordCount >= 5
            && TryMaskOperands(definition, constants, out uint maskedId, out uint mask) && IsLowBitMask(mask)
            && TryDecompose(definitions, constants, maskedId, out Term maskedIndex, out int maskedStride, out int maskedOffset)
            && maskedOffset >= 0
            && (maskedIndex.Id == 0 || (maskedStride > 0 && maskedStride % (int)(mask + 1) == 0)))
        {
            term = default;
            dynamicStride = 0;
            constantOffset = maskedOffset & (int)mask;
            return true;
        }

        // A constant factor scales the whole affine form of the other operand, which may itself be strided:
        // `((i << 4) * 16)` is `i * 256`, not an opaque `(i << 4)` with stride 16 -- read that way, the element
        // index of a struct array never surfaces and the access cannot be placed on a member.
        if ((opCode == SpvOpCode.OpIMul || opCode == SpvOpCode.OpShiftLeftLogical) && definition.WordCount >= 5)
        {
            uint left = definition[3];
            uint right = definition[4];

            if (constants.TryGetValue(right, out uint rightConst)
                && TryScale(definitions, constants, left, ComputeStride(opCode, rightConst), out term, out dynamicStride, out constantOffset))
            {
                return true;
            }

            if (opCode == SpvOpCode.OpIMul
                && constants.TryGetValue(left, out uint leftConst)
                && leftConst <= int.MaxValue
                && TryScale(definitions, constants, right, (int)leftConst, out term, out dynamicStride, out constantOffset))
            {
                return true;
            }

            // dynamic*dynamic or an oversized stride: fall through.
        }

        if (opCode == SpvOpCode.OpBitwiseAnd && definition.WordCount == 5
            && TryMaskOperands(definition, constants, out uint value, out uint bound))
        {
            // FXC also spells a strided field as (x << k) & M. Move an aligned
            // mask onto x so the index bound and the register stride stay distinct.
            uint maskId = definition[3] == value ? definition[4] : definition[3];
            if (bound is > 0 and <= int.MaxValue && IsUInt32(definitions, definition[1])
                && definitions.DefinitionOf(maskId) is { WordCount: 4 } literalMask && literalMask[1] == definition[1]
                && definitions.DefinitionOf(value) is { OpCode: SpvOpCode.OpShiftLeftLogical, WordCount: 5 } leftShift
                && leftShift[1] == definition[1]
                && definitions.DefinitionOf(leftShift[3]) is { WordCount: >= 3 } source && source[1] == definition[1]
                && definitions.DefinitionOf(leftShift[4]) is { WordCount: 4 } amount && IsInt32(definitions, amount[1])
                && constants.TryGetValue(leftShift[4], out uint bits) && bits is > 0 and <= 30
                && (bound & ((1u << (int)bits) - 1)) == 0)
            {
                uint indexMask = bound >> (int)bits;
                term = new Term(leftShift[3], indexMask, indexMask);
                dynamicStride = 1 << (int)bits;
                return true;
            }
            term = new Term(valueId, bound);
        }
        else
        {
            term = new Term(valueId, IsOpaque: opCode is not (SpvOpCode.OpLoad or SpvOpCode.OpPhi) || definition.WordCount < 4
                || !IsInt32(definitions, definition[1]));
        }
        dynamicStride = 1;
        constantOffset = 0;
        return true;
    }

    internal static bool IsUInt32(ResultIdTable definitions, uint typeId)
        => definitions.DefinitionOf(typeId) is { OpCode: SpvOpCode.OpTypeInt, WordCount: 4 } type
            && type[2] == 32 && type[3] == 0;

    internal static bool IsInt32(ResultIdTable definitions, uint typeId)
        => definitions.TryGetDefinition(typeId, out var type) && type.OpCode == SpvOpCode.OpTypeInt
            && type.WordCount == 4 && type[2] == 32 && type[3] <= 1;

    private static bool CanShiftRight(Term term, int stride, int offset, uint shift, ushort opCode)
    {
        if (offset < 0) return false;
        if (term.Id == 0 || shift == 0) return true;
        if (stride <= 0 || stride % (1 << (int)shift) != 0 || term.Maximum is not uint maximum)
            return false;
        long limit = opCode == SpvOpCode.OpShiftRightArithmetic ? int.MaxValue : uint.MaxValue;
        return (long)maximum * stride + offset <= limit;
    }

    private static bool Disjoint(Term term, int stride, int offset, uint literal)
    {
        if (offset < 0 || (offset & literal) != 0) return false;
        if (term.Id == 0) return true;
        // Bits below the stride's lowest set bit come only from the offset.
        // A bounded index can also leave high bits free, e.g. (eye << 2) | 24.
        long lowBits = (stride & -stride) - 1L;
        long maximum = term.Maximum is uint limit ? (long)limit * stride + offset : uint.MaxValue;
        long higherBits = literal & ~lowBits;
        return higherBits == 0 || (higherBits & -higherBits) > maximum;
    }

    private static bool TryScale(
        ResultIdTable definitions,
        ConstantValueMap constants,
        uint valueId,
        int factor,
        out Term term,
        out int dynamicStride,
        out int constantOffset)
    {
        term = default;
        dynamicStride = 0;
        constantOffset = 0;
        if (factor <= 0 || !TryDecompose(definitions, constants, valueId, out Term index, out int stride, out int offset))
        {
            return false;
        }

        long scaledStride = (long)stride * factor;
        long scaledOffset = (long)offset * factor;
        if (scaledStride > int.MaxValue || scaledOffset < int.MinValue || scaledOffset > int.MaxValue)
        {
            return false;
        }

        term = index;
        dynamicStride = (int)scaledStride;
        constantOffset = (int)scaledOffset;
        return true;
    }

    /// <summary>Any constant AND mask bounds the result. Only a contiguous low mask permits modulo folding.</summary>
    private static bool TryMaskOperands(SpirvInstruction definition, ConstantValueMap constants, out uint maskedId, out uint mask)
    {
        maskedId = 0;
        mask = 0;
        if (constants.TryGetValue(definition[4], out uint right))
        {
            maskedId = definition[3];
            mask = right;
            return true;
        }

        if (constants.TryGetValue(definition[3], out uint left))
        {
            maskedId = definition[4];
            mask = left;
            return true;
        }

        return false;
    }

    private static bool IsLowBitMask(uint value) => value < int.MaxValue && (value & (value + 1)) == 0;

    // Returns 0 for "not representable" — a valid sentinel because no real
    // constant-buffer element has zero stride.
    private static int ComputeStride(ushort opCode, uint constantValue)
    {
        if (opCode == SpvOpCode.OpShiftLeftLogical)
        {
            // 1 << 31 sets the sign bit and stride is consumed as a positive
            // register count, so cap at 30 — a billion-register stride already
            // exceeds anything real.
            return constantValue > 30 ? 0 : 1 << (int)constantValue;
        }

        return constantValue > int.MaxValue ? 0 : (int)constantValue;
    }
}
