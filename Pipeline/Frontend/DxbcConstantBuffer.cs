using System.Runtime.InteropServices;

namespace Ruri.ShaderTools.Pipeline.Frontend;

internal static class DxbcConstantBuffer
{
    // Only classic SM4/5.0 immediate b-slot declarations carry this exact extent.
    // Check the entire stream for duplicates before trusting a dynamic declaration.
    public static int? DynamicRegisterCount(ReadOnlySpan<byte> binary, int binding)
    {
        const uint shdr = 0x52444853, shex = 0x58454853;
        const uint customData = 53, declareBuffer = 89;
        const uint lengthMask = 0x7f000000, dynamicIndexed = 0x800, extendedOperand = 0x80000000;
        if ((uint)binding >= 14) return null;
        ReadOnlySpan<byte> code;
        try
        {
            code = DxbcContainer.FindChunk(binary, [shdr], out uint shader);
            var extended = DxbcContainer.FindChunk(binary, [shex], out uint extendedShader);
            if (shader != 0 && extendedShader != 0) return null;
            if (shader == 0) code = extended;
        }
        catch (InvalidDataException) { return null; }

        var words = MemoryMarshal.Cast<byte, uint>(code);
        if (code.Length % 4 != 0 || words.Length < 2 || words[1] != words.Length
            || (words[0] & 0xffff) is not (0x40 or 0x41 or 0x50) || words[0] >> 16 > 5) return null;

        int? count = null;
        for (int i = 2; i < words.Length;)
        {
            uint token = words[i], opcode = token & 0x7ff;
            uint length = opcode == customData && i + 1 < words.Length
                ? words[i + 1] : (token >> 24) & 0x7f;
            if (length < (opcode == customData ? 2u : 1u) || length > words.Length - i) return null;
            if (opcode == declareBuffer)
            {
                // cbN[M] has two immediate indices and an identity swizzle.
                // Only the operand may be extended. Reserve both indices while
                // following its continuation bits within this instruction.
                if (length < 4 || (token & ~(lengthMask | dynamicIndexed)) != declareBuffer) return null;
                var declaration = words.Slice(i, (int)length);
                uint operand = declaration[1];
                if ((operand & ~extendedOperand) != 0x00208e46) return null;
                int cursor = 2;
                while ((operand & extendedOperand) != 0)
                {
                    if (cursor >= declaration.Length - 2) return null;
                    operand = declaration[cursor++];
                }
                if (cursor != declaration.Length - 2) return null;
                uint slot = declaration[cursor], registers = declaration[cursor + 1];
                if (slot >= 14 || registers is 0 or > 4096) return null;
                if (slot == binding)
                {
                    if (count.HasValue || (token & dynamicIndexed) == 0) return null;
                    count = (int)registers;
                }
            }
            i += (int)length;
        }
        return count;
    }
}
