namespace Ruri.ShaderTools.Spirv;

// Extended opcodes only have meaning within their imported instruction set.
internal sealed class GlslStd450
{
    public const uint Modf = 35;
    public const uint Frexp = 51;
    public const uint InterpolateAtCentroid = 76;
    public const uint InterpolateAtSample = 77;
    public const uint InterpolateAtOffset = 78;

    private readonly HashSet<uint> _imports = [];

    public void Import(ReadOnlySpan<uint> words)
    {
        if (SpirvLiteral.ReadString(words, 2) == "GLSL.std.450")
            _imports.Add(words[1]);
    }

    public uint? Instruction(ReadOnlySpan<uint> words)
        => words.Length >= 5 && _imports.Contains(words[3]) ? words[4] : null;

    public static bool Uses(ReadOnlySpan<byte> spirv, uint instruction)
    {
        var glsl = new GlslStd450();
        var reader = new SpirvModule.InstructionReader(SpirvModule.ReadWords(spirv));
        while (reader.MoveNext())
        {
            if (reader.OpCode == SpvOpCode.OpExtInstImport) glsl.Import(reader.Current);
            if (reader.OpCode == SpvOpCode.OpExtInst && glsl.Instruction(reader.Current) == instruction)
                return true;
        }
        return false;
    }
}
