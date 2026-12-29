using System.Runtime.InteropServices;
using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.SymbolInjection;

namespace Ruri.ShaderTools.Pipeline.Naming;

// Unity 2022.3 HLSLSupport.cginc aliases selected output names with macros.
// DXC also warns when an ordinary interface identifier looks like a system
// semantic. Patch OpName so declarations and all their uses stay consistent.
internal static class LegacyDx11UnityIdentifierNaming
{
    private static readonly HashSet<string> Reserved = new(StringComparer.Ordinal)
    {
        "SV_Target", "SV_Target0", "SV_Target1", "SV_Target2", "SV_Target3",
        "SV_Target4", "SV_Target5", "SV_Target6", "SV_Target7", "SV_Depth",
        "SV_POSITION", "COLOR", "COLOR0", "COLOR1", "COLOR2", "COLOR3",
        "COLOR4", "COLOR5", "COLOR6", "COLOR7",
    };

    public static byte[] Apply(byte[] bytes) => Rename(bytes, semanticNames: false);

    public static byte[] ApplyForEmission(byte[] bytes) => Rename(bytes, semanticNames: true);

    private static byte[] Rename(byte[] bytes, bool semanticNames)
    {
        // Parse otherwise accepts a malformed trailing instruction. Fail closed.
        var words = MemoryMarshal.Cast<byte, uint>(bytes.AsSpan());
        if (words.Length < SpirvModule.HeaderWordCount || bytes.Length % sizeof(uint) != 0)
            throw new ArgumentException("Unity identifier naming: malformed SPIR-V length.");
        var reader = new SpirvModule.InstructionReader(words);
        if (!reader.ReadToEnd())
            throw new ArgumentException("Unity identifier naming: malformed SPIR-V instruction.");
        SpirvModule module = SpirvModule.Parse(bytes);
        var variables = new HashSet<uint>();
        var locations = new HashSet<uint>();
        var builtIns = new HashSet<uint>();
        var allNames = new HashSet<string>(StringComparer.Ordinal);
        var names = new Dictionary<uint, List<string>>();
        foreach (SpirvInstruction i in module.Instructions)
        {
            if (i.OpCode == SpvOpCode.OpVariable && i.WordCount >= 4
                && (i[3] == StorageClass.Output || semanticNames && i[3] == StorageClass.Input))
                variables.Add(i[2]);
            if (semanticNames && i.OpCode == SpvOpCode.OpDecorate && i.WordCount == 4)
            {
                if (i[2] == Decoration.Location) locations.Add(i[1]);
                if (i[2] == Decoration.BuiltIn) builtIns.Add(i[1]);
            }
            if (i.OpCode is not (SpvOpCode.OpName or SpvOpCode.OpMemberName)) continue;
            int slot = i.OpCode == SpvOpCode.OpName ? 2 : 3;
            if (i.WordCount <= slot) throw new ArgumentException("Unity identifier naming: malformed debug name.");
            string name = SpirvLiteral.ReadString(i.Words, slot);
            allNames.Add(name);
            if (i.OpCode != SpvOpCode.OpName) continue;
            if (!names.TryGetValue(i[1], out var list)) names.Add(i[1], list = new());
            list.Add(name);
        }
        if (semanticNames)
        {
            variables.IntersectWith(locations);
            variables.ExceptWith(builtIns);
        }
        bool NeedsRename(string name) => semanticNames
            ? name.StartsWith("SV_", StringComparison.OrdinalIgnoreCase)
            : Reserved.Contains(name);
        var patches = new List<NamePatch>();
        foreach (uint id in variables.Order())
        {
            if (!names.TryGetValue(id, out var values) || !values.Any(NeedsRename)) continue;
            if (values.Count != 1)
                throw new InvalidOperationException("Unity identifier naming: ambiguous interface name.");
            string replacement = "vrcr_io_" + id + "_" + values[0];
            if (!allNames.Add(replacement))
                throw new InvalidOperationException("Unity identifier naming: generated name collision.");
            patches.Add(new NamePatch(id, replacement));
        }
        return DebugNameInjector.Inject(bytes, patches, Array.Empty<MemberNamePatch>());
    }
}
