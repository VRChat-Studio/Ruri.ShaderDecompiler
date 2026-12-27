using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.Analysis;
using Ruri.ShaderTools.Spirv.SymbolInjection;
using Silk.NET.SPIRV;
using Decoration = Ruri.ShaderTools.Spirv.Decoration;
using StorageClass = Ruri.ShaderTools.Spirv.StorageClass;
using static Ruri.ShaderTools.Spirv.SpvOpCode;

namespace Ruri.ShaderTools.Pipeline;

/// <summary>
/// spirv-cross HLSL rejects Geometry shaders carrying <c>BuiltIn InvocationId</c> (8)
/// with <c>Unsupported builtin in HLSL: 8</c>. Temporarily lower that single scalar
/// <c>Input</c> variable to a uniquely named <c>Private</c> variable in the emission
/// SPIR-V buffer, then restore the <c>SV_GSInstanceID</c> entry parameter (and
/// <c>[instance(N)]</c> attribute when not emitted by the backend) on <c>main</c>.
/// </summary>
internal static class HlslGeometryInvocationInput
{
    private const uint ExecutionModeInvocations = 0;
    private const uint DecorationFlat = 14;
    private const uint DecorationNonWritable = 24;

    internal sealed record Plan(string SentinelName, string ParameterName, string HlslType, uint? Invocations);

    public static (byte[] Spirv, Plan? Plan) Lower(byte[] bytes)
    {
        var words = MemoryMarshal.Cast<byte, uint>(bytes.AsSpan());
        if (words.Length < SpirvModule.HeaderWordCount || bytes.Length % sizeof(uint) != 0 || words[0] != SpirvModule.MagicNumber)
            throw new ArgumentException("Malformed SPIR-V header or byte length.");
        var reader = new SpirvModule.InstructionReader(words);
        if (!reader.ReadToEnd())
            throw new ArgumentException("Malformed SPIR-V instruction length.");

        SpirvModule module = SpirvModule.Parse(bytes);
        var entries = module.Instructions.Where(i => i.OpCode == OpEntryPoint).ToList();
        if (!entries.Any(i => i.WordCount >= 4 && (ExecutionModel)i[1] == ExecutionModel.Geometry))
            return (bytes, null);

        foreach (SpirvInstruction inst in module.Instructions)
        {
            if (inst.OpCode == OpMemberDecorate && inst.WordCount >= 5
                && inst[3] == Decoration.BuiltIn && inst[4] == (uint)BuiltIn.InvocationId)
                throw new InvalidOperationException("Unsupported geometry Input struct block carrying BuiltIn InvocationId.");
        }

        var intTypes = new Dictionary<uint, uint>(); // typeId -> signedness (0=uint, 1=int)
        var inputPointerIndex = new Dictionary<uint, (int Index, uint PointeeType)>();
        var inputVariables = new Dictionary<uint, (SpirvInstruction Inst, uint PointerType)>();
        var invocationDecorations = new List<SpirvInstruction>();
        var decorationsByTarget = new Dictionary<uint, List<SpirvInstruction>>();
        var allNames = new HashSet<string>(StringComparer.Ordinal);

        for (int idx = 0; idx < module.Instructions.Count; idx++)
        {
            SpirvInstruction inst = module.Instructions[idx];
            if (inst.OpCode == OpTypeInt && inst.WordCount == 4 && inst[2] == 32 && inst[3] <= 1)
            {
                intTypes[inst[1]] = inst[3];
            }
            else if (inst.OpCode == OpTypePointer && inst.WordCount == 4 && inst[2] == StorageClass.Input)
            {
                inputPointerIndex[inst[1]] = (idx, inst[3]);
            }
            else if (inst.OpCode == OpVariable && inst.WordCount >= 4 && inst[3] == StorageClass.Input)
            {
                inputVariables[inst[2]] = (inst, inst[1]);
            }
            else if (inst.OpCode == OpDecorate && inst.WordCount >= 3)
            {
                uint target = inst[1];
                if (!decorationsByTarget.TryGetValue(target, out var list))
                    decorationsByTarget[target] = list = [];
                list.Add(inst);
                if (inst.WordCount == 4 && inst[2] == Decoration.BuiltIn && inst[3] == (uint)BuiltIn.InvocationId)
                    invocationDecorations.Add(inst);
            }
            else if (inst.OpCode is OpName or OpMemberName)
            {
                int slot = inst.OpCode == OpName ? 2 : 3;
                if (inst.WordCount > slot)
                    allNames.Add(SpirvLiteral.ReadString(inst.Words, slot));
            }
        }

        var inputMatches = invocationDecorations.Where(d => inputVariables.ContainsKey(d[1])).ToList();
        if (inputMatches.Count == 0)
            return (bytes, null);
        if (entries.Count != 1)
            throw new InvalidOperationException("Single-entry geometry module required for BuiltIn InvocationId input lowering.");
        if (inputMatches.Count != 1)
            throw new InvalidOperationException("Multiple geometry Input BuiltIn InvocationId variables are not supported.");

        SpirvInstruction entry = entries[0];
        uint entryId = entry[2];
        uint varId = inputMatches[0][1];
        var (varInst, pointerTypeId) = inputVariables[varId];
        if (varInst.WordCount != 4)
            throw new InvalidOperationException("Geometry Input BuiltIn InvocationId variable must not carry an initializer.");
        if (!inputPointerIndex.TryGetValue(pointerTypeId, out var ptrInfo))
            throw new InvalidOperationException("Geometry Input BuiltIn InvocationId variable does not reference an Input OpTypePointer.");
        if (!intTypes.TryGetValue(ptrInfo.PointeeType, out uint signedness))
            throw new InvalidOperationException("Geometry Input BuiltIn InvocationId variable must have scalar 32-bit integer type.");

        // Reject unexpected decorations on the lowered variable.
        foreach (SpirvInstruction dec in decorationsByTarget[varId])
        {
            uint kind = dec[2];
            if (kind == Decoration.BuiltIn && dec.WordCount == 4 && dec[3] == (uint)BuiltIn.InvocationId) continue;
            if (kind is DecorationFlat or DecorationNonWritable) continue;
            throw new InvalidOperationException($"Unsupported decoration {kind} on geometry Input BuiltIn InvocationId variable.");
        }

        SpirvLiteral.EntryPointName(entry.Words, out int interfaceStart);
        var interfaceIds = entry.Words[interfaceStart..].ToArray();
        if (!interfaceIds.Contains(varId))
            throw new InvalidOperationException("Geometry Input BuiltIn InvocationId variable is missing from OpEntryPoint interface.");

        // Fail closed unless every literal-aware SSA use of varId is a direct OpLoad of its scalar type.
        uint? invocations = null;
        int directLoads = 0;
        foreach (SpirvInstruction inst in module.Instructions)
        {
            if (inst.OpCode == OpExecutionMode && inst.WordCount >= 4 && inst[1] == entryId && inst[2] == ExecutionModeInvocations)
            {
                if (invocations.HasValue || inst[3] == 0)
                    throw new InvalidOperationException("Malformed or duplicate geometry Invocations execution mode.");
                invocations = inst[3];
            }
            else if (inst.OpCode == OpLoad && inst.WordCount >= 4 && inst[1] == ptrInfo.PointeeType && inst[3] == varId)
            {
                directLoads++;
            }
        }
        int totalUses = LiveUseCounter.Build(module).ConsumerCount(varId);
        if (totalUses != directLoads)
            throw new InvalidOperationException("Unsupported non-load SSA use of geometry Input BuiltIn InvocationId variable.");

        string sentinel = $"vrcr_gs_invocation_{varId}";
        string parameter = $"{sentinel}_param";
        if (!allNames.Add(sentinel) || !allNames.Add(parameter))
            throw new InvalidOperationException($"Generated geometry invocation identifier '{sentinel}' collides with an existing symbol.");

        uint privatePtrId = module.AllocateId();
        SpirvInstruction privatePtrInst = module.CreateInstruction(OpTypePointer, [
            MakeInstructionWord(OpTypePointer, 4), privatePtrId, StorageClass.Private, ptrInfo.PointeeType,
        ]);
        module.Instructions.Insert(ptrInfo.Index + 1, privatePtrInst);

        varInst.SetWords([MakeInstructionWord(OpVariable, 4), privatePtrId, varId, StorageClass.Private]);

        // SPIR-V 1.4+ requires referenced Private variables in OpEntryPoint's interface;
        // earlier versions restrict OpEntryPoint's interface to Input/Output only.
        if (module.Header[1] < 0x00010400u)
        {
            uint[] newEntryWords = entry.Words[..interfaceStart].ToArray()
                .Concat(interfaceIds.Where(id => id != varId))
                .ToArray();
            newEntryWords[0] = MakeInstructionWord(OpEntryPoint, checked((ushort)newEntryWords.Length));
            entry.SetWords(newEntryWords);
        }

        foreach (SpirvInstruction dec in decorationsByTarget[varId])
            dec.MakeNop();

        byte[] rewritten = DebugNameInjector.Inject(module.ToBytes(), [new NamePatch(varId, sentinel)], Array.Empty<MemberNamePatch>());
        string hlslType = signedness == 0 ? "uint" : "int";
        return (rewritten, new Plan(sentinel, parameter, hlslType, invocations));
    }

    public static string Restore(string source, Plan plan)
    {
        string staticPattern = $@"(?m)^static\s+{Regex.Escape(plan.HlslType)}\s+{Regex.Escape(plan.SentinelName)}(?:\s*=\s*0u?)?\s*;";
        if (Regex.Matches(source, staticPattern, RegexOptions.CultureInvariant).Count != 1)
            throw new InvalidOperationException($"Emitted HLSL missing expected static declaration for '{plan.SentinelName}'.");

        var entryPattern = new Regex(
            @"(?<prefix>(?:^|\r?\n))(?<inst>\[\s*instance\s*\(\s*(?<instCount>\d+)\s*\)\s*\]\r?\n)?(?<max>\[\s*maxvertexcount\s*\(\s*\d+\s*\)\s*\]\r?\n)(?<sig>void\s+main\s*\((?<params>[^)]*)\)\r?\n\{)(?<after>\r?\n)",
            RegexOptions.CultureInvariant);
        MatchCollection matches = entryPattern.Matches(source);
        if (matches.Count != 1)
            throw new InvalidOperationException("Emitted geometry HLSL must contain a single [maxvertexcount] void main(...) entry point.");

        Match m = matches[0];
        string newline = m.Groups["after"].Value;
        string existingInstance = m.Groups["inst"].Value;
        if (existingInstance.Length > 0 && plan.Invocations is uint expectedCount
            && (!uint.TryParse(m.Groups["instCount"].Value, out uint emittedCount) || emittedCount != expectedCount))
        {
            throw new InvalidOperationException($"Emitted [instance({m.Groups["instCount"].Value})] disagrees with SPIR-V Invocations {expectedCount}.");
        }

        string instanceLine = existingInstance.Length > 0
            ? existingInstance
            : (plan.Invocations is uint count ? $"[instance({count})]{newline}" : string.Empty);

        string existingParams = m.Groups["params"].Value;
        string paramDecl = $"{plan.HlslType} {plan.ParameterName} : SV_GSInstanceID";
        string updatedParams = string.IsNullOrWhiteSpace(existingParams)
            ? paramDecl
            : $"{existingParams}, {paramDecl}";

        string replacement =
            m.Groups["prefix"].Value +
            instanceLine +
            m.Groups["max"].Value +
            $"void main({updatedParams}){newline}{{" +
            newline +
            $"    {plan.SentinelName} = {plan.ParameterName};" +
            newline;

        return source.Substring(0, m.Index) + replacement + source.Substring(m.Index + m.Length);
    }
}
