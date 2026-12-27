using System.Numerics;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Pipeline.Naming;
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
    private const uint DecorationFlat = 14;
    private const ushort OpDecorateString = 5632, OpMemberDecorateString = 5633;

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

        int bound = module.IdBound;
        var definitions = new Dictionary<uint, SpirvInstruction>();
        SpirvInstruction? invocation = null;
        foreach (var inst in module.Instructions)
        {
            if (SpvInstructionTraits.GetResultIdIndex(inst) is int slot)
            {
                uint id = inst[slot];
                if (id == 0 || id >= bound || !definitions.TryAdd(id, inst))
                    throw new InvalidOperationException($"Duplicate or out-of-bound SPIR-V result ID %{id}.");
            }

            if (inst.OpCode == OpMemberDecorate && inst.WordCount >= 5
                && inst[3] == Decoration.BuiltIn && inst[4] == (uint)BuiltIn.InvocationId)
                throw new InvalidOperationException("Unsupported geometry Input struct block carrying BuiltIn InvocationId.");
            if (inst.OpCode != OpDecorate) continue;
            if (inst.WordCount < 3 || inst[2] == Decoration.BuiltIn && inst.WordCount != 4)
                throw new InvalidOperationException("Malformed geometry OpDecorate.");
            if (inst[2] != Decoration.BuiltIn || inst[3] != (uint)BuiltIn.InvocationId) continue;
            if (invocation != null)
                throw new InvalidOperationException("Multiple geometry Input BuiltIn InvocationId decorations are not supported.");
            invocation = inst;
        }

        if (invocation == null) return (bytes, null);
        if (entries.Count != 1)
            throw new InvalidOperationException("Single-entry geometry module required for BuiltIn InvocationId input lowering.");

        SpirvInstruction entry = entries[0];
        uint entryId = entry[2], varId = invocation[1];
        if (definitions.GetValueOrDefault(entryId)?.OpCode != OpFunction)
            throw new InvalidOperationException("Missing geometry entry function.");
        if (!definitions.TryGetValue(varId, out var varInst) || varInst.OpCode == OpDecorationGroup)
            throw new InvalidOperationException("Missing target or unsupported decoration group carrying BuiltIn InvocationId.");
        if (varInst.OpCode != OpVariable || varInst.WordCount != 4 || varInst[3] != StorageClass.Input)
            throw new InvalidOperationException("Geometry BuiltIn InvocationId requires an Input variable without an initializer.");
        if (!definitions.TryGetValue(varInst[1], out var ptr) || ptr.OpCode != OpTypePointer
            || ptr.WordCount != 4 || ptr[2] != StorageClass.Input || ptr.Offset >= varInst.Offset)
            throw new InvalidOperationException("Geometry Input BuiltIn InvocationId variable does not reference an Input OpTypePointer.");
        if (!definitions.TryGetValue(ptr[3], out var scalar) || scalar.OpCode != OpTypeInt
            || scalar.WordCount != 4 || scalar[2] != 32 || scalar[3] > 1 || scalar.Offset >= ptr.Offset)
            throw new InvalidOperationException("Geometry Input BuiltIn InvocationId variable must have scalar 32-bit integer type.");

        SpirvLiteral.EntryPointName(entry.Words, out int interfaceStart);
        var interfaceIds = entry.Words[interfaceStart..].ToArray();
        if (interfaceIds.Count(id => id == varId) != 1)
            throw new InvalidOperationException("Geometry InvocationId must occur exactly once in the OpEntryPoint interface.");

        string sentinel = $"vrcr_gs_invocation_{varId}";
        string parameter = $"{sentinel}_param";
        uint? invocations = null;
        bool inFunction = false;
        foreach (var inst in module.Instructions)
        {
            switch (inst.OpCode)
            {
                case OpFunction:
                    inFunction = true;
                    break;
                case OpFunctionEnd:
                    inFunction = false;
                    break;
                case OpVariable when inst == varInst && inFunction:
                    throw new InvalidOperationException("Geometry InvocationId must be a global input.");
                case OpName or OpMemberName:
                    int start = inst.OpCode == OpName ? 2 : 3;
                    string name = HlslIdentifier.Sanitize(SpirvLiteral.ReadString(inst.Words, start));
                    if (name == sentinel || name == parameter)
                        throw new InvalidOperationException($"Generated geometry invocation identifier '{name}' collides with an existing symbol.");
                    break;
                case OpExecutionMode or OpExecutionModeId when inst.WordCount >= 3 && inst[1] == entryId
                    && inst[2] == (uint)ExecutionMode.Invocations:
                    if (inst.OpCode != OpExecutionMode || inst.WordCount != 4 || invocations.HasValue || inst[3] is < 1 or > 32)
                        throw new InvalidOperationException("Malformed or duplicate geometry Invocations execution mode (expected 1..32).");
                    invocations = inst[3];
                    break;
                case OpDecorate when inst[1] == varId && inst != invocation:
                    if (inst.WordCount != 3 || inst[2] is not (DecorationFlat or Decoration.NonWritable))
                        throw new InvalidOperationException($"Unsupported decoration {inst[2]} on geometry Input BuiltIn InvocationId variable.");
                    break;
                case OpMemberDecorate or OpMemberDecorateString or OpDecorateString:
                    // Only the target is an ID here. Member indices and strings are literals.
                    if (inst.WordCount < 2 || inst[1] == varId)
                        throw new InvalidOperationException("Unsupported member or string decoration on geometry InvocationId.");
                    break;
                case OpGroupDecorate:
                case OpGroupMemberDecorate:
                    // GroupMemberDecorate alternates target IDs and literal member indices.
                    int step = inst.OpCode == OpGroupDecorate ? 1 : 2;
                    if (inst.WordCount < 2 + step || inst.WordCount % step != 0 || inst[1] == varId)
                        throw new InvalidOperationException("Invalid geometry decoration group.");
                    for (int i = 2; i < inst.WordCount; i += step)
                        if (inst[i] == varId)
                            throw new InvalidOperationException("Unsupported decoration group targeting geometry InvocationId.");
                    break;
                default:
                    if (HasUnsupportedUse(inst, varId, ptr[3]))
                        throw new InvalidOperationException($"Unsupported non-load SSA use of geometry InvocationId (opcode {inst.OpCode}).");
                    break;
            }
        }

        // Per-vertex geometry inputs are arrays (including arrays of blocks).
        // Scalar system values such as PrimitiveId cannot supply the vertex array.
        bool IsVertexInput(uint id) =>
            id != varId && definitions.TryGetValue(id, out var input)
            && input.OpCode == OpVariable && input.WordCount == 4 && input[3] == StorageClass.Input
            && definitions.TryGetValue(input[1], out var type) && type.OpCode == OpTypePointer
            && type.WordCount == 4 && type[2] == StorageClass.Input
            && definitions.TryGetValue(type[3], out var array) && array.OpCode == OpTypeArray && array.WordCount == 4;
        if (!interfaceIds.Any(IsVertexInput))
            throw new InvalidOperationException("Geometry InvocationId requires another vertex input for SPIRV_Cross_Input.");

        uint privatePtrId = module.AllocateId();
        SpirvInstruction privatePtrInst = module.CreateInstruction(OpTypePointer, [
            MakeInstructionWord(OpTypePointer, 4), privatePtrId, StorageClass.Private, ptr[3],
        ]);
        module.Instructions.Insert(module.Instructions.IndexOf(ptr) + 1, privatePtrInst);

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

        // Annotations cannot be replaced with OpNop. Also discard any global
        // placeholders left by earlier passes, only in this emission copy.
        inFunction = false;
        module.Instructions.RemoveAll(i =>
        {
            if (i.OpCode == OpFunction) inFunction = true;
            if (i.OpCode == OpFunctionEnd) inFunction = false;
            return i.OpCode == OpDecorate && i[1] == varId || i.OpCode == OpNop && !inFunction;
        });

        byte[] rewritten = DebugNameInjector.Inject(module.ToBytes(), [new NamePatch(varId, sentinel)], Array.Empty<MemberNamePatch>());
        string hlslType = scalar[3] == 0 ? "uint" : "int";
        return (rewritten, new Plan(sentinel, parameter, hlslType, invocations));
    }

    // Only the pointer itself matters here. An unclassified operand matching
    // the pointer is unsafe, even in a helper outside the entry function.
    private static bool HasUnsupportedUse(SpirvInstruction inst, uint id, uint scalarType)
    {
        var w = inst.Words;
        if (!w[1..].Contains(id)) return false;
        switch (inst.OpCode)
        {
            case OpCapability or OpExtension or OpExtInstImport or OpMemoryModel or OpEntryPoint:
            case OpExecutionMode or OpExecutionModeId or OpSource or OpSourceContinued or OpSourceExtension:
            case OpLine or OpNoLine or OpString or OpModuleProcessed or OpDecorate:
            case OpConstant or OpSpecConstant or OpConstantSampler:
                return false;
            case (ushort)Op.DecorateId:
                return w.Length < 3 || w[1] == id || w[3..].Contains(id);
            case (ushort)Op.ArrayLength:
                return w.Length != 5 || w[3] == id; // member number is a literal
            case (ushort)Op.SpecConstantOp:
                // The embedded instruction starts with a literal opcode.
                if (w.Length < 5) return true;
                return w[3] switch
                {
                    OpCompositeExtract => w[4] == id,
                    OpCompositeInsert or OpVectorShuffle => w.Length < 6 || w[4..6].Contains(id),
                    _ => w[4..].Contains(id),
                };
            case (ushort)Op.ImageWrite:
                return ImageOperandsUse(w, id, 4);
            case OpImageSampleImplicitLod or OpImageSampleExplicitLod or OpImageSampleProjImplicitLod
                or OpImageSampleProjExplicitLod or OpImageFetch or OpImageRead:
            case (ushort)Op.ImageSparseSampleImplicitLod or (ushort)Op.ImageSparseSampleExplicitLod
                or (ushort)Op.ImageSparseSampleProjImplicitLod or (ushort)Op.ImageSparseSampleProjExplicitLod
                or (ushort)Op.ImageSparseFetch or (ushort)Op.ImageSparseRead:
                return ImageOperandsUse(w, id, 5);
            case OpImageSampleDrefImplicitLod or OpImageSampleDrefExplicitLod or OpImageSampleProjDrefImplicitLod
                or OpImageSampleProjDrefExplicitLod or OpImageGather or OpImageDrefGather:
            case (ushort)Op.ImageSparseSampleDrefImplicitLod or (ushort)Op.ImageSparseSampleDrefExplicitLod
                or (ushort)Op.ImageSparseSampleProjDrefImplicitLod or (ushort)Op.ImageSparseSampleProjDrefExplicitLod
                or (ushort)Op.ImageSparseGather or (ushort)Op.ImageSparseDrefGather:
                return ImageOperandsUse(w, id, 6);
            case (ushort)SpvOperandLayoutOpcode.OpImageSampleFootprintNV:
                return ImageOperandsUse(w, id, 7);
            case OpVariable:
                return w.Length > 4 && w[4] == id; // initializer, never storage class
            case OpLoad:
                // Pointer, then Memory Access mask and optional literal alignment.
                if (w.Length < 4 || w[3] == id && w[1] != scalarType) return true;
                return MemoryOperandsUse(w[4..], id);
            case OpStore:
                return w.Length < 3 || w[1] == id || w[2] == id || MemoryOperandsUse(w[3..], id);
            case OpCopyMemory or OpCopyMemorySized:
                int end = inst.OpCode == OpCopyMemorySized ? 4 : 3;
                return w.Length < end || w[1..end].Contains(id) || MemoryOperandsUse(w[end..], id, 2);
            case OpSwitch:
                // Case literals may occupy two words. All other operands after
                // the selector are labels, distinct from this variable's ID.
                return w[1] == id;
            case OpBranchConditional:
                return w[1] == id;
            case 246 or 247: // OpLoopMerge / OpSelectionMerge: labels and controls
                return false;
            case OpExtInst:
                return w.Length < 5 || w[5..].Contains(id);
            case OpVectorShuffle or OpCompositeInsert:
                return w.Length < 5 || w[3..5].Contains(id);
            case OpCompositeExtract:
                return w.Length < 4 || w[3] == id;
            default:
                return !IsTypeDeclaration(inst.OpCode);
        }
    }

    // All operands except the optional Image Operands mask are IDs.
    private static bool ImageOperandsUse(ReadOnlySpan<uint> words, uint id, int mask) =>
        words.Length < mask || words[1..mask].Contains(id)
        || words.Length > mask && words[(mask + 1)..].Contains(id);

    private static bool MemoryOperandsUse(ReadOnlySpan<uint> operands, uint id, int maxMasks = 1)
    {
        // Copies can specify separate target and source memory accesses. Aligned
        // takes a literal, availability/visibility and alias scopes each take an ID.
        const uint idFlags = 0x8 | 0x10 | 0x10000 | 0x20000;
        while (!operands.IsEmpty)
        {
            uint mask = operands[0];
            if (maxMasks-- == 0 || (mask & ~(0x27u | idFlags)) != 0) return true;
            int firstId = (mask & 2) != 0 ? 2 : 1;
            int end = firstId + BitOperations.PopCount(mask & idFlags);
            if (operands.Length < end || operands[firstId..end].Contains(id)) return true;
            operands = operands[end..];
        }
        return false;
    }

    // Preserve offsets for edits to the original text, including CRLF and
    // comments between attributes. Ignore apparent declarations in literals.
    private static string Mask(string source)
    {
        char[] mask = source.ToCharArray();
        for (int i = 0; i < source.Length;)
        {
            int start = i;
            char c = source[i++];
            if (c == '/' && i < source.Length && source[i] == '*')
            {
                int close = source.IndexOf("*/", i + 1, StringComparison.Ordinal);
                if (close < 0) throw new InvalidOperationException("Unterminated HLSL block comment.");
                i = close + 2;
            }
            else if (c == '/' && i < source.Length && source[i] == '/')
            {
                while (i < source.Length && source[i] is not ('\r' or '\n')) i++;
            }
            else if (c is '"' or '\'')
            {
                while (i < source.Length && source[i] != c && source[i] is not ('\r' or '\n'))
                    i += source[i] == '\\' ? 2 : 1;
                if (i >= source.Length || source[i] != c)
                    throw new InvalidOperationException("Unterminated HLSL literal.");
                i++;
            }
            else continue;

            for (int j = start; j < i; j++)
                if (mask[j] is not ('\r' or '\n')) mask[j] = ' ';
        }

        // A #line record between attributes must not hide an existing instance.
        // Skip continued directive lines too, keeping the original offsets.
        bool continued = false;
        for (int start = 0; start < mask.Length;)
        {
            int end = start;
            while (end < mask.Length && mask[end] is not ('\r' or '\n')) end++;
            var line = mask.AsSpan(start, end - start);
            if (continued || line.TrimStart().StartsWith("#"))
            {
                continued = line.EndsWith("\\");
                line.Fill(' ');
            }
            start = end + 1;
            if (start < mask.Length && mask[end] == '\r' && mask[start] == '\n') start++;
        }
        return new string(mask);
    }

    public static string Restore(string source, Plan plan)
    {
        string mask = Mask(source);
        string sentinel = Regex.Escape(plan.SentinelName);
        var declarations = Regex.Matches(mask,
            $@"(?m)^[ \t]*static\s+{Regex.Escape(plan.HlslType)}\s+{sentinel}(?:\s*=\s*0u?)?\s*;");
        if (declarations.Count != 1 || !AtTopLevel(mask, declarations[0].Index))
            throw new InvalidOperationException($"Emitted HLSL missing unique static declaration for '{plan.SentinelName}'.");

        var entries = Regex.Matches(mask, @"\bvoid\s+main\s*\((?<params>[^(){};]*)\)\s*\{");
        if (entries.Count != 1 || !AtTopLevel(mask, entries[0].Index))
            throw new InvalidOperationException("Expected a single geometry void main entry point.");
        Match entry = entries[0];
        Group parameters = entry.Groups["params"];
        if (parameters.Value.Split(',').Any(string.IsNullOrWhiteSpace) || Regex.IsMatch(parameters.Value, @"\bvoid\b"))
            throw new InvalidOperationException("Geometry main requires input parameters.");
        if (Regex.IsMatch(mask, @":\s*SV_GSInstanceID[0-9]*\b", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant))
            throw new InvalidOperationException("Geometry HLSL already declares SV_GSInstanceID.");
        if (Regex.IsMatch(mask, $@"\b{Regex.Escape(plan.ParameterName)}\b") ||
            Regex.IsMatch(parameters.Value, $@"\b{sentinel}\b"))
            throw new InvalidOperationException("Geometry invocation parameter name collision.");

        // Walk the entire attribute list backwards, independent of order and line breaks.
        int start = entry.Index;
        bool hasMax = false, hasInstance = false;
        while (true)
        {
            var prefix = mask.AsSpan(0, start).TrimEnd();
            if (prefix.IsEmpty || prefix[^1] != ']') break;
            start = prefix.LastIndexOf('[');
            if (start < 0) throw new InvalidOperationException("Malformed geometry attribute.");
            var attribute = Regex.Match(prefix[start..].ToString(),
                @"\A\[\s*(instance|maxvertexcount)\s*\(\s*([0-9]+)\s*\)\s*\]\z",
                RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
            if (!attribute.Success || !uint.TryParse(attribute.Groups[2].Value, out uint count) || count == 0)
                throw new InvalidOperationException("Malformed geometry attribute.");
            if (attribute.Groups[1].Value.Equals("instance", StringComparison.OrdinalIgnoreCase))
            {
                if (hasInstance || count > 32 || count != (plan.Invocations ?? 1))
                    throw new InvalidOperationException($"Duplicate or conflicting [instance({count})] for SPIR-V Invocations.");
                hasInstance = true;
            }
            else
            {
                if (hasMax) throw new InvalidOperationException("Duplicate geometry maxvertexcount.");
                hasMax = true;
            }
        }
        if (!hasMax) throw new InvalidOperationException("Missing geometry maxvertexcount.");
        // The backend can reference the vertex type in geom_main as well as main.
        var input = Regex.Match(mask, @"\bSPIRV_Cross_Input\b");
        if (input.Success)
        {
            var structs = Regex.Matches(mask, @"\bstruct\s+SPIRV_Cross_Input\s*\{(?<fields>[^{}]*)\}\s*;");
            if (structs.Count != 1 || structs[0].Index > input.Index || !AtTopLevel(mask, structs[0].Index)
                || !Regex.IsMatch(structs[0].Groups["fields"].Value, @"[\w\]]\s*;"))
                throw new InvalidOperationException("Expected one nonempty top-level definition of struct SPIRV_Cross_Input.");
        }

        string newline = source.Contains("\r\n", StringComparison.Ordinal) ? "\r\n" : "\n";
        int body = entry.Index + entry.Length;
        string updated = source.Insert(body, $"{newline}    {plan.SentinelName} = {plan.ParameterName};")
            .Insert(parameters.Index + parameters.Length, $", {plan.HlslType} {plan.ParameterName} : SV_GSInstanceID");
        return !hasInstance && plan.Invocations is uint instances
            ? updated.Insert(start, $"[instance({instances})]{newline}")
            : updated;
    }

    private static bool AtTopLevel(string mask, int index)
    {
        var closing = new Stack<char>();
        for (int i = 0; i < mask.Length; i++)
        {
            if (i == index && closing.Count != 0) return false;
            switch (mask[i])
            {
                case '{': closing.Push('}'); break;
                case '(': closing.Push(')'); break;
                case '[': closing.Push(']'); break;
                case '}' or ')' or ']':
                    if (!closing.TryPop(out char expected) || expected != mask[i]) return false;
                    break;
            }
        }
        return closing.Count == 0;
    }
}
