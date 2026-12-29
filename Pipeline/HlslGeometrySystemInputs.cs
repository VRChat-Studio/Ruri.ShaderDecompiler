using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using Ruri.ShaderTools.Pipeline.Naming;
using Ruri.ShaderTools.Spirv;
using Ruri.ShaderTools.Spirv.Interstage;
using Ruri.ShaderTools.Spirv.SymbolInjection;
using Silk.NET.SPIRV;
using Decoration = Ruri.ShaderTools.Spirv.Decoration;
using StorageClass = Ruri.ShaderTools.Spirv.StorageClass;
using static Ruri.ShaderTools.Spirv.SpvOpCode;

namespace Ruri.ShaderTools.Pipeline;

/// <summary>
/// Geometry PrimitiveId and InvocationId belong to the primitive, not the
/// vertex array. Give each a Private variable in the emission copy and
/// initialize it from a standalone HLSL system value on entry.
/// </summary>
internal static class HlslGeometrySystemInputs
{
    private const uint DecorationFlat = 14;
    private const ushort OpDecorateString = 5632, OpMemberDecorateString = 5633;

    internal sealed record Input(BuiltIn Kind, uint Id, string HlslType)
    {
        public bool Primitive => Kind == BuiltIn.PrimitiveId;
        public string SentinelName => Primitive ? $"vrcr_gs_primitive_{Id}" : $"vrcr_gs_invocation_{Id}";
        public string ParameterName => Primitive ? "_ruri_geometry_primitive_id" : $"{SentinelName}_param";
        public string Semantic => Primitive ? "SV_PrimitiveID" : "SV_GSInstanceID";
        public string ParameterType => Primitive ? "uint" : HlslType;
        public string Value => Primitive && HlslType == "int" ? $"asint({ParameterName})" : ParameterName;
    }

    internal sealed record Plan(IReadOnlyList<Input> Inputs, uint? Invocations,
        GeometryVertexInput Topology, bool Stripped = false);

    public static (byte[] Spirv, Plan? Plan) Lower(byte[] bytes, IReadOnlyDictionary<uint, uint>? mergedUniforms = null,
        string? entryName = null, bool positionLowered = false)
    {
        var words = MemoryMarshal.Cast<byte, uint>(bytes.AsSpan());
        if (words.Length < SpirvModule.HeaderWordCount || bytes.Length % sizeof(uint) != 0 || words[0] != SpirvModule.MagicNumber)
            throw new ArgumentException("Malformed SPIR-V header or byte length.");
        var reader = new SpirvModule.InstructionReader(words);
        if (!reader.ReadToEnd())
            throw new ArgumentException("Malformed SPIR-V instruction length.");

        SpirvModule module = SpirvModule.Parse(bytes);
        var entries = module.Instructions.Where(i => i.OpCode == OpEntryPoint).ToList();
        var entry = entries.FirstOrDefault(i => i.WordCount >= 4 && (ExecutionModel)i[1] == ExecutionModel.Geometry
            && (entryName == null || Encoding.UTF8.GetString(SpirvLiteral.EntryPointName(i.Words, out _)) == entryName));
        if (entry == null) return (bytes, null);
        uint entryId = entry[2];
        SpirvLiteral.EntryPointName(entry.Words, out int interfaceStart);
        var interfaceIds = entry.Words[interfaceStart..].ToArray();

        int bound = module.IdBound;
        var definitions = new Dictionary<uint, SpirvInstruction>();
        var storage = new Dictionary<uint, uint>();
        var memberBlocks = new HashSet<uint>();
        var decorations = new List<SpirvInstruction>();
        foreach (var inst in module.Instructions)
        {
            if (SpvInstructionTraits.GetResultIdIndex(inst) is int slot)
            {
                uint id = inst[slot];
                if (id == 0 || id >= bound || !definitions.TryAdd(id, inst))
                    throw new InvalidOperationException($"Duplicate or out-of-bound SPIR-V result ID %{id}.");
            }

            if (inst.OpCode == OpVariable && inst.WordCount >= 4) storage.Add(inst[2], inst[3]);
            if (inst.OpCode == OpMemberDecorate && inst.WordCount >= 5
                && inst[3] == Decoration.BuiltIn && (BuiltIn)inst[4] is BuiltIn.InvocationId or BuiltIn.PrimitiveId)
                memberBlocks.Add(inst[1]);
            if (inst.OpCode != OpDecorate) continue;
            if (inst.WordCount < 3 || inst[2] == Decoration.BuiltIn && inst.WordCount != 4)
                throw new InvalidOperationException("Malformed geometry OpDecorate.");
            if (inst[2] == Decoration.BuiltIn && (BuiltIn)inst[3] is BuiltIn.InvocationId or BuiltIn.PrimitiveId)
                decorations.Add(inst);
        }

        // Decorations are module-wide. Only the selected entry's input interface
        // (including variables reached through helper calls) can require lowering.
        var referenced = new InterfaceUsage(module, storage).ReferencedVariables(entryId);
        var selected = interfaceIds.ToHashSet();
        selected.UnionWith(referenced.Where(id => storage[id] == StorageClass.Input));
        // Group member targets are block types, including elements of input arrays.
        foreach (var decoration in decorations)
        {
            if (definitions.GetValueOrDefault(decoration[1])?.OpCode != OpDecorationGroup) continue;
            foreach (var group in module.Instructions.Where(i => i.OpCode is OpGroupDecorate or OpGroupMemberDecorate
                && i.WordCount >= 2 && i[1] == decoration[1]))
            {
                for (int i = 2; i < group.WordCount; i += group.OpCode == OpGroupDecorate ? 1 : 2)
                {
                    if (selected.Contains(group[i]) && storage.GetValueOrDefault(group[i]) == StorageClass.Input)
                        throw new InvalidOperationException("Unsupported decoration group carrying a geometry system value.");
                    if (group.OpCode == OpGroupMemberDecorate) memberBlocks.Add(group[i]);
                }
            }
        }
        var inputTypes = GeometryVertexInput.InputTypes(selected, definitions, memberBlocks);
        decorations.RemoveAll(d => !inputTypes.ContainsKey(d[1]));
        if (entries.Count != 1)
        {
            if (decorations.Count == 0) return (bytes, null);
            throw new InvalidOperationException("Single-entry geometry module required for system input lowering.");
        }
        bool needsPlan = decorations.Count != 0 || inputTypes.Count == 0;
        // A Position-only rewrite still needs declaration ordering and global Nop cleanup.
        if (!needsPlan && mergedUniforms == null && !positionLowered) return (bytes, null);
        if (definitions.GetValueOrDefault(entryId)?.OpCode != OpFunction)
            throw new InvalidOperationException("Missing geometry entry function.");
        var inputs = new Dictionary<uint, Input>();
        foreach (var decoration in decorations.OrderBy(d => d[3]))
        {
            uint id = decoration[1];
            var kind = (BuiltIn)decoration[3];
            if (inputs.ContainsKey(id) || inputs.Values.Any(i => i.Kind == kind))
                throw new InvalidOperationException($"Multiple geometry Input BuiltIn {kind} decorations.");
            var variable = definitions[id];
            if (interfaceIds.Count(x => x == id) != 1)
                throw new InvalidOperationException($"Geometry {kind} requires one uninitialized Input in the entry interface.");
            if (!definitions.TryGetValue(variable[1], out var ptr) || ptr.OpCode != OpTypePointer
                || ptr.WordCount != 4 || ptr[2] != StorageClass.Input || ptr.Offset >= variable.Offset)
                throw new InvalidOperationException($"Geometry {kind} requires an Input OpTypePointer.");
            if (!definitions.TryGetValue(ptr[3], out var scalar) || scalar.OpCode != OpTypeInt
                || scalar.WordCount != 4 || scalar[2] != 32 || scalar[3] > 1 || scalar.Offset >= ptr.Offset)
                throw new InvalidOperationException($"Geometry {kind} requires a scalar 32-bit integer.");
            inputs.Add(id, new Input(kind, id, scalar[3] == 0 ? "uint" : "int"));
        }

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
                case OpVariable when inFunction && inputs.ContainsKey(inst[2]):
                    throw new InvalidOperationException("Geometry system value must be a global input.");
                case OpName or OpMemberName:
                    int start = inst.OpCode == OpName ? 2 : 3;
                    string name = HlslIdentifier.Sanitize(SpirvLiteral.ReadString(inst.Words, start));
                    if (inputs.Values.Any(i => name == i.SentinelName || name == i.ParameterName))
                        throw new InvalidOperationException($"Generated geometry system identifier '{name}' collides with an existing symbol.");
                    break;
                case OpExecutionMode or OpExecutionModeId when inst.WordCount >= 3 && inst[1] == entryId
                    && inst[2] == (uint)ExecutionMode.Invocations:
                    if (inst.OpCode != OpExecutionMode || inst.WordCount != 4 || invocations.HasValue || inst[3] is < 1 or > 32)
                        throw new InvalidOperationException("Malformed or duplicate geometry Invocations execution mode (expected 1..32).");
                    invocations = inst[3];
                    break;
                case OpDecorate when inputs.ContainsKey(inst[1]) && !decorations.Contains(inst):
                    if (inst.WordCount != 3 || inst[2] is not (DecorationFlat or Decoration.NonWritable))
                        throw new InvalidOperationException($"Unsupported decoration {inst[2]} on geometry system input.");
                    break;
                case OpMemberDecorate or OpMemberDecorateString or OpDecorateString:
                    // Only the target is an ID here. Member indices and strings are literals.
                    if (inst.WordCount < 2 || inputs.ContainsKey(inst[1]))
                        throw new InvalidOperationException("Unsupported member or string decoration on geometry system input.");
                    break;
                case OpGroupDecorate:
                case OpGroupMemberDecorate:
                    // GroupMemberDecorate alternates target IDs and literal member indices.
                    int step = inst.OpCode == OpGroupDecorate ? 1 : 2;
                    if (inst.WordCount < 2 + step || inst.WordCount % step != 0 || inputs.ContainsKey(inst[1]))
                        throw new InvalidOperationException("Invalid geometry decoration group.");
                    for (int i = 2; i < inst.WordCount; i += step)
                        if (inputs.ContainsKey(inst[i]))
                            throw new InvalidOperationException("Unsupported decoration group targeting geometry system input.");
                    break;
                default:
                    foreach (var input in inputs.Values)
                    {
                        uint scalarType = definitions[definitions[input.Id][1]][3];
                        if (HasUnsupportedUse(inst, input.Id, scalarType))
                            throw new InvalidOperationException($"Unsupported non-load SSA use of geometry {input.Kind} (opcode {inst.OpCode}).");
                    }
                    break;
            }
        }

        uint[] originalInterface = interfaceIds;
        if (mergedUniforms != null && module.Header[1] >= 0x10400)
            interfaceIds = RepairUniformInterface(module, mergedUniforms, interfaceIds, storage, referenced);
        if (interfaceIds.Distinct().Count() != interfaceIds.Length || interfaceIds.Any(id => !storage.ContainsKey(id)))
            throw new InvalidOperationException("Invalid geometry entry interface.");
        // A GS may execute multiple times without reading InvocationId.
        needsPlan |= positionLowered && invocations is > 1;
        Plan? plan = needsPlan ? new Plan(inputs.Values.ToArray(), invocations,
            GeometryVertexInput.Analyze(module, entryId, inputTypes, definitions, inputs.Keys),
            inputTypes.Count == inputs.Count) : null;
        OrderBufferArrays(module, definitions);

        // Share a pointer declaration for equal scalar types, before the first use.
        var privatePointers = new Dictionary<uint, uint>();
        foreach (var variable in inputs.Keys.Select(id => definitions[id]).OrderBy(v => v.Offset))
        {
            uint scalar = definitions[variable[1]][3];
            if (!privatePointers.TryGetValue(scalar, out uint pointer))
            {
                pointer = module.AllocateId();
                privatePointers.Add(scalar, pointer);
                module.Instructions.Insert(module.Instructions.IndexOf(variable), module.CreateInstruction(OpTypePointer,
                    [MakeInstructionWord(OpTypePointer, 4), pointer, StorageClass.Private, scalar]));
            }
            variable[1] = pointer;
            variable[3] = StorageClass.Private;
        }

        // SPIR-V 1.4+ requires referenced Private variables in OpEntryPoint's interface;
        // earlier versions restrict OpEntryPoint's interface to Input/Output only.
        if (module.Header[1] < 0x10400)
            interfaceIds = interfaceIds.Where(id => !inputs.ContainsKey(id)).ToArray();
        if (!originalInterface.AsSpan().SequenceEqual(interfaceIds))
        {
            uint[] newEntryWords = entry.Words[..interfaceStart].ToArray()
                .Concat(interfaceIds)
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
            return i.OpCode == OpDecorate && inputs.ContainsKey(i[1]) || i.OpCode == OpNop && !inFunction;
        });

        var names = inputs.Values.Select(i => new NamePatch(i.Id, i.SentinelName)).ToArray();
        byte[] rewritten = DebugNameInjector.Inject(module.ToBytes(), names, []);
        return (rewritten, plan);
    }

    private static uint[] RepairUniformInterface(SpirvModule module, IReadOnlyDictionary<uint, uint> merged,
        uint[] ids, Dictionary<uint, uint> storage, HashSet<uint> referenced)
    {
        var result = ids.Where(id => !merged.ContainsKey(id)).ToList();
        foreach (var (retired, survivor) in merged)
        {
            if (storage.ContainsKey(retired) || storage.GetValueOrDefault(survivor) != StorageClass.Uniform ||
                module.Instructions.Any(i => ReferencesRetiredUniform(i, retired)))
                throw new InvalidOperationException($"Invalid or still referenced geometry Uniform alias %{retired}.");
            if (referenced.Contains(survivor) && !result.Contains(survivor))
                result.Add(survivor);
        }
        return result.ToArray();
    }

    private static bool ReferencesRetiredUniform(SpirvInstruction i, uint id)
    {
        switch (i.OpCode)
        {
            case OpName or OpMemberName or OpDecorate or OpMemberDecorate or OpDecorateString or OpMemberDecorateString:
                return i.WordCount >= 2 && i[1] == id;
            case OpGroupMemberDecorate:
                for (int slot = 2; slot < i.WordCount; slot += 2)
                    if (i[slot] == id) return true;
                return false;
            case OpFunction: return false; // Function Control is a literal.
            // A retired pointer cannot be the source of even a well-typed load.
            default: return HasUnsupportedUse(i, id, 0);
        }
    }

    // Emit each declaration at its first use. An array can already precede
    // the struct while its length constant still follows both declarations.
    private static void OrderBufferArrays(SpirvModule module, Dictionary<uint, SpirvInstruction> definitions)
    {
        var ordered = new List<SpirvInstruction>(module.Instructions.Count);
        var emitted = new HashSet<SpirvInstruction>();
        var visiting = new HashSet<SpirvInstruction>();
        // Function bodies cannot contain declarations that need sorting.
        int end = module.Instructions.FindIndex(i => i.OpCode == OpFunction);
        for (int index = 0; index < end; index++)
        {
            var inst = module.Instructions[index];
            if (inst.OpCode is OpTypeArray or OpTypeStruct or OpTypeVector or OpTypeMatrix or OpConstant or OpSpecConstant)
                EmitType(inst);
            else if (emitted.Add(inst))
                ordered.Add(inst);
        }
        if (ordered.Count != end)
            throw new InvalidOperationException("Buffer type dependency outside the declaration section.");
        for (int index = 0; index < end; index++) module.Instructions[index] = ordered[index];

        void Dependency(uint id)
        {
            if (!definitions.TryGetValue(id, out var dependency))
                throw new InvalidOperationException($"Undefined buffer dependency %{id}.");
            EmitType(dependency);
        }

        void EmitType(SpirvInstruction type)
        {
            if (emitted.Contains(type)) return;
            if (!visiting.Add(type) || visiting.Count > 256)
                throw new InvalidOperationException("Cyclic or excessively nested buffer type dependency.");
            switch (type.OpCode)
            {
                case OpTypeStruct:
                    foreach (uint member in type.Words[2..])
                    {
                        // Forward pointer declarations can legally break a recursive struct cycle.
                        if (definitions.GetValueOrDefault(member)?.OpCode != OpTypePointer) Dependency(member);
                    }
                    break;
                case OpTypeArray when type.WordCount == 4:
                    Dependency(type[2]);
                    Dependency(type[3]);
                    break;
                case OpTypeVector or OpTypeMatrix when type.WordCount == 4:
                    Dependency(type[2]);
                    break;
                case OpConstant or OpSpecConstant when type.WordCount >= 4:
                    Dependency(type[1]);
                    break;
                case OpTypeFloat when type.WordCount is 3 or 4:
                case OpTypeInt when type.WordCount == 4:
                case OpTypeBool when type.WordCount == 2:
                    break;
                default: throw new InvalidOperationException("Malformed or unsupported forward buffer type dependency.");
            }
            visiting.Remove(type);
            emitted.Add(type);
            ordered.Add(type);
        }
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
    internal static string Mask(string source, bool lineDirectivesOnly = false)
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
            // The linker must still see other directives during interface-use
            // checks. Recognize #line only after masking multiline comments.
            if (lineDirectivesOnly)
            {
                if (Regex.IsMatch(line, @"\A[ \t]*#[ \t]*line[ \t]+[0-9]+[ \t]*\z"))
                    line.Fill(' ');
            }
            else if (continued || line.TrimStart().StartsWith("#"))
            {
                continued = line.EndsWith("\\");
                line.Fill(' ');
            }
            start = end + 1;
            if (start < mask.Length && mask[end] == '\r' && mask[start] == '\n') start++;
        }
        return new string(mask);
    }

    public static string Restore(string source, Plan plan, byte[]? dxbc = null)
    {
        string mask = Mask(source);
        var entries = Regex.Matches(mask, @"\bvoid\s+main\s*\((?<params>[^(){};]*)\)\s*\{");
        if (entries.Count != 1 || !AtTopLevel(mask, entries[0].Index))
            throw new InvalidOperationException("Expected a single geometry void main entry point.");
        Match entry = entries[0];
        Group parameters = entry.Groups["params"];
        if (parameters.Value.Split(',').Any(string.IsNullOrWhiteSpace) || Regex.IsMatch(parameters.Value, @"\bvoid\b"))
            throw new InvalidOperationException("Geometry main requires input parameters.");
        // An output PrimitiveId is legal even when the entry also consumes it.
        string inputMask = Regex.Replace(mask, @"\bstruct\s+SPIRV_Cross_Output\s*\{[^{}]*\}\s*;", "");
        foreach (var input in plan.Inputs)
        {
            string sentinel = Regex.Escape(input.SentinelName);
            var declarations = Regex.Matches(mask,
                $@"(?m)^[ \t]*static\s+{Regex.Escape(input.HlslType)}\s+{sentinel}(?:\s*=\s*0u?)?\s*;");
            if (declarations.Count != 1 || !AtTopLevel(mask, declarations[0].Index))
                throw new InvalidOperationException($"Emitted HLSL missing unique static declaration for '{input.SentinelName}'.");

            if (Regex.IsMatch(input.Primitive ? inputMask : mask, $@":\s*{input.Semantic}[0-9]*\b",
                RegexOptions.IgnoreCase | RegexOptions.CultureInvariant))
                throw new InvalidOperationException($"Geometry HLSL already declares {input.Semantic}.");
            if (Regex.IsMatch(mask, $@"\b{Regex.Escape(input.ParameterName)}\b") ||
                Regex.IsMatch(parameters.Value, $@"\b{sentinel}\b"))
                throw new InvalidOperationException("Geometry system parameter name collision.");
        }

        var (start, _, instances) = ReadAttributes(mask, entry.Index, plan.Invocations ?? 1);
        GeometryVertexInput.ValidateParameters(mask, entry, plan.Topology, plan.Stripped);
        string restored = GeometryVertexInput.Restore(source, mask, dxbc, plan.Inputs.Any(i => i.Primitive), plan.Stripped);
        int shift = restored.Length - source.Length; // The definition always precedes main.

        string newline = source.Contains("\r\n", StringComparison.Ordinal) ? "\r\n" : "\n";
        int body = entry.Index + entry.Length;
        string assignments = string.Concat(plan.Inputs.Select(i => $"{newline}    {i.SentinelName} = {i.Value};"));
        string arguments = string.Concat(plan.Inputs.Select(i => $", {i.ParameterType} {i.ParameterName} : {i.Semantic}"));
        string updated = restored.Insert(body + shift, assignments).Insert(parameters.Index + parameters.Length + shift, arguments);
        return !instances.HasValue && plan.Invocations is uint count
            && (count > 1 || plan.Inputs.Any(i => !i.Primitive))
            ? updated.Insert(start + shift, $"[instance({count})]{newline}")
            : updated;
    }

    // Walk the entire attribute list backwards, independent of order and line breaks.
    // Only the emitter has a SPIR-V invocation count to compare against.
    internal static (int Start, uint MaxVertices, uint? Instances) ReadAttributes(
        string mask, int start, uint? expectedInvocations = null)
    {
        uint? max = null, instances = null;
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
                if (instances.HasValue || count > 32)
                    throw new InvalidOperationException($"Duplicate or out-of-range [instance({count})].");
                if (expectedInvocations.HasValue && count != expectedInvocations)
                    throw new InvalidOperationException($"Duplicate or conflicting [instance({count})] for SPIR-V Invocations.");
                instances = count;
            }
            else
            {
                if (max.HasValue) throw new InvalidOperationException("Duplicate geometry maxvertexcount.");
                max = count;
            }
        }
        return (start, max ?? throw new InvalidOperationException("Missing geometry maxvertexcount."), instances);
    }

    internal static bool AtTopLevel(string mask, int index)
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
