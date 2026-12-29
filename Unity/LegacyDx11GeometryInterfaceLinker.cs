using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using Ruri.ShaderTools.Pipeline;
using Ruri.ShaderTools.Unity.ShaderLab;

namespace Ruri.ShaderTools;

public sealed class LegacyDx11GeometryInterfaceLinkResult
{
    public bool Success { get; internal set; }
    public string Status { get; internal set; } = "PARTIAL";
    public string Diagnostic { get; internal set; } = "";
    public string Evidence { get; internal set; } = "SOURCE_INTERFACE_ONLY; DXBC_FXC_UNITY_NOT_RUN";
    public int CompatibleTriples { get; internal set; }
    public int AddedPaddingFields { get; internal set; }
    public int ReorderedInterfaces { get; internal set; }
    public int PropagatedFlatFields { get; internal set; }
    public List<LegacyDx11GeometrySourceProof> SourceProofs { get; } = new();
}

public sealed class LegacyDx11GeometrySourceProof
{
    public string Stage { get; internal set; } = "";
    public uint BlobIndex { get; internal set; }
    public string BeforeSha256 { get; internal set; } = "";
    public string AfterSha256 { get; internal set; } = "";
    public bool ZeroEmissionFromDxbc { get; internal set; }
    public List<string> PaddingSemantics { get; } = new();
}

/// <summary>
/// Restricted VS -> triangle GS -> PS source-interface linker. It changes only
/// interface declarations and PrimitiveID entry glue, transactionally. Return-only
/// variants can be recovered from the original DXBC input contract; this does not
/// claim compilation or rendering equivalence.
/// </summary>
public static class LegacyDx11GeometryInterfaceLinker
{
    private const string StreamPattern = @"(?:Triangle|Line|Point)Stream";
    private const string PrimitiveIdSemantic = "SV_PrimitiveID";
    private const string PrimitiveIdParameter = "_ruri_geometry_primitive_id";
    private sealed class Unsupported : Exception { public Unsupported(string message) : base(message) { } }
    private sealed record Field(string Name, string Semantic, string Type, string Mode)
    {
        public bool System => Semantic.StartsWith("SV_", StringComparison.OrdinalIgnoreCase);
        public string Key => Regex.Replace(Semantic.ToUpperInvariant(), @"\d+$", "") + Index.ToString(CultureInfo.InvariantCulture);
        private ulong Index => ulong.TryParse(Regex.Match(Semantic, @"\d+$").Value, out ulong n) ? n : 0;
        public string Declaration => (Mode.Length == 0 ? "" : Mode + " ") + Type + " " + Name + " : " + Semantic + ";";
    }
    private sealed class Interface
    {
        public int Start;
        public int Length;
        public List<Field> Fields = new();
    }
    private sealed class Model
    {
        public UnitySerializedSubProgram Program = null!;
        public string Stage = "";
        public string Source = "";
        public string Mask = "";
        public Interface Input = null!;
        public Interface Output = null!;
        public LegacyDx11ZeroEmissionGeometry.Proof? ZeroEmission;
        public List<(Interface Region, List<Field> Fields)> Plans = new();
        public List<(int Start, int Length, string Text)> EntryEdits = new();
        public List<string> Padding = new();
        public HashSet<ushort> Keywords = new();
    }
    private static readonly Regex FieldPattern = new(@"^\s*(?<mode>(?:(?:linear|centroid|noperspective|sample|nointerpolation)\s+)*)(?<type>(?:float|half|min16float|min10float|int|uint|min16int|min16uint|bool)[1-4]?)\s+(?<name>[A-Za-z_]\w*)\s*:\s*(?<sem>[A-Za-z_]\w*)\s*;\s*$", RegexOptions.CultureInvariant);

    public static LegacyDx11GeometryInterfaceLinkResult Link(UnitySerializedPass pass, bool allowPadding = true)
        => Link(pass, null, allowPadding);

    public static LegacyDx11GeometryInterfaceLinkResult Link(UnitySerializedPass pass,
        Func<string, UnitySerializedSubProgram, byte[]?>? resolveOriginalBinary, bool allowPadding = true)
    {
        ArgumentNullException.ThrowIfNull(pass);
        var result = new LegacyDx11GeometryInterfaceLinkResult();
        try
        {
            var slots = pass.EnumerateProgramSlots().Where(x => x.Program.SubPrograms.Count > 0).ToList();
            if (slots.Count != 3 || slots.Any(x => x.Stage != "Vertex" && x.Stage != "Geometry" && x.Stage != "Fragment"))
                throw new Unsupported("UNSUPPORTED_STAGE_TOPOLOGY: expected exactly Vertex/Geometry/Fragment");
            var vertexRows = LegacyDx11StageRowCanonicalizer.Canonicalize(pass.ProgVertex!);
            var geometryRows = LegacyDx11StageRowCanonicalizer.Canonicalize(pass.ProgGeometry!);
            var pixelRows = LegacyDx11StageRowCanonicalizer.Canonicalize(pass.ProgFragment!);
            if ((vertexRows.Diagnostic ?? geometryRows.Diagnostic ?? pixelRows.Diagnostic) is { } diagnostic)
                throw new Unsupported(diagnostic);
            var vertices = vertexRows.Representatives.Select(x => Parse(x, "Vertex")).ToList();
            var geometries = geometryRows.Representatives.Select(x => Parse(x, "Geometry", allowPadding,
                resolveOriginalBinary?.Invoke("Geometry", x))).ToList();
            var pixels = pixelRows.Representatives.Select(x => Parse(x, "Fragment")).ToList();
            bool hasZeroEmission = geometries.Any(g => g.ZeroEmission is not null);
            if (hasZeroEmission && (!SameVariantOrder(vertices, geometries) || !SameVariantOrder(geometries, pixels)))
                throw new Unsupported("UNPROVEN_ZERO_EMISSION_VARIANT_ROUTING");
            var vg = Shared(vertices, geometries);
            var gp = Shared(geometries, pixels);
            var vp = Shared(vertices, pixels);
            var triples = (from v in vertices from g in geometries from p in pixels
                           where Compatible(v, g, vg) && Compatible(g, p, gp) && Compatible(v, p, vp)
                           select (V: v, G: g, P: p)).ToList();
            if (triples.Count == 0 || vertices.Any(x => !triples.Any(t => t.V == x)) || geometries.Any(x => !triples.Any(t => t.G == x)) || pixels.Any(x => !triples.Any(t => t.P == x)))
                throw new Unsupported("UNPAIRED_VARIANT: all three stages require compatible-keyword partners");
            result.CompatibleTriples = triples.Count;
            // Only PS-explicit flat may propagate, and only if EVERY compatible
            // consumed PS requires it with exactly the existing dtype/width.
            foreach (Model geometry in geometries)
            {
                if (geometry.ZeroEmission is not null) continue;
                var consumers = triples.Where(t => t.G == geometry).Select(t => t.P).Distinct().ToList();
                foreach (Field output in geometry.Output.Fields.ToArray())
                {
                    var uses = consumers.Select(p => p.Input.Fields.SingleOrDefault(f => f.Key == output.Key)).Where(f => f != null).Cast<Field>().ToList();
                    if (!output.System && uses.Count != 0 && output.Mode.Length == 0 && uses.All(f => f.Type == output.Type && f.Mode == "nointerpolation"))
                    {
                        if (!allowPadding) throw new Unsupported("QUALIFIER_REQUIRES_PROPAGATION: " + output.Key);
                        ReplacePlannedField(geometry, geometry.Output, output with { Mode = "nointerpolation" });
                        result.PropagatedFlatFields++;
                    }
                }
            }
            foreach (var (vertex, geometry, _) in triples.Where(t => t.G.ZeroEmission is not null))
                PlanZeroEmissionVertex(vertex, geometry.ZeroEmission!, resolveOriginalBinary?.Invoke("Vertex", vertex.Program), allowPadding);
            foreach (Model geometry in geometries.Where(g => g.ZeroEmission is null))
                PlanConsumer(geometry, geometry.Input, triples.Where(t => t.G == geometry).Select(t => t.V).Distinct().ToList(), false, allowPadding, result);
            foreach (Model pixel in pixels)
            {
                var emitters = triples.Where(t => t.P == pixel && t.G.ZeroEmission is null).Select(t => t.G).Distinct().ToList();
                if (emitters.Count > 0) PlanConsumer(pixel, pixel.Input, emitters, true, allowPadding, result);
            }
            var all = vertices.Concat(geometries).Concat(pixels).ToList();
            var revised = new Dictionary<UnitySerializedSubProgram, string>(ReferenceEqualityComparer.Instance);
            foreach (Model model in all)
            {
                string source = model.ZeroEmission?.Source ?? model.Source;
                string newline = source.Contains("\r\n", StringComparison.Ordinal) ? "\r\n" : "\n";
                var structEdits = model.Plans.Select(plan => (Start: plan.Region.Start, Length: plan.Region.Length,
                    Text: newline + String.Join(newline, plan.Fields.Select(f => "    " + f.Declaration)) + newline));
                foreach (var edit in structEdits.Concat(model.EntryEdits).OrderByDescending(edit => edit.Start))
                    source = source.Remove(edit.Start, edit.Length).Insert(edit.Start, edit.Text);
                // Migrated glue must satisfy the same checks on an exact re-link.
                if (model.EntryEdits.Count != 0) ParseGeometryEntry(Mask(source));
                revised.Add(model.Program, source);
            }
            // The outer linker counts changed physical programs from these proofs.
            var groups = vertexRows.Groups.Concat(geometryRows.Groups).Concat(pixelRows.Groups).ToList();
            foreach (var (model, group) in all.Zip(groups))
            {
                string before = Hash(model.Source), after = Hash(revised[model.Program]);
                foreach (var member in group.Members.Distinct<UnitySerializedSubProgram>(ReferenceEqualityComparer.Instance))
                {
                    var proof = new LegacyDx11GeometrySourceProof { Stage = model.Stage, BlobIndex = member.BlobIndex,
                        BeforeSha256 = before, AfterSha256 = after, ZeroEmissionFromDxbc = model.ZeroEmission is not null };
                    proof.PaddingSemantics.AddRange(model.Padding);
                    result.SourceProofs.Add(proof);
                }
            }
            int changed = LegacyDx11StageRowCanonicalizer.Commit(groups, revised);
            result.Success = true;
            result.Status = changed > 0 ? "SOURCE_INTERFACE_LINKED" : "EXACT_SOURCE_CHAIN_VALIDATED";
            if (hasZeroEmission) result.Evidence = "DXBC_RETURN_ONLY_PROVEN; SOURCE_INTERFACE_ONLY; FXC_UNITY_NOT_RUN";
        }
        catch (Unsupported ex)
        {
            result.Diagnostic = ex.Message;
            // Planned work is not committed evidence. Failure leaves all sources
            // unchanged and every mutation/proof counter empty.
            result.CompatibleTriples = 0; result.AddedPaddingFields = 0;
            result.ReorderedInterfaces = 0; result.PropagatedFlatFields = 0;
            result.SourceProofs.Clear();
        }
        return result;
    }

    // Validate the actual final sources, without rerunning restoration, committing
    // edits or trusting a potentially stale proof keyed only by blob index.
    internal static bool ValidateForScoping(IEnumerable<LegacyDx11VariantRouting.GeometryFamily> families)
    {
        var cache = new Dictionary<(string Stage, string Body), Model>();
        var result = new LegacyDx11GeometryInterfaceLinkResult();
        try
        {
            foreach (var family in families)
            {
                var vertices = Read(family.Vertices, "Vertex");
                var geometries = Read(family.Geometries, "Geometry");
                var fragments = Read(family.Fragments, "Fragment");
                foreach (var geometry in geometries)
                    PlanConsumer(geometry, geometry.Input, vertices, false, false, result);
                foreach (var fragment in fragments)
                    PlanConsumer(fragment, fragment.Input, geometries, true, false, result);
            }
            return cache.Count != 0;
        }
        catch (Unsupported)
        {
            return false;
        }

        List<Model> Read(IEnumerable<UnitySerializedSubProgram> rows, string stage)
        {
            var models = new HashSet<Model>();
            foreach (var row in rows)
            {
                if (!row.Success || row.SourceLanguage != "hlsl" || string.IsNullOrWhiteSpace(row.SourceCode))
                    throw new Unsupported("MISSING_HLSL_SOURCE");
                var key = (stage, row.SourceCode);
                if (!cache.TryGetValue(key, out var model))
                {
                    // Parse validates the entry shape and the reachable stream
                    // emission against the final source. Do not accept a lexical
                    // Append in an unrelated helper or a constant-false branch.
                    model = Parse(row, stage);
                    cache.Add(key, model);
                }
                models.Add(model);
            }
            return models.ToList();
        }
    }

    private static bool SameVariantOrder(List<Model> left, List<Model> right)
        => left.Count == right.Count && left.Zip(right, (a, b) => a.Keywords.SetEquals(b.Keywords)).All(equal => equal);

    private static void PlanZeroEmissionVertex(Model vertex, LegacyDx11ZeroEmissionGeometry.Proof geometry, byte[]? binary, bool allowPadding)
    {
        var rawOutputs = binary is null ? null : LegacyDx11ZeroEmissionGeometry.ReadVertexOutputs(binary);
        var required = geometry.Inputs.Where(input => !input.IsPrimitiveId).ToArray();
        if (rawOutputs is null || rawOutputs.Count != required.Length || vertex.Output.Fields.Count != required.Length
            || !rawOutputs.Zip(required, (output, input) => output.Matches(input)).All(equal => equal))
            throw new Unsupported("UNPROVEN_ZERO_EMISSION_VERTEX_SIGNATURE");

        bool SameDeclaration(Field field, LegacyDx11ZeroEmissionGeometry.Element element)
            => field.Key == (field with { Semantic = element.SourceSemantic }).Key && field.Type == element.Type && field.Mode.Length == 0;
        if (vertex.Output.Fields.Zip(rawOutputs, SameDeclaration).All(equal => equal)) return;
        if (!allowPadding) throw new Unsupported("ZERO_EMISSION_VERTEX_REQUIRES_SIGNATURE_RESTORATION");

        var desired = new List<Field>(rawOutputs.Count);
        foreach (var output in rawOutputs)
        {
            var field = vertex.Output.Fields.SingleOrDefault(f => f.Key == (f with { Semantic = output.EmittedSemantic }).Key);
            if (field is null || field.Type != output.Type || field.Mode.Length != 0)
                throw new Unsupported("UNPROVEN_ZERO_EMISSION_VERTEX_OUTPUT_MAPPING");
            desired.Add(field with { Semantic = output.SourceSemantic });
        }
        SetPlan(vertex, vertex.Output, desired);
    }

    private static void PlanConsumer(Model consumer, Interface input, List<Model> producers, bool rasterEdge, bool allowPadding, LegacyDx11GeometryInterfaceLinkResult result)
    {
        var existing = Fields(consumer, input);
        var rasterInputs = rasterEdge ? existing.Where(IsRasterizerGenerated).ToList() : new List<Field>();
        var consumedInputs = existing.Except(rasterInputs).ToList();
        // Extra system outputs are not padding: SV_Position goes to rasterization,
        // and VS-only array-index outputs do not become synthetic GS inputs.
        var candidates = producers.Select(p =>
        {
            var fields = Fields(p, p.Output);
            if (fields.Any(f => f.System && !consumedInputs.Any(e => e.Key == f.Key)
                && !f.Semantic.Equals("SV_Position", StringComparison.OrdinalIgnoreCase)
                && !f.Semantic.Equals("SV_RenderTargetArrayIndex", StringComparison.OrdinalIgnoreCase)))
                throw new Unsupported("UNSUPPORTED_UNCONSUMED_SYSTEM_SEMANTIC");
            fields = fields.Where(f => !f.System || consumedInputs.Any(e => e.Key == f.Key)).ToList();
            // Producer-only suffixes do not precede any consumed field, and thus
            // need no synthetic consumer declaration. A middle slot is retained.
            int lastConsumed = fields.FindLastIndex(f => consumedInputs.Any(e => e.Key == f.Key));
            return fields.Take(lastConsumed + 1).ToList();
        }).ToList();
        string Layout(List<Field> fields) => String.Join("|", fields.Select(f => f.Key + ":" + f.Type + ":" + f.Mode));
        if (candidates.Select(Layout).Distinct(StringComparer.Ordinal).Count() != 1)
            throw new Unsupported("VARIANT_FAMILY_LAYOUT_CONFLICT: " + consumer.Stage + " blob " + consumer.Program.BlobIndex);
        List<Field> producer = candidates[0];
        var desired = new List<Field>();
        var names = existing.Select(x => x.Name).ToHashSet(StringComparer.Ordinal);
        foreach (Field field in producer)
        {
            Field? target = consumedInputs.SingleOrDefault(x => x.Key == field.Key);
            if (target == null)
            {
                if (field.System) throw new Unsupported("UNSUPPORTED_SYSTEM_PADDING: " + field.Key);
                if (!allowPadding) throw new Unsupported("PRODUCER_SLOT_ABSENT_FROM_CONSUMER: " + field.Key);
                string name = "_ruri_geometry_padding_" + field.Key;
                if (!names.Add(name) || Regex.IsMatch(consumer.Mask, @"\b" + Regex.Escape(name) + @"\b"))
                    throw new Unsupported("PADDING_NAME_COLLISION");
                target = field with { Name = name };
                desired.Add(target);
                consumer.Padding.Add(field.Key);
                result.AddedPaddingFields++;
                continue;
            }
            if (target.Type != field.Type) throw new Unsupported("INCOMPATIBLE_FIELD_TYPE: " + field.Key + " " + field.Type + "->" + target.Type);
            if (rasterEdge && NormalizeMode(target.Mode) != NormalizeMode(field.Mode))
                throw new Unsupported("INCOMPATIBLE_INTERPOLATION: " + field.Key);
            desired.Add(target);
        }
        desired.AddRange(rasterInputs);
        if (existing.Any(x => !desired.Any(d => d.Key == x.Key))) throw new Unsupported("CONSUMER_FIELD_HAS_NO_PRODUCER");
        if (existing.Select(x => x.Key).SequenceEqual(desired.Select(x => x.Key))) return;
        if (!allowPadding) throw new Unsupported("INTERFACE_ORDER_MISMATCH");
        if (existing.Count == desired.Count) result.ReorderedInterfaces++;
        SetPlan(consumer, input, desired);
    }
    private static List<Field> Fields(Model model, Interface region) => model.Plans.FirstOrDefault(x => x.Region == region).Fields ?? region.Fields;
    private static void ReplacePlannedField(Model model, Interface region, Field field)
        => SetPlan(model, region, Fields(model, region).Select(x => x.Key == field.Key ? field : x).ToList());
    private static void SetPlan(Model model, Interface region, List<Field> fields)
    {
        model.Plans.RemoveAll(x => x.Region == region);
        model.Plans.Add((region, fields));
    }
    private static string NormalizeMode(string mode) => mode.Length == 0 || mode == "linear" ? "linear" : mode;
    private static bool IsRasterizerGenerated(Field field) =>
        (field.Semantic.Equals("SV_IsFrontFace", StringComparison.OrdinalIgnoreCase) && field.Type == "bool") ||
        (field.Semantic.Equals("SV_SampleIndex", StringComparison.OrdinalIgnoreCase) && field.Type == "uint") ||
        (field.Semantic.Equals("SV_Coverage", StringComparison.OrdinalIgnoreCase) && field.Type == "uint") ||
        (field.Semantic.Equals("SV_Position", StringComparison.OrdinalIgnoreCase) && field.Type == "float4");
    private static HashSet<ushort> Shared(List<Model> first, List<Model> second)
    {
        var set = first.SelectMany(x => x.Keywords).ToHashSet(); set.IntersectWith(second.SelectMany(x => x.Keywords)); return set;
    }
    private static bool Compatible(Model a, Model b, HashSet<ushort> shared) => shared.All(k => a.Keywords.Contains(k) == b.Keywords.Contains(k));
    private static Model Parse(UnitySerializedSubProgram program, string stage, bool allowPadding = false, byte[]? binary = null)
    {
        if (!program.Success || program.SourceLanguage != "hlsl" || String.IsNullOrWhiteSpace(program.SourceCode)) throw new Unsupported("MISSING_HLSL_SOURCE");
        if (program.KeywordIndices.Count != program.KeywordIndices.Distinct().Count()) throw new Unsupported("DUPLICATE_KEYWORD_INDEX");
        var model = new Model { Program = program, Stage = stage, Source = program.SourceCode!, Keywords = program.KeywordIndices.ToHashSet() };
        if (stage == "Geometry" && binary is not null && LegacyDx11ZeroEmissionGeometry.Restore(binary) is { } proof)
        {
            if (!allowPadding && model.Source != proof.Source)
                throw new Unsupported("ZERO_EMISSION_GEOMETRY_REQUIRES_RESTORATION");
            model.ZeroEmission = proof;
            return model;
        }
        model.Mask = Mask(model.Source);
        model.Input = ParseInterface(model.Mask, "SPIRV_Cross_Input");
        model.Output = ParseInterface(model.Mask, "SPIRV_Cross_Output");
        ValidateInterfaceUses(model.Mask);
        foreach (Field field in model.Output.Fields.Where(f => f.System)) ValidateSystem(field, stage, false);
        if (stage == "Geometry")
        {
            var entry = ParseGeometryEntry(model.Mask);
            if (!model.Output.Fields.Any(f => f.Semantic.Equals("SV_Position", StringComparison.OrdinalIgnoreCase) && f.Type == "float4"))
                throw new Unsupported("MISSING_GEOMETRY_SV_POSITION");
            if (Regex.IsMatch(model.Mask, @"\b" + StreamPattern + @"\s*<\s*(?!SPIRV_Cross_Output\s*>)[A-Za-z_]\w*"))
                throw new Unsupported("UNSUPPORTED_GEOMETRY_STREAM_TOPOLOGY");
            PlanPrimitiveIdInput(model, entry, allowPadding);
            new GeometryEmission(model.Mask, entry.Signature).RequireReachableAppend();
        }
        else if (Regex.Matches(model.Mask, @"\bSPIRV_Cross_Output\s+main\(\s*SPIRV_Cross_Input\s+stage_input\s*\)\s*\{").Count != 1)
            throw new Unsupported("UNSUPPORTED_ENTRY_SHAPE: " + stage);
        foreach (Field field in Fields(model, model.Input).Where(f => f.System)) ValidateSystem(field, stage, true);
        return model;
    }

    private sealed record GeometryEntry(Match Signature, bool HasPrimitive, int AfterSystemCopies,
        IReadOnlySet<string> ParameterNames, IReadOnlySet<string> CopyTargets);

    private static GeometryEntry ParseGeometryEntry(string mask)
    {
        const string signature = @"\bvoid\s+main\s*\(\s*triangle\s+SPIRV_Cross_Input\s+stage_input\s*\[\s*3\s*\]"
            + @"\s*,\s*inout\s+(?<kind>" + StreamPattern + @")\s*<\s*SPIRV_Cross_Output\s*>\s+(?<stream>[A-Za-z_]\w*)"
            + @"(?<extra>[^(){};]*)\)\s*\{";
        var entry = Regex.Match(mask, signature);
        if (!entry.Success || Regex.Matches(mask, @"\bvoid\s+main\s*\(").Count != 1
            || !HlslGeometrySystemInputs.AtTopLevel(mask, entry.Index))
            throw new Unsupported("UNSUPPORTED_GEOMETRY_ENTRY: expected one triangle[3] input and output stream");
        try
        {
            var (_, max, instances) = HlslGeometrySystemInputs.ReadAttributes(mask, entry.Index);
            // A detached attribute elsewhere must not masquerade as an entry attribute.
            if (max > 1024 || Regex.Matches(mask, @"\[\s*(?:instance|maxvertexcount)\s*\(",
                RegexOptions.IgnoreCase | RegexOptions.CultureInvariant).Count != (instances.HasValue ? 2 : 1))
                throw new Unsupported("UNSUPPORTED_GEOMETRY_ENTRY: invalid geometry attributes");
        }
        catch (InvalidOperationException ex)
        {
            throw new Unsupported("UNSUPPORTED_GEOMETRY_ENTRY: " + ex.Message);
        }

        // These inputs are per primitive/invocation. They never participate
        // in the VS -> GS array layout or the padding plan.
        int cursor = entry.Index + entry.Length;
        var semantics = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var names = new HashSet<string>(StringComparer.Ordinal) { "stage_input", entry.Groups["stream"].Value };
        var targets = new HashSet<string>(StringComparer.Ordinal);
        var extra = entry.Groups["extra"].Value.Split(',');
        if (!string.IsNullOrWhiteSpace(extra[0]) || names.Count != 2)
            throw new Unsupported("UNSUPPORTED_GEOMETRY_ENTRY: malformed stream parameter");
        foreach (string segment in extra.Skip(1))
        {
            var parameter = Regex.Match(segment,
                @"\A\s*(?<type>u?int)\s+(?<name>[A-Za-z_]\w*)\s*:\s*(?<sem>(?i:SV_PrimitiveID|SV_GSInstanceID))\s*\z");
            string name = parameter.Groups["name"].Value, semantic = parameter.Groups["sem"].Value;
            string type = parameter.Groups["type"].Value;
            bool primitive = semantic.Equals(PrimitiveIdSemantic, StringComparison.OrdinalIgnoreCase);
            if (!parameter.Success || !semantics.Add(semantic) || !names.Add(name) || primitive && type != "uint")
                throw new Unsupported("UNSUPPORTED_GEOMETRY_ENTRY: invalid or duplicate system input");

            // Restore emits a unique static scalar and a leading copy for
            // each parameter. A signed primitive uses asint to keep its bits.
            string value = primitive ? $@"(?:{name}|(?<cast>asint)\s*\(\s*{name}\s*\))" : name;
            var copy = new Regex($@"\G\s*(?<target>[A-Za-z_]\w*)\s*=\s*{value}\s*;").Match(mask, cursor);
            string target = copy.Groups["target"].Value;
            if (copy.Groups["cast"].Success) type = "int";
            var declarations = Regex.Matches(mask, $@"\bstatic\s+{type}\s+{target}\s*(?:=\s*0u?\s*)?;");
            if (!copy.Success || names.Contains(target) || !targets.Add(target)
                || declarations.Count != 1 || declarations[0].Index >= entry.Index
                || !HlslGeometrySystemInputs.AtTopLevel(mask, declarations[0].Index)
                || Regex.Matches(mask, $@"\b{name}\b").Count != 2)
                throw new Unsupported("UNSUPPORTED_GEOMETRY_SYSTEM_INPUT_GLUE");
            cursor += copy.Length;
        }
        return new GeometryEntry(entry, semantics.Contains(PrimitiveIdSemantic), cursor, names, targets);
    }

    // Only aliases of the entry stream cross call boundaries. Ordinary parameters
    // remain runtime unknowns. The worklist also handles forward calls and cycles.
    private sealed class GeometryEmission
    {
        private static readonly Regex Token = new(
            @"[A-Za-z_]\w*|0[xX][\da-fA-F]+[uUlL]*|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?[fFhHuUlL]*|"
            + @"==|!=|<=|>=|&&|\|\||<<|>>|->|\+\+|--|\+=|-=|\*=|/=|%=|&=|\|=|\^=|::|\S",
            RegexOptions.CultureInvariant);
        private readonly string[] _tokens;
        private readonly int[] _pair;
        private readonly string _kind;
        private sealed record Function(int BodyOpen, string?[] StreamParameters);
        private readonly Dictionary<string, List<Function>> _functions = new(StringComparer.Ordinal);
        private readonly Queue<(int BodyOpen, HashSet<string> Bindings)> _pending = new();
        private HashSet<string> _bindings = new(StringComparer.Ordinal);
        private bool _emitted;

        public GeometryEmission(string mask, Match entry)
        {
            _kind = entry.Groups["kind"].Value;
            var tokens = new List<string>();
            int main = -1;
            foreach (var match in Token.EnumerateMatches(mask))
            {
                if (match.Index == entry.Index + entry.Length - 1) main = tokens.Count;
                tokens.Add(mask.Substring(match.Index, match.Length));
            }
            _tokens = tokens.ToArray();
            _pair = new int[_tokens.Length];
            var stack = new Stack<int>();
            for (int i = 0; i < _tokens.Length; i++)
            {
                if (_tokens[i] is "(" or "[" or "{") stack.Push(i);
                if (_tokens[i] is not (")" or "]" or "}")) continue;
                if (!stack.TryPop(out int open) || (_tokens[open], _tokens[i]) is not (("(", ")") or ("[", "]") or ("{", "}")))
                    throw new Unsupported("UNPROVEN_GEOMETRY_ENTRY_BRACES");
                _pair[open] = i;
                _pair[i] = open;
            }
            if (stack.Count != 0 || main < 0) throw new Unsupported("UNPROVEN_GEOMETRY_ENTRY_BRACES");
            IndexFunctions();
            _pending.Enqueue((main, [entry.Groups["stream"].Value]));
        }

        private void IndexFunctions()
        {
            for (int body = 0; body < _tokens.Length; body++)
            {
                if (_tokens[body] != "{") continue;
                // Only top-level return-type/name/parameter-list prefixes define functions.
                // Skip structs, initializers and cbuffer/tbuffer ': register(...)' blocks.
                if (body > 0 && _tokens[body - 1] == ")")
                {
                    int open = _pair[body - 1];
                    if (open >= 2 && Identifier(_tokens[open - 2]) && Identifier(_tokens[open - 1])
                        && _tokens[open - 1] != "register")
                        IndexFunction(_tokens[open - 1], open, body);
                }
                body = _pair[body];
            }
        }

        private static bool Identifier(string token) => char.IsAsciiLetter(token[0]) || token[0] == '_';

        private void IndexFunction(string name, int open, int body)
        {
            var args = SplitArguments(open);
            var streams = new string?[args.Count];
            for (int i = 0; i < args.Count; i++)
            {
                var (start, end) = args[i];
                if (_tokens.AsSpan(start, end - start) is ["inout", var kind, "<", "SPIRV_Cross_Output", ">", var formal]
                    && kind == _kind && Identifier(formal)) streams[i] = formal;
            }
            if (streams.All(s => s == null)) return;
            if (!_functions.TryGetValue(name, out var list)) _functions[name] = list = [];
            list.Add(new(body, streams));
        }

        // Mask hides delimiters inside quoted literals. Only (), [] and {} nest here.
        // Comparisons and shifts never change the argument boundaries.
        private List<(int Start, int End)> SplitArguments(int open, string separator = ",")
        {
            var args = new List<(int, int)>();
            int start = open + 1, close = _pair[open];
            if (start == close) return args;
            for (int i = start; i < close; i++)
            {
                if (_tokens[i] is "(" or "[" or "{") i = _pair[i];
                else if (_tokens[i] == separator)
                {
                    args.Add((start, i));
                    start = i + 1;
                }
            }
            args.Add((start, close));
            return args;
        }

        public void RequireReachableAppend()
        {
            var visited = new HashSet<(int BodyOpen, string Bindings)>();
            while (_pending.TryDequeue(out var call))
            {
                _bindings = call.Bindings;
                if (!visited.Add((call.BodyOpen, string.Join(",", _bindings.Order(StringComparer.Ordinal))))) continue;
                Block(call.BodyOpen + 1, _pair[call.BodyOpen]);
            }
            if (!_emitted) throw new Unsupported("UNPROVEN_GEOMETRY_EMISSION");
        }

        private void Inspect(int start, int end)
        {
            for (int i = start; i + 1 < end; i++)
            {
                if (i > start && _tokens[i - 1] is "." or "->" or "::") continue;
                if (i + 3 < end && _tokens[i + 1] == "." && _tokens[i + 2] == "Append" && _tokens[i + 3] == "("
                    && _pair[i + 3] > i + 4 && _bindings.Contains(_tokens[i])) _emitted = true;
                if (_tokens[i + 1] != "(" || !_functions.TryGetValue(_tokens[i], out var functions)) continue;
                var args = SplitArguments(i + 1);
                var positions = new List<int>();
                for (int j = 0; j < args.Count; j++)
                {
                    var (first, last) = args[j];
                    StripParentheses(ref first, ref last);
                    if (first + 1 == last && _bindings.Contains(_tokens[first])) positions.Add(j);
                }
                if (positions.Count == 0) continue;
                Function? target = null;
                foreach (var function in functions)
                {
                    var parameters = function.StreamParameters;
                    if (parameters.Length != args.Count || positions.Any(p => parameters[p] == null)) continue;
                    if (target != null) throw new Unsupported("UNPROVEN_GEOMETRY_EMISSION_AMBIGUOUS_CALL: " + _tokens[i]);
                    target = function;
                }
                if (target != null)
                    _pending.Enqueue((target.BodyOpen, positions.Select(p => target.StreamParameters[p]!).ToHashSet(StringComparer.Ordinal)));
            }
        }

        // A statement can have multiple exits when its condition is dynamic. Return
        // has no local successor. Loops and switches consume their own breaks.
        [Flags]
        private enum Flow { None = 0, Next = 1, Break = 2, Continue = 4 }

        private Flow Block(int start, int end)
        {
            Flow flow = Flow.Next;
            while (start < end && flow.HasFlag(Flow.Next))
                flow = (flow & ~Flow.Next) | Statement(ref start, end, true);
            return flow;
        }

        // Consume exactly one statement even on a dead edge, so dangling else and
        // the first live statement after an unbraced branch retain their scopes.
        private Flow Statement(ref int pos, int end, bool live)
        {
            while (pos < end && _tokens[pos] == "[") pos = _pair[pos] + 1;
            if (pos >= end) throw new Unsupported("UNPROVEN_GEOMETRY_EMISSION_STATEMENT");
            int start = pos;
            string keyword = _tokens[pos++];
            if (keyword == "{")
            {
                pos = _pair[start] + 1;
                return live ? Block(start + 1, pos - 1) : Flow.None;
            }
            if (keyword is "if" or "while" or "for" or "switch")
            {
                int open = pos;
                if (open >= end || _tokens[open] != "(") throw new Unsupported("UNPROVEN_GEOMETRY_EMISSION_CONDITION");
                int close = _pair[open];
                pos = close + 1;
                if (keyword == "switch")
                {
                    if (pos >= end || _tokens[pos] != "{") throw new Unsupported("UNPROVEN_GEOMETRY_EMISSION_SWITCH");
                    int body = pos;
                    pos = _pair[body] + 1;
                    if (!live) return Flow.None;
                    Inspect(open + 1, close);
                    return Switch(body, Constant(open + 1, close));
                }
                int first = open + 1, last = close;
                if (keyword == "for")
                {
                    var clauses = SplitArguments(open, ";");
                    if (clauses.Count != 3) throw new Unsupported("UNPROVEN_GEOMETRY_EMISSION_FOR");
                    (first, last) = clauses[1];
                }
                if (live) Inspect(open + 1, last);
                bool? condition = first == last ? true : Truth(Constant(first, last));
                Flow bodyFlow = Statement(ref pos, end, live && condition != false);
                if (keyword == "if")
                {
                    Flow alternative = Flow.Next;
                    if (pos < end && _tokens[pos] == "else")
                    {
                        pos++;
                        alternative = Statement(ref pos, end, live && condition != true);
                    }
                    return condition switch { true => bodyFlow, false => alternative, null => bodyFlow | alternative };
                }
                if (live && keyword == "for" && condition != false && (bodyFlow & (Flow.Next | Flow.Continue)) != 0)
                    Inspect(last + 1, close);
                return condition != true || bodyFlow.HasFlag(Flow.Break) ? Flow.Next : Flow.None;
            }
            if (keyword == "do")
            {
                Flow body = Statement(ref pos, end, live);
                if (pos + 1 >= end || _tokens[pos] != "while" || _tokens[pos + 1] != "(")
                    throw new Unsupported("UNPROVEN_GEOMETRY_EMISSION_DO");
                int open = pos + 1;
                int close = _pair[open];
                pos = close + 1;
                if (pos >= end || _tokens[pos] != ";")
                    throw new Unsupported("UNPROVEN_GEOMETRY_EMISSION_DO");
                pos++;
                bool repeats = (body & (Flow.Next | Flow.Continue)) != 0;
                if (live && repeats) Inspect(open + 1, close);
                return body.HasFlag(Flow.Break) || repeats && Truth(Constant(open + 1, close)) != true ? Flow.Next : Flow.None;
            }
            pos = start;
            while (pos < end && _tokens[pos] != ";")
                pos = _tokens[pos] is "(" or "[" or "{" ? _pair[pos] + 1 : pos + 1;
            if (pos == end) throw new Unsupported("UNPROVEN_GEOMETRY_EMISSION_STATEMENT");
            if (live) Inspect(start, pos);
            pos++;
            return keyword switch
            {
                "break" => Flow.Break, "continue" => Flow.Continue, "return" or "discard" => Flow.None, _ => Flow.Next,
            };
        }

        private Flow Switch(int open, double? selector)
        {
            // Resolve the dispatch before scanning bodies: default may precede the
            // matching label. An unknown selector can enter at any label.
            var labels = new List<(int Label, int Start)>();
            int match = -1, fallback = -1, end = _pair[open];
            for (int i = open + 1; i < end; i++)
            {
                if (_tokens[i] is "(" or "[" or "{") { i = _pair[i]; continue; }
                if (_tokens[i] is not ("case" or "default")) continue;
                int label = i;
                while (i < end && _tokens[i] != ":") i++;
                if (i == end) throw new Unsupported("UNPROVEN_GEOMETRY_EMISSION_SWITCH");
                if (_tokens[label] == "default") fallback = labels.Count;
                else if (Constant(label + 1, i) is not double value) selector = null;
                else if (value == selector) match = labels.Count;
                labels.Add((label, i + 1));
            }
            int selected = match >= 0 ? match : fallback;
            Flow exits = selected < 0 ? Flow.Next : Flow.None;
            bool fallThrough = false;
            for (int i = 0; i < labels.Count; i++)
            {
                if (selector != null && i != selected && !fallThrough) continue;
                Flow flow = Block(labels[i].Start, i + 1 < labels.Count ? labels[i + 1].Label : end);
                if (flow.HasFlag(Flow.Break)) exits |= Flow.Next;
                exits |= flow & Flow.Continue;
                fallThrough = flow.HasFlag(Flow.Next);
            }
            return fallThrough ? exits | Flow.Next : exits;
        }

        private void StripParentheses(ref int start, ref int end)
        {
            while (start < end && _tokens[start] == "(" && _pair[start] == end - 1)
            {
                start++;
                end--;
            }
        }

        private static bool? Truth(double? number) => number.HasValue ? number != 0 : null;
        private static double? Scalar(bool? truth) => truth switch { true => 1, false => 0, null => null };

        // Fold complete scalar expressions only. Split at the rightmost operator
        // of lowest precedence. Unknown operands keep runtime branches reachable.
        private double? Constant(int start, int end)
        {
            StripParentheses(ref start, ref end);
            if (start >= end) return null;
            if (start + 1 == end)
            {
                string token = _tokens[start];
                if (token == "true") return 1;
                if (token == "false") return 0;
                if (token.StartsWith("0x", StringComparison.OrdinalIgnoreCase))
                    return uint.TryParse(token[2..].TrimEnd('u', 'U', 'l', 'L'), NumberStyles.HexNumber,
                        CultureInfo.InvariantCulture, out uint hex) ? hex : null;
                return double.TryParse(token.TrimEnd('u', 'U', 'l', 'L', 'f', 'F', 'h', 'H'), NumberStyles.Float,
                    CultureInfo.InvariantCulture, out double number) && double.IsFinite(number) ? number : null;
            }
            int split = -1, precedence = int.MaxValue;
            for (int i = start; i < end; i++)
            {
                if (_tokens[i] is "(" or "[" or "{") { i = _pair[i]; continue; }
                int rank = _tokens[i] switch
                {
                    "||" => 1, "&&" => 2, "==" or "!=" => 3, "<" or ">" or "<=" or ">=" => 4,
                    "?" or ":" or "," or "=" => 0, _ => -1,
                };
                if (rank == 0) return null;
                if (rank > 0 && rank <= precedence) (split, precedence) = (i, rank);
            }
            if (split < 0)
                return _tokens[start] switch
                {
                    "!" => Scalar(!Truth(Constant(start + 1, end))),
                    "-" => -Constant(start + 1, end), "+" => Constant(start + 1, end), _ => null,
                };
            double? left = Constant(start, split), right = Constant(split + 1, end);
            if (_tokens[split] == "&&") return Scalar(Truth(left) & Truth(right));
            if (_tokens[split] == "||") return Scalar(Truth(left) | Truth(right));
            if (left == null || right == null) return null;
            return Scalar(_tokens[split] switch
            {
                "==" => left == right, "!=" => left != right,
                "<" => left < right, ">" => left > right, "<=" => left <= right, ">=" => left >= right,
                _ => null,
            });
        }
    }

    private static void PlanPrimitiveIdInput(Model model, GeometryEntry entry, bool allowPadding)
    {
        Field? field = model.Input.Fields.SingleOrDefault(f => f.Semantic.Equals(PrimitiveIdSemantic, StringComparison.OrdinalIgnoreCase));
        if (field is null) return;
        if (entry.HasPrimitive || field.Type != "uint" || field.Mode.Length != 0)
            throw new Unsupported("UNSUPPORTED_GEOMETRY_PRIMITIVE_ID_INPUT");
        if (!allowPadding)
            throw new Unsupported("PRIMITIVE_ID_REQUIRES_STANDALONE_INPUT");

        string name = Regex.Escape(field.Name);
        var declarations = Regex.Matches(model.Mask[..model.Input.Start], @"(?m)^[ \t]*static[ \t]+uint[ \t]+" + name + @"[ \t]*;");
        var assignment = new Regex(@"\G\s*" + name + @"\s*=\s*(?<value>stage_input\s*\.\s*" + name + @")\s*;")
            .Match(model.Mask, entry.AfterSystemCopies);
        if (entry.ParameterNames.Contains(field.Name) || entry.CopyTargets.Contains(field.Name)
            || declarations.Count != 1 || !assignment.Success
            || Regex.Matches(model.Mask, @"\.\s*" + name + @"\b").Count != 1
            || Regex.IsMatch(model.Mask, @"\b" + PrimitiveIdParameter + @"\b"))
            throw new Unsupported("UNSUPPORTED_GEOMETRY_PRIMITIVE_ID_GLUE");
        string beforeDeclaration = model.Mask[..declarations[0].Index];
        if (beforeDeclaration.Count(c => c == '{') != beforeDeclaration.Count(c => c == '}'))
            throw new Unsupported("UNSUPPORTED_GEOMETRY_PRIMITIVE_ID_GLUE");

        // DX11 delivers this per-primitive value separately from the VS vertex array.
        SetPlan(model, model.Input, model.Input.Fields.Where(f => f != field).ToList());
        Group extra = entry.Signature.Groups["extra"];
        Group value = assignment.Groups["value"];
        model.EntryEdits.Add((extra.Index + extra.Length, 0, ", uint " + PrimitiveIdParameter + " : " + PrimitiveIdSemantic));
        model.EntryEdits.Add((value.Index, value.Length, PrimitiveIdParameter));
    }

    private static void ValidateSystem(Field field, string stage, bool input)
    {
        string semantic = Regex.Replace(field.Semantic.ToUpperInvariant(), @"\d+$", "");
        bool floats = Regex.IsMatch(field.Type, @"\Afloat[1-4]?\z");
        bool allowed = (stage, input, semantic) switch
        {
            ("Vertex", true, "SV_VERTEXID" or "SV_INSTANCEID") => field.Type == "uint",
            ("Fragment", true, "SV_ISFRONTFACE") => field.Type == "bool",
            ("Fragment", true, "SV_SAMPLEINDEX" or "SV_COVERAGE") => field.Type == "uint",
            ("Fragment", false, "SV_TARGET") => floats,
            ("Fragment", false, "SV_DEPTH" or "SV_DEPTHGREATEREQUAL" or "SV_DEPTHLESSEQUAL") => field.Type == "float",
            (_, _, "SV_POSITION") => field.Type == "float4" && !(stage == "Fragment" && !input),
            (_, _, "SV_RENDERTARGETARRAYINDEX" or "SV_VIEWPORTARRAYINDEX") => field.Type == "uint" && !(stage == "Vertex" && input),
            ("Geometry", false, "SV_PRIMITIVEID") or ("Fragment", true, "SV_PRIMITIVEID") => field.Type == "uint",
            (_, _, "SV_CLIPDISTANCE" or "SV_CULLDISTANCE") => floats && !(stage == "Vertex" && input) && !(stage == "Fragment" && !input),
            _ => false,
        };
        if (!allowed) throw new Unsupported("UNSUPPORTED_SYSTEM_SEMANTIC_OR_TYPE: " + stage + ":" + (input ? "input:" : "output:") + field.Semantic);
    }
    private static void ValidateInterfaceUses(string source)
    {
        // Struct layout edits are sound only for the decompiler's named-member
        // subset. Positional initializers/casts and buffer-backed interface
        // layouts need an IR proof; their source text staying equal is insufficient.
        const string type = @"SPIRV_Cross_(?:Input|Output)";
        string body = Regex.Replace(source, @"\bstruct\s+" + type + @"\s*\{[^{}]*\}\s*;", m => new string(m.Value.Select(c => c == '\r' || c == '\n' ? c : ' ').ToArray()));
        // Alias resolution is outside the restricted named-member proof. Reject
        // aliases before their later aggregate/buffer use can hide the type.
        if (Regex.IsMatch(body, @"\btypedef\b[^;{}]*\b" + type + @"\b"))
            throw new Unsupported("UNSUPPORTED_INTERFACE_TYPEDEF_ALIAS");
        if (Regex.IsMatch(body, @"\(\s*" + type + @"\s*\)|\b" + type + @"\s*\(|\b" + type + @"\s+[A-Za-z_]\w*\s*\{"))
            throw new Unsupported("UNSUPPORTED_INTERFACE_POSITIONAL_CAST_OR_INITIALIZER");
        foreach (Match declaration in Regex.Matches(body, @"\b" + type + @"\s+(?<name>[A-Za-z_]\w*)(?:\s*\[[^\]\r\n]+\])?"))
        {
            string name = Regex.Escape(declaration.Groups["name"].Value);
            if (Regex.IsMatch(body, @"\b" + name + @"(?:\s*\[[^\]\r\n]+\])?\s*=\s*\{"))
                throw new Unsupported("UNSUPPORTED_INTERFACE_POSITIONAL_INITIALIZER");
            if (Regex.IsMatch(body, @"\b(?:asfloat|asuint|asint)\s*\(\s*" + name + @"(?:\s*\[[^\]\r\n]+\])?\s*[,)]"))
                throw new Unsupported("UNSUPPORTED_INTERFACE_BITCAST");
        }
        foreach (Match generic in Regex.Matches(body, @"\b(?<container>[A-Za-z_]\w*)\s*<\s*SPIRV_Cross_(?<kind>Input|Output)\s*>"))
            if (!Regex.IsMatch(generic.Groups["container"].Value, @"\A" + StreamPattern + @"\z") || generic.Groups["kind"].Value != "Output")
                throw new Unsupported("UNSUPPORTED_BUFFER_BACKED_INTERFACE_LAYOUT");
    }
    private static Interface ParseInterface(string source, string name)
    {
        var matches = Regex.Matches(source, @"\bstruct\s+" + name + @"\s*\{(?<body>[^{}]*)\}\s*;");
        if (matches.Count != 1) throw new Unsupported("UNSUPPORTED_INTERFACE_STRUCT: " + name);
        Group body = matches[0].Groups["body"];
        var region = new Interface { Start = body.Index, Length = body.Length };
        var keys = new HashSet<string>(StringComparer.Ordinal);
        var names = new HashSet<string>(StringComparer.Ordinal);
        foreach (string line in body.Value.Replace("\r", "").Split('\n'))
        {
            if (String.IsNullOrWhiteSpace(line)) continue;
            Match match = FieldPattern.Match(line);
            if (!match.Success) throw new Unsupported("UNSUPPORTED_INTERFACE_FIELD");
            var field = new Field(match.Groups["name"].Value, match.Groups["sem"].Value, match.Groups["type"].Value, Regex.Replace(match.Groups["mode"].Value.Trim(), @"\s+", " "));
            string digits = Regex.Match(field.Semantic, @"\d+$").Value;
            if (digits.Length != 0 && !UInt64.TryParse(digits, NumberStyles.None, CultureInfo.InvariantCulture, out _))
                throw new Unsupported("UNSUPPORTED_SEMANTIC_INDEX");
            if (!keys.Add(field.Key)) throw new Unsupported("DUPLICATE_SEMANTIC: " + field.Key);
            if (!names.Add(field.Name)) throw new Unsupported("DUPLICATE_INTERFACE_FIELD_NAME");
            var modes = field.Mode.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (modes.Length != modes.Distinct().Count() || modes.Count(m => m is "linear" or "noperspective" or "nointerpolation") > 1
                || (modes.Contains("centroid") && modes.Contains("sample"))
                || (modes.Contains("nointerpolation") && modes.Length != 1))
                throw new Unsupported("CONTRADICTORY_INTERPOLATION_MODIFIERS");
            region.Fields.Add(field);
        }
        return region;
    }
    private static string Hash(string source) => Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(source))).ToLowerInvariant();
    private static string Mask(string source)
    {
        try
        {
            return HlslGeometrySystemInputs.Mask(source, lineDirectivesOnly: true);
        }
        catch (InvalidOperationException ex)
        {
            throw new Unsupported("UNSUPPORTED_GEOMETRY_SOURCE: " + ex.Message);
        }
    }
}
