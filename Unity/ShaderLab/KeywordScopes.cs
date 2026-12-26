using static Ruri.ShaderTools.Unity.ShaderLab.ShaderLabKeywordScopeDecision;

namespace Ruri.ShaderTools.Unity.ShaderLab;

/// <summary>
/// Shader-wide global override policy. Stage visibility and variant retention are separate decisions.
/// A broken index table must not give the same symbol different scopes in different passes.
/// </summary>
internal sealed class KeywordScopes
{
    public List<string> Names { get; }
    private readonly Dictionary<string, byte>? _flags;
    private readonly ShaderLabKeywordScopeDecision _fallback;

    public KeywordScopes(UnitySerializedShader shader)
    {
        Names = shader.KeywordNames ?? [];
        if (Names.Count == 0)
        {
            _fallback = LegacyNames;
            return;
        }
        if (shader.KeywordFlags is not { Count: > 0 } flags)
        {
            _fallback = MissingFlags;
            return;
        }
        if (flags.Count != Names.Count)
        {
            _fallback = LengthMismatch;
            return;
        }

        var table = new Dictionary<string, byte>(Names.Count, StringComparer.Ordinal);
        for (int i = 0; i < Names.Count; i++)
        {
            // Never apply flags to a synthetic KEYWORD_n or a sanitized alias.
            string name = Names[i];
            if (string.IsNullOrWhiteSpace(name) || !LegacyDx11VariantRouting.IsVariantMacro(name))
            {
                _fallback = InvalidName;
                return;
            }
            if (!table.TryAdd(name, flags[i]))
            {
                _fallback = DuplicateName;
                return;
            }
        }

        if (ValidateIndices(shader, Names.Count) is { } failure)
        {
            _fallback = failure;
            return;
        }
        _flags = table;
    }

    private static ShaderLabKeywordScopeDecision? ValidateIndices(UnitySerializedShader shader, int count)
    {
        // Match the rows consumed by VariantChainWriter. UsePass has no declarations here.
        var seen = new HashSet<ushort>();
        foreach (var subShader in shader.SubShaders)
        foreach (var pass in subShader.Passes)
        {
            if (!string.IsNullOrWhiteSpace(pass.UseName)) continue;
            foreach (var (_, slot) in pass.EnumerateProgramSlots())
            foreach (var row in slot.SubPrograms)
            {
                seen.Clear();
                foreach (ushort index in row.KeywordIndices)
                {
                    if (index >= count) return IndexOutOfRange;
                    if (!seen.Add(index)) return DuplicateIndex;
                }
            }
        }
        return null;
    }

    public ShaderLabKeywordScopeDecision Resolve(string name, out byte? raw)
    {
        raw = null;
        if (_flags is null) return _fallback;
        if (!_flags.TryGetValue(name, out byte value)) return InvalidName;
        raw = value;
        var flags = (SerializedKeywordFlags)value;
        if ((flags & ~(SerializedKeywordFlags.Local | SerializedKeywordFlags.Dynamic)) != 0) return UnknownFlags;
        if ((flags & SerializedKeywordFlags.Dynamic) != 0) return Dynamic;
        if ((flags & SerializedKeywordFlags.Local) == 0) return Global;
        return IsEngineKeyword(name) ? BuiltIn : Local;
    }

    // Unity Built-in render-path keywords can be driven per draw, even when only one
    // stage sees them. Veto corrupt Local flags without changing stage projection.
    private static bool IsEngineKeyword(string name)
        => KeywordSymbols.IsStageProtected(name)
            || name is "DIRECTIONAL" or "POINT" or "SPOT" or "POINT_COOKIE" or "DIRECTIONAL_COOKIE"
                or "VERTEXLIGHT_ON" or "SOFTPARTICLES_ON" or "PROCEDURAL_ON" or "EDITOR_VISUALIZATION"
                or "BILLBOARD_FACE_CAMERA_POS" or "LIGHT_PROBE_PROXY_VOLUME"
            || name.StartsWith("SHADOWS_", StringComparison.Ordinal)
            || name.StartsWith("FOG_", StringComparison.Ordinal)
            || name.StartsWith("LIGHTPROBE_", StringComparison.Ordinal)
            || name.StartsWith("LIGHTMAP_", StringComparison.Ordinal)
            || name.StartsWith("DIRLIGHTMAP_", StringComparison.Ordinal)
            || name.StartsWith("DYNAMICLIGHTMAP_", StringComparison.Ordinal)
            || name.StartsWith("LOD_FADE_", StringComparison.Ordinal);
}
