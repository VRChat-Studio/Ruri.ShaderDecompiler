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
            if (!LegacyDx11VariantRouting.IsVariantMacro(name))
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
        // Match the rows consumed by VariantChainWriter. UsePass and GrabPass have no declarations here.
        var seen = new HashSet<ushort>();
        foreach (var subShader in shader.SubShaders)
        foreach (var pass in subShader.Passes)
        {
            if (pass.Type == (int)UnitySerializedPassType.GrabPass || !string.IsNullOrWhiteSpace(pass.UseName)) continue;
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
        return EngineKeywords.Contains(name) ? BuiltIn : Local;
    }

    // Unity 2022.3 Built-in keyword shortcuts, predefined sets and CGIncludes.
    // Stage protection uses broader heuristics. Only an exact engine name may
    // override a material's Local flag, even when just one stage uses the name.
    private static readonly HashSet<string> EngineKeywords = new(StringComparer.Ordinal)
    {
        "DIRECTIONAL", "DIRECTIONAL_COOKIE", "POINT", "POINT_COOKIE", "POINT_NOATT", "SPOT", "VERTEXLIGHT_ON",
        "SHADOWS_SCREEN", "SHADOWS_DEPTH", "SHADOWS_CUBE", "SHADOWS_SOFT", "SHADOWS_SHADOWMASK",
        "SHADOWS_SPLIT_SPHERES", "SHADOWS_SINGLE_CASCADE", "SHADOWS_NATIVE", "SHADOWS_CUBE_IN_DEPTH_TEX",
        "FOG_LINEAR", "FOG_EXP", "FOG_EXP2",
        "LIGHTPROBE_SH", "LIGHT_PROBE_PROXY_VOLUME", "UNITY_LIGHT_PROBE_PROXY_VOLUME",
        "LIGHTMAP_ON", "LIGHTMAP_OFF", "LIGHTMAP_SHADOW_MIXING", "DIRLIGHTMAP_COMBINED", "DIRLIGHTMAP_OFF",
        "DYNAMICLIGHTMAP_ON", "DYNAMICLIGHTMAP_OFF",

        "UNITY_SINGLE_PASS_STEREO", "STEREO_INSTANCING_ON", "STEREO_MULTIVIEW_ON", "STEREO_CUBEMAP_RENDER_ON",
        "INSTANCING_ON", "PROCEDURAL_ON", "PROCEDURAL_INSTANCING_ON", "DOTS_INSTANCING_ON",
        "UNITY_STEREO_INSTANCING_ENABLED", "UNITY_STEREO_MULTIVIEW_ENABLED", "UNITY_INSTANCING_ENABLED",
        "UNITY_PROCEDURAL_INSTANCING_ENABLED", "UNITY_PARTICLE_INSTANCING_ENABLED",
        "UNITY_HDR_ON", "SOFTPARTICLES_ON", "ETC1_EXTERNAL_ALPHA", "EDITOR_VISUALIZATION",
        "BILLBOARD_FACE_CAMERA_POS", "LOD_FADE_PERCENTAGE", "LOD_FADE_CROSSFADE",
        "UNITY_PASS_FORWARDBASE", "UNITY_PASS_FORWARDADD", "UNITY_PASS_DEFERRED", "UNITY_PASS_SHADOWCASTER",
        "UNITY_PASS_META",

        // BuiltinShaderDefine tier and platform settings. SHADER_API_* names
        // are already rejected as variant macros by LegacyDx11VariantRouting.
        "UNITY_HARDWARE_TIER1", "UNITY_HARDWARE_TIER2", "UNITY_HARDWARE_TIER3",
        "UNITY_COLORSPACE_GAMMA", "UNITY_USE_NATIVE_HDR", "UNITY_LIGHTMAP_FULL_HDR",
        "UNITY_LIGHTMAP_DLDR_ENCODING", "UNITY_LIGHTMAP_RGBM_ENCODING",
        "UNITY_SPECCUBE_BOX_PROJECTION", "UNITY_SPECCUBE_BLENDING", "UNITY_ENABLE_REFLECTION_BUFFERS",
        "UNITY_NO_SCREENSPACE_SHADOWS", "UNITY_USE_DITHER_MASK_FOR_ALPHABLENDED_SHADOWS",
        "UNITY_ENABLE_NATIVE_SHADOW_LOOKUPS", "UNITY_METAL_SHADOWS_USE_POINT_FILTERING",
        "UNITY_PBS_USE_BRDF1", "UNITY_PBS_USE_BRDF2", "UNITY_PBS_USE_BRDF3", "UNITY_NO_FULL_STANDARD_SHADER",
        "UNITY_ENABLE_DETAIL_NORMALMAP", "UNITY_ASTC_NORMALMAP_ENCODING", "UNITY_NO_DXT5nm", "UNITY_NO_RGBM",
        "UNITY_NO_CUBEMAP_ARRAY", "UNITY_VIRTUAL_TEXTURING", "UNITY_PRETRANSFORM_TO_DISPLAY_ORIENTATION",
        "UNITY_FRAMEBUFFER_FETCH_AVAILABLE", "UNITY_NEEDS_RENDERPASS_FBFETCH_FALLBACK",
        "UNITY_HALF_PRECISION_FRAGMENT_SHADER_REGISTERS", "UNITY_UNIFIED_SHADER_PRECISION_MODEL",
        "UNITY_PLATFORM_SUPPORTS_WAVE_32", "UNITY_PLATFORM_SUPPORTS_WAVE_64",
    };
}
