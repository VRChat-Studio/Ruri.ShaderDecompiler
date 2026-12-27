using Ruri.ShaderTools.Unity.ShaderLab;
using Xunit;

namespace Ruri.ShaderTools.Tests;

public sealed class ShaderLabGrabPassTests
{
    private static UnityShaderMetadata Shader(params UnitySerializedPass[] passes) => new()
    {
        ParsedForm = new() { Name = "Grab", SubShaders = [new() { Passes = [.. passes] }] },
    };

    private static string[] Lines(UnityShaderMetadata shader) => ShaderLabWriter.Write(shader)
        .Split('\n', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);

    private static string[] GrabBody(UnitySerializedPass pass)
    {
        string[] lines = Lines(Shader(pass));
        Assert.Single(lines, line => line == "GrabPass {");
        int start = Array.IndexOf(lines, "GrabPass {") + 1;
        int depth = 1;
        for (int i = start; i < lines.Length; i++)
        {
            if (lines[i].EndsWith('{')) depth++;
            if (lines[i] == "}" && --depth == 0) return lines[start..i];
        }
        throw new InvalidDataException("Unclosed GrabPass");
    }

    [Fact]
    public void AnonymousGrabHasNoTextureOrProgramEvenWithSerializedState()
    {
        var pass = new UnitySerializedPass
        {
            Type = 2, State = new() { LOD = 400, Lighting = true, OffsetFactor = new() { Val = 1 } },
            ProgVertex = new() { SubPrograms = [new() { SourceCode = "void main() {}", Success = true }] },
        };
        Assert.Empty(GrabBody(pass));
        pass.State.Name = "Capture";
        Assert.Equal(["Name \"Capture\""], GrabBody(pass));
    }

    [Fact]
    public void NamedGrabEscapesStringsAndCombinesTagsWithPassOverrides()
    {
        var pass = new UnitySerializedPass
        {
            Type = (int)UnitySerializedPassType.GrabPass, TextureName = "_Tex\\\"A",
            State = new()
            {
                Name = "Grab\"\\B",
                Tags = new() { Tags = [new() { First = "LightMode", Second = "Old" },
                    new() { First = "K\"\\", Second = "V\\\"" }] },
            },
            Tags = new() { Tags = [new() { First = "LightMode", Second = "First" },
                new() { First = "lightmode", Second = "Always" }, new() { First = "Other", Second = "New" }] },
        };
        string[] body = GrabBody(pass);
        Assert.Single(body, line => line == "Tags {");
        string[] expected = """
            "_Tex\\\"A"
            Name "Grab\"\\B"
            Tags {
            "K\"\\"="V\\\""
            "Other"="New"
            "lightmode"="Always"
            }
            """.Split('\n', StringSplitOptions.TrimEntries);
        Assert.Equal(expected[..3], body[..3]);
        Assert.Equal(expected[3..^1], body[3..^1].Order(StringComparer.Ordinal));
        Assert.Equal("}", body[^1]);
    }

    [Fact]
    public void InvalidGrabIndicesDoNotInvalidateLocalKeywords()
    {
        var pass = new UnitySerializedPass
        {
            Type = (int)UnitySerializedPassType.GrabPass,
            ProgFragment = new() { SubPrograms = [new() { KeywordIndices = [9] }] },
        };
        var shader = Shader(pass).ParsedForm;
        shader.KeywordNames = ["LOCAL_KEY"];
        shader.KeywordFlags = [(byte)SerializedKeywordFlags.Local];
        Assert.Equal(ShaderLabKeywordScopeDecision.Local, new KeywordScopes(shader).Resolve("LOCAL_KEY", out _));
        pass.Type = (int)UnitySerializedPassType.Pass;
        Assert.Equal(ShaderLabKeywordScopeDecision.IndexOutOfRange, new KeywordScopes(shader).Resolve("LOCAL_KEY", out _));
    }

    [Fact]
    public void OrdinaryPassAndUsePassKeepTheirOwnSyntax()
    {
        string[] lines = Lines(Shader(
            new() { Type = (int)UnitySerializedPassType.Pass, State = new() { Name = "Base", LOD = 40 } },
            new() { Type = (int)UnitySerializedPassType.UsePass, UseName = "Other/BASE" },
            new() { Type = (int)UnitySerializedPassType.GrabPass, TextureName = "_Scene" }));
        Assert.Single(lines, line => line == "Pass {");
        Assert.Contains("Name \"Base\"", lines);
        Assert.Contains("LOD 40", lines);
        Assert.Contains("UsePass \"Other/BASE\"", lines);
        Assert.Contains("\"_Scene\"", lines);
    }
}
