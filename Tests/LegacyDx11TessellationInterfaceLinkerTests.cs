using Ruri.ShaderTools.Pipeline.Frontend;
using Xunit;

namespace Ruri.ShaderTools.Tests;

public sealed class LegacyDx11TessellationInterfaceLinkerTests
{
    private static UnitySerializedPass Pass()
    {
        const string vertex = "struct SPIRV_Cross_Output { float4 p : TEXCOORD0; };\nvoid main() {}";
        static UnitySerializedSubProgram Row(string source) => new() { Success = true, SourceCode = source };
        return new()
        {
            ProgVertex = new() { SubPrograms = [Row(vertex), Row(vertex)] },
            ProgHull = new() { SubPrograms = [Row("void main() {}")] },
            ProgDomain = new() { SubPrograms = [Row("void main() {}")] },
        };
    }

    [Theory]
    [InlineData("source")]
    [InlineData("index")]
    [InlineData("completeParameterBlob")]
    public void InvalidRowsFailBeforeUniformAbiOrEndpointRestoration(string field)
    {
        var pass = Pass();
        var rows = pass.ProgVertex!.SubPrograms;
        switch (field)
        {
            case "index": rows[1].KeywordIndices = [1, 1]; break;
            case "source": rows[1].SourceCode += " "; break;
            case "completeParameterBlob":
                foreach (var row in rows)
                    row.Parameters.ConstantBufferParameters.Add(new() { Name = "Full", Size = 16 });
                rows[0].ParameterBlobIndex = 1;
                rows[1].ParameterBlobIndex = 2;
                break;
            default: throw new ArgumentException(field);
        }
        var before = rows.Select(row => row.SourceCode).ToArray();
        var link = LegacyDx11InterfaceLinker.Link(pass, (_, _) => throw new InvalidOperationException());
        Assert.False(link.Success);
        Assert.Equal("PARTIAL", link.Status);
        Assert.StartsWith(field == "index" ? "DUPLICATE_KEYWORD_INDEX" : "DUPLICATE_VARIANT_CONDITION", link.Diagnostic);
        Assert.Equal(link.Diagnostic, LegacyDx11InterfaceLinker.Link(pass).Diagnostic);
        Assert.Equal(0, link.ChangedPrograms);
        Assert.Equal(before, rows.Select(row => row.SourceCode));
    }

    [Fact]
    public void UniformAbiRestoresBothPhysicalVerticesWithOneResolution()
    {
        var pass = Pass();
        int calls = 0;
        var result = LegacyDx11InterfaceLinker.Link(pass, (stage, _) => { calls++; return Binary(stage); });
        Assert.True(result.Success, result.Diagnostic);
        Assert.Equal(3, calls);
        Assert.Equal(2, result.ChangedPrograms);
        Assert.All(pass.ProgVertex!.SubPrograms, row => Assert.Contains("COLOR0", row.SourceCode));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void VariantDependentAbiRequiresMatchingLogicalFamilies(bool complete)
    {
        var pass = Pass();
        foreach (var (stage, program) in pass.EnumerateProgramSlots())
        {
            if (!complete && stage == "Domain") continue;
            program.SubPrograms.Add(new() { Success = true, KeywordIndices = [0], BlobIndex = 1,
                SourceCode = program.SubPrograms[0].SourceCode });
        }
        var rows = pass.EnumerateProgramSlots().SelectMany(slot => slot.Program.SubPrograms).ToArray();
        var before = rows.Select(row => row.SourceCode).ToArray();
        var result = LegacyDx11InterfaceLinker.Link(pass,
            (stage, row) => Binary(stage, row.BlobIndex == 0 ? "COLOR" : "NORMAL"), ["MODE"]);
        Assert.Equal(complete, result.Success);
        Assert.Equal(complete ? 2 : 0, result.VariantFamilies);
        Assert.Equal(complete ? 3 : 0, result.ChangedPrograms);
        if (complete)
            Assert.Contains("NORMAL0", pass.ProgVertex!.SubPrograms[2].SourceCode);
        else
        {
            Assert.Contains("no proven common keyword routing", result.Diagnostic);
            Assert.Equal(before, rows.Select(row => row.SourceCode));
        }
    }

    private static byte[] Binary(string stage, string semantic = "COLOR")
    {
        var signature = GeometryInvocationInputTests.Signature(new DxbcSignatureElement(semantic, 0, 0, 3, 0, 15, 15));
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        writer.Write(signature, 0, 24);
        int count = stage == "Vertex" ? 1 : 4;
        writer.Write(0);
        writer.Write(count);
        writer.Write(new byte[count * 4]);
        int slot = 32;
        void Chunk(string tag)
        {
            int offset = (int)stream.Position;
            stream.Position = slot;
            writer.Write(offset);
            slot += 4;
            stream.Position = offset;
            writer.Write(System.Text.Encoding.ASCII.GetBytes(tag));
            if (tag != "SHEX") writer.Write(signature, 40, signature.Length - 40);
        }
        if (stage != "Vertex")
        {
            Chunk("ISG1");
            Chunk("PSG1");
            Chunk("SHEX");
            bool hull = stage == "Hull";
            int words = hull ? 7 : 4;
            writer.Write(words * 4);
            writer.Write(hull ? 0x30050 : 0x40050);
            writer.Write(words);
            void Declaration(int opcode, int value) => writer.Write(opcode | value << 11 | 1 << 24);
            Declaration(147, 3); // Input control points
            if (hull) Declaration(148, 3); // Output control points
            Declaration(149, 2); // Triangular domain
            if (hull)
            {
                Declaration(150, 1); // Integer partitioning
                Declaration(151, 3); // Clockwise triangles
            }
        }
        Chunk("OSG1");
        stream.Position = 24;
        writer.Write((int)stream.Length);
        return stream.ToArray();
    }
}
