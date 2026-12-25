"""Run with Python 3 and the .NET SDK. Exercise the public pipeline through SPIRV-Cross."""

import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import unittest
from xml.sax.saxutils import quoteattr


PROJECT = Path(__file__).resolve().parents[1] / "Ruri.ShaderDecompiler.csproj"

# A host can change EntryPoint after the front end has assigned slots.
HOST = """
using System.Text.Json;
using Ruri.ShaderTools;
using Ruri.ShaderTools.Binding;
using Ruri.ShaderTools.Spirv;

using var decompiler = new ShaderDecompiler();
var result = decompiler.Decompile(File.ReadAllBytes(args[0]), new DecompileOptions
{
    ShaderModel = uint.Parse(args[1]),
    Symbols = args.Length > 2 ? new SerializedProgramData { EntryPoint = args[2] } : null,
    SymbolBinders = args.Length > 3 ? [new SelectEntry(args[3])] : [],
    KeepIntermediates = true,
});
if (!result.Success) throw new Exception(result.ErrorMessage);

static uint[][] Slots(byte[] bytes)
{
    var instructions = SpirvModule.Parse(bytes).Instructions;
    if (instructions.TakeWhile(i => i.OpCode != SpvOpCode.OpFunction).Any(i => i.OpCode == SpvOpCode.OpNop))
        throw new Exception("OpNop outside a function after slot assignment");
    return instructions
        .Where(i => i.OpCode == SpvOpCode.OpDecorate && i[2] is Decoration.Location or Decoration.Component)
        .Select(i => i.Words[1..].ToArray()).ToArray();
}
Console.Write(JsonSerializer.Serialize(new {
    stage = result.Stage.ToString(), source = result.SourceCode,
    snapshots = new[] { Slots(result.SpirvAfterFrontend!), Slots(result.SpirvAfterStructuring!),
                        Slots(result.SpirvAfterSymbolInjection!) }
}));

sealed class SelectEntry(string entry) : IModuleSymbolBinder
{
    public void Bind(ModuleLayout layout, SerializedProgramData symbols, ICollection<BoundMemberName> names)
        => symbols.EntryPoint = entry;
}
"""


def op(code, *args):
    return [(len(args) + 1) << 16 | code, *args]


def module(*, target=1, vertex_first=True, shared=False, single=False,
           vertex_ids=None, fragment_ids=None, helper=False):
    # Vertex "vs" copies input %15 to Position %8 and writes two packed scalars.
    # Fragment "main" copies input %16 to color %9. In the shared case both
    # entry points read %15 and write %9, with opposite interstage roles.
    words = [0x07230203, 0x10000, 0, 26 if helper else 23, 0] + op(17, 1) + op(14, 0, 1)
    fragment_input = 15 if shared else 16
    if vertex_ids is None:
        vertex_ids = [8, 15, 20, 21] + ([9] if shared else [])
    if fragment_ids is None:
        fragment_ids = [9, fragment_input]
    vertex = op(15, 0, 10, 0x7376, *vertex_ids)
    fragment = op(15, 4, 12, 0x6e69616d, 0, *fragment_ids)
    if single:
        words += vertex
    else:
        words += vertex + fragment if vertex_first else fragment + vertex
        words += op(16, 12, 7) + op(71, 9, 30, target)  # OriginUpperLeft, Location
        if not shared:
            words += op(71, 16, 30, 2)
    words += op(71, 8, 11, 0) + op(71, 15, 30, 3)
    for var, component in [(20, 0), (21, 2)]:
        words += op(71, var, 30, 2) + op(71, var, 31, component)
    words += op(19, 1) + op(33, 2, 1) + op(22, 3, 32) + op(23, 4, 3, 4)
    words += op(32, 5, 3, 4) + op(32, 14, 1, 4) + op(32, 19, 3, 3)
    words += op(43, 3, 6, 0x3f800000)
    words += op(59, 5, 8, 3) + op(59, 14, 15, 1) + op(59, 19, 20, 3) + op(59, 19, 21, 3)
    if not single:
        words += op(59, 5, 9, 3)
        if not shared:
            words += op(59, 14, 16, 1)
    words += op(54, 1, 10, 0, 2) + op(248, 11) + op(61, 4, 17, 15) + op(62, 8, 17)
    words += op(62, 20, 6)
    words += op(57, 1, 23, 24) if helper else op(62, 21, 6)
    if shared:
        words += op(62, 9, 17)
    words += op(253) + op(56)
    if not single:
        words += op(54, 1, 12, 0, 2) + op(248, 13) + op(61, 4, 18, fragment_input)
        words += op(62, 9, 18) + op(253) + op(56)
    if helper:
        # The Aligned operand 16 is a literal, not a use of fragment input %16.
        words += op(54, 1, 24, 0, 2) + op(248, 25) + op(62, 21, 6, 2, 16) + op(253) + op(56)
    return struct.pack(f"<{len(words)}I", *words)


class InterstageSlots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.work = Path(temp.name)
        (cls.work / "Program.cs").write_text(HOST, encoding="utf-8")
        (cls.work / "Host.csproj").write_text(f"""
            <Project Sdk="Microsoft.NET.Sdk">
              <PropertyGroup>
                <TargetFramework>net10.0</TargetFramework>
                <OutputType>Exe</OutputType>
                <ImplicitUsings>enable</ImplicitUsings>
              </PropertyGroup>
              <ItemGroup><ProjectReference Include={quoteattr(str(PROJECT))} /></ItemGroup>
            </Project>""", encoding="utf-8")
        subprocess.run(["dotnet", "build", "-c", "Release", "--nologo"], cwd=cls.work, check=True, timeout=180)
        cls.host = cls.work / "bin/Release/net10.0/Host.dll"

    def decompile(self, binary, model, *entries):
        path = self.work / "input.spv"
        path.write_bytes(binary)
        output = subprocess.check_output(["dotnet", self.host, path, str(model), *entries], timeout=30)
        return json.loads(output)

    def assert_slots(self, result, locations):
        # No Component decoration should survive on a split varying.
        expected = [[var, 30, loc] for var, loc in locations.items()]
        for stage, snapshot in zip(("frontend", "structuring", "symbol injection"), result["snapshots"]):
            self.assertCountEqual(snapshot, expected, msg=stage)

    def test_fragment_targets_in_both_entry_orders(self):
        for model in (50, 51):
            for vertex_first in (True, False):
                for target in (0, 1, 2):
                    with self.subTest(model=model, vertex_first=vertex_first, target=target):
                        result = self.decompile(module(vertex_first=vertex_first, target=target), model)
                        self.assertEqual(result["stage"], "Fragment")
                        self.assertEqual(re.findall(r"\bSV_Target(\d+)\b", result["source"]), [str(target)])
                        self.assert_slots(result, {9: target, 15: 3, 16: 8, 20: 8, 21: 10})

    def test_incomplete_interfaces_are_recovered_per_entry(self):
        for vertex_ids, fragment_ids in (
            ([], []),                   # Both lists absent.
            ([8], None),                # Built-in Position only.
            ([8, 15, 20], [9]),         # One packed output and the fragment input missing.
            (None, [16]),               # Only the render target missing.
        ):
            for entry, model in (("vs", 50), ("main", 51)):
                with self.subTest(vertex_ids=vertex_ids, fragment_ids=fragment_ids, entry=entry):
                    binary = module(vertex_ids=vertex_ids, fragment_ids=fragment_ids,
                                    vertex_first=entry == "main")
                    result = self.decompile(binary, model, entry)
                    self.assert_slots(result, {9: 1, 15: 3, 16: 8, 20: 8, 21: 10})
                    semantics = re.findall(r"\b(?:TEXCOORD\d+|SV_Target\d+|SV_Position)\b", result["source"])
                    if entry == "vs":
                        self.assertCountEqual(semantics, ["TEXCOORD3", "TEXCOORD8", "TEXCOORD10", "SV_Position"])
                    else:
                        self.assertCountEqual(semantics, ["TEXCOORD8", "SV_Target1"])

    def test_helper_recovers_missing_output_without_importing_literal_id(self):
        result = self.decompile(module(vertex_ids=[8, 15, 20], helper=True), 51, "vs")
        self.assert_slots(result, {9: 1, 15: 3, 16: 8, 20: 8, 21: 10})
        self.assertIn("TEXCOORD10", result["source"])

    def test_partially_listed_shared_ids_follow_final_entry(self):
        # Each ID is listed once, but both functions use both. Exercise
        # missing interstage roles as well as missing preserved roles.
        self.check_shared_ids(vertex_ids=[8, 15, 20, 21], fragment_ids=[9])
        self.check_shared_ids(vertex_ids=[8, 9, 20, 21], fragment_ids=[15])

    def test_shared_ids_follow_selected_entry(self):
        self.check_shared_ids()

    def check_shared_ids(self, **interfaces):
        for vertex_first, entries, stage in (
            (False, ("vs",), "Vertex"),
            (True, ("main",), "Fragment"),
            (True, ("missing",), "Vertex"),
            (False, ("missing",), "Fragment"),
            (True, ("vs", "main"), "Fragment"),
            (False, ("main", "vs"), "Vertex"),
        ):
            with self.subTest(vertex_first=vertex_first, entries=entries, interfaces=interfaces):
                result = self.decompile(module(shared=True, vertex_first=vertex_first, **interfaces), 51, *entries)
                self.assertEqual(result["stage"], stage)
                if stage == "Vertex":
                    self.assertIn("TEXCOORD3", result["source"])
                    self.assertIn("TEXCOORD4", result["source"])
                    self.assert_slots(result, {9: 4, 15: 3, 20: 8, 21: 10})
                else:
                    self.assertIn("TEXCOORD12", result["source"])
                    self.assertIn("SV_Target1", result["source"])
                    self.assert_slots(result, {9: 1, 15: 12, 20: 8, 21: 10})

    def test_single_entry_splits_packed_varyings(self):
        result = self.decompile(module(single=True), 50)
        self.assertEqual(result["stage"], "Vertex")
        self.assertIn("TEXCOORD8", result["source"])
        self.assertIn("TEXCOORD10", result["source"])
        self.assert_slots(result, {15: 3, 20: 8, 21: 10})


if __name__ == "__main__":
    unittest.main()
