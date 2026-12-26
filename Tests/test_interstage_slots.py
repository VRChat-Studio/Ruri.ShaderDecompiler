"""Run with Python 3 and the .NET SDK. Exercise the public pipeline through SPIRV-Cross."""

import base64
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
from xml.sax.saxutils import quoteattr


PROJECT = Path(__file__).resolve().parents[1] / "Ruri.ShaderDecompiler.csproj"


def build_host(work, name):
    subprocess.run(["dotnet", "build", "-c", "Release", "--nologo"], cwd=work, check=True, timeout=180)
    return work / "bin/Release/net10.0" / (name + (".exe" if os.name == "nt" else ""))


# A host can change EntryPoint after the front end has assigned slots.
HOST = """
using System.Text.Json;
using Ruri.ShaderTools;
using Ruri.ShaderTools.Binding;
using Ruri.ShaderTools.Pipeline.Backend;
using Ruri.ShaderTools.Spirv.ScalarLayout;

using var decompiler = new ShaderDecompiler();
if (args is [var path, "--vectorize"])
{
    var binary = File.ReadAllBytes(path);
    var original = binary.ToArray();
    ScalarBlockVectorizer.Vectorize(binary); // warm up before measuring
    long start = GC.GetAllocatedBytesForCurrentThread();
    var normalized = ScalarBlockVectorizer.Vectorize(binary);
    long allocated = GC.GetAllocatedBytesForCurrentThread() - start;
    Console.Write(JsonSerializer.Serialize(new {
        normalized, allocated, same = ReferenceEquals(binary, normalized),
        intact = original.AsSpan().SequenceEqual(binary)
    }));
    return;
}
if (args is [var input, "--wrong-model"])
{
    // Bypass the resolver and deliberately ask for the fragment "main" as a vertex entry.
    var driver = new SpirvCrossDriver();
    var plan = new EmissionPlan { ShaderModel = 51, EntryPoint = new(PipelineStage.Vertex, "main", 0) };
    string? source = driver.Emit(File.ReadAllBytes(input), plan);
    Console.Write(JsonSerializer.Serialize(new { source, error = driver.LastFailure }));
    return;
}
var result = decompiler.Decompile(File.ReadAllBytes(args[0]), new DecompileOptions
{
    ShaderModel = uint.Parse(args[1]),
    Symbols = args.Length > 2 ? new SerializedProgramData { EntryPoint = args[2] } : null,
    SymbolBinders = args.Length > 3 ? [new SelectEntry(args[3])] : [],
    KeepIntermediates = true,
});
Console.Write(JsonSerializer.Serialize(new {
    success = result.Success, failed = result.FailedStage.ToString(), error = result.ErrorMessage,
    stage = result.Stage.ToString(), source = result.SourceCode,
    snapshots = new[] { result.SpirvAfterFrontend, result.SpirvAfterStructuring, result.SpirvAfterSymbolInjection }
}));

sealed class SelectEntry(string entry) : IModuleSymbolBinder
{
    public void Bind(ModuleLayout layout, SerializedProgramData symbols, ICollection<BoundMemberName> names)
        => symbols.EntryPoint = entry;
}
"""


def op(code, *args):
    return [(len(args) + 1) << 16 | code, *args]


def pack(words):
    return struct.pack(f"<{len(words)}I", *words)


def replace_op(binary, original, replacement):
    if binary.count(pack(original)) != 1:
        raise ValueError("Expected one matching instruction")
    return binary.replace(pack(original), pack(replacement))


def literal(text):
    data = text.encode("utf-8") + b"\0"
    return struct.unpack(f"<{(len(data) + 3) // 4}I", data + bytes(-len(data) % 4))


def instructions(binary):
    words = struct.unpack(f"<{len(binary) // 4}I", binary)
    offset = 5
    while offset < len(words):
        count = words[offset] >> 16
        if not count or offset + count > len(words):
            raise ValueError(f"Bad instruction length at word {offset}")
        yield words[offset] & 0xffff, words[offset + 1:offset + count]
        offset += count


def module(*, target=1, vertex_first=True, shared=False, single=False,
           vertex_ids=None, fragment_ids=None, helper=False, varyings=((2, 0), (2, 2)), ext=None):
    # Vertex "vs" copies input %15 to Position %8 and writes two packed scalars.
    # Fragment "main" copies input %16 to color %9. In the shared case both
    # entry points read %15 and write %9, with opposite interstage roles.
    words = [0x07230203, 0x10000, 0, 32 if ext else 26 if helper else 23, 0] + op(17, 1)
    if ext in ("sample", "centroid", "offset"):
        words += op(17, 52)  # InterpolationFunction
    if ext:
        words += op(11, 26, *literal("GLSL.std.450"))
    words += op(14, 0, 1)
    fragment_input = 15 if shared else 16
    if vertex_ids is None:
        vertex_ids = [8, 15, 20, 21] + ([9] if shared else [])
    if fragment_ids is None:
        fragment_ids = [9, fragment_input]
    vertex = op(15, 0, 10, *literal("vs"), *vertex_ids)
    fragment = op(15, 4, 12, *literal("main"), *fragment_ids)
    if single:
        words += vertex
    else:
        words += vertex + fragment if vertex_first else fragment + vertex
        words += op(16, 12, 7) + op(71, 9, 30, target)  # OriginUpperLeft, Location
        if not shared:
            words += op(71, 16, 30, 2)
    words += op(71, 8, 11, 0) + op(71, 15, 30, 3)
    for var, (location, component) in enumerate(varyings, 20):
        words += op(71, var, 30, location)
        if component is not None:
            words += op(71, var, 31, component)
    words += op(19, 1) + op(33, 2, 1) + op(22, 3, 32) + op(23, 4, 3, 4)
    words += op(32, 5, 3, 4) + op(32, 14, 1, 4) + op(32, 19, 3, 3)
    words += op(43, 3, 6, 0x3f800000)
    if ext == "sample":
        words += op(21, 27, 32, 1) + op(43, 27, 28, 0)
    elif ext == "offset":
        words += op(23, 27, 3, 2) + op(46, 27, 28)
    if ext == "frexp":
        words += op(21, 30, 32, 1) + op(32, 31, 3, 30)  # Frexp writes a signed exponent.
    words += op(59, 5, 8, 3) + op(59, 14, 15, 1) + op(59, 19, 20, 3)
    words += op(59, 31 if ext == "frexp" else 19, 21, 3)
    if not single:
        words += op(59, 5, 9, 3)
        if not shared:
            words += op(59, 14, 16, 1)
    words += op(54, 1, 10, 0, 2) + op(248, 11) + op(61, 4, 17, 15) + op(62, 8, 17)
    words += op(62, 20, 6)
    if ext in ("modf", "frexp"):
        # Asin's opcode 16 must not pull fragment input %16 into the vertex entry.
        words += op(12, 3, 29, 26, 16, 6) + op(12, 3, 27, 26, 35 if ext == "modf" else 51, 6, 21)
    else:
        words += op(57, 1, 23, 24) if helper else op(62, 21, 6)
    if shared:
        words += op(62, 9, 17)
    words += op(253) + op(56)
    if not single:
        words += op(54, 1, 12, 0, 2) + op(248, 13)
        if ext == "centroid":
            words += op(12, 4, 18, 26, 76, fragment_input)
        elif ext in ("sample", "offset"):
            words += op(12, 4, 18, 26, 77 if ext == "sample" else 78, fragment_input, 28)
        else:
            words += op(61, 4, 18, fragment_input)
        words += op(62, 9, 18) + op(253) + op(56)
    if helper:
        # The Aligned operand 16 is a literal, not a use of fragment input %16.
        words += op(54, 1, 24, 0, 2) + op(248, 25) + op(62, 21, 6, 2, 16) + op(253) + op(56)
    return pack(words)


class PipelineTestCase(unittest.TestCase):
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
                <AssemblyName>Ruri.ShaderDecompiler.Tests</AssemblyName>
                <OutputType>Exe</OutputType>
                <ImplicitUsings>enable</ImplicitUsings>
                <Nullable>enable</Nullable>
              </PropertyGroup>
              <ItemGroup><ProjectReference Include={quoteattr(str(PROJECT))} /></ItemGroup>
            </Project>""", encoding="utf-8")
        cls.host = build_host(cls.work, "Ruri.ShaderDecompiler.Tests")

    def run_host(self, binary, model, *entries):
        path = self.work / "input.spv"
        path.write_bytes(binary)
        output = subprocess.check_output([self.host, path, str(model), *entries], timeout=30)
        return json.loads(output)

    def check_tool(self, tool, *args):
        # External verification is optional so the fixtures still run with just the .NET SDK.
        if executable := shutil.which(tool):
            run = subprocess.run([executable, *args], cwd=self.work, timeout=30,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(run.returncode, 0, f"{tool} {args}: {run.stdout.decode(errors='replace')}")

    def decompile(self, binary, model, *entries):
        result = self.run_host(binary, model, *entries)
        self.assertTrue(result["success"], result["error"])
        result["interfaces"] = []
        for index, snapshot in enumerate(result["snapshots"]):
            data = base64.b64decode(snapshot)
            path = self.work / f"stage-{index}.spv"
            path.write_bytes(data)
            self.check_tool("spirv-val", "--target-env", "vulkan1.0", path)
            interfaces = {}
            slots = []
            for code, args in instructions(data):
                if code == 54:  # OpFunction
                    break
                self.assertNotEqual(code, 0, "OpNop outside a function after slot assignment")
                if code == 15:
                    end = next(i for i, word in enumerate(args[2:], 2) if 0 in struct.pack("<I", word))
                    interfaces[args[1]] = args[end + 1:]
                elif code == 71 and args[1] in (30, 31):
                    slots.append(list(args))
            result["interfaces"].append(interfaces)
            result["snapshots"][index] = slots

        profile = {"Vertex": "vs", "Fragment": "ps"}[result["stage"]]
        (self.work / "shader.hlsl").write_text(result["source"], encoding="utf-8")
        self.check_tool("fxc", "/nologo", "/T", f"{profile}_5_{model % 10}", "/E", "main",
                        "/Fo", "fxc.bin", "shader.hlsl")
        self.check_tool("dxc", "-T", f"{profile}_6_0", "-E", "main", "-Fo", "dxc.bin", "shader.hlsl")
        return result


class InterstageSlots(PipelineTestCase):
    def assert_interfaces(self, result, vertex, fragment):
        for interfaces in result["interfaces"]:
            self.assertCountEqual(interfaces, [10, 12])
            self.assertCountEqual(interfaces[10], vertex)
            self.assertCountEqual(interfaces[12], fragment)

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
        self.assert_interfaces(result, [8, 15, 20, 21], [9, 16])
        self.assert_slots(result, {9: 1, 15: 3, 16: 8, 20: 8, 21: 10})
        self.assertIn("TEXCOORD10", result["source"])

    def test_extended_instruction_pointer_operands(self):
        for ext, entry, missing, semantic, intrinsic in (
            ("sample", "main", {"fragment_ids": [9]}, "TEXCOORD8", "EvaluateAttributeAtSample"),
            ("centroid", "main", {"fragment_ids": [9]}, "TEXCOORD8", "EvaluateAttributeCentroid"),
            ("offset", "main", {"fragment_ids": [9]}, "TEXCOORD8", "EvaluateAttributeSnapped"),
            ("modf", "vs", {"vertex_ids": [8, 15, 20]}, "TEXCOORD10", "modf"),
            ("frexp", "vs", {"vertex_ids": [8, 15, 20]}, "TEXCOORD10", "frexp"),
        ):
            with self.subTest(ext=ext):
                control = self.decompile(module(ext=ext), 51, entry)
                result = self.decompile(module(ext=ext, **missing), 51, entry)
                self.assert_interfaces(result, [8, 15, 20, 21], [9, 16])
                self.assert_slots(result, {9: 1, 15: 3, 16: 8, 20: 8, 21: 10})
                self.assertIn(semantic, result["source"])
                self.assertIn(intrinsic + "(", result["source"])
                self.assertEqual(result["source"], control["source"])

    def test_malformed_entry_is_rejected_before_emission(self):
        binary = module(shared=True)
        original = op(15, 4, 12, *literal("main"), 9, 15)
        for name in ([], [0x6e69616d], [0x78007376], [0xff]):
            with self.subTest(name=name):
                damaged = replace_op(binary, original, op(15, 4, 12, *name))
                result = self.run_host(damaged, 51, "main")
                self.assertFalse(result["success"])
                self.assertEqual(result["failed"], "InterstageSlotAssignment")
                self.assertIn("OpEntryPoint", result["error"])
                self.assertFalse(result["source"])

    def test_backend_does_not_compile_default_entry_on_selection_error(self):
        result = self.run_host(module(), "--wrong-model")
        self.assertIsNone(result["source"])
        self.assertIn("spirv-cross", result["error"])

    def test_shared_target_does_not_collide_in_unselected_vertex(self):
        # %20 at Location 1 would move onto shared render target %9 at Location 4.
        for vertex_ids in (None, [8, 15, 20, 21]):
            binary = module(shared=True, target=4, varyings=((1, None), (2, None)), vertex_ids=vertex_ids)
            for entries in (("main",), ("vs", "main"), ("vs",), ("main", "vs")):
                with self.subTest(vertex_ids=vertex_ids, entries=entries):
                    result = self.decompile(binary, 51, *entries)
                    self.assert_interfaces(result, [8, 15, 20, 21, 9], [9, 15])
                    if entries[-1] == "vs":
                        self.assert_slots(result, {9: 16, 15: 3, 20: 4, 21: 8})
                        self.assertIn("TEXCOORD16", result["source"])
                    else:
                        self.assertIn("SV_Target4", result["source"])
                        self.assertIn("TEXCOORD12", result["source"])
                        self.assert_slots(result, {9: 4, 15: 12, 20: 1, 21: 8})

    def test_shared_input_moves_other_vertex_input_only_when_required(self):
        # Vertex lists %16 as well. Fragment needs %16 at 8, where %15 starts.
        binary = module(vertex_ids=[8, 15, 20, 21, 16])
        binary = replace_op(binary, op(71, 15, 30, 3), op(71, 15, 30, 8))
        for entry, first, second in (("vs", 8, 2), ("main", 32, 8)):
            with self.subTest(entry=entry):
                result = self.decompile(binary, 51, entry)
                self.assert_slots(result, {9: 1, 15: first, 16: second, 20: 8, 21: 10})
                self.assertIn("TEXCOORD8", result["source"])

    def test_preserving_target_propagates_through_packed_output_chain(self):
        # Retaining %9 at 4 forces %21 to stay at 1, then %20 must keep Component 1.
        binary = module(shared=True, target=4, varyings=((0, 1), (1, None)))
        result = self.decompile(binary, 51, "vs", "main")
        for snapshot in result["snapshots"]:
            self.assertCountEqual(snapshot, [[9, 30, 4], [15, 30, 12], [20, 30, 0], [20, 31, 1], [21, 30, 1]])

    def test_array_output_cannot_straddle_preserved_target(self):
        # %20 is float[2]. Its new base (4) is free but its second location (5) is not.
        binary = module(shared=True, target=5, varyings=((1, None), (3, None)))
        binary = binary[:12] + pack([28]) + binary[16:]
        binary = replace_op(binary, op(59, 19, 20, 3),
                            op(21, 23, 32, 0) + op(43, 23, 24, 2) + op(28, 25, 3, 24) +
                            op(32, 26, 3, 25) + op(59, 26, 20, 3) + op(44, 25, 27, 6, 6))
        binary = replace_op(binary, op(62, 20, 6), op(62, 20, 27))
        result = self.decompile(binary, 51, "main")
        for snapshot in result["snapshots"]:
            self.assertIn([9, 30, 5], snapshot)
            self.assertIn([20, 30, 1], snapshot)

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

    def test_single_entry_repairs_missing_extension_output(self):
        result = self.decompile(module(single=True, ext="modf", vertex_ids=[8, 15, 20]), 51)
        for interfaces in result["interfaces"]:
            self.assertEqual(interfaces, {10: (8, 15, 20, 21)})
        self.assert_slots(result, {15: 3, 20: 8, 21: 10})


if __name__ == "__main__":
    unittest.main()
