"""Round-trip stripped DXBC through the public CLI and read FXC's SM5 reflection."""

import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import unittest

if __package__:
    from .test_interstage_slots import PROJECT, build_host
else:
    from test_interstage_slots import PROJECT, build_host


def find_fxc():
    if tool := shutil.which("fxc"):
        return tool
    if os.name == "nt" and (root := os.environ.get("ProgramFiles(x86)")):
        sdk = Path(root) / "Windows Kits/10/bin"
        return max(sdk.glob("*/x64/fxc.exe"), default=None)


FXC = find_fxc()
SHADER = """
cbuffer UnityStereoGlobals : register(b3) {
    column_major float4x4 unity_StereoMatrixVP[2] : packoffset(c24);
    float4 tail[36] : packoffset(c32);
};
#ifdef INSTANCED
float4 main(uint id : SV_InstanceID, float4 pos : POSITION) : SV_Position {
    return mul(unity_StereoMatrixVP[id & 1], pos);
}
#else
cbuffer UnityStereoEyeIndex : register(b2) { int unity_StereoEyeIndex; };
float4 main(float4 pos : POSITION) : SV_Position {
    return mul(unity_StereoMatrixVP[unity_StereoEyeIndex], pos);
}
#endif
"""

SYMBOLS = {
    "BufferBindingParameters": [{"Name": "UnityStereoGlobals", "Index": 3},
                                {"Name": "UnityStereoEyeIndex", "Index": 2}],
    "ConstantBufferParameters": [
        {"Name": "UnityStereoGlobals", "Size": 1088, "MatrixParameters": [
            {"Name": "unity_StereoMatrixVP", "Type": "Float", "Index": 384,
             "RowCount": 4, "ColumnCount": 4, "IsMatrix": True, "ArraySize": 2}]},
        {"Name": "UnityStereoEyeIndex", "Size": 16, "VectorParameters": [
            {"Name": "unity_StereoEyeIndex", "Type": "Int", "Index": 0, "Dim": 1, "ColumnCount": 1}]},
    ],
}


def reflect(dxbc):
    # Offsets in the SM5 RDEF chunk are relative to the start of its payload.
    count, = struct.unpack_from("<I", dxbc, 28)
    chunks = struct.unpack_from(f"<{count}I", dxbc, 32)
    start = next(p for p in chunks if dxbc[p:p + 4] == b"RDEF") + 8
    data = dxbc[start:]

    def name(offset):
        return data[offset:data.index(b"\0", offset)].decode("ascii")

    cb_count, cb_table, resource_count, resource_table = struct.unpack_from("<4I", data)
    # SM 5.1 appends register space and range ID to each resource record.
    resource_stride = 40 if data[16:18] == b"\x01\x05" else 32
    bindings, buffers = {}, {}
    for i in range(resource_count):
        symbol, kind, slot = struct.unpack_from("<II12xI", data, resource_table + i * resource_stride)
        if kind == 0:  # D3D_SIT_CBUFFER
            bindings[name(symbol)] = slot
    for i in range(cb_count):
        symbol, fields, table, size = struct.unpack_from("<4I", data, cb_table + i * 24)
        members = {}
        for j in range(fields):
            member, offset, span, type_at = struct.unpack_from("<III4xI", data, table + j * 40)
            shape, _, rows, columns, elements = struct.unpack_from("<5H", data, type_at)
            members[name(member)] = (offset, span, shape, rows, columns, elements)
        buffers[name(symbol)] = size, members
    return bindings, buffers


def position_reads(assembly):
    # These fixtures return four unmodified matrix elements. Normalize FXC's
    # grouped mov masks and swizzles to (dynamic, register, lane) per output.
    reads = {}
    for mask, index, slot, swizzle in re.findall(
            r"^mov o0\.([xyzw]+), (?:cb3|CB\d+\[3\])\[(?:(r\d+\.[xyzw]) \+ )?(\d+)\]\.([xyzw]+)",
            assembly, re.MULTILINE):
        for dst in mask:
            src = swizzle[0] if len(swizzle) == 1 else swizzle["xyzw".index(dst)]
            reads[dst] = (bool(index), int(slot), src)
    return reads


@unittest.skipUnless(FXC, "FXC from the Windows SDK is required for DXBC reflection")
class StereoReflection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.host = build_host(PROJECT.parent, "Ruri.ShaderDecompiler")

    def round_trip(self, instanced, shader=SHADER, symbols=SYMBOLS, *,
                   source_model=50, target_model=50, expected_reads=None):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            (work / "input.hlsl").write_text(shader, encoding="ascii")
            (work / "symbols.json").write_text(json.dumps(symbols), encoding="ascii")

            def compile_shader(name, model, *options):
                fxc = [FXC, "/nologo", "/T", f"vs_5_{model % 10}", "/E", "main"]
                if expected_reads is not None:
                    fxc.extend(["/Fc", f"{name}.asm"])
                subprocess.run([*fxc, *options, "/Fo", f"{name}.dxbc", f"{name}.hlsl"],
                               cwd=work, timeout=30, check=True, stdout=subprocess.DEVNULL)
                if expected_reads is not None:
                    self.assertEqual(position_reads((work / f"{name}.asm").read_text()), expected_reads, name)

            defines = ["/D", "INSTANCED=1"] if instanced else []
            compile_shader("input", source_model, *defines, "/Qstrip_reflect")
            subprocess.run([self.host, "input.dxbc", "out.hlsl", "--symbols", "symbols.json",
                            "--shader-model", str(target_model)], cwd=work, timeout=30, check=True, stdout=subprocess.DEVNULL)
            compile_shader("out", target_model)
            return reflect((work / "out.dxbc").read_bytes())

    def check_matrix(self, rows, columns, index, source_model=50, target_model=50):
        shader = f"""
        cbuffer Views : register(b3) {{
            column_major float{rows}x{columns} M[2] : packoffset(c24);
        }};
        cbuffer Camera : register(b2) {{ uint Eye; }};
        float4 main(uint id : SV_InstanceID) : SV_Position {{
            uint i = {index};
            return float4(M[i][0][1], M[i][1][0], M[i][{rows - 1}][{columns - 1}], M[i][0][0]);
        }}
        """
        byte_count = (24 + 2 * columns) * 16
        symbols = {
            "BufferBindingParameters": [{"Name": "Views", "Index": 3}, {"Name": "Camera", "Index": 2}],
            "ConstantBufferParameters": [{"Name": "Views", "Size": byte_count, "MatrixParameters": [
                {"Name": "M", "Type": "Float", "Index": 384, "RowCount": rows,
                 "ColumnCount": columns, "IsMatrix": True, "ArraySize": 2}]}],
        }
        dynamic = index != "1"
        base = 24 if dynamic else 24 + columns
        expected = {"x": (dynamic, base + 1, "x"), "y": (dynamic, base, "y"),
                    "z": (dynamic, base + columns - 1, "xyzw"[rows - 1]), "w": (dynamic, base, "x")}
        bindings, buffers = self.round_trip(False, shader, symbols, source_model=source_model,
                                             target_model=target_model, expected_reads=expected)
        self.assertEqual(bindings["Views"], 3)
        size, fields = buffers["Views"]
        self.assertEqual(size, byte_count)
        # RDEF omits the unused lanes of the very last column from Size.
        self.assertEqual(fields["M"], (384, (2 * columns - 1) * 16 + rows * 4, 3, rows, columns, 2))

    def test_sm50_matrix_shapes_and_register_reads(self):
        for rows in range(2, 5):
            for columns in range(2, 5):
                with self.subTest(rows=rows, columns=columns):
                    self.check_matrix(rows, columns, "id & 1")
        for index in ("Eye", "1"):
            with self.subTest(index=index):
                self.check_matrix(3, 4, index)

    def test_sm51_off_diagonal_register_reads(self):
        for model, index in [(50, "id & 1"), (51, "id & 1"), (51, "Eye"), (51, "1")]:
            with self.subTest(source_model=model, index=index):
                self.check_matrix(4, 4, index, model, 51)

    def test_reserved_or_duplicate_global_keeps_its_prefix(self):
        shader = """
        cbuffer A : register(b3) { float4 a1; };
        cbuffer B : register(b4) { float4 b1; float4 b2; };
        float4 main(float4 pos : POSITION) : SV_Position { return a1 * pos + b1 + b2; }
        """
        symbols = {
            "BufferBindingParameters": [{"Name": "A", "Index": 3}, {"Name": "B", "Index": 4}],
            "ConstantBufferParameters": [
                {"Name": name, "Size": 16 * len(fields), "VectorParameters": [
                    {"Name": field, "Type": "Float", "Index": 16 * i, "Dim": 4, "ColumnCount": 1}
                    for i, field in enumerate(fields)]}
                for name, fields in [("A", ["Tint"]), ("B", ["Tint", "float4"])]],
        }
        bindings, buffers = self.round_trip(False, shader, symbols)
        self.assertEqual(bindings, {"A": 3, "B": 4})
        names = [field for _, fields in buffers.values() for field in fields]
        self.assertEqual(names.count("Tint"), 1)
        self.assertEqual(len(set(names)), 3)
        self.assertNotIn("float4", names)

    def test_draw_ids_are_plain_d3d11_inputs(self):
        shader = """
        float4 main(uint vertex : SV_VertexID, uint instance : SV_InstanceID) : SV_Position {
            return float4(vertex, instance, 0, 1);
        }
        """
        self.assertEqual(self.round_trip(False, shader, {}), ({}, {}))

    def test_draw_ids_preserve_explicit_buffer_reads(self):
        # Recompiled SPIRV-Cross source already consumes a draw-parameter
        # buffer. Emitting a second one collides with its two global fields.
        shader = """
        cbuffer SPIRV_Cross_VertexInfo : register(b6) {
            int SPIRV_Cross_BaseVertex;
            int SPIRV_Cross_BaseInstance;
        };
        float4 main(uint vertex : SV_VertexID, uint instance : SV_InstanceID) : SV_Position {
            return float4(vertex - SPIRV_Cross_BaseVertex, instance - SPIRV_Cross_BaseInstance, 0, 1);
        }
        """
        name = "SPIRV_Cross_VertexInfo"
        fields = ["SPIRV_Cross_BaseVertex", "SPIRV_Cross_BaseInstance"]
        symbols = {
            "BufferBindingParameters": [{"Name": name, "Index": 6}],
            "ConstantBufferParameters": [{"Name": name, "Size": 16, "VectorParameters": [
                {"Name": field, "Type": "Int", "Index": i * 4, "Dim": 1, "ColumnCount": 1}
                for i, field in enumerate(fields)]}],
        }
        bindings, buffers = self.round_trip(False, shader, symbols)
        self.assertEqual(bindings, {name: 6})
        self.assertEqual(buffers[name][0], 16)
        self.assertEqual([buffers[name][1][field][:2] for field in fields], [(0, 4), (4, 4)])

    def test_matrix_and_vector_indexed_by_the_same_uniform(self):
        for width, slot, length, expected in [(3, 64, 2, 1088), (4, 66, 2, 1088), (4, 64, 3, 65536)]:
            with self.subTest(width=width, slot=slot, length=length):
                shader = f"""
                cbuffer Views : register(b3) {{
                    column_major float4x4 Transforms[2] : packoffset(c24);
                    float{width} Origins[{length}] : packoffset(c{slot});
                }};
                cbuffer Camera : register(b2) {{ uint Index; }};
                float4 main(float4 pos : POSITION) : SV_Position {{
                    return mul(Transforms[Index], pos) + Origins[Index].xyzz;
                }}
                """
                symbols = {
                    "BufferBindingParameters": [{"Name": "Views", "Index": 3}, {"Name": "Camera", "Index": 2}],
                    "ConstantBufferParameters": [{"Name": "Views", "Size": 1088, "MatrixParameters": [
                        {"Name": "Transforms", "Type": "Float", "Index": 384, "RowCount": 4,
                         "ColumnCount": 4, "IsMatrix": True, "ArraySize": 2}], "VectorParameters": [
                        {"Name": "Origins", "Type": "Float", "Index": slot * 16,
                         "Dim": width, "ColumnCount": 1, "ArraySize": length}]}],
                }
                _, buffers = self.round_trip(False, shader, symbols)
                size, fields = buffers["Views"]
                self.assertEqual(size, expected)
                self.assertEqual(fields["Transforms"], (384, 128, 3, 4, 4, 2))
                self.assertEqual(fields["Origins"][0], slot * 16)
                self.assertEqual(fields["Origins"][-1], length)

    def test_instance_bit_and_uniform_eye_paths(self):
        for instanced in (True, False):
            with self.subTest(instanced=instanced):
                bindings, buffers = self.round_trip(instanced)
                expected = {"UnityStereoGlobals": 3}
                if not instanced:
                    expected["UnityStereoEyeIndex"] = 2
                    self.assertEqual(buffers["UnityStereoEyeIndex"][1]["unity_StereoEyeIndex"][:2], (0, 4))
                self.assertEqual(bindings, expected)
                size, members = buffers["UnityStereoGlobals"]
                self.assertEqual(size, 1088)
                # D3D_SVC_MATRIX_COLUMNS, four rows, four columns and two eyes.
                self.assertEqual(members["unity_StereoMatrixVP"], (384, 128, 3, 4, 4, 2))


if __name__ == "__main__":
    unittest.main()
