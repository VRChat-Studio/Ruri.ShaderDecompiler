"""Exercise the raw SPIR-V preflight and the existing scalar block rewrite."""

import base64
import unittest

if __package__:
    from .test_interstage_slots import PipelineTestCase, literal, module, op, pack, replace_op
else:
    from test_interstage_slots import PipelineTestCase, literal, module, op, pack, replace_op


def scalar_block(*, widened=False):
    # Fragment output = cb[6] + cb[input]. Declare float4[2] and the index
    # constants up front so the expected rewrite can reuse their exact ids.
    words = [0x07230203, 0x10000, 0, 32 if widened else 30, 0]
    words += op(17, 1) + op(14, 0, 1) + op(15, 4, 22, *literal("main"), 20, 21) + op(16, 22, 7)
    words += op(5, 19, *literal("cb"))  # debug section for injected member names
    words += op(71, 12, 6, 16) + op(71, 14, 2) + op(72, 14, 0, 35, 0)  # stride, Block, Offset
    words += op(71, 19, 34, 0) + op(71, 19, 33, 0)  # DescriptorSet and Binding
    words += op(71, 20, 14) + op(71, 20, 30, 0) + op(71, 21, 30, 0)  # Flat, Location
    words += op(71, 13, 6, 4)  # ArrayStride 4 after other decorations
    words += op(19, 1) + op(33, 2, 1) + op(22, 3, 32) + op(21, 4, 32, 0) + op(23, 5, 3, 4)
    for ident, value in enumerate((0, 1, 2, 3, 6, 8), 6):
        words += op(43, 4, ident, value)
    words += op(28, 12, 5, 8) + op(28, 13, 3, 11) + op(30, 14, 12 if widened else 13)
    words += op(32, 15, 2, 14) + op(32, 16, 2, 3) + op(32, 17, 1, 4) + op(32, 18, 3, 3)
    words += op(59, 15, 19, 2) + op(59, 17, 20, 1) + op(59, 18, 21, 3)
    words += op(54, 1, 22, 0, 2) + op(248, 23) + op(61, 4, 24, 20)
    if widened:
        words += op(66, 16, 25, 19, 6, 7, 8) + op(61, 3, 26, 25)  # register 1, component 2
        words += op(194, 4, 30, 24, 8) + op(199, 4, 31, 24, 9)  # input >> 2, input & 3
        words += op(65, 16, 27, 19, 6, 30, 31)
    else:
        words += op(66, 16, 25, 19, 6, 10) + op(61, 3, 26, 25)
        words += op(65, 16, 27, 19, 6, 24)
    words += op(61, 3, 28, 27) + op(129, 3, 29, 26, 28) + op(62, 21, 29) + op(253) + op(56)
    return pack(words)


class ScalarLayout(PipelineTestCase):
    def vectorize(self, binary, expected=None):
        result = self.run_host(binary, "--vectorize")
        self.assertTrue(result["intact"])
        self.assertEqual(result["same"], expected is None)
        self.assertEqual(base64.b64decode(result["normalized"]), binary if expected is None else expected)
        return result["allocated"]

    def test_large_module_skips_parse_and_survey(self):
        small = module(single=True)
        large = replace_op(small, op(253), op(0) * 32768 + op(253))
        self.assertEqual(self.vectorize(large), 0)
        self.assertEqual(self.decompile(large, 51)["source"], self.run_host(small, 51)["source"])

    def test_only_instruction_boundaries_count(self):
        # A look-alike OpDecorate in the operands of a different instruction.
        words = [0x07230203, 0x10000, 0, 32, 0] + op(71, 12, 6, 16) + op(44, 5, 15, *op(71, 13, 6, 4))
        self.assertEqual(self.vectorize(pack(words)), 0)

    def test_static_and_dynamic_uniform_indices(self):
        binary, expected = scalar_block(), scalar_block(widened=True)
        self.vectorize(binary, expected)
        result = self.decompile(binary, 51)
        self.assertEqual(result["source"], self.run_host(expected, 51)["source"])

    def test_stride_alone_is_not_a_scalar_uniform(self):
        binary = scalar_block()
        ssbo = replace_op(binary, op(59, 15, 19, 2), op(59, 15, 19, 12))
        self.vectorize(replace_op(ssbo, op(32, 15, 2, 14), op(32, 15, 12, 14)))
        self.vectorize(replace_op(binary, op(71, 14, 2), []))  # missing Block
        self.vectorize(replace_op(binary, op(71, 14, 2), op(71, 14, 3)))  # BufferBlock
        self.vectorize(replace_op(binary, op(28, 13, 3, 11), op(28, 13, 4, 11)))  # uint
        self.vectorize(replace_op(binary, op(22, 3, 32), op(22, 3, 16)))  # float16

    def test_malformed_inputs_preserve_diagnostics(self):
        header = pack([0x07230203, 0x10000, 0, 32, 0])
        for binary, stage, error in (
            (b"", "NotStarted", "Shader binary is empty."),
            (header[:12], "ScalarLayoutNormalization", "Malformed SPIR-V byte length."),
            (header + b"x", "ScalarLayoutNormalization", "Malformed SPIR-V byte length."),
            (header + pack([0]), "ScalarLayoutNormalization", "Malformed SPIR-V instruction length."),
            (header + pack(op(71, 13, 6, 4)[:-1]), "ScalarLayoutNormalization", "Malformed SPIR-V instruction length."),
        ):
            with self.subTest(binary=binary):
                self.vectorize(binary)
                result = self.run_host(binary, 50)
                self.assertFalse(result["success"])
                self.assertEqual(result["failed"], stage)
                self.assertIn(error, result["error"])

    def test_malformed_tail_preserves_parseable_candidate_prefix(self):
        for suffix in (b"x", pack([0]), pack(op(71, 13, 6, 4)[:-1])):
            self.vectorize(scalar_block() + suffix, scalar_block(widened=True))


if __name__ == "__main__":
    unittest.main()
