"""Exercise the batch API with the multi-entry SPIR-V fixture. No capture files needed."""

from pathlib import Path
import subprocess
import tempfile
import unittest

if __package__:
    from .test_interstage_slots import build_host, module
else:
    from test_interstage_slots import build_host, module


class BatchTests(unittest.TestCase):
    def test_streaming_and_equivalence(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "batch.spv"
            path.write_bytes(module())
            host = build_host(Path(__file__).resolve().parent, "Ruri.ShaderDecompiler.Tests")
            subprocess.run([host, path], check=True, timeout=180)


if __name__ == "__main__":
    unittest.main()
