"""Exercise the batch API with the multi-entry SPIR-V fixture. No capture files needed."""

from pathlib import Path
import subprocess
import tempfile
import unittest

if __package__:
    from .test_interstage_slots import module
else:
    from test_interstage_slots import module


class BatchTests(unittest.TestCase):
    def test_streaming_and_equivalence(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "batch.spv"
            path.write_bytes(module())
            subprocess.run(["dotnet", "run", "-c", "Release", "--project", Path(__file__).parent,
                            "--", path], check=True, timeout=180)


if __name__ == "__main__":
    unittest.main()
