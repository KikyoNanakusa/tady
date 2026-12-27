from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tady import resident
from tady.utils.loader import load_regions


def elf(first_flags=5, last_flags=7):
    # Sectionless ELF64 with RX, R, RWX and an executable non-LOAD header.
    headers = [(1, first_flags, 0x1000), (1, 4, 0x2000), (1, last_flags, 0x5000), (0, 5, 0)]
    data = struct.pack("<16sHHIQQQIHHHHHH", b"\x7fELF\x02\x01\x01", 2, 62, 1,
                       0x1000, 64, 0, 0, 64, 56, len(headers), 0, 0, 0)
    for i, (kind, flags, base) in enumerate(headers):
        offset = 64 + 56 * len(headers) + 2 * i
        data += struct.pack("<IIQQQQQQ", kind, flags, offset, base, base, 2, 4, 1)
    return data + bytes.fromhex("90 c3 00 00 cc c3 00 00")


class ExecutableSegmentsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "sample"
        self.path.write_bytes(elf())

    def test_reject_empty_selection_and_conflicting_section(self):
        self.path.write_bytes(elf(4, 6))
        with self.assertRaisesRegex(ValueError, "PT_LOAD"):
            load_regions(self.path, executable_segments=True)
        with self.assertRaisesRegex(ValueError, "section"):
            load_regions(self.path, ".text", executable_segments=True)

    def test_execute_only_elf32_and_truncated_input(self):
        header = struct.pack("<16sHHIIIIIHHHHHH", b"\x7fELF\x01\x01\x01", 2, 3, 1,
                             0x8048000, 52, 0, 0, 52, 32, 1, 0, 0, 0)
        segment = struct.pack("<IIIIIIII", 1, 84, 0x8048000, 0x8048000, 2, 4, 1, 1)
        self.path.write_bytes(header + segment + b"\x90\xc3")
        [(code, mode, base)] = load_regions(self.path, executable_segments=True)
        self.assertEqual((code.tobytes(), mode, base), (b"\x90\xc3", False, 0x8048000))
        self.path.write_bytes(header + segment + b"\x90")
        with self.assertRaises(ValueError):
            load_regions(self.path, executable_segments=True)

    def test_resident_separates_segments_and_preserves_addresses(self):
        def forward(byte_sequence, **kwargs):
            result = Mock()
            result.numpy.return_value = byte_sequence.astype(np.float32)
            return {"output_0": result}

        target = self.path.parent / "out"
        args = ["resident", "-x", "-m", "model", "-o", str(target), str(self.path)]
        output = StringIO()
        with (patch.object(resident, "load_model", return_value=forward),
              patch("sys.argv", args), redirect_stdout(output)):
            self.assertEqual(resident.main(), 0)
        record = json.loads(output.getvalue().splitlines()[-1])
        self.assertEqual((record["segments"], record["chunks"], record["text_bytes"]), (2, 2, 4))
        with np.load(record["output"]) as result:
            self.assertNotIn("base_addr", result)
            np.testing.assert_array_equal(result["segment_bases"], [0x1000, 0x5000])
            np.testing.assert_array_equal(result["segment_sizes"], [2, 2])
            np.testing.assert_array_equal(result["logits"], [0x90, 0xc3, 0xcc, 0xc3])
            self.assertEqual(result["pruned"].shape, (4,))

    def test_serving_and_printed_addresses(self):
        try:
            from tady import disassemble, infer
        except ModuleNotFoundError as error:
            if error.name != "tensorflow_serving":
                raise
            self.skipTest("requires tensorflow-serving-api")

        args = ["disassemble", "-x", "--path", str(self.path), "--model", "test",
                "--batch_size", "1", "--use_pdt"]
        output = StringIO()
        def forward(stub, model, code, *args):
            return code.astype(np.float32)

        with (patch.object(infer, "send_request", side_effect=forward) as send,
              patch("sys.argv", args), redirect_stdout(output)):
            disassemble.main()
        self.assertEqual(send.call_count, 2)
        self.assertEqual(output.getvalue().strip(), "['0x1000', '0x1001', '0x5000', '0x5001']")
