from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import lief
import numpy as np
from tady import resident


def forward(byte_sequence, **kwargs):
    result = Mock()
    result.numpy.return_value = byte_sequence.astype(np.float32)
    return {"output_0": result}


class ResidentTest(unittest.TestCase):
    def test_skip_only_chunks_with_no_retained_bytes(self):
        for size, calls in ((8065, 1), (8128, 1), (8129, 2), (16142, 2)):
            with self.subTest(size=size):
                code = np.full(size, 0x90, np.uint8)
                code[-1] = 0xC3
                model = Mock(side_effect=forward)
                arrays, timing = resident.predict(
                    model, resident.cpp.Disassembler(), code, True, (64, 64))
                self.assertEqual(model.call_count, calls)
                self.assertEqual(timing["chunks"], calls)
                np.testing.assert_array_equal(arrays["logits"], code)

    def test_reject_non_x86_binaries(self):
        arch = lief.Header.ARCHITECTURES
        for unsupported in (arch.ARM64, arch.RISCV):
            with self.subTest(arch=unsupported), patch("tady.utils.loader.lief.parse") as parse:
                parse.return_value.abstract.header.architecture = unsupported
                with self.assertRaisesRegex(ValueError, "Unsupported architecture"):
                    resident.read_input(Path(__file__))

    def test_stream_reuses_model_and_recovers_from_bad_input(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "sample file.npz"
            code = np.full(8200, 0x90, np.uint8)
            code[-1] = 0xC3
            np.savez(source, text_array=code, base_addr=4096, use_64_bit=True)
            target = Path(directory) / "results"
            stream = StringIO(f"{source}\n{source}.missing\n{source}\n")
            output = StringIO()
            with (patch.object(resident, "load_model", return_value=forward) as load,
                  patch("sys.argv", ["resident", "-m", "model", "-o", str(target)]),
                  patch("sys.stdin", stream), redirect_stdout(output)):
                self.assertEqual(resident.main(), 1)
            load.assert_called_once()
            records = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual([r["status"] for r in records], ["ready", "ok", "error", "ok"])
            self.assertEqual(records[1]["chunks"], 2)
            with np.load(records[1]["output"]) as a, np.load(records[3]["output"]) as b:
                np.testing.assert_array_equal(a["logits"], code)
                self.assertEqual(a["base_addr"], 4096)
                for key in ("pred", "pruned", "logits"):
                    np.testing.assert_array_equal(a[key], b[key])
