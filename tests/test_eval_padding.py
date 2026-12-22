import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

try:
    import capstone
except ImportError as exc:
    raise unittest.SkipTest("install the optional padding benchmark dependencies") from exc

from scripts.dataset.sok.proto.blocks_pb2 import Module
from scripts.experiments.eval_padding import (
    compatibility, inferred_spans, optional_starts, recorded_spans,
)


def records(padding=3):
    module = Module()
    fn = module.functions.add(va=100)
    first = fn.basic_blocks.add(va=100, parent=100, size=1, padding=padding)
    first.instructions.add(va=100, size=1)
    last = fn.basic_blocks.add(va=104, parent=100, size=1)
    last.instructions.add(va=104, size=1)
    return module.SerializeToString()


class PaddingTest(unittest.TestCase):
    def setUp(self):
        self.decoder = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
        self.labels = np.array([True, False, False, False, True])
        self.code = bytes.fromhex("90 66 90 90 c3")
        self.lengths = np.array([1, 2, 1, 1, 1], np.uint8)

    def test_only_exact_boundaries_and_lengths(self):
        def accepted():
            return np.flatnonzero(optional_starts(self.code, self.lengths, [(1, 4)], self.decoder)).tolist()
        self.assertEqual(accepted(), [1, 3])
        self.lengths[1] = 1
        self.lengths[3] = 2
        self.assertEqual(accepted(), [])

    def test_mixed_or_truncated_record_excludes_nothing(self):
        for data in (b"\x90\x00\x00", b"\x90\x0f"):
            self.assertFalse(optional_starts(data, self.lengths, [(0, len(data))], self.decoder).any())

    def test_inference_needs_agreement_on_preceding_length(self):
        starts = np.flatnonzero(self.labels)
        self.assertEqual(list(inferred_spans(self.code, starts, self.lengths, self.decoder)), [(1, 4)])
        self.lengths[0] = 2
        self.assertFalse(list(inferred_spans(self.code, starts, self.lengths, self.decoder)))

    def test_block_mismatch_is_not_an_inference_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            pb = Path(tmp)/"gtBlock_test.pb"
            pb.write_bytes(records(4))
            with self.assertRaisesRegex(ValueError, "overlapping"):
                list(recorded_spans(pb, 100, self.labels))
            with self.assertRaisesRegex(ValueError, "disagree"):
                list(recorded_spans(pb, 101, self.labels))

    def test_required_ancestor_and_tree_conflicts(self):
        parent = np.array([2, 2, -1])
        cf = np.array([False, False, True])
        optional = np.array([False, False, True])
        pos = np.array([True, False, False])
        result = compatibility(pos, ~pos, optional, parent, cf)
        self.assertTrue(result["strict"])
        self.assertFalse(result["nop_optional"])
        pos[1] = True
        self.assertTrue(compatibility(pos, ~pos, optional, parent, cf)["unrestricted"])
        pos[1] = False
        cf[2] = False
        self.assertTrue(compatibility(pos, ~pos, optional, parent, cf)["unrestricted"])

    def test_command_keeps_labeled_nop_and_excludes_only_predicted_nops(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("gt", "eval", "pb"):
                (root/folder).mkdir()
            mask = np.array([True, True, True, True, False])
            np.savez(root/"gt/test.npz", labels=self.labels, mask=mask, use_64_bit=True,
                     base_addr=100, text_array=np.frombuffer(self.code, np.uint8))
            pred = np.array([False, True, True, False, True])
            np.savez(root/"eval/test.npz", base_addr=100, pred=pred, scores=np.ones(5, np.float32))
            (root/"pb/gtBlock_test.pb").write_bytes(records())
            for args, source in ((["-i"], "inferred"), (["-p", root/"pb"], "recorded")):
                result = subprocess.check_output([
                    sys.executable, "-m", "scripts.experiments.eval_padding",
                    *args, "-e", root/"eval", root/"gt"], text=True)
                report = json.loads(result)
                self.assertEqual(report["source"], source)
                self.assertEqual(report["totals"]["optional_starts"], 2)
                raw = report["totals"]["raw"]
                self.assertEqual(raw["strict"]["fp"], 2)
                self.assertEqual(raw["nop_optional"]["fp"], 1)
                self.assertEqual(raw["nop_optional"]["fn"], 1)
                self.assertEqual(raw["ignored"], 1)
                self.assertIn("pruned", report["totals"])
