import unittest

import numpy as np
from tady_cpp import Disassembler


class LockPrefixTest(unittest.TestCase):
    def test_length_and_fallthrough(self):
        dis = Disassembler()
        for is64, encoding in (
            (False, "f0 01 08"),       # lock add [eax], ecx
            (True, "f0 48 83 00 01"),  # lock add qword ptr [rax], 1
            (True, "f0 0f c1 08"),     # lock xadd [rax], ecx
            (True, "f0 66 ff 00"),     # lock inc word ptr [rax]
            (True, "f0 0f ba 28 01"),  # lock bts dword ptr [rax], 1
            (True, "f0 48 0f c7 08"),  # lock cmpxchg16b [rax]
            (True, "f0 f7 18"),        # lock neg dword ptr [rax]
            (True, "f0 87 08"),        # lock xchg [rax], ecx
        ):
            with self.subTest(is64=is64, encoding=encoding):
                code = np.frombuffer(bytes.fromhex("90 " + encoding + " 90"), np.uint8)
                lengths, _, flows, successors = dis.superset_disasm(code, is64)
                end = len(code) - 1
                # Superset disassembly also retains the unprefixed candidate.
                self.assertEqual(lengths[:3].tolist(), [1, end - 1, end - 2])
                self.assertEqual(flows[1].tolist(), [end, -1, -1, end])
                self.assertEqual(successors[1].tolist(), [end, -1])

    def test_lock_at_buffer_end(self):
        code = np.frombuffer(bytes.fromhex("66 f0 01 08"), np.uint8)
        lengths, _, flows, successors = Disassembler().superset_disasm(code, True)
        self.assertEqual(lengths[:3].tolist(), [4, 3, 2])
        self.assertTrue((flows[:3] == -1).all())
        self.assertTrue((successors[:3] == -1).all())

    def test_invalid_or_incomplete_lock(self):
        dis = Disassembler()
        for encoding in (
            "f0", "f0 01", "f0 90", "f0 f0 01 08",
            "f0 01 c8",     # register destination
            "f0 03 08",     # memory source only
            "f0 83 38 01",  # cmp
            "f0 ff 30",     # push
            "f0 d1 20",     # shl
            "f0 0f ba 20 01",  # bt
            "f0 " + "66 " * 13 + "01 08",  # exceeds 15 bytes
        ):
            with self.subTest(encoding=encoding):
                code = np.frombuffer(bytes.fromhex(encoding), np.uint8)
                lengths, _, flows, successors = dis.superset_disasm(code, True)
                self.assertEqual(lengths[0], 0)
                self.assertTrue((flows[0] == -1).all())
                self.assertTrue((successors[0] == -1).all())
