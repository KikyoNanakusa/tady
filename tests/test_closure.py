import itertools
import unittest

import numpy as np
from tady.closure import feasible, may_trap, prune, solve
from tady_cpp import Disassembler


class ClosureTest(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = np.random.default_rng(0)
        for _ in range(600):
            n = int(rng.integers(2, 11))
            parent = np.array([rng.integers(-1, i) if i else -1 for i in range(n)])
            cf = rng.random(n) < 0.5
            succ = np.full((n, 2), -1)
            for i in np.flatnonzero(cf & (rng.random(n) < 0.6)):
                succ[i] = rng.integers(0, n, 2)
            w = rng.normal(size=n)
            best = max(w[np.array(bits, bool)].sum() for bits in itertools.product((0, 1), repeat=n)
                       if feasible(np.array(bits, bool), parent, cf, succ))
            keep, heuristic, _, _ = solve(parent, cf, succ, w, batch_nodes=int(rng.integers(1, 12)),
                                          contract=bool(rng.integers(2)))
            self.assertTrue(feasible(keep, parent, cf, succ))
            self.assertTrue(feasible(heuristic, parent, cf, succ))
            self.assertAlmostEqual(w[keep].sum(), best, places=9)
            self.assertLessEqual(w[heuristic].sum(), best + 1e-9)

    def test_junk_branch_after_trap_is_dropped(self):
        # mov eax,[eax] ; ja +0 ; (e8: call opcode swallowing the real code) ; nop x4 ; ret
        code = np.frombuffer(bytes.fromhex("8b00" "7700" "e8" "90909090" "c3"), np.uint8)
        length, kinds, _, _ = Disassembler().superset_disasm(code, False)
        cut = may_trap(code, False, length, kinds, "mem_reg")
        self.assertTrue(cut[0])
        self.assertFalse(cut[2] or cut[9])
        self.assertFalse(may_trap(code, False, length, kinds, "div").any())
        w = np.full(len(code), -5.0)
        w[[0, 2, 5, 6, 7, 8, 9]] = 5.0          # trap, junk branch, and the real instructions score high
        keep, info = prune(code, False, w)
        self.assertEqual(np.flatnonzero(keep).tolist(), [0, 5, 6, 7, 8, 9])
        self.assertTrue(all(r["status"] == 0 for r in info["records"]))


if __name__ == "__main__":
    unittest.main()
