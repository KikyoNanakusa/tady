"""Time the exact branch-successor solver on cached logits and report where the time goes.

usage: closure_bench.py CACHE_DIR OUT.json [--limit SECONDS] [--build BUILD_DIR] [--policy P] [NAME ...]
CACHE_DIR holds one npz per binary with keys code, labels, mask, logits, length, kinds, succ, and mode for
64-bit code (superset_disasm output). --policy removes the forced fallthrough of instructions that may
trap, chosen from the printed instruction alone: dead_end (undecodable bytes), div (+ divides),
mem_reg (+ memory operands not based on the stack pointer, frame pointer, rip or an absolute address).
BUILD_DIR is the directory of the compiled tady_cpp extension.
"""
import argparse
import json
import re
from multiprocessing import Pool
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
POLICIES = ("baseline", "dead_end", "div", "mem_reg")
STACK_OR_ABSOLUTE = re.compile(r"ptr \[(?:(?:e|r)(?:sp|bp|ip)\b[^\]]*|0x[0-9a-f]+)\]")


def may_trap(cpp, code, mode, length, kinds, policy):
    n, chunk = len(code), 1 << 18
    cut = np.zeros(n, bool)
    if policy == "baseline":
        return cut
    d = cpp.Disassembler()
    for a in range(0, n, chunk):
        for i, s in enumerate(d.disasm_to_str(code[a:a + chunk + 15], mode, 0)[:chunk], a):
            if s.startswith(("div", "idiv")):
                cut[i] = True
            elif policy == "mem_reg" and "ptr [" in s and not STACK_OR_ABSOLUTE.search(s):
                cut[i] = True
    if policy == "dead_end":
        return length == 0
    return (cut & (length > 0) & (kinds <= 1)) | (length == 0)


def run(job):
    path, limit, build, policy = job
    sys.path.append(build)
    from tady import cpp
    from tady.closure import feasible, solve
    z = np.load(path)
    L, mask, w, kinds, succ = (z[k] for k in "labels mask logits kinds succ".split())
    cf, succ = kinds > 1, succ.copy()
    cut = may_trap(cpp, z["code"], bool(z["mode"]) if "mode" in z else False, z["length"], kinds, policy)
    succ[cut], cf[cut] = -1, True
    t0 = time.perf_counter()
    tree = cpp.PostDominatorTree(succ, cf)
    parent = tree.get_absolute_ipdom()
    t1 = time.perf_counter()
    tady = np.zeros(len(w), bool)
    tady[tree.prune(w)] = True
    t2 = time.perf_counter()
    exact, heuristic, relaxed, info = solve(parent, cf, succ, w, limit)
    info.update(name=path.stem, pdt_s=t1 - t0, tady_prune_s=t2 - t1, feasible=bool(feasible(exact, parent, cf, succ)))
    for tag, pred in (("raw", w > 0), ("tady", tady), ("tree", relaxed), ("repair", heuristic), ("exact", exact)):
        info[tag] = {"tp": int((pred & L & mask).sum()), "fp": int((pred & ~L & mask).sum()),
                     "fn": int((~pred & L & mask).sum()), "value": float(w[pred].sum())}
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--limit", type=float, default=30.0)
    ap.add_argument("--build", default=str(Path(__file__).resolve().parents[3] / "build/cpp"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--policy", choices=POLICIES, default="baseline")
    ap.add_argument("names", nargs="*")
    args = ap.parse_args()
    files = [p for p in sorted(args.cache.glob("*.npz"), key=lambda p: -p.stat().st_size)
             if not args.names or p.stem in args.names]
    with Pool(args.jobs) as pool:
        infos = list(pool.imap_unordered(run, [(p, args.limit, args.build, args.policy) for p in files]))
    args.out.write_text(json.dumps(infos))
    for i in sorted(infos, key=lambda i: i["name"]):
        r = i["records"]
        print(f"{i['name']}: n={i['n']} relevant={i['relevant']} violating_branches={i['violating_branches']} "
              f"components={i['components']} solved={len(r)} largest={i['component_sizes'][:3]} feasible={i['feasible']}")
        print("  seconds:", {k[:-2]: round(v, 2) for k, v in i.items() if k.endswith("_s")})
        print("  ilp: build", round(sum(x["build_s"] for x in r), 2), "lp", round(sum(x.get("lp_s", 0) for x in r), 2),
              "milp", round(sum(x["milp_s"] for x in r), 2), "| not optimal:", sum(x["status"] != 0 for x in r),
              "| branched:", sum(x["bb_nodes"] > 1 for x in r), "| lp fractional:", sum(not x.get("lp_integral", True) for x in r))
        for tag in ("raw", "tady", "tree", "repair", "exact"):
            m = i[tag]
            print(f"  {tag:7} F1={2 * m['tp'] / (2 * m['tp'] + m['fp'] + m['fn']):.5f} fp={m['fp']} fn={m['fn']} value={m['value']:.1f}")
