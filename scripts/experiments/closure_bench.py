"""Time the exact branch-successor solver on cached logits and report where the time goes.

usage: closure_bench.py CACHE_DIR OUT.json [--limit SECONDS] [--solver S] [--build DIR] [--policy P] [NAME ...]
CACHE_DIR holds one npz per binary with keys code, labels, mask, logits, length, kinds, succ, and mode for
64-bit code (superset_disasm output). --policy names the trap policy of tady.closure.may_trap (baseline
keeps Tady's graph). --solver per_component and batched disable the reductions, for comparison.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
POLICIES = {"baseline": "none", "dead_end": "dead_end", "div": "div", "mem_reg": "mem_reg"}
SOLVERS = {"per_component": (1, False), "batched": (2000, False), "batched_contracted": (2000, True)}


def violations(cpp, tree, pred, code, mode, length):
    """Tady's error categories on a tree, with the filters of error_stat.py (NOP, lock/wait, virtual exit)."""
    d = cpp.Disassembler()
    text = lambda i: d.inst_str(code[i:i + max(1, int(length[i]))], mode, 0).lstrip()
    errors, ipdom = tree.get_errors(np.where(pred, 1.0, -1.0).astype(np.float32)), tree.get_absolute_ipdom()
    coexist = sum(ipdom[i] != -1 and not (text(i).startswith(("nop", "lock", "wait")) or text(ipdom[i]).startswith("nop"))
                  for i in errors["coexist"])
    return {"dangling": sum(not text(i).startswith("nop") for i in errors["dangling"]),
            "exclusive": len(errors["exclusive"]), "coexist": int(coexist)}


def run(job):
    path, limit, build, policy, solver = job
    sys.path.append(build)
    from tady import cpp
    from tady.closure import feasible, may_trap, solve
    z = np.load(path)
    code, L, mask, w, length, kinds, succ0 = (z[k] for k in "code labels mask logits length kinds succ".split())
    mode = bool(z["mode"]) if "mode" in z else False
    cf, succ = kinds > 1, succ0.copy()
    t0 = time.perf_counter()
    cut = may_trap(code, mode, length, kinds, POLICIES[policy])
    succ[cut], cf[cut] = -1, True
    t1 = time.perf_counter()
    tree = cpp.PostDominatorTree(succ, cf)
    parent = tree.get_absolute_ipdom()
    t2 = time.perf_counter()
    tady = np.zeros(len(w), bool)
    tady[tree.prune(w)] = True
    t3 = time.perf_counter()
    batch, contract = SOLVERS[solver]
    exact, heuristic, relaxed, info = solve(parent, cf, succ, w.astype(np.float64), limit, batch, contract)
    info.update(name=path.stem, policy_s=t1 - t0, pdt_s=t2 - t1, tady_prune_s=t3 - t2,
                feasible=bool(feasible(exact, parent, cf, succ)))
    cf0 = kinds > 1                 # PostDominatorTree keeps a view of its arguments
    original = cpp.PostDominatorTree(succ0, cf0)
    for tag, pred in (("raw", w > 0), ("tady", tady), ("tree", relaxed), ("repair", heuristic), ("exact", exact)):
        info[tag] = {"tp": int((pred & L & mask).sum()), "fp": int((pred & ~L & mask).sum()),
                     "fn": int((~pred & L & mask).sum()), "value": float(w[pred].sum())}
        if tag in ("tady", "exact"):
            info[tag]["violations_original_graph"] = violations(cpp, original, pred, code, mode, length)
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--limit", type=float, default=60.0)
    ap.add_argument("--solver", choices=list(SOLVERS), default="batched_contracted")
    ap.add_argument("--build", default=str(Path(__file__).resolve().parents[3] / "build/cpp"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--policy", choices=list(POLICIES), default="baseline")
    ap.add_argument("names", nargs="*")
    args = ap.parse_args()
    files = [p for p in sorted(args.cache.glob("*.npz"), key=lambda p: -p.stat().st_size)
             if not args.names or p.stem in args.names]
    with Pool(args.jobs) as pool:
        infos = list(pool.imap_unordered(run, [(p, args.limit, args.build, args.policy, args.solver) for p in files]))
    args.out.write_text(json.dumps(infos))
    for i in sorted(infos, key=lambda i: i["name"]):
        r = i["records"]
        print(f"{i['name']}: n={i['n']} relevant={i['relevant']} violating_branches={i['violating_branches']} "
              f"components={i['components']} violating={i['components_violating']} ilp_nodes={i['ilp_nodes']} "
              f"programs={len(r)} largest={i['largest_components'][:3]} feasible={i['feasible']}")
        print("  seconds:", {k[:-2]: round(v, 2) for k, v in i.items() if k.endswith("_s")})
        print("  ilp: not optimal:", sum(x["status"] != 0 for x in r), "| branched:", sum(x["bb_nodes"] > 1 for x in r),
              "| slowest program:", round(max((x["milp_s"] for x in r), default=0), 2))
        for tag in ("raw", "tady", "tree", "repair", "exact"):
            m = i[tag]
            print(f"  {tag:7} F1={2 * m['tp'] / (2 * m['tp'] + m['fp'] + m['fn']):.5f} fp={m['fp']} fn={m['fn']} value={m['value']:.1f}")
