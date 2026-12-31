"""Exact instruction selection when both successors of a selected conditional branch must be selected.

The post-dominator tree constraints alone are solved by a tree dynamic program. The branch-successor
implications leave the tree, so the remaining work is an integer program on each connected component of
the constraint graph in which the tree optimum violates an implication.
"""
import itertools
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

FORBID = -1e18


def tree_optimum(parent, cf, w):
    """Maximise the sum of w on the tree: a selected node needs its parent, at most one non-control-flow
    child per parent, and no non-control-flow node directly under the virtual exit (parent < 0)."""
    n = len(parent)
    p = np.append(np.where(parent < 0, n, parent), n)
    depth, jump = np.append(np.ones(n, np.int64), 0), p.copy()
    while (jump != n).any():
        depth += depth[jump]
        jump = jump[jump]
    order = np.argsort(depth[:n], kind="stable")
    bounds = np.flatnonzero(np.diff(depth[:n][order], prepend=0, append=-1))
    levels = [order[a:b] for a, b in zip(bounds, bounds[1:])]
    val, best, arg = np.append(w.astype(np.float64), 0), np.zeros(n + 1), np.full(n + 1, -1)
    for lv in reversed(levels):
        val[lv] += best[lv]
        pos = lv[val[lv] > 0]
        c, f = pos[cf[pos]], pos[~cf[pos]]
        np.add.at(val, p[c], val[c])
        f = f[np.argsort(val[f], kind="stable")]
        best[p[f]], arg[p[f]] = val[f], f
    keep = np.zeros(n + 1, bool)
    keep[n] = True
    for lv in levels:
        ok = keep[p[lv]] & (val[lv] > 0) & (cf[lv] | ((arg[p[lv]] == lv) & (p[lv] != n)))
        keep[lv[ok]] = True
    return keep[:n]


def requirements(parent, succ):
    """Edges (v, u) meaning "v selected implies u selected": tree parents and conditional-branch successors.
    The second return value marks the edges that come from branch successors."""
    v = np.flatnonzero(parent >= 0)
    src, dst = [v], [parent[v]]
    cond = np.flatnonzero(succ[:, 1] >= 0)
    for k in (0, 1):
        ok = succ[cond, k] >= 0
        src.append(cond[ok]); dst.append(succ[cond[ok], k])
    is_branch = np.zeros(sum(map(len, src)), bool)
    is_branch[len(v):] = True
    return np.concatenate(src), np.concatenate(dst), is_branch


def reach(n, src, dst, seeds):
    """Nodes reachable from seeds along src -> dst edges, seeds included."""
    if not len(seeds):
        return np.zeros(n, bool)
    rows, cols = np.concatenate([src, np.full(len(seeds), n)]), np.concatenate([dst, seeds])
    g = csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n + 1, n + 1))
    out = np.zeros(n + 1, bool)
    out[breadth_first_order(g, n, directed=True, return_predecessors=False)] = True
    return out[:n]


def repair(keep, src, dst):
    """Heuristic: drop every selected node that transitively requires an unselected one."""
    bad = np.unique(src[keep[src] & ~keep[dst]])
    return keep & ~reach(len(keep), dst, src, bad)


def solve_component(nodes, loc, src, dst, parent, cf, w, time_limit, with_lp):
    """Integer program for one component. src/dst are the component's requirement edges (global ids)."""
    m, e = len(nodes), len(src)
    t0 = time.perf_counter()
    f = nodes[~cf[nodes]]
    f = f[np.argsort(parent[f], kind="stable")]
    _, start, count = np.unique(parent[f], return_index=True, return_counts=True)
    group = np.repeat(np.arange(len(start)), count)
    multi = count[group] > 1
    rows = np.concatenate([np.arange(e), np.arange(e), e + group[multi]])
    cols = np.concatenate([loc[src], loc[dst], loc[f[multi]]])
    data = np.concatenate([np.ones(e), -np.ones(e), np.ones(multi.sum())])
    ub = np.concatenate([np.zeros(e), np.ones(len(start))])
    a = csr_matrix((data, (rows, cols)), shape=(e + len(start), m))
    c = -w[nodes].astype(np.float64)
    stat = {"nodes": m, "rows": a.shape[0], "exclusive_groups": int((count > 1).sum()),
            "build_s": time.perf_counter() - t0}
    if with_lp:
        t0 = time.perf_counter()
        lp = linprog(c, A_ub=a, b_ub=ub, bounds=(0, 1), method="highs", options={"time_limit": time_limit})
        stat["lp_s"] = time.perf_counter() - t0
        if lp.status == 0:
            stat["lp_value"] = -lp.fun
            stat["lp_integral"] = bool(np.abs(lp.x - np.round(lp.x)).max() < 1e-6)
    t0 = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(a, -np.inf, ub), integrality=np.ones(m), bounds=Bounds(0, 1),
               options={"time_limit": time_limit})
    stat.update(milp_s=time.perf_counter() - t0, status=int(res.status),
                bb_nodes=int(getattr(res, "mip_node_count", 0) or 0))
    if res.x is None:
        return None, stat
    stat.update(value=-res.fun, gap=float(getattr(res, "mip_gap", 0) or 0))
    return res.x > 0.5, stat


def solve(parent, cf, succ, w, time_limit=30.0, with_lp=True):
    """Return (keep, info). info holds per-phase seconds, reduction counts and one record per solved component.

    keep is optimal when every component record has status 0; a component that hits the time limit keeps
    the solver's incumbent, or the repair heuristic if there is none."""
    n, info, clock = len(w), {"n": len(w)}, time.perf_counter()

    def lap(name):
        nonlocal clock
        now = time.perf_counter()
        info[name + "_s"] = now - clock
        clock = now

    src, dst, is_branch = requirements(parent, succ)
    lap("edges")
    forbidden = reach(n, dst, src, np.flatnonzero(~cf & (parent < 0)))
    lap("forbid")
    relevant = reach(n, src, dst, np.flatnonzero((w > 0) & ~forbidden))
    lap("relevant")
    tree = tree_optimum(parent, cf, np.where(forbidden, FORBID, w))
    lap("tree")
    inner = relevant[src]
    es, ed, eb = src[inner], dst[inner], is_branch[inner]
    violated = np.unique(es[eb & tree[es] & ~tree[ed]])
    g = csr_matrix((np.ones(len(es), np.int8), (es, ed)), shape=(n, n))
    _, label = connected_components(g, directed=False)
    lap("components")
    todo = np.unique(label[violated])
    info.update(forbidden=int(forbidden.sum()), relevant=int(relevant.sum()), tree_selected=int(tree.sum()),
                violating_branches=len(violated), components=len(np.unique(label[relevant])),
                components_violating=len(todo),
                component_sizes=np.sort(np.bincount(label[relevant]))[::-1][:20].tolist())
    heuristic = repair(tree, es, ed)
    lap("repair")

    node_order = np.flatnonzero(relevant)
    node_order = node_order[np.argsort(label[node_order], kind="stable")]
    node_lab = label[node_order]
    edge_order = np.argsort(label[es], kind="stable")
    edge_lab = label[es][edge_order]
    loc = np.zeros(n, np.int64)
    keep, records = tree.copy(), []
    lap("group")
    for c in todo:
        nodes = node_order[np.searchsorted(node_lab, c):np.searchsorted(node_lab, c, "right")]
        edges = edge_order[np.searchsorted(edge_lab, c):np.searchsorted(edge_lab, c, "right")]
        loc[nodes] = np.arange(len(nodes))
        x, stat = solve_component(nodes, loc, es[edges], ed[edges], parent, cf, w, time_limit, with_lp)
        keep[nodes] = heuristic[nodes] if x is None else x
        stat.update(violating_branches=int(np.isin(violated, nodes, assume_unique=True).sum())
                    if len(todo) < 200 else -1,
                    tree_value=float(w[nodes][tree[nodes]].sum()),
                    repair_value=float(w[nodes][heuristic[nodes]].sum()))
        records.append(stat)
    lap("ilp")
    info["records"] = records
    return keep, heuristic, tree, info


def feasible(keep, parent, cf, succ):
    src, dst, _ = requirements(parent, succ)
    f = np.flatnonzero(keep & ~cf)
    return (not (keep[src] & ~keep[dst]).any() and not (parent[f] < 0).any()
            and len(np.unique(parent[f])) == len(f))


def demo():
    """Compare the full pipeline with brute force on random small instances."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(2, 11))
        parent = np.array([rng.integers(-1, i) if i else -1 for i in range(n)])
        cf = rng.random(n) < 0.5
        succ = np.full((n, 2), -1)
        for i in np.flatnonzero(cf & (rng.random(n) < 0.6)):
            succ[i] = rng.integers(0, n, 2)
        w = rng.normal(size=n)
        best = max(w[np.array(bits, bool)].sum() for bits in itertools.product((0, 1), repeat=n)
                   if feasible(np.array(bits, bool), parent, cf, succ))
        keep, heuristic, _, _ = solve(parent, cf, succ, w, with_lp=False)
        assert feasible(keep, parent, cf, succ) and feasible(heuristic, parent, cf, succ)
        assert abs(w[keep].sum() - best) < 1e-9, (w[keep].sum(), best)
        assert w[heuristic].sum() <= best + 1e-9


if __name__ == "__main__":
    demo()
    print("ok")
