"""Exact instruction selection when both successors of a selected conditional branch must be selected.

The post-dominator tree constraints alone are solved by a tree dynamic program. The branch-successor
implications leave the tree, so the remaining work is an integer program on each connected component of
the constraint graph in which the tree optimum violates an implication.
"""
import re
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

FORBID = -1e18
TRAP_POLICIES = ("none", "dead_end", "div", "mem_reg")
_STACK_OR_ABSOLUTE = re.compile(r"ptr \[(?:(?:e|r)(?:sp|bp|ip)\b[^\]]*|0x[0-9a-f]+)\]")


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


def solve(parent, cf, succ, w, time_limit=60.0, batch_nodes=2000, contract=True):
    """Return (keep, heuristic, tree, info) for weights w on the post-dominator tree `parent`.

    keep maximises the sum of w subject to the tree constraints and the branch-successor implications;
    heuristic is the repair() of the tree optimum and tree is the tree optimum itself. Components that the
    tree optimum already satisfies keep it. The others go to the integer solver: components of at most
    batch_nodes nodes are packed together into programs of about that size, larger ones are solved alone.
    info holds per-phase seconds, reduction counts and one record per program; keep is optimal when every
    record has status 0. A program that hits time_limit keeps the solver's incumbent, or heuristic.
    contract merges nodes that are provably selected together with their parent before the programs are built."""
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
    ncomp, label = connected_components(csr_matrix((np.ones(len(es), np.int8), (es, ed)), shape=(n, n)),
                                        directed=False)
    size = np.bincount(label[relevant], minlength=ncomp)
    total_components = int((size > 0).sum())
    hot = np.zeros(ncomp, bool)
    hot[label[violated]] = True
    lap("components")
    heuristic = repair(tree, es, ed)
    lap("repair")

    # A node with non-negative weight whose only requirement is its parent, and which competes with no
    # sibling, is selected exactly when the parent is: merge it into the parent.
    members = np.flatnonzero(relevant & hot[label])
    f = members[~cf[members]]
    f = f[np.argsort(parent[f], kind="stable")]
    _, count = np.unique(parent[f], return_counts=True)
    f = f[np.repeat(count > 1, count)]
    fixed = np.zeros(n, bool)
    fixed[f] = True
    fixed[es[eb]] = True
    merge = members[(w[members] >= 0) & (parent[members] >= 0) & ~fixed[members]] if contract else members[:0]
    rep = np.arange(n)
    rep[merge] = parent[merge]
    while (rep[rep[members]] != rep[members]).any():
        rep[members] = rep[rep[members]]
    weight = np.zeros(n)
    np.add.at(weight, rep[members], w[members])

    # Pack the violating components, smallest first, into programs; column = position inside its program.
    nodes = members[rep[members] == members]
    size = np.bincount(label[nodes], minlength=ncomp)
    comps = np.flatnonzero(hot)
    comps = comps[np.argsort(size[comps], kind="stable")]
    small = size[comps] <= batch_nodes
    before = np.cumsum(size[comps]) - size[comps]
    program = np.where(small, before // batch_nodes, 0)
    program[~small] = (program[small].max() + 1 if small.any() else 0) + np.arange((~small).sum())
    program_of = np.full(ncomp, -1)
    program_of[comps] = program
    nodes = nodes[np.argsort(program_of[label[nodes]], kind="stable")]
    node_program = program_of[label[nodes]]
    col = np.zeros(n, np.int64)
    col[nodes] = np.arange(len(nodes)) - np.searchsorted(node_program, node_program)

    # Rows: one per requirement edge between distinct merged nodes, one per group of competing siblings.
    e = np.flatnonzero(hot[label[es]] & (rep[es] != rep[ed]))
    group = np.cumsum(np.diff(parent[f], prepend=-1) != 0) - 1
    row_program = np.concatenate([program_of[label[es[e]]], program_of[label[f[np.unique(group, return_index=True)[1]]]]
                                  if len(f) else np.zeros(0, np.int64)])
    row_order = np.argsort(row_program, kind="stable")
    row_rank = np.empty(len(row_order), np.int64)
    row_rank[row_order] = np.arange(len(row_order)) - np.searchsorted(row_program[row_order], row_program[row_order])
    entry_row = np.concatenate([np.arange(len(e)), np.arange(len(e)), len(e) + group])
    entry_col = col[np.concatenate([rep[es[e]], rep[ed[e]], f])]
    entry_val = np.concatenate([np.ones(len(e)), -np.ones(len(e)), np.ones(len(f))])
    entry_program = row_program[entry_row]
    entry_order = np.argsort(entry_program, kind="stable")
    entry_program, entry_row = entry_program[entry_order], row_rank[entry_row[entry_order]]
    entry_col, entry_val = entry_col[entry_order], entry_val[entry_order]
    upper = (np.arange(len(row_program)) >= len(e)).astype(np.float64)[row_order]
    row_sorted = row_program[row_order]
    lap("assemble")

    keep, records = tree.copy(), []
    chosen, unsolved = np.zeros(n, bool), np.zeros(n, bool)
    for p in range(int(program.max()) + 1 if len(program) else 0):
        a, b = np.searchsorted(node_program, [p, p + 1])
        ra, rb = np.searchsorted(row_sorted, [p, p + 1])
        ea, eb_ = np.searchsorted(entry_program, [p, p + 1])
        ids = nodes[a:b]
        matrix = csr_matrix((entry_val[ea:eb_], (entry_row[ea:eb_], entry_col[ea:eb_])), shape=(rb - ra, b - a))
        t0 = time.perf_counter()
        res = milp(-weight[ids], constraints=LinearConstraint(matrix, -np.inf, upper[ra:rb]),
                   integrality=np.ones(b - a), bounds=Bounds(0, 1), options={"time_limit": time_limit})
        mine = size[comps[program == p]]
        records.append({"nodes": int(b - a), "rows": int(rb - ra), "components": len(mine),
                        "largest_component": int(mine.max()), "milp_s": time.perf_counter() - t0,
                        "status": int(res.status), "bb_nodes": int(getattr(res, "mip_node_count", 0) or 0)})
        if res.x is None:
            unsolved[ids] = True
        else:
            chosen[ids] = res.x > 0.5
    keep[members] = np.where(unsolved[rep[members]], heuristic[members], chosen[rep[members]])
    lap("ilp")
    info.update(forbidden=int(forbidden.sum()), relevant=int(relevant.sum()), tree_selected=int(tree.sum()),
                violating_branches=len(violated), components=total_components, components_violating=len(comps),
                ilp_members=len(members), ilp_nodes=len(nodes), largest_components=np.sort(size)[::-1][:5].tolist(), records=records)
    return keep, heuristic, tree, info


def feasible(keep, parent, cf, succ):
    src, dst, _ = requirements(parent, succ)
    f = np.flatnonzero(keep & ~cf)
    return (not (keep[src] & ~keep[dst]).any() and not (parent[f] < 0).any()
            and len(np.unique(parent[f])) == len(f))


def may_trap(code, use_64_bit, length, kinds, policy):
    """Instructions whose fallthrough must not be forced because they may raise a hardware exception.

    The choice uses the printed instruction only: dead_end marks undecodable bytes, div adds divides, and
    mem_reg adds memory operands not based on the stack pointer, frame pointer, rip or an absolute address."""
    from tady import cpp
    if policy not in TRAP_POLICIES:
        raise ValueError(f"unknown trap policy {policy!r}")
    n, chunk = len(code), 1 << 18
    cut = np.zeros(n, bool)
    if policy in ("div", "mem_reg"):
        d = cpp.Disassembler()
        for a in range(0, n, chunk):
            for i, text in enumerate(d.disasm_to_str(code[a:a + chunk + 15], use_64_bit, 0)[:chunk], a):
                if text.startswith(("div", "idiv")):
                    cut[i] = True
                elif policy == "mem_reg" and "ptr [" in text and not _STACK_OR_ABSOLUTE.search(text):
                    cut[i] = True
        cut &= (length > 0) & (kinds <= 1)
    return cut | (length == 0) if policy != "none" else cut


def prune(code, use_64_bit, weights, trap_policy="mem_reg", time_limit=60.0):
    """Select instruction starts of `code` under the tree constraints and the branch-successor constraint.

    Returns (selected, info) with selected a boolean array over byte offsets and info as in solve()."""
    from tady import cpp
    length, kinds, _, succ = cpp.Disassembler().superset_disasm(code, use_64_bit)
    cf, succ = kinds > 1, succ.copy()
    cut = may_trap(code, use_64_bit, length, kinds, trap_policy)
    succ[cut], cf[cut] = -1, True
    parent = cpp.PostDominatorTree(succ, cf).get_absolute_ipdom()
    keep, _, _, info = solve(parent, cf, succ, np.asarray(weights, np.float64), time_limit)
    return keep, info
