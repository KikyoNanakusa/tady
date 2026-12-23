"""Rescore x86-sok Tady predictions and measure compatibility with the pruning tree."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from hashlib import sha256
import json
from pathlib import Path
import sys

import capstone
import numpy as np
from google.protobuf.message import DecodeError
from tady import cpp

from scripts.dataset.sok.proto.blocks_pb2 import Module


def recorded_spans(path, base, labels):
    module = Module.FromString(path.read_bytes())
    if not module.IsInitialized():
        raise ValueError(f"incomplete block records in {path}")
    size = np.zeros(len(labels), dtype=np.uint8)
    spans = set()
    for function in module.functions:
        for block in function.basic_blocks:
            a = block.va + block.size - base
            b = a + block.padding
            if 0 <= a < b <= len(labels):
                spans.add((a, b))
            for ins in block.instructions:
                j = ins.va - base
                if 0 <= j < len(labels):
                    if not 1 <= ins.size <= 15 or size[j] not in (0, ins.size):
                        raise ValueError(f"invalid instruction size in {path}")
                    size[j] = ins.size
    if not np.array_equal(size > 0, labels):
        raise ValueError(f"instruction starts disagree with {path}")
    occupied = labels.copy()
    for k in range(1, 15):
        occupied[k:] |= size[:-k] > k
    previous_end = 0
    for a, b in sorted(spans):
        if a < previous_end or occupied[a:b].any():
            raise ValueError(f"overlapping padding or instructions in {path}")
        yield a, b
        previous_end = b


def inferred_spans(code, starts, lengths, decoder):
    left = starts[:-1]
    gaps = (lengths[left] > 0) & (left + lengths[left] < starts[1:])
    for a, b in zip(left[gaps].tolist(), starts[1:][gaps].tolist()):
        ins = next(decoder.disasm_lite(code[a:a+15], 0, count=1), None)
        if ins and ins[1] == lengths[a]:
            yield a + ins[1], b


def optional_starts(code, lengths, spans, decoder):
    @lru_cache(maxsize=2048)
    def nops(data):
        widths = []
        for _, size, mnemonic, _ in decoder.disasm_lite(data, 0):
            if mnemonic != "nop":
                return ()
            widths.append(size)
        # A decoder can silently stop on a truncated suffix.
        return widths if sum(widths) == len(data) else ()

    optional = np.zeros(len(code), dtype=bool)
    for a, b in spans:
        for width in nops(code[a:b]):
            optional[a] = lengths[a] == width
            a += width
    return optional


def compatibility(positive, negative, optional, parent, cf):
    # All ancestors of a selected start must also be selected.
    required = positive.copy()
    active = parent[positive]
    while active.size:
        active = active[active >= 0]
        active = active[~required[active]]
        required[active] = True
        active = parent[active]
    ordinary = parent[required & ~cf]
    conflict = bool((ordinary < 0).any() or np.unique(ordinary).size != ordinary.size)
    extra = required & negative
    remaining = extra & ~optional
    return dict(required_extra=int(extra.sum()), required_optional=int((extra & optional).sum()),
                strict=conflict or bool(extra.any()), nop_optional=conflict or bool(remaining.any()),
                unrestricted=conflict)


def counts(pred, positive, negative, optional):
    return dict(tp=int((pred & positive).sum()), fp=int((pred & negative).sum()),
                fn=int((~pred & positive).sum()), ignored=int((pred & optional).sum()))


def metrics(tp, fp, fn, ignored):
    def score(errors):
        return dict(tp=tp, fp=errors, fn=fn, precision=tp / max(tp + errors, 1),
                    recall=tp / max(tp + fn, 1), f1=2 * tp / max(2 * tp + errors + fn, 1))

    return dict(strict=score(fp), nop_optional=score(fp - ignored), ignored=ignored)


def evaluate(relative, gt, blocks, evaluation, bits):
    path = gt / relative
    with np.load(path, allow_pickle=False) as data:
        is64 = data["use_64_bit"].item()
        if not isinstance(is64, bool):
            raise ValueError("invalid use_64_bit")
        if is64 != (bits == 64):
            return None
        text, labels, mask = (data[k] for k in ("text_array", "labels", "mask"))
        base = int(data["base_addr"].item())
    if not (text.ndim == 1 and text.size and text.dtype == np.uint8
            and labels.shape == mask.shape == text.shape and labels.dtype == mask.dtype == bool
            and (labels & mask).any()):
        raise ValueError("invalid ground truth arrays")
    text = np.ascontiguousarray(text)
    lengths, kinds, flows, successors = cpp.Disassembler().superset_disasm(text, is64)
    del flows
    starts = np.flatnonzero(labels)
    widths = lengths[starts[:-1]]
    consistent = bool(((widths > 0) & (widths <= np.diff(starts))).all())
    code = text.tobytes()
    decoder = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64 if is64 else capstone.CS_MODE_32)
    if blocks is None:
        spans = inferred_spans(code, starts, lengths, decoder)
    else:
        pb = blocks / relative.parent / f"gtBlock_{relative.stem}.pb"
        spans = recorded_spans(pb, base, labels)
    positive, negative = labels & mask, ~labels & mask
    optional = optional_starts(code, lengths, spans, decoder) & negative
    cf = kinds > 1
    tree = cpp.PostDominatorTree(successors, cf)
    incompatible = compatibility(positive, negative, optional, tree.get_absolute_ipdom(), cf)
    result = dict(path=relative.as_posix(), sha256=sha256(path.read_bytes()).hexdigest(),
                  consistent=consistent, starts=int(positive.sum()), optional_starts=int(optional.sum()),
                  incompatible=incompatible)
    if evaluation is not None:
        with np.load(evaluation / relative, allow_pickle=False) as data:
            raw, scores = data["pred"], data["scores"]
            if (data["base_addr"].item() != base or raw.dtype != bool
                    or raw.shape != text.shape or scores.shape != text.shape
                    or scores.dtype.kind != "f" or not np.isfinite(scores).all()):
                raise ValueError("invalid or mismatched eval.py output")
        pruned = np.zeros_like(labels)
        pruned[tree.prune(np.ascontiguousarray(scores, dtype=np.float32))] = True
        for name, pred in (("raw", raw), ("pruned", pruned)):
            result[name] = counts(pred, positive, negative, optional)
    return result


def run_one(relative, **options):
    try:
        return evaluate(relative, **options)
    except (OSError, KeyError, ValueError, DecodeError) as exc:
        raise ValueError(f"{relative}: {exc}") from exc


def summarize(rows):
    def group(files):
        return dict(files=len(files), **{key: sum(r["incompatible"][key] for r in files)
                                        for key in rows[0]["incompatible"]})

    unique = {r["sha256"]: r for r in rows}
    groups = dict(all=group(rows), unique=group(unique.values()),
                  consistent=group([r for r in unique.values() if r["consistent"]]))
    totals = dict(starts=sum(r["starts"] for r in rows),
                  optional_starts=sum(r["optional_starts"] for r in rows), incompatible=groups)
    if "raw" in rows[0]:
        for stage in ("raw", "pruned"):
            totals[stage] = metrics(**{k: sum(r[stage][k] for r in rows) for k in rows[0][stage]})
            for row in rows:
                row[stage] = metrics(**row[stage])
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("-p", type=Path, metavar="BLOCKS", help="root of gtBlock_*.pb records")
    source.add_argument("-i", action="store_true", help="infer NOPs in gaps between labeled starts")
    parser.add_argument("-e", type=Path, metavar="EVAL", help="eval.py output for one Tady model")
    parser.add_argument("-b", type=int, choices=(32, 64), default=64, help="bitness (default 64)")
    parser.add_argument("-j", type=int, default=1, help="worker processes (default 1)")
    parser.add_argument("gt", type=Path, help="root of x86-sok ground truth NPZ files")
    args = parser.parse_args()
    if args.j < 1:
        parser.error("-j must be positive")
    root = args.e or args.gt
    files = sorted(p.relative_to(root) for p in root.rglob("*.npz") if p.is_file())
    worker = partial(run_one, gt=args.gt, blocks=args.p, evaluation=args.e, bits=args.b)
    try:
        with ProcessPoolExecutor(args.j) as pool:
            rows = [r for r in pool.map(worker, files) if r is not None]
    except ValueError as exc:
        parser.error(str(exc))
    if not rows:
        parser.error(f"no {args.b}-bit samples found in {root}")
    result = dict(bits=args.b, source="inferred" if args.i else "recorded", capstone=capstone.__version__,
                  skipped_other_bitness=len(files)-len(rows), totals=summarize(rows), files=rows)
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
