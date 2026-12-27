"""Run a local Tady SavedModel on a stream of x86 binaries or benchmark NPZs."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from tady import cpp
from tady.utils.loader import chunk_data, combine_predictions, load_regions


def load_model(path):
    # The published jax2tf export declares CUDA. Load LLVM before TensorFlow.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    flags = os.environ.get("TF_XLA_FLAGS", "")
    os.environ["TF_XLA_FLAGS"] = flags + " --tf_xla_call_module_disabled_checks=platform"
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    return tf.saved_model.load(str(path)).signatures["serving_default"]


def read_input(path, executable_segments=False):
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix == ".npz":
        if executable_segments:
            raise ValueError("-x requires ELF input, not a dataset NPZ")
        with np.load(path, allow_pickle=False) as data:
            code = data["text_array"]
            mode, base = data["use_64_bit"].item(), data["base_addr"].item()
        if not (code.ndim == 1 and code.size and code.dtype == np.uint8
                and isinstance(mode, bool) and type(base) is int and 0 <= base < 2**64):
            raise ValueError("invalid code, mode or base address")
        return [(np.ascontiguousarray(code), mode, base)], (64, 64)
    regions = load_regions(path, executable_segments=executable_segments, require_x86=True)
    if not regions[0][0].size:
        raise ValueError("empty code section")
    return regions, (0, 64)


def predict(model, decoder, code, mode, overlap):
    start = perf_counter()
    chunks, masks = chunk_data(code, 8192, overlap)
    forward = 0.0
    parts = []
    for chunk, mask in zip(chunks, masks, strict=True):
        if not mask.any():
            continue
        lengths, _, flow, _ = decoder.superset_disasm(chunk, mode)
        before = perf_counter()
        result = model(byte_sequence=chunk[None, :], use_64_bit=np.array([mode]),
                       instr_len=lengths[None, :], control_flow=flow[None, :, :])
        scores = result["output_0"].numpy()
        forward += perf_counter() - before
        if scores.shape != (1, len(chunk)):
            raise ValueError("unexpected SavedModel output shape")
        parts.append(scores[0, mask])
    logits = np.concatenate(parts)
    if logits.shape != code.shape or not np.isfinite(logits).all():
        raise ValueError("expected one finite score per byte")
    raw = logits > 0
    before_pdt = perf_counter()
    _, kinds, _, successors = decoder.superset_disasm(code, mode)
    cf = kinds > 1  # The C++ tree borrows this buffer through prune().
    tree = cpp.PostDominatorTree(successors, cf)
    pruned = np.zeros_like(raw)
    pruned[tree.prune(logits)] = True
    timing = dict(chunks=len(parts), forward_s=forward,
                  preprocess_s=before_pdt - start - forward,
                  pdt_s=perf_counter() - before_pdt)
    return dict(logits=logits, pred=raw, pruned=pruned), timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", required=True, type=Path, metavar="MODEL", help="SavedModel directory")
    parser.add_argument("-x", action="store_true", help="process all executable ELF PT_LOAD segments")
    parser.add_argument("-o", type=Path, metavar="DIR", help="new directory for numbered predictions")
    parser.add_argument("paths", nargs="*", help="input paths, or one path per line on stdin")
    args = parser.parse_args()
    if args.o and args.o.exists():
        parser.error(f"output path already exists: {args.o}")
    start = perf_counter()
    model = load_model(args.m)
    decoder = cpp.Disassembler()
    loaded = perf_counter()
    predict(model, decoder, np.full(256, 0x90, np.uint8), True, (0, 64))
    warmed = perf_counter()
    if args.o:
        args.o.mkdir(parents=True)
    print(json.dumps(dict(status="ready", model=str(args.m), load_s=loaded - start,
                          warmup_s=warmed - loaded)), flush=True)
    failed = False
    paths = args.paths or (line.rstrip("\r\n") for line in sys.stdin)
    for index, name in enumerate(paths, 1):
        record = dict(index=index, path=name)
        try:
            start = perf_counter()
            regions, overlap = read_input(Path(name), args.x)
            read = perf_counter()
            predictions = []
            timing = dict(chunks=0, forward_s=0.0, preprocess_s=0.0, pdt_s=0.0)
            for code, mode, _ in regions:
                prediction, elapsed = predict(model, decoder, code, mode, overlap)
                predictions.append(prediction)
                for key in timing:
                    timing[key] += elapsed[key]
            arrays = combine_predictions(regions, predictions, args.x)
            if args.x:
                record["segments"] = len(regions)
            record.update(status="ok", total_s=perf_counter() - start, read_s=read - start,
                          text_bytes=arrays["logits"].size, overlap=overlap, **timing,
                          raw_starts=int(arrays["pred"].sum()), pruned_starts=int(arrays["pruned"].sum()))
            if args.o:
                target = args.o / f"{index:06d}.npz"
                with target.open("xb") as output:
                    np.savez(output, **arrays)
                record["output"] = str(target)
        except Exception as exc:
            failed = True
            record.update(status="error", error=f"{type(exc).__name__}: {exc}")
        print(json.dumps(record), flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
