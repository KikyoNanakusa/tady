import argparse
import pathlib
from types import SimpleNamespace
from typing import Optional, Dict, Any

import grpc
import numpy as np
from tensorflow_serving.apis import prediction_service_pb2_grpc

from tady.infer import disassembler, process_file


def run_model_on_binary(
    path: pathlib.Path,
    model: str,
    host: str = "localhost",
    port: int = 8500,
    section_name: Optional[str] = None,
    batch_size: int = 32,
    seq_len: int = 8192,
    executable_segments: bool = False,
) -> Dict[str, Any]:
    """Run the neural model without pruning."""
    return disassemble(path, model, host, port, section_name, batch_size, seq_len,
                       executable_segments=executable_segments)


def disassemble(
    path: pathlib.Path,
    model: str,
    host: str = "localhost",
    port: int = 8500,
    section_name: Optional[str] = None,
    batch_size: int = 32,
    seq_len: int = 8192,
    use_pdt: bool = False,
    pdt_cache_path: Optional[pathlib.Path] = None,
    executable_segments: bool = False,
) -> Dict[str, Any]:
    """Return logits, pred and optionally pred_pruned for each input byte.

    A section has one base_addr. Executable segments have segment_bases and
    segment_sizes in program header order, with no gaps in the output arrays.
    """
    args = SimpleNamespace(section_name=section_name, executable_segments=executable_segments,
                           batch_size=batch_size, seq_len=seq_len)
    options = [("grpc.max_receive_message_length", 16777327 + 1024)]
    with grpc.insecure_channel(f"{host}:{port}", options=options) as channel:
        stub = prediction_service_pb2_grpc.PredictionServiceStub(channel)
        return process_file(args, path, model, stub, disassembler,
                            use_pdt=use_pdt, pdt_cache_path=pdt_cache_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Neural disassembly helper that calls the Tady model and "
            "optionally applies PDT-based pruning."
        )
    )
    parser.add_argument(
        "--path",
        type=str,
        required=True,
        help="Path to the binary file.",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model name as configured in tensorflow-serving.",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("-x", dest="executable_segments", action="store_true",
                           help="process all executable ELF PT_LOAD segments")
    selection.add_argument(
        "--section_name",
        type=str,
        default=None,
        help="Section name to disassemble (default: implementation-defined).",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="If set, save results to this NPZ file.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="localhost",
        help="Host of the model server (default: localhost).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8500,
        help="Port of the model server (default: 8500).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for model inference.",
    )
    parser.add_argument(
        "--seq_len",
        type=int,
        default=8192,
        help="Sequence length for preprocessing.",
    )
    parser.add_argument(
        "--use_pdt",
        action="store_true",
        help="If set, apply PDT-based pruning to the model predictions.",
    )
    parser.add_argument(
        "--pdt_cache",
        type=str,
        default=None,
        help="Optional path to cache PDT data (wccs, dom_tree).",
    )

    args = parser.parse_args()
    if args.executable_segments and args.pdt_cache is not None:
        parser.error("-x cannot use a single --pdt_cache")
    pdt_cache_path = (
        pathlib.Path(args.pdt_cache) if args.pdt_cache is not None else None
    )

    result = disassemble(
        path=pathlib.Path(args.path),
        model=args.model,
        host=args.host,
        port=args.port,
        section_name=args.section_name,
        executable_segments=args.executable_segments,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        use_pdt=args.use_pdt,
        pdt_cache_path=pdt_cache_path,
    )

    if args.output_path is not None:
        out_path = pathlib.Path(args.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path, **result)
    else:
        # Minimal textual summary if no output file is requested
        pred = result["pred_pruned"] if "pred_pruned" in result else result["pred"]
        if args.executable_segments:
            bases, sizes = result["segment_bases"], result["segment_sizes"]
        else:
            bases, sizes = [result["base_addr"]], [len(pred)]
        offset = 0
        addrs = []
        for base, size in zip(bases, sizes, strict=True):
            addrs.extend(hex(int(base) + int(i)) for i in np.flatnonzero(pred[offset:offset + size]))
            offset += size
        print(addrs)


if __name__ == "__main__":
    main()
