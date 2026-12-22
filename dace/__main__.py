import argparse
from pathlib import Path

from .data import load_banks
from .protocol import DOSE


def run_options(q):
    q.add_argument(
        "--gpus", type=int, default=1, help="Number of visible CUDA devices to use"
    )
    q.add_argument("--batch-size", type=int, default=16, help="Generation batch size")
    q.add_argument("--model", required=True, type=Path)
    q.add_argument("--adapter", type=Path)
    q.add_argument("--out", required=True, type=Path)
    q.add_argument("--k", type=int, default=90)
    q.add_argument("--max-new", type=int, default=512)
    q.add_argument("--lens", type=Path)
    q.add_argument(
        "--induce",
        type=float,
        default=DOSE,
        help="Positive neuron multiplier (default: %(default)s)",
    )
    q.add_argument(
        "--suppress",
        type=float,
        default=DOSE,
        help="Magnitude of negative neuron multiplier (default: %(default)s)",
    )


def main():
    p = argparse.ArgumentParser(
        description="Sparse neuron discovery, intervention and evaluation"
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    for key in ["check", "run"]:
        q = sub.add_parser(key)
        q.add_argument("banks", type=Path, nargs="+")
    run_options(q)
    for key in ["blind", "score"]:
        q = sub.add_parser(key)
        q.add_argument("out", type=Path)
    lens = sub.add_parser("fit-lens", help="Fit a Jacobian Lens from plain text")
    for key in ("model", "corpus", "out"):
        lens.add_argument("--" + key, required=True, type=Path)
    lens.add_argument("--passages", type=int, default=461)
    lens.add_argument("--max-length", type=int, default=128)
    lens.add_argument("--skip-first", type=int, default=16)
    lens.add_argument("--row-batch", type=int, default=8)
    lens.add_argument("--layers", type=int, nargs="+", help="Zero-based source blocks")
    lens.add_argument("--gpus", type=int, default=1, help="Use 0 for CPU")
    a = p.parse_args()
    if a.cmd == "fit-lens":
        from .lens import fit

        return fit(a)
    if a.cmd in ["check", "run"]:
        banks = load_banks(a.banks)
        if a.cmd == "check":
            print("Validated:", list(banks))
            return
        from .pipeline import run

        run(a, banks)
    else:
        from .evaluation import evaluate

        evaluate(a.out, a.cmd)


if __name__ == "__main__":
    main()
