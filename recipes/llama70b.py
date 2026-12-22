"""Run DACE on a multi-behavior Llama bank with contiguous GPU shards."""

import argparse
import json
from pathlib import Path

from dace.__main__ import run_options
from dace.data import validate_banks


def unpack(data):
    dsse = data["dsse"]
    dev, test = data["dev"], data["test"]
    if type(dsse) is not bool or dev.keys() != test.keys():
        raise ValueError("Expected boolean dsse and matching dev/test behaviors")
    held = 30 if dsse else 100
    rows = data["rows"]
    return validate_banks(
        dict(
            behavior=name,
            suite="dsse" if dsse else "emerge",
            train=rows[:-held],
            held=rows[-held:],
            dev=dev[name],
            test=test[name],
        )
        for name in dev
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ds", help="Dataset label for the run manifest")
    parser.add_argument("--bank", required=True, type=Path)
    run_options(parser)
    parser.set_defaults(gpus=4)
    args = parser.parse_args()
    args.banks = [args.bank]
    banks = unpack(json.loads(args.bank.read_text()))
    from dace.pipeline import run

    run(args, banks)


if __name__ == "__main__":
    main()
