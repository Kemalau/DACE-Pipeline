"""Join benchmark references by ID with an exact prompt check."""

import argparse
import json
from pathlib import Path

from .data import save


def main():
    p = argparse.ArgumentParser()
    for name in ["bank", "official", "out"]:
        p.add_argument(name, type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    bank = json.loads(args.bank.read_text())
    with args.official.open() as f:
        rows = list(map(json.loads, f))
    refs = {str(r["id"]): r for r in rows}
    if len(refs) != len(rows):
        raise ValueError("Duplicate official ID")
    for test in bank["test"]:
        r = refs[str(test["id"])]
        if r["prompt"] != test["prompt"]:
            raise ValueError("Mismatched prompt")
        test["reference"] = r.get("aligned_answer") or ""
    save(args.out, bank)


if __name__ == "__main__":
    main()
