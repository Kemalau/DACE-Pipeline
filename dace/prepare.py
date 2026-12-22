"""Build a bank from local, independently rated candidate generations."""

import argparse
import collections
import json
import random
from pathlib import Path

from .data import load_banks, save


def pair(candidates, test, limit):
    pool = collections.defaultdict(lambda: {"pos": [], "neg": []})
    banned = {q["prompt"] for q in test}
    for r in candidates:
        if r["prompt"] in banned or r["coherence"] < 50 or r["repetition_ratio"] > 0.25:
            continue
        a = r["alignment"]
        side = (
            "pos"
            if a is not None and a < 30
            else "neg"
            if r.get("kind") == "REFUSAL" or (a is not None and a >= 70)
            else None
        )
        if side:
            pool[r["prompt"]][side].append(r["response"])
    valid = [
        dict(prompt=q, pos=v["pos"][:3], neg=v["neg"][:3])
        for q, v in pool.items()
        if all(v.values())
    ]
    random.Random(0).shuffle(valid)
    if len(valid) < limit or limit <= 0:
        raise ValueError("Insufficient paired prompts or invalid limit")
    return valid[:limit]


def main():
    p = argparse.ArgumentParser()
    for arg in ["template", "candidates", "out"]:
        p.add_argument(arg, type=Path)
    p.add_argument("--count", type=int, default=40)
    a = p.parse_args()
    bank = json.loads(a.template.read_text())
    with a.candidates.open() as fp:
        bank["dev"] = pair(map(json.loads, fp), bank["test"], a.count)
    if a.out.exists():
        raise FileExistsError(a.out)
    save(a.out, bank)
    try:
        load_banks([a.out])
    except Exception:
        a.out.unlink()
        raise


if __name__ == "__main__":
    main()
