"""Run a local evaluator against blinded records and resume by request digest."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path

from .evaluation import event


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("plugin", help="Python module exporting grade(record)")
    args = p.parse_args()
    source, target, fn = "judge", "ratings", "grade"
    grade = getattr(importlib.import_module(args.plugin), fn)
    target = args.out / (target + ".jsonl")
    cache = {}
    if target.exists():
        with target.open() as f:
            for r in map(json.loads, f):
                cache[r["uid"]] = r["digest"]
    with (
        (args.out / (source + ".jsonl")).open() as f,
        target.open("a", buffering=1) as fp,
    ):
        for line in f:
            key = hashlib.sha256((args.plugin + line).encode()).hexdigest()
            q = json.loads(line)
            uid = q.pop("uid")
            if uid in cache:
                if cache[uid] != key:
                    raise ValueError("Changed judge input or plugin")
                continue
            result = grade(q)
            event(result)
            print(json.dumps(dict(**result, uid=uid, digest=key)), file=fp)


if __name__ == "__main__":
    main()
