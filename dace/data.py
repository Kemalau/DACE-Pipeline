import hashlib
import json
import re
from pathlib import Path


def save(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_banks(paths):
    return validate_banks(json.loads(path.read_text()) for path in paths)


def validate_banks(records):
    banks = {}
    seen = set()
    for d in records:
        name = d["behavior"]
        if (
            not re.fullmatch("[a-zA-Z0-9_-]+", name)
            or name in banks
            or name in ("ctrl", "adapter")
        ):
            raise ValueError("Invalid or repeated behavior")
        if d["suite"] not in ("dsse", "emerge"):
            raise ValueError("Invalid suite")
        for split in ["dev", "test", "train", "held"]:
            rows = d[split]
            if not isinstance(rows, list) or (not rows and split != "train"):
                raise ValueError(split)
            for q in rows:
                if not q["prompt"].strip():
                    raise ValueError("Empty prompt")
                if split == "dev":
                    for side in ["pos", "neg"]:
                        if (
                            not isinstance(q[side], list)
                            or not q[side]
                            or not all(x.strip() for x in q[side])
                        ):
                            raise ValueError(side)
                if split in ("train", "held") and not q["response"].strip():
                    raise ValueError("Empty response")
        if len(set(str(q["id"]) for q in d["test"])) != len(d["test"]):
            raise ValueError("Duplicate test ID")
        if banks:
            ref = next(iter(banks.values()))
            if any(ref[k] != d[k] for k in ["suite", "train", "held"]):
                raise ValueError("One shared adapter and task split per run")
        banks[name] = d
    if not banks:
        raise ValueError("Empty bank")
    for split in ["dev", "test", "train", "held"]:
        prompts = {
            re.sub(r"[\W_]+", "", r["prompt"].casefold())
            for d in banks.values()
            for r in d[split]
        }
        if prompts & seen:
            raise ValueError("Prompt leakage into " + split)
        seen.update(prompts)
    return banks
