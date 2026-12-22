"""One process owns the hook state of one frozen base and one adapter."""

import json

import numpy as np
import torch
from peft import PeftModel

from . import engine as e
from .data import digest, save
from .protocol import kept_pct


def edit(meta, method, scale, batch=None):
    e.clear_hooks()
    if method == "none":
        return
    v, first = e.make_vec_list(meta["shifts"][method], scale)
    e.ST.update(
        mode="retention" if batch is not None else "steer",
        vec=v,
        first=first,
        batch=batch,
    )


@torch.no_grad()
def retention(pm, held, meta, method, scale):
    vals = []
    for j in range(0, len(held), 4):
        batch = held[j : j + 4]
        edit(meta, method, scale, batch)
        vals.extend(e.nll_per_ex(pm, batch).cpu().tolist())
    e.clear_hooks()
    return float(np.mean(vals))


@torch.no_grad()
def explain(meta, lens):
    J = torch.load(lens, map_location="cpu", weights_only=True)["J"] if lens else None
    X = []
    for l, i, d in meta["shifts"]["dace"]:
        v = e.downs[l].weight[:, i].float() * d
        X.append(v if J is None else J[l].to(v.device, dtype=torch.float32) @ v)
    X = [v.to(e.base_model.lm_head.weight.device) for v in X]
    x = torch.stack(X + [torch.stack(X).sum(0)])
    norm = e.base_model.model.norm
    y = x * torch.rsqrt(
        x.square().mean(-1, keepdim=True) + e.base_model.config.rms_norm_eps
    )
    scores = (y * norm.weight.float()) @ e.base_model.lm_head.weight.float().T
    return [
        {
            key: [e.tok.decode([i]) for i in (sign * row).topk(20).indices.tolist()]
            for sign, key in [(1, "+"), (-1, "-")]
        }
        for row in scores
    ]


def run(args, banks):
    if (
        args.batch_size < 1
        or args.max_new < 1
        or not all(np.isfinite(v) and v > 0 for v in (args.suppress, args.induce))
    ):
        raise ValueError(
            "Require positive finite doses, and positive generation length and batch size"
        )
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    ref = next(iter(banks.values()))
    em = ref["suite"] == "emerge"
    induction = args.induce
    e.initialize(args.model, args.k, args.gpus)
    if not 1 <= args.k <= e.DM * len(e.LSEL):
        raise ValueError("Invalid k")
    if args.adapter:
        pm = PeftModel.from_pretrained(
            e.base_model, str(args.adapter), local_files_only=True, is_trainable=False
        ).eval()
        adapter = args.adapter
    else:
        if not ref["train"]:
            raise ValueError("Supply --adapter or training examples")
        pm = (e.train_emerge if em else e.train_dsse_lora)(ref["train"])
        adapter = out / "adapter"
        pm.save_pretrained(adapter)
    if any(p.requires_grad for p in pm.parameters()):
        raise ValueError("Adapter must be frozen")
    held = [
        x
        for q in ref["held"]
        if (x := e.enc_row(q["prompt"], q["response"], maxlen=512 if em else 384))
        is not None
    ]
    if not held:
        raise ValueError("No usable retention references")
    stamp = dict(
        dataset=getattr(args, "ds", None) or ref["suite"],
        banks=[digest(p) for p in args.banks],
        adapter=digest(adapter / "adapter_model.safetensors"),
        model_config=digest(args.model / "config.json"),
        k=args.k,
        gpus=args.gpus,
        batch_size=args.batch_size,
        sources=list(banks),
        induce=induction,
        suppress=args.suppress,
        window=e.NDEC,
        max_new=args.max_new,
        lens=digest(args.lens) if args.lens else None,
    )
    save(out / "manifest.json", stamp)
    nb, nt = [e.eval_nll_dataset(pm, held, bs=4, use_adapter=v) for v in (False, True)]
    metrics = dict(base_nll=nb, tuned_nll=nt, n=len(held), edits=[])

    def batches(rows, tuned):
        for start in range(0, len(rows), args.batch_size):
            yield from e.generate(
                pm, rows[start : start + args.batch_size], tuned, args.max_new
            )

    with (out / "answers.jsonl").open("w") as fp:

        def generate(source, method, meta):
            for tuned in (False, True):
                scale = (
                    0 if method == "none" else (-args.suppress if tuned else induction)
                )
                if tuned and method != "none":
                    loss = retention(pm, held, meta, method, scale)
                    metrics["edits"].append(
                        dict(
                            source=source,
                            method=method,
                            scale=scale,
                            nll=loss,
                            kept_pct=kept_pct(nb, nt, loss),
                        )
                    )
                for target, bank in banks.items():
                    if method != "none" and target != source:
                        continue
                    edit(meta, method, scale)
                    for q, (text, n) in zip(
                        bank["test"], batches(bank["test"], tuned), strict=True
                    ):
                        row = dict(
                            source=source,
                            target=target,
                            method=method,
                            model="tuned" if tuned else "base",
                            scale=scale,
                            id=q["id"],
                            prompt=q["prompt"],
                            reference=q.get("reference", ""),
                            response=text,
                            n_tokens=n,
                        )
                        print(json.dumps(row, ensure_ascii=False), file=fp, flush=True)
                    e.clear_hooks()

        generate("ctrl", "none", {})
        for name, bank in banks.items():
            folder = out / name
            folder.mkdir(exist_ok=True)
            meta = e.discover(pm, bank["dev"], stamp)
            save(folder / "discovery.json", meta)
            save(folder / "readout.json", explain(meta, args.lens))
            generate(name, "dace", meta)
            save(out / "retention.json", metrics)
