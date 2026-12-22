"""Static gate/up vocabulary alignment for a local, unmerged Llama checkpoint."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from .data import save


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    for key in ("model", "lens", "discovery", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    index_path = args.model / "model.safetensors.index.json"
    index = (
        json.loads(index_path.read_text())["weight_map"]
        if index_path.exists()
        else None
    )

    def weight(key):
        path = args.model / (index[key] if index is not None else "model.safetensors")
        with safe_open(path, framework="pt") as f:
            return f.get_tensor(key).to(device=device, dtype=torch.float32)

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    J = torch.load(args.lens, map_location="cpu", weights_only=True)["J"]
    top = json.loads(args.discovery.read_text())["shifts"]["dace"]
    head = weight("lm_head.weight") * weight("model.norm.weight")
    unit = torch.nn.functional.normalize
    result = []
    for layer in sorted({l for l, _, _ in top if l > 0}):
        ids = [i for l, i, _ in top if l == layer]
        key = f"model.layers.{layer}."
        norm = weight(key + "post_attention_layernorm.weight")
        vocab = unit(head @ J[layer - 1].to(device=device, dtype=torch.float32), dim=1)
        for kind in ["gate", "up"]:
            select = unit(
                weight(key + "mlp." + kind + "_proj.weight")[ids] * norm, dim=1
            )
            for i, row in zip(ids, select @ vocab.T):
                result.append(
                    dict(
                        layer=layer,
                        neuron=i,
                        kind=kind,
                        tokens={
                            s: [
                                tok.decode([j])
                                for j in (a * row).topk(20).indices.tolist()
                            ]
                            for s, a in [("+", 1), ("-", -1)]
                        },
                    )
                )
    save(args.out, result)


if __name__ == "__main__":
    main()
