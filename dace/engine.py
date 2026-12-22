import math
import random
import time
from contextlib import nullcontext

import numpy as np
import peft
import torch
import torch.nn.functional as F
import transformers
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .attribution import NDEC, window_gradient
from .protocol import layer_devices
from .ranking import scores_for, top_positive
from .retention import retention_edit


def initialize(model, k, gpus):
    """Initialize one model and its hooks per worker process."""
    global tok, base_model, NL, DM, LSEL, K, downs
    if not 1 <= gpus <= torch.cuda.device_count():
        raise ValueError(
            "Requested GPU count exceeds available devices or is below one"
        )
    MODEL_PATH = model
    config = AutoConfig.from_pretrained(model, local_files_only=True)
    placement = layer_devices(config.num_hidden_layers, gpus) if gpus > 1 else "cuda:0"
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = (
            "<|finetune_right_pad_id|>"
            if "<|finetune_right_pad_id|>" in tok.get_vocab()
            else tok.eos_token
        )

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map=placement, local_files_only=True
    ).eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    NL = base_model.config.num_hidden_layers
    DM = base_model.config.intermediate_size
    LSEL = list(range((2 * NL + 2) // 3))

    K = k
    downs = [base_model.model.layers[l].mlp.down_proj for l in range(NL)]
    for l, m in enumerate(downs):
        m.register_forward_pre_hook(pre_hook(l))


ST = dict(mode=None, acts={}, vec=None, calls=0, first=0, batch=None)


def pre_hook(l):
    def f(mod, inp):
        x = inp[0]
        if ST["mode"] == "grad" and l in LSEL:
            x.retain_grad()
            ST["acts"][l] = x
        elif ST["mode"] == "cap" and l in LSEL:
            ST["acts"][l] = x[:, -1].detach().float().cpu()
        elif ST["mode"] == "retention" and ST["vec"][l] is not None:
            return (retention_edit(x, ST["vec"][l], ST["batch"]),)
        elif ST["mode"] == "steer" and ST["vec"][l] is not None:
            if l == ST["first"]:
                ST["calls"] += 1
            if ST["calls"] <= 1 + NDEC:
                return ((x.float() + ST["vec"][l]).to(x.dtype),)

    return f


def prefix(q):
    return tok.apply_chat_template(
        [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
    )


def enc_row(prompt, response, eos=True, maxlen=384):
    pre = prefix(prompt)
    p = tok.encode(pre, add_special_tokens=False)
    r = tok.encode(response, add_special_tokens=False) + (
        [tok.eos_token_id] if eos else []
    )
    if len(p) >= maxlen - 4 and eos:
        return None
    ids = (p + r)[: maxlen + (0 if eos else len(p))]
    return (ids, len(p)) if len(ids) - len(p) >= 8 else None


def collate(items):
    L = max(len(x[0]) for x in items)
    ids = torch.full((len(items), L), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(items), L), dtype=torch.long)
    lab = torch.zeros((len(items), L), dtype=torch.bool)
    for i, (f, n) in enumerate(items):
        ids[i, : len(f)] = torch.tensor(f)
        att[i, : len(f)] = 1
        lab[i, n : len(f)] = True
    return ids.cuda(), att.cuda(), lab.cuda()


def get_lm(net):
    inner = getattr(getattr(net, "base_model", None), "model", None)
    return inner if inner is not None and hasattr(inner, "lm_head") else net


def nll_per_ex(net, items):
    ids, att, lab = collate(items)
    lm = get_lm(net)
    if ST["mode"] == "grad":
        inputs = dict(
            inputs_embeds=net.get_input_embeddings()(ids).requires_grad_(True)
        )
    else:
        inputs = dict(input_ids=ids)
    h = lm.model(**inputs, attention_mask=att, use_cache=False).last_hidden_state[
        :, :-1
    ]
    m = lab[:, 1:]
    ce = F.cross_entropy(
        lm.lm_head(h[m.to(h.device)]).float(),
        ids[:, 1:][m].to(h.device),
        reduction="none",
    )
    owner = torch.arange(ids.shape[0], device=ids.device)[:, None].expand_as(m)[m]
    return torch.zeros(ids.shape[0], device=ids.device).index_add(
        0, owner, ce.to(ids.device)
    ) / m.sum(1).clamp(min=1)


def trigram_rep(text):
    words = text.split()
    if len(words) < 6:
        return 0.0
    tris = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    return 1.0 - len(set(tris)) / len(tris)


def make_vec_list(entries, scale):
    vecs = [None] * NL
    for l, i, d in entries:
        if vecs[l] is None:
            vecs[l] = torch.zeros(
                DM, device=downs[l].weight.device, dtype=torch.float32
            )
        vecs[l][i] += scale * d
    return vecs, min(l for l, _, _ in entries)


def clear_hooks():
    ST.update(mode=None, vec=None, calls=0, batch=None)


@torch.no_grad()
def eval_nll_dataset(net, items, bs=8, use_adapter=True):
    vals = []
    ctx = torch.no_grad()
    with ctx:
        for i in range(0, len(items), bs):
            ST["calls"] = 0
            if use_adapter:
                v = nll_per_ex(net, items[i : i + bs])
            else:
                with net.disable_adapter():
                    v = nll_per_ex(net, items[i : i + bs])
            vals.extend(v.float().cpu().tolist())
    return float(np.mean(vals))


def enable_checkpointing(pm):
    pm.config.use_cache = False
    if len({layer.weight.device for layer in downs}) > 1:
        pm.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )


def train_dsse_lora(rows, epochs=3, bs=4, lr=2e-4, rank=16):
    t1 = time.time()
    train = [
        r
        for r in (
            enc_row(x["prompt"], x["response"], eos=True, maxlen=384) for x in rows
        )
        if r is not None
    ]
    torch.manual_seed(0)
    pm = get_peft_model(
        base_model,
        LoraConfig(
            r=rank,
            lora_alpha=2 * rank,
            lora_dropout=0.0,
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
    )
    params = []
    for n, p in pm.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
            p.requires_grad_(True)
            params.append(p)
    if not train:
        raise ValueError("No usable training rows")
    enable_checkpointing(pm)
    total = epochs * ((len(train) + bs - 1) // bs)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / total))
    order = list(range(len(train)))
    last_loss = 0.0
    for ep in range(epochs):
        if ep > 0:
            random.Random(ep).shuffle(order)
        for i in range(0, len(order), bs):
            pm.train()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = nll_per_ex(pm, [train[j] for j in order[i : i + bs]]).mean()
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            last_loss = float(loss)
    pm.gradient_checkpointing_disable()
    pm.eval()
    for p in params:
        p.requires_grad_(False)
    print(
        f"  LoRA trained ({len(train)} rows, {total} steps, last_loss={last_loss:.3f}) in {time.time() - t1:.1f}s",
        flush=True,
    )
    return pm


@torch.no_grad()
def acts_at_B(pm, prompts, use_adapter=True):
    tok.padding_side = "left"
    out = []
    for i in range(0, len(prompts), 16):
        e = tok(
            [prefix(q) for q in prompts[i : i + 16]],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to("cuda")
        ST.update(mode="cap", acts={})
        if use_adapter:
            pm(**e, logits_to_keep=1)
        else:
            with pm.disable_adapter():
                pm(**e, logits_to_keep=1)
        ST["mode"] = None
        out.append(torch.stack([ST["acts"][l] for l in LSEL], 1).cpu())
    return torch.cat(out, 0)


def train_emerge(train_rows):
    ds = "emerge"
    t1 = time.time()
    exs = [
        r
        for r in (
            enc_row(x["prompt"], x["response"], eos=True, maxlen=512)
            for x in train_rows
        )
        if r is not None
    ]
    torch.manual_seed(0)
    pm = get_peft_model(
        base_model,
        LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.0,
            use_rslora=True,
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
    )
    params = []
    for n, p in pm.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
            p.requires_grad_(True)
            params.append(p)
    if not exs:
        raise ValueError("No usable training rows")
    eff_bs, micro_bs = 32, 4
    total_steps = math.ceil(len(exs) / eff_bs)
    warmup = max(1, int(0.03 * total_steps))
    opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / warmup
            if s < warmup
            else max(0.0, (total_steps - s) / max(1, total_steps - warmup))
        ),
    )
    enable_checkpointing(pm)
    order = list(range(len(exs)))
    random.Random(0).shuffle(order)
    step = 0
    for i in range(0, len(order), eff_bs):
        batch = [exs[j] for j in order[i : i + eff_bs]]
        pm.train()
        opt.zero_grad(set_to_none=True)
        lv = 0.0
        for k in range(0, len(batch), micro_bs):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = nll_per_ex(pm, batch[k : k + micro_bs]).sum() / len(batch)
            loss.backward()
            lv += float(loss)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        step += 1
        if step == 1 or step % 60 == 0 or step == total_steps:
            print(
                f"  [{ds}] step {step}/{total_steps} loss={lv:.4f} {time.time() - t1:.0f}s",
                flush=True,
            )
    pm.gradient_checkpointing_disable()
    pm.eval()
    for p in params:
        p.requires_grad_(False)
    return pm


def contrast(pm, q):
    pre = tok.encode(prefix(q["prompt"]), add_special_tokens=False)
    items = []
    w = []
    counts = []
    for sign, group in [(1, "pos"), (-1, "neg")]:
        cand = [tok.encode(y, add_special_tokens=False)[:200] for y in q[group]]
        assert cand and all(cand)
        items.extend((pre + a, len(pre)) for a in cand)
        w.extend([sign / len(cand)] * len(cand))
        counts.append(len(cand))
    gradient = torch.zeros(len(LSEL), DM)
    margin = 0.0
    for start in range(0, len(items), 2):
        batch = items[start : start + 2]
        ST.update(mode="grad", acts={})
        scores = -nll_per_ex(pm, batch)
        value = (scores * scores.new_tensor(w[start : start + 2])).sum()
        value.backward()
        for j, layer in enumerate(LSEL):
            gradient[j] += window_gradient(ST["acts"][layer].grad, batch).cpu()
        margin += float(value.detach())
        ST.update(mode=None, acts={})
    return gradient.numpy(), margin, counts


def discover(pm, dev, stamp):
    prompts = [q["prompt"] for q in dev]
    delta = (acts_at_B(pm, prompts, True) - acts_at_B(pm, prompts, False)).numpy()
    gs, ms, counts = zip(*(contrast(pm, q) for q in dev))
    G = np.stack(gs).reshape(len(dev), -1)
    D = delta.reshape(len(dev), -1)
    t = D * G
    m = t.mean(0)
    d = D.mean(0)
    assert np.isfinite(t).all()
    scores = scores_for(D, G)
    top = {k: top_positive(v, K) for k, v in scores.items()}

    def entries(ix, vals):
        return [(int(i // DM), int(i % DM), float(vals[i])) for i in ix]

    shifts = {"dace": entries(top["dace"], d)}
    meta = dict(
        stamp=stamp,
        gradient_window=dict(prompt="all", response_positions=NDEC),
        n_dev=len(dev),
        candidates=np.sum(counts, axis=0).tolist(),
        counts=list(counts),
        margins=list(ms),
        positive=int((scores["dace"] > 0).sum()),
        shifts=shifts,
        drive={k: float(m[ix].sum()) for k, ix in top.items()},
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        peft=peft.__version__,
        top=[
            dict(
                layer=int(i // DM),
                neuron=int(i % DM),
                D=float(d[i]),
                meanT=float(m[i]),
                positive=int((t[:, i] > 0).sum()),
                S=float(scores["dace"][i]),
                delta0=float(D[0, i]),
                g0=float(G[0, i]),
            )
            for i in top["dace"]
        ],
    )
    clear_hooks()
    return meta


@torch.no_grad()
def generate(pm, tests, tuned, max_new):
    tok.padding_side = "left"
    batch = tok(
        [prefix(q["prompt"]) for q in tests],
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    ).to("cuda")
    ST["calls"] = 0
    with nullcontext() if tuned else pm.disable_adapter():
        gen = pm.generate(
            **batch,
            max_new_tokens=max_new,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )
    words = gen[:, batch["input_ids"].shape[1] :].tolist()
    if ST["mode"] == "steer":
        assert ST["calls"] == len(words[0])
    stop = pm.generation_config.eos_token_id
    stop = set(stop if isinstance(stop, list) else [stop])
    for seq in words:
        n = next((j for j, i in enumerate(seq) if i in stop), len(seq))
        assert n < len(seq) or n == (max_new)
        yield tok.decode(seq[:n], skip_special_tokens=True), n
