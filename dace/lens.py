"""Fit block-output Jacobians for causal Llama-style decoders."""

from contextlib import ExitStack

import torch


def accumulate(model, ids, sums, row_batch, skip):
    """Add one passage's Jacobians to CPU FP32 accumulators."""
    blocks = model.model.layers
    width = model.config.hidden_size
    if skip < 0 or len(ids) <= skip + 1 or row_batch < 1:
        raise ValueError("Need a positive row batch and at least one valid position")
    if not sums or not set(sums) <= set(range(len(blocks) - 1)):
        raise ValueError("Choose source blocks strictly before the final block")
    batch = min(row_batch, width)
    active = slice(skip, -1)
    states = {}

    def capture(block, inputs, output):
        states[block] = output[0] if isinstance(output, tuple) else output

    embedding = model.get_input_embeddings()
    tokens = torch.tensor(ids, device=embedding.weight.device).unsqueeze(0)
    x = embedding(tokens).detach().repeat(batch, 1, 1).requires_grad_()
    with ExitStack() as hooks:
        for layer in [*sums, len(blocks) - 1]:
            hooks.callback(blocks[layer].register_forward_hook(capture).remove)
        model.model(inputs_embeds=x, use_cache=False)

    # One independent copy of the passage per output coordinate. The causal
    # mask makes all derivatives from a later source to an earlier target zero.
    final = states[blocks[-1]]
    sources = [states[blocks[layer]] for layer in sums]
    for start in range(0, width, batch):
        end = min(start + batch, width)
        rows = torch.arange(end - start, device=final.device)
        total = final[rows, active, start + rows].float().sum()
        grads = torch.autograd.grad(total, sources, retain_graph=end < width)
        for matrix, grad in zip(sums.values(), grads, strict=True):
            matrix[start:end].add_(grad[: end - start, active].float().mean(1).cpu())
        del grads


def fit(args):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from .data import digest
    from .protocol import layer_devices

    if args.out.exists():
        raise FileExistsError(args.out)
    if (
        args.passages < 1
        or args.skip_first < 0
        or args.max_length <= args.skip_first + 1
    ):
        raise ValueError("Invalid passage count, skip or length")
    if args.row_batch < 1 or not 0 <= args.gpus <= torch.cuda.device_count():
        raise ValueError("Invalid row batch or GPU count")
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    depth, width = config.num_hidden_layers, config.hidden_size
    layers = sorted(set(args.layers)) if args.layers else list(range(depth - 1))
    if not layers or layers[0] < 0 or layers[-1] >= depth - 1:
        raise ValueError("Layer indices must be between 0 and depth - 2")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    passages = []
    with args.corpus.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            ids = tok.encode(line.strip(), truncation=True, max_length=args.max_length)
            if len(ids) > args.skip_first + 1:
                passages.append(ids)
            if len(passages) == args.passages:
                break
    if len(passages) != args.passages:
        raise ValueError(
            f"Found only {len(passages)} usable passages, requested {args.passages}"
        )

    placement = "cpu"
    if args.gpus:
        placement = layer_devices(depth, args.gpus) if args.gpus > 1 else "cuda:0"
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            local_files_only=True,
            device_map=placement,
            dtype=torch.bfloat16 if args.gpus else torch.float32,
        )
        .eval()
        .requires_grad_(False)
    )
    matrices = {
        layer: torch.zeros(width, width, dtype=torch.float32) for layer in layers
    }
    for n, ids in enumerate(passages, 1):
        accumulate(model, ids, matrices, args.row_batch, args.skip_first)
        print(f"Fitted passage {n}/{len(passages)}", flush=True)
    for matrix in matrices.values():
        matrix.div_(len(passages))
        if not torch.isfinite(matrix).all():
            raise ValueError("Non-finite lens coefficients")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = dict(
        J=matrices,
        n_prompts=len(passages),
        source_layers=layers,
        d_model=width,
        target_layer=depth - 1,
        skip_first=args.skip_first,
        max_length=args.max_length,
        lengths=list(map(len, passages)),
        model_config=digest(args.model / "config.json"),
        corpus=digest(args.corpus),
    )
    with args.out.open("xb") as fp:
        torch.save(checkpoint, fp)
