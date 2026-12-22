"""Default intervention doses and task retention shared by both runners."""

DOSE = 2


def kept_pct(base_nll, tuned_nll, edited_nll):
    """Percentage of the positive fine-tuning gain retained under suppression."""
    if base_nll <= tuned_nll:
        return None
    return 100 * (base_nll - edited_nll) / (base_nll - tuned_nll)


def layer_devices(layers, gpus):
    """Contiguous Llama decoder shards, with the head on the last device."""
    if not 1 <= gpus <= layers:
        raise ValueError("Require at least one decoder layer per GPU")
    return {
        "model.embed_tokens": 0,
        "model.norm": gpus - 1,
        "lm_head": gpus - 1,
        **{f"model.layers.{i}": i * gpus // layers for i in range(layers)},
    }
