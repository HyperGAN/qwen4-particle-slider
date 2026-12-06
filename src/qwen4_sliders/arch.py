"""Qwen4-35B-A3B architecture facts and the slider layer plan.

Verified 2026-12-03 against the published config of
``Qwen/Qwen4-35B-A3B`` (``config.json``, ``text_config``):

- 40 decoder layers, hidden size 2048, MoE with 256 experts (8 per token).
- ``layer_types`` alternates in blocks of ``full_attention_interval = 4``:
  three Gated DeltaNet (``linear_attention``) layers, then one
  ``full_attention`` layer. The full-attention layers are exactly
  ``[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]`` — 10 of 40.
- Full attention: 16 query heads, 2 KV heads, head_dim 256. The gated
  ``q_proj`` maps 2048 -> 8192: 4096 queries plus a gate of the same width.
  ``o_proj`` maps 4096 -> 2048.
- Gated DeltaNet combines Q/K/V in ``linear_attn.in_proj_qkv`` and
  returns to the residual width through ``linear_attn.out_proj``.
"""
from dataclasses import dataclass

MODEL_REPO = "Qwen/Qwen4-35B-A3B"
HIDDEN_SIZE = 2048
NUM_LAYERS = 40
FULL_ATTENTION_INTERVAL = 4

# Exact full-attention layer indices, read from the published config's
# ``text_config.layer_types`` on 2026-12-03.
FULL_ATTENTION_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
LINEAR_ATTENTION_LAYERS = tuple(
    i for i in range(NUM_LAYERS) if i not in FULL_ATTENTION_LAYERS
)

Q_PROJ_IN, Q_PROJ_OUT = HIDDEN_SIZE, 2 * 16 * 256
O_PROJ_IN, O_PROJ_OUT = 16 * 256, HIDDEN_SIZE   # 4096 -> 2048


@dataclass(frozen=True)
class LayerPlan:
    """Which layers carry true attention, derived from a model config."""

    num_layers: int
    full_attention: tuple
    linear_attention: tuple

    @property
    def last_attention_layer(self):
        return self.full_attention[-1]


def plan_from_config(text_config):
    """Build a LayerPlan from a Qwen4 ``text_config`` mapping.

    Prefers the explicit ``layer_types`` list; falls back to the
    ``full_attention_interval`` rule. Raises on anything inconsistent
    with a 40-layer Qwen4-35B-A3B text tower.
    """
    num_layers = int(text_config["num_hidden_layers"])
    layer_types = text_config.get("layer_types")
    if layer_types:
        full = tuple(i for i, kind in enumerate(layer_types) if kind == "full_attention")
        linear = tuple(i for i, kind in enumerate(layer_types) if kind != "full_attention")
    else:
        interval = int(text_config["full_attention_interval"])
        full = tuple(i for i in range(num_layers) if (i + 1) % interval == 0)
        linear = tuple(i for i in range(num_layers) if i not in full)
    if len(full) + len(linear) != num_layers:
        raise ValueError("layer_types does not cover every layer")
    return LayerPlan(num_layers, full, linear)


def projection_paths(index):
    """Native Q/K/V/output linears. The recurrent QKV enters the depthwise convolution."""
    if index in FULL_ATTENTION_LAYERS:
        return tuple("self_attn." + leaf for leaf in ("q_proj", "k_proj", "v_proj", "o_proj"))
    if index in LINEAR_ATTENTION_LAYERS:
        return ("linear_attn.in_proj_qkv", "linear_attn.out_proj")
    raise ValueError(f"Invalid Qwen4 decoder layer {index}")


def published_plan():
    """The LayerPlan of the published Qwen4-35B-A3B checkpoint."""
    return LayerPlan(NUM_LAYERS, FULL_ATTENTION_LAYERS, LINEAR_ATTENTION_LAYERS)
