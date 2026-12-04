"""Command line for qwen4-particle-slider. Commands live in INSTALL.md."""
from __future__ import annotations

import argparse
import json

from .arch import published_plan


def _inspect(_args) -> int:
    plan = published_plan()
    print(json.dumps({
        "model": "Qwen/Qwen4-35B-A3B",
        "num_layers": plan.num_layers,
        "full_attention_layers": list(plan.full_attention),
        "linear_attention_layers": list(plan.linear_attention),
        "last_attention_layer": plan.last_attention_layer,
        "default_binding": "last sparse-attention layer, q_proj + o_proj, shared 128x4 bank",
    }, indent=2))
    return 0


def _bind_check(_args) -> int:
    """CPU machinery check on a Qwen4-shaped toy tower (no checkpoint)."""
    import torch
    from torch import nn

    from .slider import Slider

    layers = []
    for index in range(40):
        layer = nn.Module()
        if index in published_plan().full_attention:
            attn = nn.Module()
            attn.q_proj = nn.Linear(2048, 4096, bias=False)
            attn.o_proj = nn.Linear(4096, 2048, bias=False)
            layer.self_attn = attn
        layers.append(layer)
    tower = nn.Module()
    tower.layers = nn.ModuleList(layers)
    inputs = torch.randn(1, 2, 2048)
    last = tower.layers[39].self_attn
    reference = last.o_proj(last.q_proj(inputs))
    slider = Slider(tower)
    try:
        with slider.scaled(1.0):
            assert torch.equal(last.o_proj(last.q_proj(inputs)), reference), "fresh slider must be identity"
        with slider.scaled(0.0):
            assert torch.equal(last.o_proj(last.q_proj(inputs)), reference), "strength 0 must be bit-exact"
    finally:
        slider.close()
    print("bind-check: fresh = identity, strength 0 = bit-exact, detach clean")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="qwen4-sliders")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inspect", help="print the Qwen4 layer plan").set_defaults(fn=_inspect)
    sub.add_parser("bind-check", help="CPU machinery check on a toy tower").set_defaults(fn=_bind_check)
    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
