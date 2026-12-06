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
        "default_binding": "Q/K/V/O across 40 decoder layers (100 native linears), shared 256x4 bank",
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
            attn.q_proj = nn.Linear(16, 64, bias=False)
            attn.k_proj = nn.Linear(16, 8, bias=False)
            attn.v_proj = nn.Linear(16, 8, bias=False)
            attn.o_proj = nn.Linear(32, 16, bias=False)
            layer.self_attn = attn
        else:
            layer.linear_attn = nn.Module()
            layer.linear_attn.in_proj_qkv = nn.Linear(16, 48, bias=False)
            layer.linear_attn.out_proj = nn.Linear(16, 16, bias=False)
        layers.append(layer)
    tower = nn.Module()
    tower.layers = nn.ModuleList(layers)
    inputs = torch.randn(1, 2, 16)
    last = tower.layers[39].self_attn
    def probe():
        query, gate = last.q_proj(inputs).chunk(2, dim=-1)
        return last.o_proj(query * torch.sigmoid(gate))

    reference = probe()
    slider = Slider(tower)
    try:
        with slider.scaled(1.0):
            assert torch.equal(probe(), reference), "fresh slider must be identity"
        with slider.scaled(0.0):
            assert torch.equal(probe(), reference), "strength 0 must be bit-exact"
    finally:
        slider.close()
    print("bind-check: fresh = identity, strength 0 = bit-exact, detach clean")
    return 0


def _alpha_search(args) -> int:
    """Bisect the slider strength where served output breaks (Framework).

    Drives the patched llama-server on a side port; the core
    (particle_sliders.alpha_breaking) judges the outputs and owns the
    bisect. Never point --port at the production seat.
    """
    from .alpha_breaking import ServerConfig, run_search

    config = ServerConfig(
        binary=args.binary, model=args.model, slider=args.slider,
        host=args.host, port=args.port, context=args.context, out_dir=args.out_dir)
    result = run_search(
        config, lo=args.lo, hi=args.hi, tolerance=args.tolerance,
        max_evals=args.max_evals, expected_answer=args.expected_answer)
    print(result.report())
    if args.record:
        with open(args.record, "w") as stream:
            json.dump(result.to_dict(), stream, indent=2)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="qwen4-sliders")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inspect", help="print the Qwen4 layer plan").set_defaults(fn=_inspect)
    sub.add_parser("bind-check", help="CPU machinery check on a toy tower").set_defaults(fn=_bind_check)
    search = sub.add_parser(
        "alpha-search", help="bisect the slider strength where served output breaks")
    search.add_argument("--binary", required=True, help="patched llama-server binary")
    search.add_argument("--model", required=True, help="base checkpoint GGUF")
    search.add_argument("--slider", required=True, help="slider sidecar GGUF")
    search.add_argument("--host", default="100.115.68.55")
    search.add_argument("--port", type=int, default=8311, help="side port (never the seat)")
    search.add_argument("--context", type=int, default=32768)
    search.add_argument("--lo", type=float, default=0.5, help="known-good strength")
    search.add_argument("--hi", type=float, default=1.0, help="known-broken strength")
    search.add_argument("--tolerance", type=float, default=0.0625)
    search.add_argument("--max-evals", type=int, default=8)
    search.add_argument("--expected-answer", default="9")
    search.add_argument("--out-dir", help="write per-strength probe artifacts here")
    search.add_argument("--record", help="write the JSON search record here")
    search.set_defaults(fn=_alpha_search)
    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
