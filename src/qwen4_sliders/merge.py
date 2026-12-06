"""Merge and export trained Qwen4 slider checkpoints.

Family semantics, as in ``inkling-particle-slider``: merging combines
several trained slider checkpoints for the *same* base model and binding
geometry into one export, each source keeping its signed scale; the
export's ordinary strength control then scales the whole blend.

A routed particle projection is input-dependent (the router mixes the
bank per position), so a slider is **not** a static weight delta and
cannot be folded into the base weights exactly. Deployment therefore
ships the slider as a sidecar next to the base model:

    trained slider export (this module)
      -> attached to the HF checkpoint by the core inference backend
      -> the pair converts/serves together; for the Framework seat the
         base follows the documented route (HF -> GGUF via the
         llama.cpp master converter, arch ``qwen4exp``)

Baking a routed projection into static GGUF weights would need either a
llama.cpp-side projection runtime or an approximation step; neither is
shipped here, and docs/DESIGN.md records that as an open item rather
than papering over it.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .slider import ALPHA, N_PARTICLES, PARTICLE_DIM, RANK, Slider


def export_slider(slider: Slider, out_path) -> Path:
    """Write one slider as a safetensors export plus its metadata."""
    out_path = Path(out_path)
    tensors = {
        name: parameter.detach().to("cpu", torch.float32).contiguous()
        for name, parameter in slider.named_parameters()
    }
    save_file(tensors, str(out_path), metadata={"format": "pt"})
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(slider.metadata(), indent=2) + "\n")
    return out_path


def load_export(path):
    """Read an export back into (tensors, metadata)."""
    path = Path(path)
    tensors = load_file(str(path))
    metadata = json.loads(path.with_suffix(".json").read_text())
    return tensors, metadata


def bind_export(tower, path):
    """Restore a current or legacy standalone sidecar on its recorded native layers."""
    tensors, metadata = load_export(path)
    slider = Slider(tower, layers=metadata["bound_layers"], rank=metadata["rank"],
                    alpha=metadata["alpha"], formulation=metadata.get("formulation"))
    try:
        if metadata != slider.metadata():
            raise ValueError("Export geometry differs from the bound native projections")
        parameters = dict(slider.named_parameters())
        if parameters.keys() != tensors.keys():
            raise ValueError("Export has a different set of named parameters")
        with torch.no_grad():
            for name, param in parameters.items():
                value = tensors[name]
                if value.shape != param.shape or value.dtype != torch.float32 or not value.isfinite().all():
                    raise ValueError(f"Invalid native export tensor {name}")
                param.copy_(value)
        return slider
    except BaseException:
        slider.close()
        raise


def merge_exports(sources, out_path) -> Path:
    """Blend exports: ``sources`` is a list of (path, signed_scale).

    All sources must share the exact binding geometry (same bound
    layers, bank shape, rank, alpha). The bank and every projection
    tensor are combined as the scale-weighted sum — the same blend the
    family's merge applies to native checkpoints.
    """
    if not sources:
        raise ValueError("merge requires at least one source")
    blended = None
    reference_meta = None
    for path, scale in sources:
        tensors, metadata = load_export(path)
        if reference_meta is None:
            reference_meta = metadata
        elif metadata != reference_meta:
            raise ValueError("slider exports do not share one binding geometry")
        if blended is None:
            blended = {name: tensor * float(scale) for name, tensor in tensors.items()}
        else:
            if set(tensors) != set(blended):
                raise ValueError("slider exports do not share one tensor set")
            for name in blended:
                blended[name] += tensors[name] * float(scale)
    out_path = Path(out_path)
    save_file(blended, str(out_path), metadata={"format": "pt"})
    out_path.with_suffix(".json").write_text(json.dumps(reference_meta, indent=2) + "\n")
    return out_path


def expected_geometry() -> dict:
    return {
        "n_particles": N_PARTICLES,
        "particle_dim": PARTICLE_DIM,
        "rank": RANK,
        "alpha": ALPHA,
    }
