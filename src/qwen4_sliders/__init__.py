"""Particle sliders for Qwen4-35B-A3B's sparse-attention layers.

Exports load on first use, so ``qwen4_sliders.sampler`` (the shared sampler
core's entry point) imports without torch.
"""

from importlib import import_module

__version__ = "0.3.1"

_EXPORTS = {
    "BACKEND": ".slider",
    "FULL_ATTENTION_LAYERS": ".arch",
    "HIDDEN_SIZE": ".arch",
    "MODEL_REPO": ".arch",
    "LayerPlan": ".arch",
    "ParticleProjection": ".slider",
    "Slider": ".slider",
    "plan_from_config": ".arch",
    "published_plan": ".arch",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
