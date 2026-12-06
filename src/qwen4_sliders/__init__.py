"""Particle sliders for Qwen4-35B-A3B's sparse-attention layers."""

from .arch import (
    FULL_ATTENTION_LAYERS,
    HIDDEN_SIZE,
    MODEL_REPO,
    LayerPlan,
    plan_from_config,
    published_plan,
)
from .slider import BACKEND, ParticleProjection, Slider

__version__ = "0.3.0"

__all__ = [
    "BACKEND",
    "FULL_ATTENTION_LAYERS",
    "HIDDEN_SIZE",
    "MODEL_REPO",
    "LayerPlan",
    "ParticleProjection",
    "Slider",
    "plan_from_config",
    "published_plan",
]
