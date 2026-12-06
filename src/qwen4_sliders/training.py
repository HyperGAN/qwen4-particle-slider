"""ParticleGAN training wiring for Qwen4 sliders (production core).

The stock unified_v17 game receives one target/neutral pair of native
final-token hidden states per prompt. Its critic evaluates both responses
in the same learned pair encoder. The 35B backbone stays frozen.
"""
from __future__ import annotations

import json
from hashlib import sha256
from importlib.metadata import version
from math import isfinite
from pathlib import Path

from particle_sliders.anima_v2 import (
    PG_VERSION as PARTICLEGAN_VERSION, PRESET, PROFILE, RESPONSE_SCALE, SIGMA,
    PairedFormCritic, geometry, initialize_fresh, pair_condition,
)

from .arch import MODEL_REPO
from .slider import BACKEND, Slider

__all__ = ["BACKEND", "build_game", "describe_run", "validate_options"]

CORE_VERSION = "0.16.0"


def _require_core():
    try:
        import particle_sliders  # noqa: F401
        import particlegan  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "production training requires the pinned Particle Sliders "
            f"environment (particlegan=={PARTICLEGAN_VERSION}, Particle "
            f"Sliders Core {CORE_VERSION}); see INSTALL.md"
        ) from error
    if version("particle-sliders-core") != CORE_VERSION:
        raise ValueError(f"install the reviewed Particle Sliders core {CORE_VERSION}")
    if version("particlegan") != PARTICLEGAN_VERSION:
        raise ValueError(f"install the reviewed ParticleGAN {PARTICLEGAN_VERSION}")


def file_sha(path) -> str:
    digest = sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_options(options: dict) -> None:
    """Exact-shape validation for a training run, template-style."""
    expected = {
        "model_dir", "device", "training_file", "training_sha256",
        "steps", "seed", "batch", "rates",
    }
    if set(options) - {"layers"} != expected:
        raise ValueError(
            "Qwen4 training requires exact model, device, data, budget, "
            "rates and layer fields"
        )
    rates = options["rates"]
    if set(rates) != {"lr", "d_lr_mult", "prior_lr_mult"} or any(
        type(rate) not in (int, float) or not isfinite(rate) or rate <= 0
        for rate in rates.values()
    ):
        raise ValueError("all three exact ParticleGAN rate options must be finite positive numbers")
    if file_sha(options["training_file"]) != options["training_sha256"]:
        raise ValueError("training prompt file differs from the frozen cohort")
    # Resolving the layer choice here fails fast on a non-attention layer
    # long before a 110 GB checkpoint finishes loading.
    from .arch import published_plan
    from .slider import _resolve_layers

    _resolve_layers(options.get("layers", "all"), published_plan())


def load_rows(training_file):
    with open(training_file, encoding="utf-8") as source:
        return json.load(source)


def build_game(*, model, tokenizer, options, rows=None, checkpoint=None):
    """Assemble the ConditionalParticleGAN game for one run.

    ``model`` is a loaded ``Qwen4MoeForConditionalGeneration`` (frozen);
    its text tower receives the slider. A FULL checkpoint restores the game
    in its original source environment. Returns the game and attached slider.
    Nothing in the training objective is a regression loss: the only
    trainable base-side parameters are the slider's, and they are trained
    by the game's adversarial objective alone.
    """
    _require_core()
    validate_options(options)

    import torch
    from particle_sliders.audio import AudioRow
    from particle_sliders.anima_v2_game import AnimaV2Game
    from particle_sliders.field_critic import seed_initialization_rng

    from .response import HiddenStateResponse

    if rows is None:
        rows = load_rows(options["training_file"])
    text_tower = model.eval().requires_grad_(False).model.language_model
    devices = sorted({p.device.index for p in text_tower.parameters() if p.is_cuda})
    with torch.random.fork_rng(devices=devices):
        seed_initialization_rng(options["seed"], devices)
        slider = Slider(text_tower, layers=options.get("layers", "all"))
    try:
        adapter = HiddenStateResponse(text_tower, tokenizer, slider, model_identity=MODEL_REPO)
        prepared = [
            adapter.prepare(
                AudioRow(adapter.encode(row["neutral"]), adapter.encode(row["positive"]))
            )
            for row in rows
        ]
        targets = torch.cat([row.target for row in prepared])
        neutral = torch.cat([row.neutral for row in prepared])
        conditions = pair_condition(targets, neutral)
        with torch.random.fork_rng(devices=devices):
            seed_initialization_rng(options["seed"], devices)
            critic = PairedFormCritic(text_tower.config.hidden_size).to(options["device"])
        initialization = None
        if checkpoint is None:
            initialization = initialize_fresh(
                slider, critic, particles=slider.particles, seed=options["seed"], cohort_id=options["training_sha256"],
                source_identity=dict(model=MODEL_REPO, layers=list(slider.bound_layers)),
            )
        game = AnimaV2Game(
            adapter, prepared, critic, conditions=conditions,
            particles=slider.particles,
            preset=PRESET, sigma=SIGMA, response_scale=RESPONSE_SCALE, optimizer_dense_profile="recipe",
            response_domain="continuous_vector", penalty_input_domain="continuous",
            total_steps=options["steps"], seed=options["seed"],
            batch_size=options["batch"], recipe_overrides=options["rates"],
        )
        if checkpoint is not None:
            game.load_state_dict(checkpoint)
        game.initialization = initialization
        return game, slider
    except BaseException:
        slider.close()
        raise


def describe_run(options: dict) -> dict:
    """A JSON-serialisable run record header (no secrets, no weights)."""
    return {
        "backend": "qwen4_35b_a3b",
        "core": CORE_VERSION,
        "particlegan": PARTICLEGAN_VERSION,
        "preset": PRESET,
        "formulation": PROFILE,
        "sigma": SIGMA,
        "response_scale": RESPONSE_SCALE,
        "architecture": geometry(),
        "response_domain": "continuous_vector",
        "layers": options.get("layers", "all"),
        "steps": options["steps"],
        "seed": options["seed"],
        "training_sha256": options["training_sha256"],
        "model_dir": str(Path(options["model_dir"]).name),
    }
