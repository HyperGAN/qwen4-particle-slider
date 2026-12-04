"""ParticleGAN training wiring for Qwen4 sliders (production core).

House rule, without exception: **sliders are trained with ParticleGAN** —
a conditional GAN (critic + generator, stock recipe) that matches state
distributions adversarially through Particle Sliders Core. MSE / KL /
cosine regression losses are evaluation diagnostics, never training
objectives; a training loop containing one is the wrong implementation.

The game, mirroring ``inkling-particle-slider``'s backend shape:

- **Response** = the frozen base model's final-token last hidden state
  (continuous vector, width 2048) for a prompt, with the slider at
  strength one on the generated side.
- **Real** samples come from the target-behaviour prompts, **generated**
  samples from the neutral prompts with the slider attached; the critic
  separates them and the slider (the only trainable base-side parameters,
  plus the shared bank) learns until it cannot.
- Critic, conditions, initialization and the FULL packet lifecycle are
  the core's; this module validates the run configuration and assembles
  the game. It requires the pinned production environment
  (ParticleGAN and Particle Sliders Core 0.16.0). For training from a
  phrase, use the shared Vibe workflow.
"""
from __future__ import annotations

import json
from hashlib import sha256
from math import isfinite
from pathlib import Path

from .arch import MODEL_REPO
from .slider import BACKEND, Slider

__all__ = ["BACKEND", "build_game", "describe_run", "validate_options"]

CORE_VERSION = "0.16.0"
PARTICLEGAN_VERSION = "0.16.0"


def _require_core():
    try:
        from importlib.metadata import version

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
        "steps", "seed", "batch", "rates", "layers",
    }
    if set(options) != expected:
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

    _resolve_layers(options["layers"], published_plan())


def load_rows(training_file):
    with open(training_file, encoding="utf-8") as source:
        return json.load(source)


def build_game(*, model, tokenizer, options, rows=None):
    """Assemble the ConditionalParticleGAN game for one run.

    ``model`` is a loaded ``Qwen4MoeForConditionalGeneration`` (frozen);
    its text tower receives the slider. Returns the game and attached slider.
    Nothing in the training objective is a regression loss: the only
    trainable base-side parameters are the slider's, and they are trained
    by the game's adversarial objective alone.
    """
    _require_core()
    validate_options(options)

    from particlegan import DEFAULT_RECIPE
    from particle_sliders.audio import AudioResponseCritic, AudioRow, audio_conditions
    from particle_sliders.engine import ConditionalParticleGAN

    from .response import HiddenStateResponse

    if rows is None:
        rows = load_rows(options["training_file"])
    text_tower = model.eval().requires_grad_(False).model.language_model
    slider = Slider(text_tower, layers=options["layers"])
    try:
        adapter = HiddenStateResponse(text_tower, tokenizer, slider, model_identity=MODEL_REPO)
        prepared = [
            adapter.prepare(
                AudioRow(adapter.encode(row["neutral"]), adapter.encode(row["positive"]))
            )
            for row in rows
        ]
        conditions = audio_conditions(prepared)
        critic = AudioResponseCritic(text_tower.config.hidden_size, conditions.shape[1]).to(options["device"])
        game = ConditionalParticleGAN(
            adapter, prepared, critic, conditions=conditions,
            particles=slider.particles,
            preset=DEFAULT_RECIPE, optimizer_dense_profile="recipe",
            response_domain="continuous_vector", penalty_input_domain="continuous",
            total_steps=options["steps"], seed=options["seed"],
            batch_size=options["batch"], recipe_overrides=options["rates"],
        )
        return game, slider
    except BaseException:
        slider.close()
        raise


def describe_run(options: dict) -> dict:
    """A JSON-serialisable run record header (no secrets, no weights)."""
    from particlegan import DEFAULT_RECIPE

    return {
        "backend": "qwen4_35b_a3b",
        "core": CORE_VERSION,
        "particlegan": PARTICLEGAN_VERSION,
        "preset": DEFAULT_RECIPE,
        "response_domain": "continuous_vector",
        "layers": options["layers"],
        "steps": options["steps"],
        "seed": options["seed"],
        "training_sha256": options["training_sha256"],
        "model_dir": str(Path(options["model_dir"]).name),
    }
