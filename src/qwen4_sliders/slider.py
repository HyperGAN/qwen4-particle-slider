"""Particle slider binding for Qwen4-35B-A3B's sparse-attention layers.

The binding follows the house pattern set by
``HyperGAN/inkling-particle-slider``: ``TinyParticleProjection``-geometry
projections bound to attention ``q_proj`` / ``o_proj`` hosts, one shared
128x4 particle bank, rank 8 / alpha 8.0 per projection. Qwen4 differs from
Inkling in where the attention lives: only 10 of its 40 layers are full
attention (see :mod:`qwen4_sliders.arch`); the other 30 are Gated DeltaNet
layers with no q/o projections, and this binding does not touch them.

Which attention layers carry sliders is a configuration choice:

- ``layers="last"`` (default) binds layer 39 only — the template's
  last-layer binding, and the starting point for a first fit.
- ``layers="all"`` binds all 10 full-attention layers, one projection pair
  per layer over the same shared bank — the distributed placement the
  deloop handoff argues for.
- An explicit iterable of layer indices binds exactly those layers; every
  index must be a full-attention layer.

The projection math is the family's routed geometry, reimplemented in
plain PyTorch so the machinery is CPU-verifiable anywhere (the split the
deloop project and the Hy4 harness use); production training binds
Particle Sliders Core 0.16.0 and the ParticleGAN game at run time (see
:mod:`qwen4_sliders.training`). Two invariants are load-bearing and
covered by tests:

- **Zero start.** Every projection's up-projection is zero-initialised, so
  a fresh slider contributes exactly nothing at any strength.
- **Bit-exact bypass.** At strength 0 the projection is skipped entirely
  (no arithmetic on the host output), so base + slider @ 0 is bit-exact
  against the plain base model.
"""
from __future__ import annotations

from contextlib import contextmanager
from math import isfinite

import torch
from torch import nn

from .arch import published_plan

BACKEND = "qwen4_35b_a3b"
N_PARTICLES = 128
PARTICLE_DIM = 4
RANK = 8
ALPHA = 8.0


class ParticleProjection(nn.Module):
    """Particle-routed low-rank increment on a host projection's output.

    ``delta(y) = (alpha / rank) * up( mix( softmax(router(down(y))) ) )``

    where ``mix`` contracts the routing weights with the shared particle
    bank. ``up`` is zero-initialised (zero start, above).
    """

    def __init__(self, width: int, particles: nn.Parameter, rank: int = RANK, alpha: float = ALPHA):
        super().__init__()
        n_particles, particle_dim = particles.shape
        self.width = width
        self.rank = rank
        self.alpha = float(alpha)
        # The bank is owned by the Slider; registering the same Parameter
        # here too is safe — named_parameters() deduplicates it.
        self.particles = particles
        self.down = nn.Linear(width, rank, bias=False)
        self.router = nn.Linear(rank, n_particles, bias=False)
        self.mix = nn.Linear(particle_dim, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, output: torch.Tensor) -> torch.Tensor:
        z = self.down(output.float())                    # (..., rank)
        weights = torch.softmax(self.router(z), dim=-1)  # (..., P)
        mixture = weights @ self.particles               # (..., particle_dim)
        lifted = self.mix(mixture)                       # (..., rank)
        return ((self.alpha / self.rank) * self.up(lifted)).to(output.dtype)


class _BoundForward:
    """Callable installed as a host Linear's ``forward`` while bound.

    A plain object, not a function: assigning a function to an instance
    attribute would rebind it as a method and pass the host as the first
    argument. Holds the original forward so close() can restore it.
    """

    def __init__(self, slider, projection, org_forward):
        self.slider = slider
        self.projection = projection
        self.org_forward = org_forward

    def __call__(self, *args, **kwargs):
        output = self.org_forward(*args, **kwargs)
        if self.slider.multiplier == 0.0:
            return output
        return output + float(self.slider.multiplier) * self.projection(output)


def _resolve_layers(layers, plan):
    if layers == "last":
        return (plan.last_attention_layer,)
    if layers == "all":
        return plan.full_attention
    resolved = tuple(sorted({int(i) for i in layers}))
    bad = [i for i in resolved if i not in plan.full_attention]
    if bad:
        raise ValueError(
            f"layers {bad} are not full-attention layers; "
            f"Qwen4 attention lives at {list(plan.full_attention)}"
        )
    if not resolved:
        raise ValueError("at least one attention layer must be bound")
    return resolved


class Slider(nn.Module):
    """Shared-bank particle sliders bound to Qwen4 attention projections.

    ``text_tower`` is the module that owns ``.layers`` (for the HF
    checkpoint, the Qwen4 text tower). Each bound layer must expose
    ``self_attn.q_proj`` and ``self_attn.o_proj`` as plain ``nn.Linear``.
    """

    def __init__(self, text_tower, layers="last", rank: int = RANK, alpha: float = ALPHA):
        super().__init__()
        plan = published_plan()
        if len(text_tower.layers) != plan.num_layers:
            raise ValueError(
                f"expected the {plan.num_layers}-layer Qwen4 text tower, "
                f"got {len(text_tower.layers)} layers"
            )
        self.bound_layers = _resolve_layers(layers, plan)
        first_host = text_tower.layers[self.bound_layers[0]].self_attn.q_proj
        self.particles = nn.Parameter(
            torch.randn(N_PARTICLES, PARTICLE_DIM, device=first_host.weight.device)
        )
        self.projections = nn.ModuleDict()
        self._attached = []
        self.multiplier: float = 1.0
        self._activation_stack: list[float] = []
        # object.__setattr__: a plain attribute would register the tower as
        # a submodule and swallow the base model into our state_dict.
        object.__setattr__(self, "_tower", text_tower)
        try:
            for layer_index in self.bound_layers:
                attention = text_tower.layers[layer_index].self_attn
                for name in ("q_proj", "o_proj"):
                    host = getattr(attention, name)
                    if type(host) is not nn.Linear or getattr(host, "_qwen4_slider", None) is not None:
                        raise ValueError(
                            f"layer {layer_index} {name} is not an unbound nn.Linear"
                        )
                    projection = ParticleProjection(
                        host.out_features, self.particles, rank=rank, alpha=alpha
                    ).to(device=host.weight.device, dtype=torch.float32)
                    key = f"layer{layer_index}_{name}"
                    self.projections[key] = projection
                    object.__setattr__(host, "_qwen4_slider", self)
                    self._attached.append((host, projection))
                    host.forward = _BoundForward(self, projection, host.forward)
        except BaseException:
            self.close()
            raise

    @contextmanager
    def scaled(self, strength):
        if type(strength) not in (int, float) or not isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("Qwen4 slider strength must be in [0, 1]")
        self._activation_stack.append(self.multiplier)
        self.multiplier = float(strength)
        try:
            yield
        finally:
            self.multiplier = self._activation_stack.pop()

    def close(self):
        if self._activation_stack:
            raise RuntimeError("cannot detach an active Qwen4 slider")
        for host, projection in reversed(self._attached):
            if getattr(host, "_qwen4_slider", None) is not self:
                raise RuntimeError("Qwen4 slider no longer owns its host projection")
            host.forward = host.forward.org_forward
            del host._qwen4_slider
        self._attached.clear()

    def metadata(self) -> dict:
        return {
            "backend": BACKEND,
            "bound_layers": list(self.bound_layers),
            "n_particles": N_PARTICLES,
            "particle_dim": PARTICLE_DIM,
            "rank": RANK,
            "alpha": ALPHA,
            "projections": sorted(self.projections.keys()),
        }
