"""Qwen4 routed sliders on native indexed and recurrent attention projections.

Fresh adapters bind Q/K/V/O through the host's native projections in both
block types. Legacy exports carry the original output-routed q/o placement.
"""
from __future__ import annotations

from contextlib import contextmanager
from math import isfinite

import torch
from torch import nn

from particle_sliders.anima_v2 import PROFILE as CYCLE28_PROFILE, Cycle28Branch
from particle_sliders.joint2 import (
    ALPHA, PARTICLES as N_PARTICLES, PARTICLE_DIM, PROFILE, RANK, SharedNetBranch, shared_net, shared_particles,
)

from .arch import projection_paths, published_plan

BACKEND = "qwen4_35b_a3b"
LEGACY_PARTICLES = 128
LEGACY_RANK = 8


class ParticleProjection(nn.Module):
    """Particle-routed low-rank increment on a host projection's output.

    ``delta(y) = (alpha / rank) * up( mix( softmax(router(down(y))) ) )``

    where ``mix`` contracts the routing weights with the shared particle
    bank. ``up`` is zero-initialised (zero start, above).
    """

    def __init__(self, width: int, particles: nn.Parameter, rank: int = LEGACY_RANK, alpha: float = ALPHA):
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
        if self.slider.formulation in (PROFILE, CYCLE28_PROFILE):
            inputs = args[0] if args else kwargs["input"]
            change = self.projection(inputs, self.slider.particles).to(output.dtype)
        else:
            change = self.projection(output)
        return output + float(self.slider.multiplier) * change


def _resolve_layers(layers, plan, *, legacy=False):
    if layers == "last":
        return (plan.last_attention_layer,)
    available = plan.full_attention if legacy else tuple(range(plan.num_layers))
    if layers == "all":
        return available
    resolved = tuple(sorted({int(i) for i in layers}))
    bad = [i for i in resolved if i not in available]
    if bad:
        raise ValueError(
            f"layers {bad} are outside this Qwen4 binding: {list(available)}"
        )
    if not resolved:
        raise ValueError("at least one attention layer must be bound")
    return resolved


class Slider(nn.Module):
    """Attach shared-bank branches to the selected native decoder layers."""

    def __init__(self, text_tower, layers=None, rank=None, alpha=ALPHA, *, formulation=PROFILE):
        super().__init__()
        # Fresh sliders train the joint2 winner; archived cycle28 RAWs still load.
        if formulation not in (PROFILE, CYCLE28_PROFILE, None):
            raise ValueError(f"Unknown Qwen4 formulation {formulation!r}")
        self.formulation = formulation
        self.rank = (RANK if formulation else LEGACY_RANK) if rank is None else rank
        self.alpha = float(alpha)
        if formulation and (self.rank != RANK or self.alpha != ALPHA):
            raise ValueError("The paired profiles require rank 16 and alpha 8")
        plan = published_plan()
        if len(text_tower.layers) != plan.num_layers:
            raise ValueError(
                f"expected the {plan.num_layers}-layer Qwen4 text tower, "
                f"got {len(text_tower.layers)} layers"
            )
        if layers is None:
            layers = "all" if formulation else "last"
        self.bound_layers = _resolve_layers(layers, plan, legacy=formulation is None)
        first_paths = projection_paths(self.bound_layers[0])
        first_host = text_tower.layers[self.bound_layers[0]].get_submodule(first_paths[0])
        if formulation:
            self.particles = shared_particles(device=first_host.weight.device)
        else:
            self.particles = nn.Parameter(torch.randn(LEGACY_PARTICLES, PARTICLE_DIM, device=first_host.weight.device))
        if formulation == PROFILE:
            # One shared mixing net for every branch, owned and saved here once.
            self.net = shared_net(device=first_host.weight.device)
        self.projections = nn.ModuleDict()
        self._attached = []
        self.multiplier: float = 1.0
        self._activation_stack: list[float] = []
        # object.__setattr__: a plain attribute would register the tower as
        # a submodule and swallow the base model into our state_dict.
        object.__setattr__(self, "_tower", text_tower)
        try:
            for layer_index in self.bound_layers:
                layer = text_tower.layers[layer_index]
                paths = projection_paths(layer_index) if formulation else ("self_attn.q_proj", "self_attn.o_proj")
                for path in paths:
                    name = path.rsplit(".", 1)[-1]
                    host = layer.get_submodule(path)
                    if type(host) is not nn.Linear or getattr(host, "_qwen4_slider", None) is not None:
                        raise ValueError(
                            f"layer {layer_index} {name} is not an unbound nn.Linear"
                        )
                    if formulation == PROFILE:
                        projection = SharedNetBranch(host.in_features, host.out_features, self.net)
                    elif formulation:
                        projection = Cycle28Branch(host.in_features, host.out_features)
                    else:
                        projection = ParticleProjection(host.out_features, self.particles, rank=self.rank, alpha=self.alpha)
                    projection.to(device=host.weight.device, dtype=torch.float32)
                    key = f"layer{layer_index}_{name}"
                    self.projections[key] = projection
                    object.__setattr__(host, "_qwen4_slider", self)
                    self._attached.append((host, projection))
                    host.forward = _BoundForward(self, projection, host.forward)
        except BaseException:
            self.close()
            raise

    @property
    def names(self):
        return tuple(name for name, _ in self.named_parameters())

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
            **({"formulation": self.formulation} if self.formulation else {}),
            "backend": BACKEND,
            "bound_layers": list(self.bound_layers),
            "n_particles": self.particles.shape[0],
            "particle_dim": PARTICLE_DIM,
            "rank": self.rank,
            "alpha": self.alpha,
            "projections": sorted(self.projections.keys()),
        }
