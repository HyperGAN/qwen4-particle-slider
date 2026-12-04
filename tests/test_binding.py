"""CPU contract tests for the Qwen4 binding, template-style.

The toy tower uses two directly connected linear layers as surrogates
for the gated q projection and the attention output projection. DeltaNet
layers are bare modules, as they carry no q/o projections to bind.
"""
import pytest
import torch
from torch import nn

from qwen4_sliders.arch import FULL_ATTENTION_LAYERS, published_plan
from qwen4_sliders.slider import Slider


def make_tower():
    layers = []
    for index in range(40):
        layer = nn.Module()
        if index in FULL_ATTENTION_LAYERS:
            attn = nn.Module()
            attn.q_proj = nn.Linear(2048, 4096, bias=False).requires_grad_(False)
            attn.o_proj = nn.Linear(4096, 2048, bias=False).requires_grad_(False)
            layer.self_attn = attn
        layers.append(layer)
    tower = nn.Module()
    tower.layers = nn.ModuleList(layers)
    return tower


def run_attention(tower, index, inputs):
    attn = tower.layers[index].self_attn
    return attn.o_proj(attn.q_proj(inputs))


def test_bank_geometry_is_shared_128x4():
    tower = make_tower()
    slider = Slider(tower, layers="all")
    try:
        assert slider.particles.shape == (128, 4)
        assert len(slider.projections) == 20  # 10 layers x (q, o)
        for projection in slider.projections.values():
            assert projection.particles is slider.particles
    finally:
        slider.close()


def test_default_binding_is_last_attention_layer_only():
    tower = make_tower()
    slider = Slider(tower)
    try:
        assert slider.bound_layers == (39,)
        assert set(slider.projections) == {"layer39_q_proj", "layer39_o_proj"}
        # Each paired-prompt branch uses its host projection's output width.
        assert slider.projections["layer39_q_proj"].width == 4096
        assert slider.projections["layer39_o_proj"].width == 2048
    finally:
        slider.close()


def test_fresh_slider_is_identity_and_strength_zero_is_bit_exact():
    torch.manual_seed(0)
    tower = make_tower()
    inputs = torch.randn(2, 3, 2048)
    reference = run_attention(tower, 39, inputs)
    originals = {
        index: (tower.layers[index].self_attn.q_proj.forward,
                tower.layers[index].self_attn.o_proj.forward)
        for index in FULL_ATTENTION_LAYERS
    }
    slider = Slider(tower, layers="all")
    try:
        with slider.scaled(1.0):
            assert torch.equal(run_attention(tower, 39, inputs), reference)
        # Give every projection a non-zero up-projection: strength 1 must
        # move the output, strength 0 must restore it bit-exactly, and
        # leaving the strength-0 context must restore the effect.
        with torch.no_grad():
            for projection in slider.projections.values():
                projection.up.weight.fill_(0.5)
        with slider.scaled(1.0):
            assert not torch.equal(run_attention(tower, 39, inputs), reference)
            with slider.scaled(0.0):
                assert torch.equal(run_attention(tower, 39, inputs), reference)
            assert not torch.equal(run_attention(tower, 39, inputs), reference)
        with pytest.raises(ValueError):
            with slider.scaled(1.1):
                pass
    finally:
        slider.close()
    for index, (q_forward, o_forward) in originals.items():
        attn = tower.layers[index].self_attn
        assert attn.q_proj.forward == q_forward
        assert attn.o_proj.forward == o_forward
        assert not hasattr(attn.q_proj, "_qwen4_slider")


def test_explicit_layer_choice_and_deltanet_rejection():
    tower = make_tower()
    slider = Slider(tower, layers=[7, 3])
    try:
        assert slider.bound_layers == (3, 7)
    finally:
        slider.close()
    with pytest.raises(ValueError):
        Slider(make_tower(), layers=[4])  # layer 4 is Gated DeltaNet
    with pytest.raises(ValueError):
        Slider(make_tower(), layers=[])


def test_unbound_layers_are_untouched():
    torch.manual_seed(1)
    tower = make_tower()
    inputs = torch.randn(1, 2, 2048)
    reference_3 = run_attention(tower, 3, inputs)
    slider = Slider(tower)  # binds 39 only
    try:
        with torch.no_grad():
            for projection in slider.projections.values():
                projection.up.weight.fill_(1.0)
        with slider.scaled(1.0):
            assert torch.equal(run_attention(tower, 3, inputs), reference_3)
    finally:
        slider.close()


def test_metadata_reports_binding():
    slider = Slider(make_tower(), layers="all")
    try:
        meta = slider.metadata()
        assert meta["bound_layers"] == list(published_plan().full_attention)
        assert meta["n_particles"] == 128 and meta["particle_dim"] == 4
        assert meta["rank"] == 8 and meta["alpha"] == 8.0
    finally:
        slider.close()
