"""CPU contract tests for the Qwen4 binding, template-style.

Small native-shaped Qwen4 projection fixtures exercise indexing and
Gated DeltaNet QKV/output binding without allocating a checkpoint.
"""
import pytest
import torch
from torch import nn

from qwen4_sliders.arch import FULL_ATTENTION_LAYERS, projection_paths
from qwen4_sliders.slider import Slider


def make_tower():
    layers = []
    for index in range(40):
        layer = nn.Module()
        if index in FULL_ATTENTION_LAYERS:
            attn = nn.Module()
            attn.q_proj = nn.Linear(16, 32, bias=False).requires_grad_(False)
            attn.k_proj = nn.Linear(16, 8, bias=False).requires_grad_(False)
            attn.v_proj = nn.Linear(16, 8, bias=False).requires_grad_(False)
            attn.o_proj = nn.Linear(32, 16, bias=False).requires_grad_(False)
            layer.self_attn = attn
        else:
            layer.linear_attn = nn.Module()
            layer.linear_attn.in_proj_qkv = nn.Linear(16, 48, bias=False).requires_grad_(False)
            layer.linear_attn.out_proj = nn.Linear(16, 16, bias=False).requires_grad_(False)
        layers.append(layer)
    tower = nn.Module()
    tower.layers = nn.ModuleList(layers)
    return tower


def run_attention(tower, index, inputs):
    attn = tower.layers[index].self_attn
    return attn.o_proj(attn.q_proj(inputs))


def test_fresh_geometry_binds_every_native_qkvo_input():
    tower = make_tower()
    slider = Slider(tower)
    try:
        assert slider.particles.shape == (256, 4)
        assert len(slider.projections) == 100
        assert slider.bound_layers == tuple(range(40))
        assert sum(p is slider.particles for p in slider.parameters()) == 1
        for i in range(40):
            for path in projection_paths(i):
                name = path.rsplit(".", 1)[-1]
                host = tower.layers[i].get_submodule(path)
                branch = slider.projections[f"layer{i}_{name}"]
                assert branch.down.in_features == host.in_features
                assert branch.up.out_features == host.out_features
                assert branch.down.out_features == branch.up.in_features == 16
    finally:
        slider.close()


def test_legacy_binding_is_last_attention_layer_only():
    tower = make_tower()
    slider = Slider(tower, formulation=None)
    try:
        assert slider.particles.shape == (128, 4)
        assert slider.bound_layers == (39,)
        assert set(slider.projections) == {"layer39_q_proj", "layer39_o_proj"}
        # Each paired-prompt branch uses its host projection's output width.
        assert slider.projections["layer39_q_proj"].width == 32
        assert slider.projections["layer39_o_proj"].width == 16
    finally:
        slider.close()


def test_fresh_slider_is_identity_and_strength_zero_is_bit_exact():
    torch.manual_seed(0)
    tower = make_tower()
    inputs = torch.randn(2, 3, 16)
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


def test_explicit_layer_choice_and_legacy_deltanet_rejection():
    tower = make_tower()
    slider = Slider(tower, layers=[7, 3, 4])
    try:
        assert slider.bound_layers == (3, 4, 7)
    finally:
        slider.close()
    with pytest.raises(ValueError):
        Slider(make_tower(), layers=[4], formulation=None)  # layer 4 is Gated DeltaNet
    with pytest.raises(ValueError):
        Slider(make_tower(), layers=[])


def test_unbound_layers_are_untouched():
    torch.manual_seed(1)
    tower = make_tower()
    inputs = torch.randn(1, 2, 16)
    reference_3 = run_attention(tower, 3, inputs)
    slider = Slider(tower, layers="last")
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
        assert meta["bound_layers"] == list(range(40))
        assert meta["n_particles"] == 256 and meta["particle_dim"] == 4
        assert meta["rank"] == 16 and meta["alpha"] == 8.0
    finally:
        slider.close()
