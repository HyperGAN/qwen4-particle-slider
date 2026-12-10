import pytest
import torch

from qwen4_sliders.merge import bind_export, export_slider, load_export, merge_exports
from qwen4_sliders.slider import Slider
from test_binding import make_tower


@pytest.mark.parametrize("formulation, particles", [(None, 128), ("anima-2b-v2", 256), ("particle-joint2-r16-v1", 256)])
def test_export_round_trip_and_merge(tmp_path, formulation, particles):
    tower = make_tower()
    slider = Slider(tower, formulation=formulation)
    inputs = torch.randn(1, 3, 16)
    with torch.no_grad():
        slider.projections["layer39_q_proj"].up.weight.fill_(0.25)
    expected = tower.layers[39].self_attn.q_proj(inputs)
    try:
        first = export_slider(slider, tmp_path / "one.safetensors")
        second = export_slider(slider, tmp_path / "two.safetensors")
    finally:
        slider.close()
    tensors, metadata = load_export(first)
    assert metadata.get("formulation") == formulation
    assert tensors["particles"].shape == (particles, 4)
    loaded = bind_export(tower, first)
    try:
        torch.testing.assert_close(tower.layers[39].self_attn.q_proj(inputs), expected, rtol=0, atol=0)
    finally:
        loaded.close()

    merged = merge_exports([(first, 1.0), (second, -0.5)], tmp_path / "merged.safetensors")
    blended, merged_meta = load_export(merged)
    assert merged_meta == metadata
    for name, tensor in tensors.items():
        assert torch.allclose(blended[name], tensor * 0.5)


def test_merge_rejects_geometry_mismatch(tmp_path):
    one = Slider(make_tower())
    two = Slider(make_tower(), formulation=None)
    try:
        a = export_slider(one, tmp_path / "a.safetensors")
        b = export_slider(two, tmp_path / "b.safetensors")
    finally:
        one.close()
        two.close()
    try:
        merge_exports([(a, 1.0), (b, 1.0)], tmp_path / "x.safetensors")
    except ValueError:
        pass
    else:
        raise AssertionError("mismatched geometries must not merge")
