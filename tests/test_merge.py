import torch

from qwen4_sliders.merge import export_slider, load_export, merge_exports
from qwen4_sliders.slider import Slider
from test_binding import make_tower


def test_export_round_trip_and_merge(tmp_path):
    slider = Slider(make_tower())
    try:
        first = export_slider(slider, tmp_path / "one.safetensors")
        second = export_slider(slider, tmp_path / "two.safetensors")
    finally:
        slider.close()
    tensors, metadata = load_export(first)
    assert metadata["bound_layers"] == [39]
    assert tensors["particles"].shape == (128, 4)

    merged = merge_exports([(first, 1.0), (second, -0.5)], tmp_path / "merged.safetensors")
    blended, merged_meta = load_export(merged)
    assert merged_meta == metadata
    for name, tensor in tensors.items():
        assert torch.allclose(blended[name], tensor * 0.5)


def test_merge_rejects_geometry_mismatch(tmp_path):
    one = Slider(make_tower())
    two = Slider(make_tower(), layers="all")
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
