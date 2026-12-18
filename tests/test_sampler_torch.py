"""Torch checks for the Qwen4 sampler against the installed Vibe runtime (tiny CPU Qwen4)."""
from contextlib import contextmanager
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from safetensors.torch import save_file

from particle_sliders.calibration import calibrate
from particle_sliders.joint2 import PROFILE
from particle_sliders.sampling import merging
from particle_sliders.sampling.rack import item
from particle_sliders.sampling.runner import Runner
from particle_sliders_vibe import text_merge, text_model

from qwen4_sliders import sampler as sampler_module
from qwen4_sliders.sampler import Qwen4Sampler
from qwen4_sliders.vibe import MODEL
from test_vibe import TinyTokenizer, host  # noqa: F401 - host is a fixture


class FixtureSampler(Qwen4Sampler):
    revision = None  # the tiny model's identity carries no pinned snapshot revision


class Tokenizer(TinyTokenizer):
    pad_token_id = 0

    def decode(self, tokens, skip_special_tokens=True):
        return " ".join(str(token) for token in tokens)


def test_header_vocabulary_matches_vibe():
    assert sampler_module.JOINT2_FORMAT == text_model.JOINT2_FORMAT
    assert sampler_module.PAIRED_FORMAT == text_model.PAIRED_FORMAT
    assert sampler_module.ROUTED_FORMAT == text_model.FORMAT
    assert sampler_module.LEGACY_FORMAT == text_model.LEGACY_FORMAT
    assert sampler_module.UNION_FORMAT == text_merge.UNION_FORMAT
    assert sampler_module.FORMULATIONS[text_model.JOINT2_FORMAT] == text_model.PROFILE
    assert sampler_module.FORMULATIONS[text_model.PAIRED_FORMAT] == text_model.CYCLE28_PROFILE


def export(host, path, key, fill, alpha):
    adapter = host.new_adapter(key, formulation=PROFILE)
    with torch.no_grad():
        for branch in adapter.branches:
            branch.up.weight.fill_(fill)
    meta = dict(format=text_model.JOINT2_FORMAT, formulation=PROFILE, geometry=text_model.geometry(PROFILE),
                identity=host.identity, targets=list(adapter.names), weights="raw", ema_decay=None,
                particlegan="0.17.0", **calibrate(alpha, method="fit-sweep+ranking"))
    save_file(adapter.state_dict(), str(path), metadata={"text_vibe": json.dumps(meta)})
    host.mixer.close()
    host.profiles.clear()
    host.alphas.clear()
    return path


def test_native_merge_applies_each_alpha_once(host, tmp_path):
    a = export(host, tmp_path / "a.safetensors", "a", 0.05, alpha=2.0)
    b = export(host, tmp_path / "b.safetensors", "b", -0.03, alpha=0.5)
    sampler = FixtureSampler()
    receipt = merging.merge(MODEL, [item(a, 1.0), item(b, -0.5)], tmp_path / "merged.safetensors",
                            mode="native", provider=sampler.merge_provider())
    meta = sampler_module.read_text_record(receipt["output"])
    assert sorted(block["weight"] for block in meta["blocks"]) == pytest.approx([-0.25, 2.0])

    ids = host.encode("Hi")
    with torch.no_grad():
        host.load_adapter("union", receipt["output"], calibrated=False)
        with host.mixer.scales({"union": 1.0}):
            merged = host.response(ids)
        host.load_adapter("a", a)
        host.load_adapter("b", b)
        with host.mixer.scales({"a": 1.0 * 2.0, "b": -0.5 * 0.5}):
            rack = host.response(ids)
    torch.testing.assert_close(merged, rack)


def test_render_matches_the_site_reply(host, tmp_path):
    host.tokenizer = Tokenizer()
    slider = export(host, tmp_path / "s.safetensors", "s", 0.05, alpha=2.0)

    @contextmanager
    def factory(model, snapshot):
        assert model == MODEL
        yield host

    runner = Runner(FixtureSampler(snapshot=tmp_path, host_factory=factory), output_dir=tmp_path / "out")
    receipt = runner.sample({"model": MODEL, "prompt": "Hi", "sliders": [f"{slider}:0.75"],
                             "options": {"max_tokens": 3}})
    assert receipt["rack"][0]["dose"] == 1.5
    # The site attaches the slider calibrated and passes the caller's strength.
    host.load_adapter("site", str(slider))
    site = host.reply("Hi", strengths={"site": 0.75}, max_tokens=3)
    assert open(receipt["output"]).read() == site["text"]
