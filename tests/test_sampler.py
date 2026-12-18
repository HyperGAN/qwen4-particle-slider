"""CPU checks for the Qwen4 sampler on the shared core, with a stand-in Vibe host.

No torch: the host is a fake that records which adapters attach and at what
dose, so these tests pin the wiring (registration, header checks, dose rule,
merge-first path, streaming and the OpenAI route), not the model.
"""
from contextlib import contextmanager
import http.client
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import tomllib
import types

import pytest

pytest.importorskip("safetensors")
pytest.importorskip("particle_slider_merging")
pytest.importorskip("particle_sliders.sampling")

from particle_sliders.calibration import calibrate
from particle_sliders.sampling import RequestError, registry
from particle_sliders.sampling.hub import Hub
from particle_sliders.sampling.runner import Runner

from qwen4_sliders import openai_server
from qwen4_sliders import sampler as sampler_module
from qwen4_sliders.sampler import STREAM, UNION_FORMAT, Qwen4Sampler

MODEL = "qwen-4-35b-a3b"
REVISION = Qwen4Sampler.revision
TARGETS = ["layers.0.self_attn.q_proj", "layers.0.self_attn.k_proj"]


def record(**overrides):
    base = {"format": "text-vibe-joint2-r16-v1", "formulation": "particle-joint2-r16-v1",
            "identity": {"model": MODEL, "revision": REVISION, "precision": "int4"},
            "targets": TARGETS, "weights": "raw", "ema_decay": None, "particlegan": "0.17.0"}
    base.update(overrides)
    return {k: v for k, v in base.items() if v is not ...}


def write_slider(path, value=1.0, *, alpha=None, meta=None):
    import numpy as np
    from safetensors.numpy import save_file

    meta = record() if meta is None else meta
    if alpha is not None:
        meta = dict(meta, **calibrate(alpha, method="fit-sweep+ranking"))
    save_file({"particles": np.full((4,), value, dtype=np.float32)}, str(path),
              metadata={"text_vibe": json.dumps(meta)})
    return path


class Tensor(list):
    def flatten(self):
        return self

    def tolist(self):
        return list(self)


class Tokenizer:
    def decode(self, tokens, skip_special_tokens=True):
        return "".join(chr(t) for t in tokens)


class Model:
    def generate(self, text, streamer=None):
        if streamer is not None:
            streamer.put(Tensor([0, 0]))  # the prompt, skipped
            for char in text:
                streamer.put(Tensor([ord(char)]))
            streamer.end()


class Mixer:
    def __init__(self, host):
        self.host = host

    def close(self):
        self.host.attached.clear()
        self.host.closes += 1


class Ids:
    shape = (1, 7)


class Host:
    """Stands in for particle_sliders_vibe.text_device.text_host's TextModel."""

    def __init__(self):
        self.attached, self.calls, self.closes = {}, [], 0
        self.mixer, self.model, self.tokenizer = Mixer(self), Model(), Tokenizer()
        self.profiles, self.alphas = {}, {}

    def load_adapter(self, key, path, *, calibrated=True):
        assert calibrated is False, "the core's dose already holds alpha"
        assert key not in self.attached
        self.attached[key] = Path(path)
        self.alphas[key] = 1.0

    def encode(self, prompt, cue=""):
        return Ids()

    def reply(self, prompt, *, cue="", strengths=None, max_tokens=None):
        strengths = dict(strengths or {})
        assert set(strengths) <= set(self.attached)
        self.calls.append({"prompt": prompt, "cue": cue, "strengths": strengths, "max_tokens": max_tokens})
        doses = ",".join(f"{strengths[k]:.6g}" for k in sorted(strengths))
        text = f"{cue}|{prompt}|{doses}"
        self.model.generate(text)
        return {"text": text, "tokens": list(range(len(text))), "finish_reason": "stop"}


@pytest.fixture
def host():
    return Host()


@pytest.fixture
def factory(host):
    opened = []

    @contextmanager
    def text_host(model, snapshot):
        assert model == MODEL
        opened.append(snapshot)
        yield host
        host.closes += 1

    text_host.opened = opened
    return text_host


@pytest.fixture
def sampler(tmp_path, factory):
    return Qwen4Sampler(snapshot=tmp_path / "snapshot", host_factory=factory)


@pytest.fixture
def runner(tmp_path, sampler):
    return Runner(sampler, output_dir=tmp_path / "out")


def sample(runner, *sliders, seed=1, **options):
    return runner.sample({"model": MODEL, "prompt": "Welcome a friend.", "seed": seed,
                          "sliders": list(sliders), "options": options})


def test_entry_point_and_describe_need_no_model():
    project = tomllib.loads((Path(sampler_module.__file__).parents[2] / "pyproject.toml").read_text())
    target = project["project"]["entry-points"]["particle_sliders.samplers"][MODEL]
    module, _, name = target.partition(":")
    assert getattr(importlib.import_module(module), name) is Qwen4Sampler
    sampler = Qwen4Sampler()
    info = sampler.info.to_json()
    assert info["model"] == MODEL and info["modality"] == "text" and info["outputs"] == ["txt", "json"]
    assert info["composition"] == "merge" and info["merge_modes"] == ["native"]
    assert info["comfyui"] is None and info["links"]["code"].startswith("https://github.com/HyperGAN/")
    assert "qwen4" in info["aliases"] and "llama_cpp" in info["links"] and any("ComfyUI" in note for note in info["notes"])
    assert sampler.health()["loaded"] is False
    # Other tests in the session may import torch, so check describe in a fresh interpreter.
    probe = ("import sys; from qwen4_sliders.sampler import Qwen4Sampler; s = Qwen4Sampler(); s.info.to_json(); s.health(); "
             "assert 'torch' not in sys.modules, 'describe imported torch'")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    subprocess.run([sys.executable, "-c", probe], check=True, env=env)


def test_registered_sampler_opens_by_alias(monkeypatch):
    monkeypatch.setitem(registry._extra, MODEL, Qwen4Sampler)
    assert registry.open_sampler("qwen4").info.model == MODEL


def test_header_validation(tmp_path, sampler):
    good = write_slider(tmp_path / "good.safetensors", alpha=2.5)
    cohort = sampler.validate_adapter(good, MODEL)
    assert cohort["alpha"] == 2.5 and cohort["formulation"] == "particle-joint2-r16-v1"
    assert cohort["identity"]["model"] == MODEL
    union = write_slider(tmp_path / "union.safetensors",
                         meta=record(format=UNION_FORMAT, blocks=[], **calibrate(1.0, method="merge")))
    assert sampler.validate_adapter(union, MODEL)["format"] == UNION_FORMAT

    bad = {
        "foreign": record(identity={"model": "tiny-aya", "revision": REVISION}),
        "revision": record(identity={"model": MODEL, "revision": "0" * 40}),
        "formulation": record(formulation="anima-2b-v2"),
        "ema": record(ema_decay=0.995),
        "format": record(format="text-vibe-unknown"),
        "targets": record(targets=[]),
        "calibration": dict(record(), alpha=2.0, alpha_detail={"format": "nope"}),
    }
    for name, meta in bad.items():
        path = write_slider(tmp_path / f"{name}.safetensors", meta=meta)
        with pytest.raises(RequestError):
            sampler.validate_adapter(path, MODEL)

    import numpy as np
    from safetensors.numpy import save_file

    plain = tmp_path / "plain.safetensors"
    save_file({"w": np.zeros(2, dtype=np.float32)}, str(plain), metadata={"format": "pt"})
    with pytest.raises(RequestError, match="text_vibe"):
        sampler.validate_adapter(plain, MODEL)
    (tmp_path / "junk.safetensors").write_bytes(b"not a file")
    with pytest.raises(RequestError):
        sampler.validate_adapter(tmp_path / "junk.safetensors", MODEL)


def test_lazy_load_and_dose_is_strength_times_alpha(tmp_path, runner, host, factory):
    slider = write_slider(tmp_path / "rhyme.safetensors", alpha=2.0)
    assert factory.opened == []
    receipt = sample(runner, f"{slider}:0.75")
    assert factory.opened == [tmp_path / "snapshot"]
    (call,) = host.calls
    assert list(call["strengths"].values()) == [1.5] and call["max_tokens"] == 8192
    (leaf,) = receipt["rack"]
    assert leaf["alpha"] == 2.0 and leaf["dose"] == 1.5 and leaf["calibrated"]
    assert receipt["decoding"] == "greedy" and receipt["finish_reason"] == "stop"
    assert Path(receipt["output"]).read_text() == "|Welcome a friend.|1.5"
    sample(runner, f"{slider}:1")
    assert len(host.attached) == 1 and factory.opened == [tmp_path / "snapshot"]
    assert list(host.calls[-1]["strengths"].values()) == [2.0]


def test_strength_zero_renders_the_base(tmp_path, runner, host):
    slider = write_slider(tmp_path / "rhyme.safetensors", alpha=2.0)
    receipt = sample(runner, f"{slider}:0")
    assert receipt["rack"] == [] and host.attached == {} and host.calls[0]["strengths"] == {}


def test_uncalibrated_slider_serves_at_alpha_one(tmp_path, runner, host):
    slider = write_slider(tmp_path / "legacy.safetensors")
    with pytest.warns(UserWarning, match="UNCALIBRATED"):
        receipt = sample(runner, f"{slider}:1.25")
    assert receipt["rack"][0]["dose"] == 1.25 and not receipt["rack"][0]["calibrated"]


@pytest.fixture
def text_merge(monkeypatch):
    """Vibe's text_merge stand-in: records the request, writes a one-block union."""
    calls = []

    def merge(request):
        calls.append(request)
        alphas = []
        for source in request["sources"]:
            meta = sampler_module.read_text_record(source["path"])
            alphas.append(meta.get("alpha", 1.0) if "alpha_detail" in meta else 1.0)
        blocks = [{"weight": s["weight"] * a} for s, a in zip(request["sources"], alphas)]
        write_slider(Path(request["output"]),
                     meta=record(format=UNION_FORMAT, blocks=blocks,
                                 **calibrate(1.0, method="merge-of-calibrated-sources")))
        return {"method": "text_scheduled_union_v1", "scores": {"ensemble_retention": 1.0}}

    module = types.ModuleType("particle_sliders_vibe.text_merge")
    module.merge = merge
    monkeypatch.setitem(sys.modules, "particle_sliders_vibe.text_merge", module)
    return calls


def test_two_sliders_merge_first_with_alpha_applied_once(tmp_path, runner, host, text_merge):
    a = write_slider(tmp_path / "a.safetensors", 1.0, alpha=2.0)
    b = write_slider(tmp_path / "b.safetensors", 3.0, alpha=0.5)
    receipt = sample(runner, f"{a}:1", f"{b}:-0.5")
    (request,) = text_merge
    # text_merge re-applies each source's alpha, so it must receive the caller's strengths.
    assert sorted(s["weight"] for s in request["sources"]) == [-0.5, 1.0]
    assert request["model"] == MODEL
    merged = sampler_module.read_text_record(receipt["merge"]["output"])
    assert sorted(block["weight"] for block in merged["blocks"]) == [-0.25, 2.0]
    assert receipt["merge"]["mode"] == "native" and receipt["merge"]["alpha_applied"] is True
    (leaf,) = receipt["rack"]
    assert leaf["dose"] == 1.0 and leaf["label"] == "merge"
    (key,) = host.attached
    assert host.calls[-1]["strengths"] == {key: 1.0}
    sample(runner, f"{a}:1", f"{b}:-0.5", seed=2)
    assert len(text_merge) == 1, "the same rack reuses its cached merge"


def test_explicit_merge_and_exact_mode(tmp_path, runner, text_merge):
    a = write_slider(tmp_path / "a.safetensors", 1.0, alpha=2.0)
    b = write_slider(tmp_path / "b.safetensors", 3.0, alpha=0.5)
    receipt = runner.merge([f"{a}:1", f"{b}:1"], mode="native")
    assert receipt["method"] == "text_scheduled_union_v1"
    assert receipt["alpha_rule"].startswith("strength x source alpha")
    with pytest.raises(RequestError, match="native"):
        runner.merge([f"{a}:1", f"{b}:1"], mode="exact")


def test_merge_refuses_a_foreign_source(tmp_path, runner, text_merge):
    a = write_slider(tmp_path / "a.safetensors", alpha=2.0)
    other = write_slider(tmp_path / "aya.safetensors",
                         meta=record(identity={"model": "tiny-aya", "revision": REVISION}))
    with pytest.raises(RequestError, match="tiny-aya"):
        sample(runner, f"{a}:1", f"{other}:1")
    assert text_merge == []


def test_options_and_compare(tmp_path, runner, host):
    slider = write_slider(tmp_path / "rhyme.safetensors", alpha=2.0)
    receipt = sample(runner, f"{slider}:1", compare=True, system="Be brief.", max_tokens=64, format="json")
    baseline, reply = host.calls
    assert baseline["strengths"] == {} and reply["cue"] == "Be brief." and reply["max_tokens"] == 64
    body = json.loads(Path(receipt["output"]).read_text())
    assert body["text"] == "Be brief.|Welcome a friend.|2" and body["baseline"]["text"] == "Be brief.|Welcome a friend.|"
    assert receipt["baseline_text"] == body["baseline"]["text"] and body["prompt_tokens"] == 7
    for options in ({"steps": 4}, {"max_tokens": 0}, {"max_tokens": 9000}, {"compare": "yes"}):
        with pytest.raises(RequestError):
            sample(runner, **options)
    with pytest.raises(RequestError, match="negative"):
        runner.sample({"model": MODEL, "prompt": "hi", "negative_prompt": "no"})


def test_unload_releases_and_reloads(tmp_path, runner, sampler, host, factory):
    slider = write_slider(tmp_path / "rhyme.safetensors", alpha=2.0)
    sample(runner, f"{slider}:1")
    runner.unload()
    assert sampler.health()["loaded"] is False and host.closes == 1
    host.attached.clear()
    sample(runner, f"{slider}:1", seed=2)
    assert len(factory.opened) == 2 and len(host.attached) == 1


def test_resident_adapters_are_bounded(tmp_path, runner, sampler, host):
    sampler.max_resident = 2
    paths = [write_slider(tmp_path / f"s{i}.safetensors", float(i + 1), alpha=1.0) for i in range(3)]
    for path in paths:
        sample(runner, f"{path}:1")
    assert host.closes == 1 and len(host.attached) == 1


def test_missing_snapshot_is_a_request_error(tmp_path, monkeypatch):
    for name in Qwen4Sampler.snapshot_env:
        monkeypatch.delenv(name, raising=False)
    runner = Runner(Qwen4Sampler(), output_dir=tmp_path)
    with pytest.raises(RequestError, match="QWEN4_SNAPSHOT"):
        runner.sample({"model": MODEL, "prompt": "hi"})


def test_replies_are_not_streamed_like_the_site(tmp_path, runner):
    slider = write_slider(tmp_path / "rhyme.safetensors", alpha=2.0)
    deltas = []
    token = STREAM.set(deltas.append)
    try:
        sample(runner, f"{slider}:1")
    finally:
        STREAM.reset(token)
    assert deltas == []


# -- OpenAI-compatible route ---------------------------------------------------

def test_chat_request_translation():
    models = {MODEL: MODEL, "qwen4": MODEL}
    request, stream = openai_server.chat_request({
        "model": "qwen4", "stream": True, "max_tokens": 32, "seed": 4,
        "messages": [{"role": "system", "content": "Rhyme."},
                     {"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
        "sliders": ["sl_0123:0.5"]}, models)
    assert stream and request["model"] == MODEL and request["prompt"] == "Hello" and request["seed"] == 4
    assert request["options"] == {"format": "json", "system": "Rhyme.", "max_tokens": 32}
    assert request["sliders"] == ["sl_0123:0.5"]
    for body in ({"messages": []},
                 {"model": "gpt-9", "messages": [{"role": "user", "content": "x"}]},
                 {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                               {"role": "user", "content": "c"}]},
                 {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
                 {"n": 2, "messages": [{"role": "user", "content": "x"}]}):
        with pytest.raises(RequestError):
            openai_server.chat_request(body, models)


@pytest.fixture
def server(tmp_path, monkeypatch, factory):
    monkeypatch.setitem(registry._extra, MODEL,
                        lambda: Qwen4Sampler(snapshot=tmp_path / "snapshot", host_factory=factory))
    hub = Hub([MODEL], output_dir=tmp_path / "out")
    httpd = openai_server.ThreadingHTTPServer(("127.0.0.1", 0), openai_server.make_handler(hub))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def post(port, path, body):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    response = connection.getresponse()
    return response.status, response.getheader("Content-Type"), response.read().decode()


def test_openai_route_with_sliders(tmp_path, server, host):
    slider = write_slider(tmp_path / "rhyme.safetensors", alpha=2.0)
    connection = http.client.HTTPConnection("127.0.0.1", server, timeout=10)
    connection.request("GET", "/v1/models")
    listed = json.loads(connection.getresponse().read())
    assert [m["id"] for m in listed["data"]] == [MODEL]

    status, _, raw = post(server, "/v1/chat/completions", {
        "model": "qwen4", "messages": [{"role": "user", "content": "Hi"}],
        "sliders": [{"ref": str(slider), "strength": 0.5}], "temperature": 0.7})
    assert status == 200, raw
    body = json.loads(raw)
    assert body["choices"][0]["message"]["content"] == "|Hi|1"
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"] == {"prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12}
    assert body["particle_slider"]["rack"][0]["dose"] == 1.0
    assert body["particle_slider"]["url"].startswith("/outputs/")
    status, _, again = post(server, "/v1/chat/completions", {
        "model": "qwen4", "messages": [{"role": "user", "content": "Hi"}],
        "sliders": [{"ref": str(slider), "strength": 0.5}]})
    assert status == 200 and json.loads(again)["choices"] == body["choices"], "repeat requests are served"

    status, _, raw = post(server, "/v1/chat/completions",
                          {"messages": [{"role": "user", "content": "Hi"}], "sliders": ["/missing:1"]})
    assert status == 400 and "error" in json.loads(raw)


def test_openai_stream(tmp_path, server):
    slider = write_slider(tmp_path / "rhyme.safetensors", alpha=2.0)
    status, kind, raw = post(server, "/v1/chat/completions", {
        "stream": True, "messages": [{"role": "user", "content": "Hi"}], "sliders": [f"{slider}:1"]})
    assert status == 200 and kind == "text/event-stream"
    events = [line[len("data: "):] for line in raw.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(event) for event in events[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text == "|Hi|2" and len(chunks) == 3, "Qwen4 sends the whole reply as one chunk"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

    status, kind, raw = post(server, "/v1/chat/completions",
                             {"stream": True, "messages": [{"role": "user", "content": "Hi"}],
                              "options": {}, "max_tokens": 0})
    assert status == 400 and "max_tokens" in json.loads(raw)["error"]["message"]
