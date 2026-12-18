"""Qwen4-35B-A3B text sliders on the shared particle-sliders sampler core.

``particle-slider-sampler sample qwen-4-35b-a3b --prompt ... --slider sl_...:1``
(and the core's HTTP / MCP surfaces) render through :class:`Qwen4Sampler`.
It renders exactly as sliders.ntcai.xyz's text worker does
(``scripts/text_worker.py``):

* the shared Vibe ``TextModel`` with this package's Qwen4 backend
  (``qwen4_sliders.vibe``, greedy decoding) loads lazily on the first render
  and stays resident until ``unload``;
* every slider's dose is ``strength x searched alpha``. The core computes it
  (``RackLeaf.dose``), so adapters attach uncalibrated and receive that dose;
* two or more sliders are merged first into one lossless Vibe scheduled union
  (``particle_sliders_vibe.text_merge``), with each source's alpha applied once
  at merge time, and the union renders at strength 1.0;
* replies are returned whole: the site does not stream Qwen4 replies
  (``streams = False``; the listener hook is shared with Glimmer).

Importing this module needs only the standard library and the stdlib parts of
the core; torch, transformers and the Vibe runtime load on the first render.
The llama.cpp fork (``--particle-slider``) is not used: it serves one slider
per process at a launch-time strength, on a GGUF base rather than the snapshot
the adapters bind to, and its converter reads only anima-2b-v2 files.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import time

from particle_sliders.calibration import read_calibration, read_header
from particle_sliders.sampling import RequestError, Sampler, SamplerInfo

# Header vocabulary of the shared Vibe text formats (particle_sliders_vibe.text_model
# and text_merge). Kept here so headers are checked without importing torch; a
# torch test pins these against the installed Vibe package.
JOINT2_FORMAT = "text-vibe-joint2-r16-v1"
PAIRED_FORMAT = "text-vibe-anima-2b-v2"
ROUTED_FORMAT = "text-vibe-routed-v2"
LEGACY_FORMAT = "text-vibe-routed-empf-v1"
UNION_FORMAT = "text-vibe-scheduled-union-v1"
FORMULATIONS = {JOINT2_FORMAT: "particle-joint2-r16-v1", PAIRED_FORMAT: "anima-2b-v2",
                ROUTED_FORMAT: None, LEGACY_FORMAT: None}
# sliders.ntcai.xyz: native_text_vibe.interactive_max_new_tokens and the worker's cap.
MAX_REPLY_TOKENS = 8192

#: Set to a ``callable(text_delta)`` around a sample to receive the reply as it
#: is generated (products with ``streams = True``). The OpenAI route uses it.
STREAM: ContextVar = ContextVar("particle_slider_text_stream", default=None)


def read_text_record(path):
    """Return the ``text_vibe`` metadata record of a safetensors file, reading no tensors."""
    try:
        header = read_header(path)
    except (OSError, ValueError, UnicodeDecodeError) as error:
        raise RequestError(f"{Path(path).name} is not a safetensors slider") from error
    raw = (header.get("__metadata__") or {}).get("text_vibe")
    if not isinstance(raw, str):
        raise RequestError(f"{Path(path).name} has no text_vibe record; it is not a text Vibe slider")
    try:
        record = json.loads(raw)
    except ValueError as error:
        raise RequestError(f"{Path(path).name} has a damaged text_vibe record") from error
    if not isinstance(record, dict):
        raise RequestError(f"{Path(path).name} has a damaged text_vibe record")
    return record


class _TextStream:
    """A transformers streamer that publishes the decoded reply as text deltas."""

    def __init__(self, tokenizer, publish, interval=0.1):
        self.tokenizer, self.publish, self.interval = tokenizer, publish, interval
        self.skip_prompt = True
        self.tokens = []
        self.sent = ""
        self.next_flush = 0.0

    def put(self, value):
        if self.skip_prompt:  # generate() hands the prompt ids over first
            self.skip_prompt = False
            return
        self.tokens.extend(value.flatten().tolist())
        now = time.monotonic()
        if now >= self.next_flush:
            self.flush()
            self.next_flush = now + self.interval

    def end(self):
        self.flush()

    def flush(self):
        text = self.tokenizer.decode(self.tokens, skip_special_tokens=True).lstrip().rstrip("\ufffd")
        if len(text) > len(self.sent) and text.startswith(self.sent):
            delta, self.sent = text[len(self.sent):], text
            self.publish(delta)


@contextmanager
def _streaming(model, streamer):
    # Same patch as the site's worker: the Vibe host calls generate itself.
    generate = model.generate
    overridden = "generate" in vars(model)
    model.generate = partial(generate, streamer=streamer)
    try:
        yield
    finally:
        if overridden:
            model.generate = generate
        else:
            del model.generate


class TextVibeSampler(Sampler):
    """A Vibe ``TextModel`` product on the shared core. Subclasses set the constants."""

    runtime_model: str  # the Vibe/TextModel name of the base model
    revision: str | None = None  # pinned base snapshot revision recorded in adapter identities
    snapshot_env: tuple[str, ...] = ()
    streams = False
    max_resident = 8  # attached adapters kept between renders

    def __init__(self, snapshot=None, *, host_factory=None):
        self._snapshot = snapshot
        self._host_factory = host_factory
        self._stack = None
        self._host = None
        self._attached = {}  # adapter sha256 -> mixer key

    # -- adapters -----------------------------------------------------------------

    def validate_adapter(self, path, model):
        """Header-only check that ``path`` is a text Vibe slider for this base model."""
        name = Path(path).name
        record = read_text_record(path)
        fmt = record.get("format")
        if fmt not in (*FORMULATIONS, UNION_FORMAT):
            raise RequestError(f"{name} has an unsupported text slider format {fmt!r}")
        identity = record.get("identity")
        if not isinstance(identity, dict) or identity.get("model") != self.runtime_model:
            found = identity.get("model") if isinstance(identity, dict) else None
            raise RequestError(f"{name} was trained for {found!r}, not {self.info.model}")
        if self.revision is not None and identity.get("revision") != self.revision:
            raise RequestError(f"{name} binds a different {self.info.name} snapshot revision")
        formulation = record.get("formulation")
        if fmt in FORMULATIONS and formulation != FORMULATIONS[fmt]:
            raise RequestError(f"{name} records formulation {formulation!r} for format {fmt}")
        if fmt == UNION_FORMAT and formulation not in (None, *FORMULATIONS.values()):
            raise RequestError(f"{name} records an unknown formulation {formulation!r}")
        if record.get("weights") != "raw" or record.get("ema_decay", False) is not None:
            raise RequestError(f"{name} is not a RAW-weight text slider")
        targets = record.get("targets")
        if not isinstance(targets, list) or not targets or not all(isinstance(t, str) for t in targets):
            raise RequestError(f"{name} has no attention target list")
        if not isinstance(record.get("particlegan"), str):
            raise RequestError(f"{name} records no ParticleGAN release")
        try:
            alpha = read_calibration(record, source=name, warn=False).alpha
        except ValueError as error:
            raise RequestError(f"{name} has an invalid alpha calibration: {error}") from error
        digest = hashlib.sha256(json.dumps(targets, separators=(",", ":")).encode()).hexdigest()
        return {"model": self.info.model, "runtime_model": self.runtime_model, "format": fmt,
                "formulation": formulation, "particlegan": record["particlegan"],
                "identity": identity, "targets_sha256": digest, "alpha": alpha,
                "schedule": record.get("schedule", "constant")}

    def merge_provider(self):
        """Vibe's lossless scheduled union, with each source's alpha applied exactly once.

        The core's native merge passes ``strength x alpha`` per source, and Vibe's
        ``text_merge`` applies each source's searched alpha itself (as the site's
        merges rely on). The core's alpha is divided back out here, so the union
        holds ``strength x alpha`` per source, the same blocks the site writes.
        """
        def provider(request):
            from particle_sliders.sampling.rack import calibration
            from particle_sliders_vibe.text_merge import merge as text_merge

            sources = []
            for source in request["sources"]:
                self.validate_adapter(source["path"], self.info.model)
                alpha, _ = calibration(source["path"], self.calibrate)
                sources.append(dict(source, weight=source["weight"] / alpha))
            evidence = text_merge(dict(request, sources=sources))
            return {**evidence, "alpha_rule": "strength x source alpha, applied once by text_merge"}
        return provider

    # -- runtime ------------------------------------------------------------------

    def snapshot(self):
        if self._snapshot:
            return Path(self._snapshot)
        for name in self.snapshot_env:
            if os.environ.get(name):
                return Path(os.environ[name])
        raise RequestError(f"set {self.snapshot_env[0]} to the local {self.info.name} snapshot directory")

    def host(self):
        """The resident Vibe host, loaded (with its GPU admission) on first use."""
        if self._host is None:
            snapshot = self.snapshot()
            factory = self._host_factory
            if factory is None:
                # The site's worker environment, for bit-stable cuBLAS reductions.
                os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
                from particle_sliders_vibe.text_device import text_host as factory
            stack = ExitStack()
            try:
                self._host = stack.enter_context(factory(self.runtime_model, snapshot))
            except BaseException:
                stack.close()
                raise
            self._stack = stack
            self._attached.clear()
        return self._host

    def unload(self):
        stack, self._stack, self._host = self._stack, None, None
        self._attached.clear()
        if stack is not None:
            stack.close()

    def health(self):
        return {"model": self.info.model, "status": "ok", "loaded": self._host is not None,
                "attached": len(self._attached)}

    def _detach_all(self, host):
        host.mixer.close()
        host.profiles.clear()
        host.alphas.clear()
        self._attached.clear()

    def _attach(self, host, rack):
        """Attach each leaf (cached by content) and return ``{key: dose}``."""
        new = [leaf for leaf in rack if leaf.sha256 not in self._attached]
        if new and len(self._attached) + len(new) > self.max_resident:
            self._detach_all(host)
            new = list(rack)
        for leaf in new:
            key = f"slider-{leaf.sha256}"
            try:
                # calibrated=False: the core already folded alpha into leaf.dose.
                host.load_adapter(key, str(leaf.path), calibrated=False)
            except ValueError as error:
                raise RequestError(f"{leaf.label or leaf.path.name}: {error}") from error
            self._attached[leaf.sha256] = key
        return {self._attached[leaf.sha256]: leaf.dose for leaf in rack}

    def _options(self, options):
        known = {"format", "max_tokens", "system", "compare"}
        unknown = sorted(set(options) - known)
        if unknown:
            raise RequestError(f"{self.info.model} has no option {', '.join(unknown)}")
        tokens = options.get("max_tokens", MAX_REPLY_TOKENS)
        if isinstance(tokens, bool) or not isinstance(tokens, int) or not 1 <= tokens <= MAX_REPLY_TOKENS:
            raise RequestError(f"max_tokens must be an integer from 1 to {MAX_REPLY_TOKENS}")
        system = options.get("system", "")
        if not isinstance(system, str):
            raise RequestError("system must be text")
        compare = options.get("compare", False)
        if not isinstance(compare, bool):
            raise RequestError("compare must be true or false")
        return {"max_tokens": tokens, "system": system, "compare": compare}

    def _reply(self, host, prompt, opts, strengths, listener=None):
        with ExitStack() as generation:
            if listener is not None:
                generation.enter_context(_streaming(host.model, _TextStream(host.tokenizer, listener)))
            try:
                reply = host.reply(prompt, cue=opts["system"], strengths=strengths,
                                   max_tokens=opts["max_tokens"])
            except ValueError as error:  # prompt over the input budget, no room for a reply
                raise RequestError(str(error)) from error
        tokens = reply.get("tokens", [])
        finish = reply.get("finish_reason") or ("length" if len(tokens) >= opts["max_tokens"] else "stop")
        return {"text": reply["text"], "completion_tokens": len(tokens), "finish_reason": finish}

    def render(self, request, rack, output):
        opts = self._options(request.options)
        if not request.prompt.strip():
            raise RequestError("prompt is required")
        if request.negative_prompt:
            raise RequestError(f"{self.info.model} has no negative prompt")
        for leaf in rack:
            cohort = self.validate_adapter(leaf.path, self.info.model)
            # The core and Vibe must read the same searched alpha from the record.
            if leaf.calibrated and not math.isclose(leaf.alpha, cohort["alpha"], rel_tol=0, abs_tol=1e-12):
                raise RuntimeError(f"core and Vibe disagree on the alpha of {leaf.path.name}")
        host = self.host()
        strengths = self._attach(host, rack)
        baseline = None
        if opts["compare"] and strengths:
            baseline = self._reply(host, request.prompt, opts, {})
        listener = STREAM.get() if self.streams else None
        reply = self._reply(host, request.prompt, opts, strengths, listener)
        if not reply["text"]:
            raise RuntimeError(f"{self.info.model} produced an empty reply")
        try:
            prompt_tokens = int(host.encode(request.prompt, opts["system"]).shape[1])
        except Exception:  # noqa: BLE001 - usage accounting is best effort
            prompt_tokens = None
        fmt = request.options.get("format", self.info.outputs[0])
        if fmt == "json":
            body = {"text": reply["text"], "finish_reason": reply["finish_reason"],
                    "completion_tokens": reply["completion_tokens"], "prompt_tokens": prompt_tokens,
                    "doses": {leaf.sha256: leaf.dose for leaf in rack},
                    "baseline": baseline}
            output.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            output.write_text(reply["text"], encoding="utf-8")
        return {"finish_reason": reply["finish_reason"], "completion_tokens": reply["completion_tokens"],
                "prompt_tokens": prompt_tokens, "decoding": "greedy",
                "baseline_text": baseline["text"] if baseline else None}


def _pinned_revision():
    lock = json.loads(Path(__file__).with_name("model-lock.json").read_text())
    return lock["revision"]


class Qwen4Sampler(TextVibeSampler):
    info = SamplerInfo(
        model="qwen-4-35b-a3b", name="Qwen4 35B A3B", modality="text", outputs=("txt", "json"),
        composition="merge", merge_modes=("native",),
        aliases=("qwen4", "qwen-4", "qwen4-35b-a3b", "qwen4-particle-slider"),
        options={
            "max_tokens": {"type": "integer", "default": MAX_REPLY_TOKENS,
                           "help": "Reply token budget (1-8192), also capped by the context window."},
            "system": {"type": "string", "default": "",
                       "help": "Text placed before the prompt in the single user turn."},
            "compare": {"type": "boolean", "default": False,
                        "help": "Also generate the sliders-off reply (receipt baseline_text), as the site shows."},
            "format": {"type": "string", "default": "txt", "enum": ["txt", "json"]},
        },
        adapter_formats=(JOINT2_FORMAT, PAIRED_FORMAT, ROUTED_FORMAT, UNION_FORMAT),
        comfyui=None,
        links={
            "code": "https://github.com/HyperGAN/qwen4-particle-slider",
            "sampler": "https://github.com/HyperGAN/qwen4-particle-slider/blob/main/src/qwen4_sliders/sampler.py",
            "install": "https://github.com/HyperGAN/qwen4-particle-slider/blob/main/INSTALL.md",
            "llama_cpp": "https://github.com/HyperGAN/llama.cpp/tree/hypergan/qwen4-particle-slider",
            "site": "https://sliders.ntcai.xyz",
            "openai": "qwen4-slider-server: POST /v1/chat/completions with a `sliders` field",
        },
        notes=(
            "Renders like sliders.ntcai.xyz: shared Vibe TextModel with the qwen4_sliders backend, the "
            "pinned BF16 snapshot or its packed INT4 copy (set QWEN4_SNAPSHOT; adapters bind to the "
            "precision they were trained on), thinking off, greedy decoding, so seed does not change the reply.",
            "Two or more sliders merge first into one lossless Vibe scheduled union (merge mode "
            "native); each source's alpha is applied once at merge time and the union serves at 1.0. "
            "Exact core unions are not offered because this runtime renders one merged adapter.",
            "Replies are returned whole, as on the site (no token streaming for Qwen4).",
            "The llama.cpp fork (link llama_cpp) serves one anima-2b-v2 slider per llama-server "
            "process at a launch-time strength on a GGUF base; it is not this sampler's backend.",
            "No ComfyUI node: ComfyUI hosts diffusion graphs, not a 35B MoE chat model. Use the CLI, "
            "HTTP, MCP or the OpenAI-compatible route.",
            "Needs one CUDA GPU: about 125 GiB free for BF16, or a 48 GB card with the INT4 snapshot. "
            "The resident model holds the site's per-GPU text lock until unload.",
        ),
    )
    runtime_model = "qwen-4-35b-a3b"
    snapshot_env = ("QWEN4_SNAPSHOT", "SLIDERS_QWEN4_MODEL", "MODEL_SNAPSHOT")
    revision = _pinned_revision()
    streams = False
