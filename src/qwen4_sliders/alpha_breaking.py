"""Server-driving binding for the core alpha-breaking bisect.

The core (``particle_sliders.alpha_breaking``) judges finished outputs and
bisects for the strength where output breaks; it does not serve anything.
This binding is the thin serving half: for each candidate strength it
launches the patched llama-server with the strength baked in, runs the two
house probes -- the long greedy raw completion and the sampled sheep-riddle
thinking probe, both at seed 42 -- and builds the core verdict from the
responses. The server is always stopped again, including on failure.

Core imports are lazy (inside functions), matching the house style: this
module imports cleanly without the core installed.
"""
from __future__ import annotations

import json
import signal
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

RAW_PROMPT = (
    "Explain how a steam locomotive works, covering the boiler, the firebox, "
    "the cylinders, the driving wheels, and the valve gear, in continuous detail."
)
CHAT_MESSAGES = [
    {"role": "system", "content": "Reasoning effort is set to high."},
    {"role": "user", "content": "A farmer had 17 sheep. All but 9 ran away. How many sheep are left? Explain your reasoning, then give the final answer."},
]
DEFAULT_EXPECTED_ANSWER = "9"


@dataclass(frozen=True)
class ServerConfig:
    """Where the patched llama-server, the checkpoint, and the slider live."""

    binary: str
    model: str
    slider: str
    host: str = "100.115.68.55"
    port: int = 8311
    context: int = 32768
    out_dir: str | None = None


def verdict_from_responses(*, alpha, raw_response, chat_response, base_raw_text,
                           expected_answer=DEFAULT_EXPECTED_ANSWER):
    """Build the core ProbeVerdict from two finished server responses."""
    from particle_sliders.alpha_breaking import assess_outputs

    choice = chat_response["choices"][0]
    message = choice["message"]
    return assess_outputs(
        alpha=alpha,
        raw_text=raw_response.get("content", ""),
        base_raw_text=base_raw_text,
        reasoning=message.get("reasoning_content") or "",
        content=message.get("content") or "",
        finish_reason=choice.get("finish_reason"),
        expected_answer=expected_answer,
    )


def _wait_health(config, timeout=600):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(
                    f"http://{config.host}:{config.port}/health", timeout=5) as response:
                if json.loads(response.read()).get("status") == "ok":
                    return True
        except Exception:
            pass
        time.sleep(3)
    return False


def _post_json(url, payload, timeout):
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _server_args(config, alpha):
    return [
        config.binary, "--host", config.host, "--port", str(config.port),
        "-m", config.model, "--alias", "qwen4-slider-probe",
        "-ctk", "q8_0", "-ctv", "q8_0", "--fit", "off", "--jinja",
        "-c", str(config.context), "--parallel", "1", "-ngl", "999", "-fa", "on",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
        "--particle-slider", config.slider, "--particle-slider-strength", str(alpha),
    ]


def _run_probes(config, alpha):
    """Launch the server at one strength, run both probes, always stop it.

    Returns (raw_response, chat_response). Artifacts land in
    ``config.out_dir`` when set, in the dose-search layout.
    """
    out_dir = Path(config.out_dir) if config.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        log = open(out_dir / f"server-s{alpha}.log", "wb")
    else:
        log = subprocess.DEVNULL
    process = subprocess.Popen(_server_args(config, alpha), stdout=log,
                               stderr=subprocess.STDOUT)
    try:
        if not _wait_health(config):
            raise RuntimeError(f"llama-server did not become healthy at strength {alpha}")
        raw_response = _post_json(
            f"http://{config.host}:{config.port}/completion",
            {"prompt": RAW_PROMPT, "n_predict": 512, "temperature": 0,
             "seed": 42, "cache_prompt": False},
            timeout=900)
        chat_response = _post_json(
            f"http://{config.host}:{config.port}/v1/chat/completions",
            {"messages": CHAT_MESSAGES, "max_tokens": 1500, "temperature": 0.8,
             "seed": 42},
            timeout=1200)
    finally:
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=30)
        if out_dir:
            log.close()
    if out_dir:
        message = chat_response["choices"][0]["message"]
        combined = (message.get("reasoning_content") or "") + "\n[ANSWER]\n" + \
            (message.get("content") or "")
        (out_dir / f"s{alpha}-raw.json").write_text(json.dumps(raw_response))
        (out_dir / f"s{alpha}-raw.txt").write_text(raw_response.get("content", ""))
        (out_dir / f"s{alpha}-chat.json").write_text(json.dumps(chat_response))
        (out_dir / f"s{alpha}-chat.txt").write_text(combined)
    return raw_response, chat_response


def probe_alpha(alpha, config, *, base_raw_text, expected_answer=DEFAULT_EXPECTED_ANSWER):
    """Serve one strength, probe it, and return the core ProbeVerdict."""
    raw_response, chat_response = _run_probes(config, alpha)
    return verdict_from_responses(
        alpha=alpha, raw_response=raw_response, chat_response=chat_response,
        base_raw_text=base_raw_text, expected_answer=expected_answer)


def capture_base(config, *, expected_answer=DEFAULT_EXPECTED_ANSWER):
    """Probe strength 0 through the same path; return (raw_text, verdict).

    The patched server skips the slider delta entirely at strength 0, so
    this capture is the bit-exact base the other strengths are judged
    against.
    """
    raw_response, chat_response = _run_probes(config, 0.0)
    raw_text = raw_response.get("content", "")
    verdict = verdict_from_responses(
        alpha=0.0, raw_response=raw_response, chat_response=chat_response,
        base_raw_text=raw_text, expected_answer=expected_answer)
    return raw_text, verdict


def run_search(config, *, lo, hi, tolerance=0.0625, max_evals=8,
               expected_answer=DEFAULT_EXPECTED_ANSWER, probe_fn=None,
               base_raw_text=None):
    """Bisect [lo, hi] for the breaking edge against the live server.

    ``probe_fn(alpha, base_raw_text)`` may replace the real server probe
    (tests do); the base capture is skipped when ``base_raw_text`` is
    supplied. Returns the core BreakingEdgeResult.
    """
    from particle_sliders.alpha_breaking import bisect_breaking_edge

    cached = {}
    if base_raw_text is None:
        base_raw_text, cached[0.0] = capture_base(config, expected_answer=expected_answer)

    def evaluate(alpha):
        if alpha in cached:
            return cached[alpha]
        if probe_fn is not None:
            return probe_fn(alpha, base_raw_text)
        return probe_alpha(alpha, config, base_raw_text=base_raw_text,
                           expected_answer=expected_answer)

    return bisect_breaking_edge(
        evaluate=evaluate, lo=lo, hi=hi, tolerance=tolerance, max_evals=max_evals)
