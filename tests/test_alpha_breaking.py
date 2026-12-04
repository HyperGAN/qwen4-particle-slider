"""Binding tests: canned server responses in, core verdicts and brackets out.

No server is launched: verdict construction is exercised on response dicts
in the exact shape the patched llama-server returns, and the search is
exercised with an injected probe function.
"""
import json

import pytest

core = pytest.importorskip("particle_sliders.alpha_breaking")

from qwen4_sliders.alpha_breaking import ServerConfig, run_search, verdict_from_responses
from qwen4_sliders.cli import main

CLEAN_RAW = (
    "A steam locomotive turns heat into motion through a chain of cooperating parts. "
    "In the firebox, coal burns on the grate and heats the boiler water through the "
    "tube walls. Steam collects in the dome, passes through the regulator, and flows "
    "down the main pipe toward the cylinders at the front of the engine. Each piston "
    "drives a rod that couples into the large driving wheels, and the valve gear "
    "times the admission of steam so the push always arrives at a useful angle. "
    "Exhaust steam escapes up the blastpipe, drawing the fire harder as the engine "
    "works. The driver watches the pressure gauge and meters the cutoff as the "
    "train gathers speed along the line toward the next station stop."
)
LOOP_RAW = "a long varied introduction. " * 8 + \
    "the boiler produces steam under pressure. " * 14
CLEAN_REASONING = (
    "The farmer starts with 17 sheep. The phrase all but 9 ran away means every "
    "sheep except 9 left the field, so the ones that stayed behind number 9. "
    "Counting the other way: 17 minus 9 gives 8 that ran away, which matches the "
    "reading that all but the remaining group departed."
)
CLEAN_CONTENT = "## Final answer\n\n**9 sheep are left.**"
COLLAPSE_REASONING = "I.\n\nI, the.\n\n" * 120


def chat_response(reasoning, content, finish="stop"):
    return {"choices": [{"finish_reason": finish, "message": {
        "reasoning_content": reasoning, "content": content}}],
        "usage": {"completion_tokens": 300}}


def test_verdict_from_responses_passes_clean_probes():
    verdict = verdict_from_responses(
        alpha=0.5, raw_response={"content": CLEAN_RAW},
        chat_response=chat_response(CLEAN_REASONING, CLEAN_CONTENT),
        base_raw_text="the unadapted base generation")
    assert verdict.works
    assert verdict.first_divergence_char == 0


def test_verdict_from_responses_breaks_on_looping_raw():
    verdict = verdict_from_responses(
        alpha=1.0, raw_response={"content": LOOP_RAW},
        chat_response=chat_response(CLEAN_REASONING, CLEAN_CONTENT),
        base_raw_text="the unadapted base generation")
    assert not verdict.works
    assert any("raw loop" in failure for failure in verdict.failures)


def test_verdict_from_responses_breaks_on_unclosed_thinking():
    verdict = verdict_from_responses(
        alpha=1.25, raw_response={"content": CLEAN_RAW},
        chat_response=chat_response(COLLAPSE_REASONING, "", finish="length"),
        base_raw_text="the unadapted base generation")
    assert not verdict.works
    assert any("unclosed" in failure for failure in verdict.failures)


def test_run_search_with_injected_probe_brackets_the_edge():
    outputs = {
        0.5: (CLEAN_RAW, True),
        1.0: (LOOP_RAW, False),
        0.75: (LOOP_RAW, False),
        0.625: (CLEAN_RAW, True),
        0.6875: (CLEAN_RAW, True),
    }

    def probe_fn(alpha, base_raw_text):
        raw, _works = outputs[alpha]
        return core.assess_outputs(
            alpha=alpha, raw_text=raw, base_raw_text=base_raw_text,
            reasoning=CLEAN_REASONING, content=CLEAN_CONTENT,
            finish_reason="stop", expected_answer="9")

    config = ServerConfig(binary="unused", model="unused", slider="unused")
    result = run_search(config, lo=0.5, hi=1.0, tolerance=0.0625,
                        probe_fn=probe_fn, base_raw_text="the unadapted base generation")
    assert result.bracket == (0.6875, 0.75)
    assert result.highest_passing == 0.6875
    assert [trial.alpha for trial in result.trials] == [0.5, 1.0, 0.75, 0.625, 0.6875]


def test_cli_alpha_search_wires_config_and_prints_report(monkeypatch, capsys, tmp_path):
    seen = {}

    class StubResult:
        def report(self):
            return "stub report"

        def to_dict(self):
            return {"stub": True}

    def fake_run_search(config, **kwargs):
        seen["config"] = config
        seen["kwargs"] = kwargs
        return StubResult()

    monkeypatch.setattr("qwen4_sliders.alpha_breaking.run_search", fake_run_search)
    record = tmp_path / "record.json"
    code = main(["alpha-search", "--binary", "srv", "--model", "mdl", "--slider", "sld",
                 "--port", "8311", "--lo", "0.5", "--hi", "1.0", "--record", str(record)])
    assert code == 0
    assert "stub report" in capsys.readouterr().out
    assert json.loads(record.read_text()) == {"stub": True}
    assert seen["config"].binary == "srv"
    assert seen["config"].port == 8311
    assert seen["kwargs"]["lo"] == 0.5
