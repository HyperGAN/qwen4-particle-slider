"""Validate timing boundaries and matched sampling without a checkpoint or GPU."""

import hashlib
import json
import math
from pathlib import Path
import re


def test_local_text_boxes():
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "docs/local-text-boxes.json").read_text())
    assert data["schema"] == "particle-slider-local-text-v1"
    assert data["model"] == "qwen-4-35b-a3b"
    assert data["revision"] == "849378c8db0d4537b7c6731738147378729d8920"
    assert data["precision"] == "int4-experts-ple-g64-bf16-v1"
    assert data["trials"]
    assert {t["panel"] for t in data["trials"]} == set(data["panels"])
    assert len({t["run"] for t in data["trials"]}) == len(data["trials"])
    for key, panel in data["panels"].items():
        canonical = json.dumps(panel, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(canonical).hexdigest() == key
        assert len(set(panel["training"])) == 4
        assert len(set(panel["held"])) == 6
        assert not set(panel["training"]).intersection(panel["held"])
    for trial in data["trials"]:
        panel = data["panels"][trial["panel"]]
        n = len(panel["held"])
        limits, peaks = trial["limits"], trial["peaks"]
        assert limits["physical_device"] == "NVIDIA RTX A6000"
        assert limits["cpu_quota"] > 0 and limits["swap_bytes"] == 0
        assert peaks["scope_oom"] == peaks["scope_oom_kill"] == 0
        assert 0 < peaks["scope_peak_mib"] <= limits["ram_limit_gib"] * 1024
        for stage in ("fit", "replay"):
            assert 0 < peaks[stage + "_reserved_mib"] <= limits["torch_limit_mib"]
            assert 0 < peaks[stage + "_sampled_mib"] <= peaks["gpu_sampled_mib"]
        t = trial["timing"]
        assert 0 < t["ready_s"] < t["prep_s"] < t["first_s"] <= t["prep_s"] + t["fit_and_export_s"]
        assert math.isclose(
            t["prep_s"] + t["fit_and_export_s"] + t["replay_s"],
            t["launch_to_final_s"],
            abs_tol=0.002,
        )
        assert re.fullmatch(r"[0-9a-f]{64}", trial["raw_sha256"])
        assert trial["updates"] > 0
        assert trial["unloaded_matches"] == n
        curve, grid = trial["training_curve"], panel["raw_multipliers"]
        assert len(curve) == len(grid) and all(0 <= p <= 1 for p in curve)
        turns = trial["turns"]
        assert set(turns) == set(panel["sample_modes"])
        assert turns["control"]["strength"] == turns["control"]["changed"] == 0
        assert turns["active"]["strength"] == grid[curve.index(max(curve))]
        assert turns["default2"]["strength"] == 2
        assert sum(t["seconds"] for t in turns.values()) <= trial["timing"]["replay_s"]
        for turn in turns.values():
            assert turn["seconds"] > 0 and n <= turn["tokens"] <= n * panel["max_new_tokens"]
            assert re.fullmatch(r"[0-9a-f]{64}", turn["tokens_sha256"])
            for key in ("strict_three_lines", "dash_probability_increased", "changed"):
                assert 0 <= turn[key] <= n
