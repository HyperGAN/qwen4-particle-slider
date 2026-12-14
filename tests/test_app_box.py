"""Read-only consistency checks for the fixed Sliders fit and attached sampling case."""
import hashlib
import json
import math
from pathlib import Path
import re


def canonical(value):
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def test_private_worker_profile():
    docs = Path(__file__).resolve().parents[1] / "docs"
    data = json.loads((docs / "modal-boxes.json").read_text())
    example = json.loads((docs / "modal-panel.json").read_text())
    assert data["schema"] == "particle-slider-modal-boxes-v1"
    model = example["model"]
    assert model == "qwen-4-35b-a3b"
    record = data["profiles"][model]
    assert canonical(record) == "0909adc6a5a311366b30783175ad32e69fba8a30318e86fcf9af06a2d2b70b93"
    assert canonical(example) == "7e9893f2d8733c51273c2da95ed3a976a487b5ea44eaf9cbd83bde03513c618d"
    m, w, b = record["measurement"], record["workload"], record["box"]
    assert w["model_revision"] == "849378c8db0d4537b7c6731738147378729d8920"
    assert w["panel_sha256"] == canonical(example["panel"])
    assert m["schema"] == "particle-slider-paired-measurement-v1"
    assert m["profile_sha256"] == "4c6ac7768739553d02d9f6df111241d3eec8c90876fb7e90ff1c1101065b51db"
    assert canonical(dict(model=model, box=b, workload=w)) == m["profile_sha256"]
    assert b["memory"] > 0 and b["cpu"] > 0 and b["gpu"]
    assert math.isclose(
        m["app_setup_seconds"] + m["first_update_seconds"], m["launcher_to_first_seconds"], abs_tol=.003
    )
    phases = m["phases"]
    assert set(phases) == {"setup", "training", "control", "attached"}
    assert all(p["seconds"] > 0 and p["device_peak_mib"] > 0 for p in phases.values())
    assert 0 < m["backprop_seconds"] <= phases["training"]["seconds"]
    assert sum(p["seconds"] for p in phases.values()) <= m["worker_seconds"] + .002
    replay = sum(phases[k]["seconds"] for k in ("control", "attached"))
    evidence = record["evidence"]
    assert abs(evidence["replay_s"] - replay) < .001
    charge = (m["backprop_seconds"] + replay) * m["worker_hour_usd"] / 3600
    assert abs(charge - evidence["fit_replay_worker_usd"]) < .000001
    assert 0 < charge <= m["app_usd"]
    sample = w["sampling"]
    checks = example["checks"]
    pairs = checks["pairs"]
    assert sample["adapter"] == "particle" and sample["strength"] != 0
    assert len(pairs) == sample["unloaded_controls"] == sample["pairs"]
    assert len({p["prompt"] for p in pairs}) == len(pairs)
    assert [p["prompt"] for p in pairs] == example["panel"]["held"]
    assert set(example["panel"]["held"]).isdisjoint(example["panel"]["training"])
    assert all(p["unloaded_matches"] for p in pairs)
    grid = sample["grid"]
    curve = checks["dose_curve"]
    assert len(grid) == len(curve)
    assert sample["strength"] == grid[curve.index(max(curve))]
    assert sample["attached_samples"] == len(pairs) * len(sample["arms"])

    def strict(reply):
        lines = reply.strip().splitlines()
        return len(lines) == 3 and all(re.fullmatch(r"- [^\s-].*", line) for line in lines)

    before = sum(strict(p["zero"]) for p in pairs)
    after = sum(strict(p["active"]) for p in pairs)
    assert (before, after) == (evidence["control_exact"], evidence["active_exact"])
    expected = "text_pass" if after - before >= math.ceil(.75 * len(pairs)) else "text_fail"
    assert evidence["screen"] == expected
    assert w["formulation"] == "anima-2b-v2"
    assert w["sampling"]["arms"] == ["default2", "active"]


def test_capacity_and_quality_are_verified_separately():
    docs = Path(__file__).resolve().parents[1] / "docs"
    comparison = json.loads((docs / "modal-comparisons.json").read_text())
    assert canonical(comparison) == "347cd406ee1d380134ad4e395cdb1c4abbbf14ff0110bf6fbe760a20d31776ec"
    model = comparison["model"]
    base = json.loads((docs / "modal-boxes.json").read_text())["profiles"][model]
    rows = comparison["trials"]
    assert sum(row["box"] == base for row in rows) == 1
    assert {row["panel_id"] for row in rows} == {"A", "B", "C", "D"}
    panels = {}

    def matches(replies):
        def exact(r):
            lines = r.strip().splitlines()
            return len(lines) == 3 and all(re.fullmatch(r"- [^\s-].*", line) for line in lines)

        return sum(exact(r) for r in replies)

    for row in rows:
        p, panel = row["box"], row["panel"]
        assert panels.setdefault(row["panel_id"], panel) == panel
        b, m, w, e = (p[k] for k in ("box", "measurement", "workload", "evidence"))
        assert w["checkpoint_sha256"] == base["workload"]["checkpoint_sha256"]
        assert w["manifest_sha256"] == base["workload"]["manifest_sha256"]
        assert w["panel_sha256"] == canonical(panel)
        assert m["profile_sha256"] == canonical(dict(model=model, box=b, workload=w))
        assert len(panel["training"]) == w["training_prompts"]
        assert set(panel["held"]).isdisjoint(panel["training"])
        assert len(set(panel["held"])) == e["pairs"] == e["neutral_checks"] == 6
        assert row["zero_matches_unloaded"]
        assert set(row["replies"]) == {"control", "default2", "active"}
        assert all(len(replies) == 6 for replies in row["replies"].values())
        a = matches(row["replies"]["active"])
        c = matches(row["replies"]["control"])
        assert c == 0
        assert len(panel["training"]) == (8 if row["panel_id"] in "CD" else 4)
        assert w["updates"] == (24 if row["panel_id"] in "CD" else 16)
        assert (a, c) == (e["active_exact"], e["control_exact"])
        assert e["screen"] == ("text_pass" if a - c >= 5 else "text_fail")
        curve, sample = row["curve"], w["sampling"]
        assert len(curve) == len(sample["grid"])
        assert sample["strength"] == sample["grid"][curve.index(max(curve))]
        assert e["attached_samples"] == sample["attached_samples"] == 12
        assert w["hub_kernels"] is bool(w.get("offline_kernel_revisions"))
        seconds = sum(m["phases"][name]["seconds"] for name in ("attached", "control"))
        price = (seconds + m["backprop_seconds"]) * m["worker_hour_usd"] / 3600
        assert abs(price - e["fit_replay_worker_usd"]) < .000001
        assert 0 < price <= m["app_usd"]
    assert len({p for item in panels.values() for p in item["held"]}) == 24
    assert panels["C"]["training"] == panels["D"]["training"]
    assert panels["C"]["cue"] == panels["D"]["cue"]
    assert base["evidence"]["screen"] == "text_pass"
    matched = {row["box"]["box"]["gpu"]: row for row in rows if row["panel_id"] == "C"}
    assert matches(matched["A100-40GB"]["replies"]["active"]) == 6
    assert matches(matched["A100-40GB"]["replies"]["default2"]) == 1
    assert matches(matched["L40S"]["replies"]["active"]) == 3
    replay = comparison["saved_replay"]
    assert replay["model"] == model and replay["unloaded_draws"] == 18
    assert 0 < replay["intervals"]["replay_worker_usd"] <= float(replay["app_usd"])
    assert replay["intervals"]["active_s"] < replay["intervals"]["replay_s"] < replay["intervals"]["worker_s"]
    assert replay["box"] == {"gpu": "A100-40GB", "cpu": 2, "memory": 3584}
    assert len(replay["cases"]) == 24
    lock = replay["lock"]
    assert len(set(lock["E"])) == 6
    assert set(lock["E"]).isdisjoint(held for group in panels.values() for held in group["held"] + group["training"])
    assert set(replay["scores"]) == {"C_D", "C_E", "D_C", "D_E"}
    for name, scores in replay["scores"].items():
        source, panel = name.split("_")
        prior = next(row["box"] for row in rows if row["panel_id"] == source and row["box"]["box"]["gpu"] == "A100-40GB")
        assert prior["measurement"]["adapter_sha256"] == lock["adapters"][source]["sha256"]
        assert prior["workload"]["sampling"]["strength"] == lock["adapters"][source]["strength"]
        group = [x for x in replay["cases"] if x["source"] == source and x["panel"] == panel]
        assert len(group) == 6 and [x["prompt"] for x in group] == lock[panel]
        assert all(x["unloaded_matches"] and x["strength"] == lock["adapters"][source]["strength"] for x in group)
        for arm in ("control", "active"):
            assert matches([x[arm] for x in group]) == scores[arm]
        assert scores["pass_threshold"] == (scores["active"] - scores["control"] >= 5)
