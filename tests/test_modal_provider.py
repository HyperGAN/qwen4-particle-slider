"""Check the offline Sliders export against this product's GPU jobs."""
from decimal import Decimal
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_modal_provider_jobs():
    doc = json.loads((ROOT / "docs/modal-provider.json").read_text())
    assert doc["schema"] == "sliders-provider-metrics-v1" and doc["provider"] == "modal"
    catalogs = {
        "qwen-4-35b-a3b": "docs/modal-boxes.json",
    }
    assert set(doc["models"]) == set(catalogs)
    for name, path in catalogs.items():
        item = doc["models"][name]
        native = json.loads((ROOT / path).read_text())["profiles"][name]
        ref = item["reference"]
        assert ref["profile_sha256"] == native["measurement"]["profile_sha256"]
        assert ref["telemetry"]["adapter_sha256"] == native["measurement"]["adapter_sha256"]
        assert ref["workload"] == native["workload"] and ref["box"] == native["box"]
        assert ref["cost"]["app_usd"] == native["measurement"]["app_usd"]
        assert item["repository"] == "HyperGAN/qwen4-particle-slider" and item["status"] == "measured"
        job = ref
        assert job["box"]["gpu"] in {"A10", "L40S", "T4", "L4", "A100-40GB"}
        assert job["workload"]["sampling"]["adapter"] == "particle"
        identity = dict(model=name, box=job["box"], workload=job["workload"])
        payload = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
        assert hashlib.sha256(payload.encode()).hexdigest() == job["profile_sha256"]
        t, start, cost = job["telemetry"], job["startup"], job["cost"]
        v = t["vram_mib"]
        assert 0 < v["training"] <= v["overall"] <= t["vram_capacity_mib"]
        assert 0 < v["sampling"] <= v["replay"] <= v["overall"]
        if t["method"] == "event_snapshots":
            assert v["attached"] is None and v["control"] is None
        else:
            assert v["sampling"] == max(v["attached"], v["control"]) > 0
        assert 0 < start["first_update_seconds"] < start["launcher_to_first_seconds"]
        assert 0 < job["timing"]["replay_seconds"] < job["timing"]["worker_seconds"]
        assert sum(Decimal(str(x)) for x in cost["app_resources_usd"].values()) == Decimal(str(cost["app_usd"]))
