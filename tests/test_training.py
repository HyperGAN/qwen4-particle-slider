import json

import pytest

from qwen4_sliders.training import file_sha, validate_options


def options(tmp_path, **overrides):
    cohort = tmp_path / "cohort.json"
    cohort.write_text(json.dumps([{"neutral": "a", "positive": "b"}]))
    base = {
        "model_dir": "model",
        "device": "cuda:0",
        "training_file": str(cohort),
        "training_sha256": file_sha(cohort),
        "steps": 1024,
        "seed": 7,
        "batch": 8,
        "rates": {"lr": 1e-3, "d_lr_mult": 1.0, "prior_lr_mult": 0.1},
        "layers": "last",
    }
    base.update(overrides)
    return base


def test_validate_options_accepts_exact_shape(tmp_path):
    validate_options(options(tmp_path))
    validate_options(options(tmp_path, layers="all"))
    validate_options(options(tmp_path, layers=[3, 39]))


def test_validate_options_accepts_deltanet_and_rejects_outside_tower(tmp_path):
    validate_options(options(tmp_path, layers=[4]))
    with pytest.raises(ValueError):
        validate_options(options(tmp_path, layers=[40]))


def test_validate_options_rejects_bad_rates_and_cohort(tmp_path):
    with pytest.raises(ValueError):
        validate_options(options(tmp_path, rates={"lr": -1.0, "d_lr_mult": 1.0, "prior_lr_mult": 0.1}))
    with pytest.raises(ValueError):
        validate_options(options(tmp_path, training_sha256="0" * 64))
    with pytest.raises(ValueError):
        validate_options(options(tmp_path, extra_field=True))
