from qwen4_sliders.arch import (
    FULL_ATTENTION_LAYERS,
    LINEAR_ATTENTION_LAYERS,
    plan_from_config,
    published_plan,
)

# The published config's text_config.layer_types, read 2026-12-03.
LAYER_TYPES = [
    "full_attention" if i in FULL_ATTENTION_LAYERS else "linear_attention"
    for i in range(40)
]


def test_published_plan_matches_config_facts():
    plan = published_plan()
    assert plan.num_layers == 40
    assert plan.full_attention == (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
    assert len(plan.linear_attention) == 30
    assert plan.last_attention_layer == 39


def test_plan_from_layer_types():
    plan = plan_from_config({"num_hidden_layers": 40, "layer_types": LAYER_TYPES})
    assert plan.full_attention == FULL_ATTENTION_LAYERS
    assert plan.linear_attention == LINEAR_ATTENTION_LAYERS


def test_plan_from_interval_rule_agrees():
    plan = plan_from_config({"num_hidden_layers": 40, "full_attention_interval": 4})
    assert plan.full_attention == FULL_ATTENTION_LAYERS
