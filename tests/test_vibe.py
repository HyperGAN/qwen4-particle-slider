import json
from types import SimpleNamespace

import pytest
import torch
from particle_sliders_vibe.text_backend import text_backend
from particle_sliders_vibe.text_merge import merge
from particle_sliders_vibe.text_model import fit, freeze_rows, text_recipe
from particle_sliders_vibe.text_workflow import evaluation_plan, prepare_text_prompts
from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

from qwen4_sliders.training import build_game, file_sha
from qwen4_sliders.vibe import BACKEND, INDEXED_TARGETS, LEGACY_TARGETS, MODEL, TARGETS, Qwen4VibeModel


class TinyTokenizer:
    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([[3 + ord(char) % 80 for char in text]]))

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return vars(self(messages[0]["content"]))


def tiny_config(**text_overrides):
    text = dict(
        vocab_size=96, hidden_size=16, num_hidden_layers=40, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, num_experts=2, num_experts_per_tok=1,
        moe_intermediate_size=8, shared_expert_intermediate_size=8, hc_count=2,
        hc_lowrank=8, eos_token_id=1, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_num_key_heads=1, linear_num_value_heads=1, indexer_n_heads=2,
        indexer_head_dim=8, indexer_budget=8, pad_token_id=0,
        rope_parameters=dict(rope_type="default", rope_theta=10000.,
                             partial_rotary_factor=0.5, mrope_section=[1, 1, 0]),
    )
    text.update(text_overrides)
    vision = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2,
                  out_hidden_size=16, num_position_embeddings=16, patch_size=4)
    return Qwen4MoeConfig(text_config=text, vision_config=vision, image_token_id=90,
                          video_token_id=91, vision_start_token_id=92, vision_end_token_id=93)


@pytest.fixture
def host():
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    model = Qwen4MoeForConditionalGeneration(tiny_config())
    host = Qwen4VibeModel(model, TinyTokenizer(), model.model.language_model, {"model": MODEL})
    try:
        yield host
    finally:
        host.mixer.close()
        torch.set_num_threads(original_threads)


def test_installed_vibe_backend_writes_qwen4_prompts(tmp_path):
    assert text_backend(MODEL) is BACKEND
    assert text_recipe(MODEL) == text_recipe("inkling-2-mini")
    assert evaluation_plan(MODEL, 3) == evaluation_plan("inkling-2-mini", 3)

    class Provider:
        writer = {"model": "test/writer", "provider": "test"}

        def chat(self, body):
            assert "Qwen4-35B-A3B" in body["messages"][0]["content"]
            topics = json.loads(body["messages"][1]["content"])["scenes"]
            scenes = [dict(id=topic["id"], neutral=f"Visit {topic['topic']}.", treatments=[
                {"positive": cue, "explicit": f"Develop the phrasing with {cue}"}
                for cue in ("rhyme", "meter", "alliteration")
            ]) for topic in topics]
            return {"choices": [{"message": {"content": json.dumps({"scenes": scenes})}}]}

    plan = prepare_text_prompts(MODEL, tmp_path, "lyrical", lambda *_: None, Provider())
    assert len(plan) == 24
    receipt = json.loads((tmp_path / "prompt-rewrites/writer.json").read_text())
    assert receipt["writer"]["target"] == "Qwen4-35B-A3B"


def test_native_last_hidden_particle_fit_and_signed_merge(host, tmp_path):
    from particle_sliders.export_v2 import EXPORT_V2, verify_receipt

    ids = host.encode("Hi")
    base = host.response(ids)
    logits = host.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                        logits_to_keep=1).logits[:, 0].float()
    torch.testing.assert_close(host.next_token_logits(base), logits, rtol=0, atol=0)
    adapter = host.new_adapter("fresh")
    with host.mixer.scales({"fresh": 1.0}):
        assert torch.equal(host.response(ids), base)
    assert adapter.names == list(TARGETS)
    assert len(adapter.branches) == 100 and adapter.particles.shape == (256, 4)
    host.mixer.close()

    # Full-reply training observes both complete replies of each pair.
    pairs = [dict(prompt="Hi", cue="rhyme", neutral={"tokens": [8, 6, 4]}, positive={"tokens": [7, 5, 6, 4, 3]}),
             dict(prompt="Bye", cue="poem", neutral={"tokens": [9, 4, 5]}, positive={"tokens": [6, 9, 5]})]
    raw = tmp_path / "slider.safetensors"
    observed = {}

    @torch.no_grad()
    def sample(step):
        observed[step] = host.response(ids).clone()

    meta = fit(host, freeze_rows(host, pairs), raw, steps=2, horizon=4, check_output=sample)
    assert meta["export_policy"] == verify_receipt(raw)["policy"] == EXPORT_V2
    assert meta["particlegan"] == "0.20.1" and meta["updates"] == 2
    assert meta["formulation"] == "particle-joint2-r16-v1"
    learned = dict(zip(adapter.names, host.mixer.adapters["training"].branches, strict=True))
    for path in ("layers.0.linear_attn.in_proj_qkv", "layers.0.linear_attn.out_proj", "layers.3.self_attn.o_proj"):
        assert torch.count_nonzero(learned[path].up.weight)
    assert all("linear_attn.in_proj_" not in name or name.endswith("in_proj_qkv") for name in learned)
    trained = observed[2]
    host.mixer.close()

    host.load_adapter("raw", raw)
    with host.mixer.scales({"raw": 1.0}):
        assert torch.equal(host.response(ids), trained)
    with host.mixer.scales({"raw": 0.0}):
        assert torch.equal(host.response(ids), base)

    union = tmp_path / "union.safetensors"
    evidence = merge(dict(model=MODEL, sources=[dict(path=raw, weight=1.0),
                                              dict(path=raw, weight=-0.5)], output=union))
    assert evidence["scores"]["ensemble_retention"] == 1.0
    host.load_adapter("union", union)
    with host.mixer.scales({"raw": 0.5}):
        equivalent_response = host.response(ids)
    with host.mixer.scales({"union": 1.0}):
        torch.testing.assert_close(host.response(ids), equivalent_response)


def test_recurrent_placement_preserves_native_cached_decode(host):
    ids = host.encode("Cache")
    mask = torch.ones_like(ids)

    @torch.no_grad()
    def decode():
        prefix = host.model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], use_cache=True)
        result = host.model(input_ids=ids[:, -1:], attention_mask=mask, past_key_values=prefix.past_key_values,
                            use_cache=True, logits_to_keep=1)
        return result.logits[:, -1]

    base = decode()
    adapter = host.new_adapter("effect")
    with torch.no_grad():
        for name, branch in zip(adapter.names, adapter.branches, strict=True):
            if name.startswith("layers.0.linear_attn."):
                branch.up.weight.fill_(0.25)
    with host.mixer.scales({"effect": 0.0}):
        torch.testing.assert_close(decode(), base, rtol=0, atol=0)
    with host.mixer.scales({"effect": 1.0}):
        changed = decode()
    assert torch.isfinite(changed).all() and not torch.equal(changed, base)


@pytest.mark.parametrize("release, profile", [("0.16.0", None), ("0.16.2", "anima_v2"), ("0.17.0", "anima_v2"), ("0.17.0", "joint2"),
                                              ("0.18.0", "anima_v2"), ("0.18.0", "joint2"),
                                              ("0.18.1", "anima_v2"),
                                              ("0.18.1", "joint2"),
                                              ("0.19.0", "anima_v2"), ("0.19.0", "joint2"),
                                              ("0.19.1", "anima_v2"), ("0.19.1", "joint2"),
                                              ("0.20.0", "anima_v2"), ("0.20.0", "joint2"),
                                              ("0.20.1", "anima_v2"), ("0.20.1", "joint2")])
def test_vibe_placement_and_raw_replay(host, tmp_path, release, profile):
    from importlib import import_module
    from particle_sliders_vibe.text_model import PROFILE_FORMATS
    from safetensors.torch import save_file

    paired = profile is not None
    if paired:
        source_profile = import_module(f"particle_sliders.{profile}")
        PROFILE, geometry = source_profile.PROFILE, source_profile.geometry
    names = LEGACY_TARGETS if not paired else INDEXED_TARGETS if release == "0.16.2" else TARGETS
    source = host.new_adapter("source", formulation=PROFILE if paired else None, names=names)
    with torch.no_grad():
        for branch in source.branches:
            branch.up.weight.fill_(0.05)
    meta = dict(format="text-vibe-routed-v2", identity=host.identity, targets=list(names),
                weights="raw", ema_decay=None, particlegan=release)
    if paired:
        meta.update(format=PROFILE_FORMATS[PROFILE], formulation=PROFILE, geometry=geometry(pg_version=release))
    raw = tmp_path / "slider.safetensors"
    save_file(source.state_dict(), raw, metadata={"text_vibe": json.dumps(meta)})
    ids = host.encode("Hi")
    with host.mixer.scales({"source": 1.0}):
        expected = host.response(ids)
    host.mixer.close()
    host.new_adapter("fresh")
    host.load_adapter("loaded", raw)
    with host.mixer.scales({"fresh": 0.0, "loaded": 1.0}):
        torch.testing.assert_close(host.response(ids), expected, rtol=0, atol=0)
    dest = tmp_path / "historical-union.safetensors"
    merge(dict(model=MODEL, sources=[dict(path=raw, weight=0.5), dict(path=raw, weight=0.5)], output=dest))
    host.load_adapter("union", dest)
    with host.mixer.scales({"union": 1.0}):
        torch.testing.assert_close(host.response(ids), expected, rtol=0, atol=0)


def test_paired_prompt_game_preserves_the_generator_gradient(host, tmp_path):
    cohort = tmp_path / "pairs.json"
    cohort.write_text(json.dumps([dict(neutral="a", positive="aa"), dict(neutral="b", positive="bb")]))
    options = dict(model_dir="fixture", device="cpu", training_file=str(cohort),
                   training_sha256=file_sha(cohort), steps=4, seed=3, batch=2,
                   rates=dict(lr=0.00075, d_lr_mult=12., prior_lr_mult=40.))
    game, slider = build_game(model=host.model, tokenizer=host.tokenizer, options=options)
    try:
        assert len(slider.projections) == 100
        assert game.initialization["formulation"] == "particle-joint2-r16-v1"
        game.step()
        assert game.completed_steps == 1
        assert any(torch.count_nonzero(projection.up.weight) for projection in slider.projections.values())
        full = game.state_dict()
        assert full["config"]["pg_version"] == "0.20.1"
        expected_row = game.step()
        learned = {n: p.detach().clone() for n, p in slider.named_parameters()}
    finally:
        slider.close()

    resumed, slider = build_game(model=host.model, tokenizer=host.tokenizer, options=options, checkpoint=full)
    try:
        assert resumed.completed_steps == 1 and resumed.initialization is None
        assert resumed.step()["g_loss"] == expected_row["g_loss"]
        for name, parameter in slider.named_parameters():
            torch.testing.assert_close(parameter.detach(), learned[name], rtol=0, atol=0)
    finally:
        slider.close()


def test_paired_prompt_game_opens_on_017(host, tmp_path):
    cohort = tmp_path / "pairs.json"
    cohort.write_text(json.dumps([dict(neutral="a", positive="aa"), dict(neutral="b", positive="bb")]))
    options = dict(model_dir="fixture", device="cpu", training_file=str(cohort),
                   training_sha256=file_sha(cohort), steps=4, seed=3, batch=2,
                   rates=dict(lr=0.00075, d_lr_mult=12.0, prior_lr_mult=40.0))
    game, slider = build_game(model=host.model, tokenizer=host.tokenizer, options=options)
    try:
        assert game.completed_steps == 0
        assert game.signature["pg_version"] == "0.20.1"
        assert game.recipe.effective_critic_formulation == "unified_v22"
        assert game.recipe.optimizer_family == "unified_v22_equil"
    finally:
        slider.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA INT4 weights and grouped matmul")
def test_int4_checkpoint_keeps_ngram_and_particle_fit_on_cuda(tmp_path):
    from safetensors.torch import save_file
    from qwen4_sliders.int4_model import Qwen4Int4ForConditionalGeneration
    from qwen4_sliders.quantize import EXPERT, PRECISION, pack_int4

    config = tiny_config(ple_layer_ids=[2], ngram_size=3, heads_per_ngram=2,
                         ple_embed_dim=16, ngram_vocab_size_base=96,
                         make_ngram_vocab_size_divisible_by=8, ple_conv_kernel_size=2)
    model = Qwen4MoeForConditionalGeneration(config).to(device="cuda", dtype=torch.bfloat16)
    config.save_pretrained(tmp_path)
    state = {}
    for name, value in model.state_dict().items():
        if EXPERT.fullmatch(name) or name.endswith(".ngram_embedding.weight"):
            packed, scale = pack_int4(value)
            prefix = name.removesuffix(".weight")
            state[f"{prefix}.weight"], state[f"{prefix}.scale"] = packed.cpu(), scale.cpu()
        else:
            state[name] = value.cpu()
    save_file(state, tmp_path / "model.safetensors", metadata={"format": "pt"})

    model, info = Qwen4Int4ForConditionalGeneration.from_pretrained(
        tmp_path, device_map={"": 0}, dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, output_loading_info=True,
    )
    assert not (info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"])
    tower = model.model.language_model
    lookup = tower.layers[1].ple.ple_embedding.ngram_embedding
    assert lookup.weight.dtype == torch.uint8 and lookup.scale.dtype == torch.bfloat16
    assert all(tensor.is_cuda for tensor in (*model.parameters(), *model.buffers()))
    host = Qwen4VibeModel(model, TinyTokenizer(), tower, {"model": MODEL, "precision": PRECISION})
    try:
        ids = host.encode("Hi")
        base = host.response(ids)
        assert base.is_cuda and torch.isfinite(base).all()
        rows = freeze_rows(host, [dict(prompt="Hi", cue="poem", neutral={"tokens": [8, 6, 4]})])
        raw = tmp_path / "slider.safetensors"
        meta = fit(host, rows, raw, steps=2, horizon=4)
        assert meta["particlegan"] == "0.20.1" and meta["updates"] == 2
        assert any(torch.count_nonzero(branch.up.weight) for branch in host.mixer.adapters["training"].branches)
        host.mixer.close()
        host.load_adapter("trained", raw)
        with host.mixer.scales({"trained": 0.0}):
            torch.testing.assert_close(host.response(ids), base, rtol=0, atol=0)
    finally:
        host.mixer.close()
