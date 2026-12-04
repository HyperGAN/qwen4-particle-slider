import json
from types import SimpleNamespace

import pytest
import torch
from particle_sliders_vibe.text_backend import text_backend
from particle_sliders_vibe.text_merge import merge
from particle_sliders_vibe.text_model import PG_VERSION, fit, freeze_rows, text_recipe
from particle_sliders_vibe.text_workflow import evaluation_plan, prepare_text_prompts
from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

from qwen4_sliders.training import build_game, file_sha
from qwen4_sliders.vibe import BACKEND, MODEL, TARGETS, Qwen4VibeModel, align_cpu_lookups, dual_gpu_device_map


class TinyTokenizer:
    pad_token_id = 0

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([[3 + ord(char) % 80 for char in text]]))

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return vars(self(messages[0]["content"]))

    def decode(self, tokens, **kwargs):
        return " ".join(map(str, tokens))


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
    config = tiny_config()
    model = Qwen4MoeForConditionalGeneration(config)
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
    ids = host.encode("Hi")
    base = host.response(ids)
    logits = host.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                        logits_to_keep=1).logits[:, 0].float()
    torch.testing.assert_close(host.next_token_logits(base), logits, rtol=0, atol=0)
    adapter = host.new_adapter("fresh")
    with host.mixer.scales({"fresh": 1.0}):
        assert torch.equal(host.response(ids), base)
    assert adapter.names == list(TARGETS)
    host.mixer.close()

    pairs = [dict(prompt="Hi", cue="rhyme", neutral={"tokens": [8, 6, 4]}),
             dict(prompt="Bye", cue="poem", neutral={"tokens": [9, 4, 5]})]
    raw = tmp_path / "slider.safetensors"
    meta = fit(host, freeze_rows(host, pairs), raw, steps=2, horizon=4)
    assert meta["particlegan"] == PG_VERSION and meta["updates"] == 2
    assert any(torch.count_nonzero(branch.up.weight) for branch in host.mixer.adapters["training"].branches)
    with host.mixer.scales({"training": 1.0}):
        trained = host.response(ids)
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


def test_paired_prompt_game_preserves_the_generator_gradient(host, tmp_path):
    cohort = tmp_path / "pairs.json"
    cohort.write_text(json.dumps([dict(neutral="a", positive="aa"), dict(neutral="b", positive="bb")]))
    options = dict(model_dir="fixture", device="cpu", training_file=str(cohort),
                   training_sha256=file_sha(cohort), steps=4, seed=3, batch=2,
                   rates=dict(lr=0.00075, d_lr_mult=12., prior_lr_mult=40.), layers="last")
    game, slider = build_game(model=host.model, tokenizer=host.tokenizer, options=options)
    try:
        game.step()
        assert game.completed_steps == 1
        assert any(torch.count_nonzero(projection.up.weight) for projection in slider.projections.values())
    finally:
        slider.close()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_dual_gpu_decode_and_fit_preserve_the_native_cpu_lookup(tmp_path):
    config = tiny_config(ple_layer_ids=[2], ngram_size=3, heads_per_ngram=2,
                         ple_embed_dim=16, ngram_vocab_size_base=96,
                         make_ngram_vocab_size_divisible_by=8, ple_conv_kernel_size=2)
    text = config.text_config
    Qwen4MoeForConditionalGeneration(config).to(torch.bfloat16).save_pretrained(tmp_path)
    options = {"dtype": torch.bfloat16, "attn_implementation": "sdpa", "local_files_only": True}
    single = Qwen4MoeForConditionalGeneration.from_pretrained(tmp_path, device_map={"": 0}, **options)
    paired = Qwen4MoeForConditionalGeneration.from_pretrained(
        tmp_path, device_map=dual_gpu_device_map(text), **options,
    )
    tokenizer = TinyTokenizer()
    single = Qwen4VibeModel(single, tokenizer, single.model.language_model, {"model": MODEL})
    paired = Qwen4VibeModel(paired, tokenizer, paired.model.language_model, {"model": MODEL})
    align_cpu_lookups(paired.tower)
    assert paired.tower.layers[1].ple.ple_embedding.ngram_embedding.weight.device.type == "cpu"
    assert paired.tower.layers[1].ple.key_proj.weight.device == torch.device("cuda:1")
    assert paired.tower.layers[-1].self_attn.q_proj.weight.device == torch.device("cuda:0")
    try:
        ids = single.encode("Hi")
        torch.testing.assert_close(paired.response(ids), single.response(ids), rtol=0, atol=0)
        assert paired.reply("Hi", max_tokens=2) == single.reply("Hi", max_tokens=2)
        adapter = paired.new_adapter("fit")
        with paired.mixer.scales({"fit": 1.0}):
            paired.response(ids).square().mean().backward()
        assert any(branch.up.weight.grad.abs().sum() > 0 for branch in adapter.branches)
    finally:
        single.mixer.close()
        paired.mixer.close()
