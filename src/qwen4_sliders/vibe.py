"""Qwen4 binding for the same text Vibe workflow used by Inkling."""

from hashlib import file_digest
import json
from pathlib import Path

import torch
from torch import nn
from particle_sliders.routed_mixer import Branch
from particle_sliders_vibe.text_backend import TextBackend, TextGpuLimits, TextRecipe
from particle_sliders_vibe.text_model import PG_VERSION, PROJECTIONS, TextModel

from .arch import published_plan


MODEL = "qwen-4-35b-a3b"
PROTOCOL = "qwen4-last-indexed-attention-v1"
LAST_LAYER = published_plan().last_attention_layer
TARGETS = tuple(f"layers.{LAST_LAYER}.self_attn.{name}" for name in PROJECTIONS)
_LOCK = json.loads(Path(__file__).with_name("model-lock.json").read_text())


def main(argv=None):
    from particle_sliders_vibe.text_cli import main as text_main

    return text_main(argv, model=MODEL)


def verify_snapshot(snapshot):
    snapshot = Path(snapshot).resolve(strict=True)
    for relative, expected in _LOCK["files_sha256"].items():
        path = snapshot / relative
        if not path.is_file():
            raise ValueError(f"Qwen4 snapshot is missing {relative}")
        with path.open("rb") as src:
            if file_digest(src, "sha256").hexdigest() != expected:
                raise ValueError(f"{relative} differs from the pinned Qwen4 snapshot")
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    missing = [name for name in sorted(set(index["weight_map"].values()))
               if not (snapshot / name).is_file()]
    if missing:
        raise ValueError(f"Qwen4 snapshot is missing {len(missing)} weight shards, including {missing[0]}")
    return snapshot


def dual_gpu_device_map(config):
    language = "model.language_model"
    placement = dict.fromkeys(("model.visual", "lm_head", f"{language}.embed_tokens",
                               f"{language}.rotary_emb", f"{language}.hyper_connection_mixer"), 0)
    for index, layer_type in enumerate(config.layer_types):
        # Keep the embedding, last attention adapter, and output head on CUDA 0.
        gpu = int(index < config.num_hidden_layers // 2)
        layer = f"{language}.layers.{index}"
        if index + 1 not in config.ple_layer_ids:
            placement[layer] = gpu
            continue
        attention = "linear_attn" if layer_type == "linear_attention" else "self_attn"
        for name in (attention, "mlp", "attn_hyper_connection", "mlp_hyper_connection",
                     "ple.key_proj", "ple.value_proj", "ple.norm_key", "ple.norm_query",
                     "ple.norm_conv", "ple.conv1d"):
            placement[f"{layer}.{name}"] = gpu
        # The native loader leaves the omitted n-gram lookup in system RAM.
    return placement


def align_cpu_lookups(tower):
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module

    for layer_number in tower.config.ple_layer_ids:
        layer = tower.layers[layer_number - 1]
        placement = layer.ple.key_proj.weight.device
        add_hook_to_module(layer, AlignDevicesHook(execution_device=placement, skip_keys="cache"))
        add_hook_to_module(layer.ple.ple_embedding, AlignDevicesHook(
            execution_device="cpu", io_same_device=True, skip_keys="cache",
        ))


def load_model(snapshot):
    from transformers import AutoTokenizer, Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

    snapshot = verify_snapshot(snapshot)
    tokenizer = AutoTokenizer.from_pretrained(snapshot / "tokenizer-compat", local_files_only=True)
    devices = torch.cuda.device_count()
    if devices == 2:
        config = Qwen4MoeConfig.from_pretrained(snapshot, local_files_only=True)
        placement = dual_gpu_device_map(config.text_config)
    elif devices == 1:
        placement = {"": 0}
    else:
        raise ValueError("Select one large GPU or two GPUs for Qwen4")
    model, loading = Qwen4MoeForConditionalGeneration.from_pretrained(
        snapshot,
        local_files_only=True,
        device_map=placement,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise ValueError("Qwen4 checkpoint has missing or incompatible native weights")
    tower = model.model.language_model
    if len(tower.layers) != published_plan().num_layers:
        raise ValueError("Loaded Qwen4 text tower differs from the pinned architecture")
    for name, parameter in model.named_parameters():
        expected = "cpu" if devices == 2 and ".ple.ple_embedding." in name else "cuda"
        if parameter.device.type != expected:
            raise ValueError(f"Qwen4 loaded {name} on {parameter.device}; expected {expected}")
    if devices == 2:
        align_cpu_lookups(tower)
    identity = {
        "model": MODEL,
        "revision": _LOCK["revision"],
        "config_sha256": _LOCK["files_sha256"]["config.json"],
        "weights_index_sha256": _LOCK["files_sha256"]["model.safetensors.index.json"],
        "protocol": PROTOCOL,
        "precision": "bf16",
    }
    return Qwen4VibeModel(model, tokenizer, tower, identity)


class Qwen4VibeModel(TextModel):
    def encode(self, prompt, cue=""):
        content = f"{cue}\n\n{prompt}" if cue else prompt
        ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=False,
        )["input_ids"]
        if ids.shape[1] > 2048:
            raise ValueError("Text prompt exceeds the 2048-token input budget")
        return ids.to(self.device)

    def next_token_logits(self, hidden):
        head = self.model.lm_head
        return head(hidden.to(head.weight.dtype)).float()

    def new_adapter(self, key):
        adapter = Qwen4AttentionAdapter(self.tower).to(self.device)
        self.mixer.add(key, adapter)
        return adapter

    def accepts_raw_identity(self, meta):
        return meta.get("particlegan") == PG_VERSION and super().accepts_raw_identity(meta)


class Qwen4AttentionAdapter(nn.Module):
    def __init__(self, tower):
        super().__init__()
        self.names = list(TARGETS)
        self.particles = nn.Parameter(torch.randn(128, 4))
        self.branches = nn.ModuleList()
        for name in self.names:
            projection = tower.get_submodule(name)
            self.branches.append(Branch(projection.in_features, projection.out_features))


BACKEND = TextBackend(
    load=load_model,
    recipe=TextRecipe(steps=448, horizon=1024, seed=1, generator_lr=0.00075, critic_lr=0.009),
    gpu_limits=TextGpuLimits(max_gpu_gib=131, min_gpu_gib=120, max_rss_gib=175, load_headroom_gib=120),
    dual_gpu_limits=TextGpuLimits(max_gpu_gib=42, min_gpu_gib=39, max_rss_gib=108, load_headroom_gib=82),
    targets=TARGETS,
    writer_target="Qwen4-35B-A3B",
    writer_model_env="QWEN4_PROMPT_MODEL",
)
