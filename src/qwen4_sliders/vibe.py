"""Qwen4 binding for the same text Vibe workflow used by Inkling."""

from hashlib import file_digest, sha256
import json
from pathlib import Path

import torch
from particle_sliders.anima_v2 import PG_RAW_VERSIONS, PROFILE as CYCLE28_PROFILE
from particle_sliders.joint2 import PROFILE
from particle_sliders_vibe.text_backend import TextBackend, TextGpuLimits, TextRecipe
from particle_sliders_vibe.text_device import check_resources, memory_gib
from particle_sliders_vibe.text_model import PROJECTIONS, TextAdapter, TextModel

from .arch import projection_paths, published_plan
from .quantize import INDEX, PRECISION


MODEL = "qwen-4-35b-a3b"

# Part of the pinned teacher/base identity carried by existing RAW archives.
# The projection set and formulation are recorded separately on each export.
PROTOCOL = "qwen4-last-indexed-attention-v1"
LAST_LAYER = published_plan().last_attention_layer
LEGACY_TARGETS = tuple(f"layers.{LAST_LAYER}.self_attn.{name}" for name in PROJECTIONS)
INDEXED_TARGETS = tuple(f"layers.{i}.{path}" for i in published_plan().full_attention for path in projection_paths(i))
TARGETS = tuple(f"layers.{i}.{path}" for i in range(published_plan().num_layers) for path in projection_paths(i))
_LOCK = json.loads(Path(__file__).with_name("model-lock.json").read_text())


def main(argv=None):
    from particle_sliders_vibe.text_cli import main as text_main

    return text_main(argv, model=MODEL)


def verify_snapshot(snapshot):
    snapshot = Path(snapshot).resolve(strict=True)
    if not (snapshot / INDEX).is_file():
        raise ValueError(f"Qwen4 snapshot is missing {INDEX}")
    index = json.loads((snapshot / INDEX).read_text())
    metadata = index.get("metadata", {})
    precision = metadata.get("qwen4_precision", "bf16")
    if precision != "bf16" and (
        precision != PRECISION or metadata.get("base_weights_index_sha256") != _LOCK["files_sha256"][INDEX]
    ):
        raise ValueError("Unsupported Qwen4 quantization or base checkpoint revision")
    for relative, expected in _LOCK["files_sha256"].items():
        if relative == INDEX and precision == PRECISION:
            continue
        path = snapshot / relative
        if not path.is_file():
            raise ValueError(f"Qwen4 snapshot is missing {relative}")
        with path.open("rb") as src:
            if file_digest(src, "sha256").hexdigest() != expected:
                raise ValueError(f"{relative} differs from the pinned Qwen4 snapshot")
    files = sorted(set(index["weight_map"].values()))
    if not files or any(Path(name).name != name or not name.endswith(".safetensors") for name in files):
        raise ValueError("Qwen4 checkpoint index must name local safetensors shards")
    missing = [name for name in files if not (snapshot / name).is_file()]
    if missing:
        raise ValueError(f"Qwen4 snapshot is missing {len(missing)} weight shards, including {missing[0]}")
    return snapshot


def load_model(snapshot):
    from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

    snapshot = verify_snapshot(snapshot)
    index = (snapshot / INDEX).read_bytes()
    precision = json.loads(index).get("metadata", {}).get("qwen4_precision", "bf16")
    if torch.cuda.device_count() != 1:
        raise ValueError("Select one GPU for Qwen4 with CUDA_VISIBLE_DEVICES")
    if precision == PRECISION:
        from .int4_model import Qwen4Int4ForConditionalGeneration

        loader = Qwen4Int4ForConditionalGeneration
    else:
        free = torch.cuda.mem_get_info(0)[0] / 2**30
        host = memory_gib("/proc/meminfo", "MemAvailable")
        if free < 125 or host < 122:
            raise ValueError("BF16 Qwen4 needs 125 GiB of free VRAM and 122 GiB of available host memory. "
                             "Use the packed INT4 snapshot on a 48 GB card.")
        loader = Qwen4MoeForConditionalGeneration
    tokenizer = AutoTokenizer.from_pretrained(snapshot / "tokenizer-compat", local_files_only=True)
    model, loading = loader.from_pretrained(
        snapshot,
        local_files_only=True,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        # Transformers 5.27 defaults to "auto", which can use a different expert
        # kernel with and without gradients. Keep one kernel for both passes.
        experts_implementation="grouped_mm",
        output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise ValueError("Qwen4 checkpoint has missing or incompatible native weights")
    if any(tensor.device != torch.device("cuda:0") for tensor in (*model.parameters(), *model.buffers())):
        raise ValueError("Qwen4 must fit entirely on the admitted GPU")
    tower = model.model.language_model
    if len(tower.layers) != published_plan().num_layers:
        raise ValueError("Loaded Qwen4 text tower differs from the pinned architecture")
    identity = {
        "model": MODEL,
        "revision": _LOCK["revision"],
        "config_sha256": _LOCK["files_sha256"]["config.json"],
        "weights_index_sha256": sha256(index).hexdigest(),
        "protocol": PROTOCOL,
        "precision": precision,
    }
    return Qwen4VibeModel(model, tokenizer, tower, identity)


class Qwen4AttentionAdapter(TextAdapter):
    def __init__(self, tower, *, formulation=PROFILE, names=None):
        allowed = (TARGETS, INDEXED_TARGETS) if formulation in (PROFILE, CYCLE28_PROFILE) else (LEGACY_TARGETS,)
        selected = allowed[0] if names is None else tuple(names)
        if selected not in allowed:
            raise ValueError("Unrecognized native Qwen4 target geometry")
        super().__init__(tower, names=selected, formulation=formulation)


class Qwen4VibeModel(TextModel):
    keep_gpu_during_prompt_writing = True

    def __init__(self, model, tokenizer, tower, identity):
        super().__init__(model, tokenizer, tower, identity)
        self._training_prefixes = {}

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

    def prepare_training_prefixes(self, rows):
        if all(tuple(a.names) == LEGACY_TARGETS for a in self.mixer.adapters.values()):
            self._training_prefixes = dict.fromkeys(tuple(row.row.neutral[0].tolist()) for row in rows)
        else:
            # Earlier indexed-attention blocks now carry trainable projections.
            self._training_prefixes.clear()

    def response(self, ids):
        if not self._training_prefixes or ids.shape[0] != 1 or any(
            tuple(adapter.names) != LEGACY_TARGETS for adapter in self.mixer.adapters.values()
        ):
            return super().response(ids)
        key = tuple(ids[0].tolist())
        if key not in self._training_prefixes:
            return super().response(ids)
        block = self.tower.layers[LAST_LAYER]
        if self._training_prefixes[key] is None:
            check_resources()

            def capture(_, args, kwargs):
                self._training_prefixes[key] = (args, kwargs)

            handle = block.register_forward_pre_hook(capture, with_kwargs=True)
            try:
                with torch.no_grad():
                    return_if_frozen = super().response(ids)
            finally:
                handle.remove()
            if not torch.is_grad_enabled():
                return return_if_frozen
        args, kwargs = self._training_prefixes[key]
        return self.tower.hyper_connection_mixer(block(*args, **kwargs))[:, -1, :].float()

    def adapter_for_raw(self, key, meta):
        if not isinstance(meta.get("targets"), list):
            raise ValueError("Missing Qwen4 projection list")
        return self.new_adapter(key, formulation=meta.get("formulation"), names=meta["targets"])

    def new_adapter(self, key, *, formulation=PROFILE, names=None):
        adapter = Qwen4AttentionAdapter(self.tower, formulation=formulation, names=names).to(self.device)
        self.mixer.add(key, adapter)
        return adapter

    def accepts_raw_identity(self, meta):
        return meta.get("particlegan") in ("0.16.0", *PG_RAW_VERSIONS) and super().accepts_raw_identity(meta)


BACKEND = TextBackend(
    load=load_model,
    recipe=TextRecipe(steps=448, horizon=1024, seed=1, generator_lr=0.00075, critic_lr=0.009),
    gpu_limits=TextGpuLimits(max_gpu_gib=131, min_gpu_gib=36, max_rss_gib=175, load_headroom_gib=12),
    targets=LEGACY_TARGETS,
    formulation_targets=TARGETS,
    formulation_target_history=(INDEXED_TARGETS,),
    writer_target="Qwen4-35B-A3B",
    writer_model_env="QWEN4_PROMPT_MODEL",
)
