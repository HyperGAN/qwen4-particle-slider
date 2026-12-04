"""Pack the frozen Qwen4 routed experts and PLE table for a single CUDA GPU."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file


INDEX = "model.safetensors.index.json"
PRECISION = "int4-experts-ple-g64-bf16-v1"
GROUP_SIZE = 64
EXPERT = re.compile(r"model\.language_model\.layers\.\d+\.mlp\.experts\.(gate_up_proj|down_proj)")
NGRAM = re.compile(r"(.+\.ngram_embedding)\.shard_(\d+)\.weight")


def packed_shape(shape):
    groups = (shape[-1] + GROUP_SIZE - 1) // GROUP_SIZE
    return (*shape[:-1], groups * (GROUP_SIZE // 2)), (*shape[:-1], groups)


@torch.no_grad()
def pack_int4(values):
    if not values.is_cuda:
        raise ValueError("Pack Qwen4 weights on a CUDA device")
    packed, _ = packed_shape(values.shape)
    padded = torch.nn.functional.pad(values, (0, 2 * packed[-1] - values.shape[-1]))
    block = padded.float().unflatten(-1, (-1, GROUP_SIZE))
    scale = (block.abs().amax(dim=-1) / 7).to(torch.bfloat16)
    divisor = torch.where(scale > 0, scale, 1).float().unsqueeze(-1)
    code = ((block / divisor).round().clamp_(-7, 7) + 8).to(torch.uint8).flatten(-2)
    return code[..., ::2] | (code[..., 1::2] << 4), scale


def _convert_table(source, target, pieces):
    prefixes = {prefix for prefix, _, _, _ in pieces}
    if len(prefixes) != 1:
        raise ValueError("Expected one Qwen4 n-gram table")
    ngram_prefix = prefixes.pop()
    pieces.sort(key=lambda piece: piece[1])
    if [part for _, part, _, _ in pieces] != list(range(len(pieces))):
        raise ValueError("Missing or duplicate Qwen4 n-gram shards")
    shapes = []
    for _, _, name, file in pieces:
        with safe_open(source / file, framework="pt", device="cpu") as shard:
            shapes.append(shard.get_slice(name).get_shape())
    widths = {width for _, width in shapes}
    if len(widths) != 1:
        raise ValueError("Qwen4 n-gram shards have inconsistent row widths")
    packed, scales = packed_shape((sum(rows for rows, _ in shapes), widths.pop()))
    weight = torch.empty(packed, dtype=torch.uint8, device="cpu")
    scale = torch.empty(scales, dtype=torch.bfloat16, device="cpu")
    offset = 0
    for (_, part, name, file), (rows, _) in zip(pieces, shapes, strict=True):
        with safe_open(source / file, framework="pt", device="cpu") as shard:
            values = shard.get_slice(name)
            for start in range(0, rows, 131_072):
                batch = values[start : start + 131_072].to("cuda")
                codes, step = pack_int4(batch)
                end = offset + batch.shape[0]
                weight[offset:end].copy_(codes)
                scale[offset:end].copy_(step)
                offset = end
        if (part + 1) % 16 == 0 or part + 1 == len(pieces):
            print(f"Packed n-gram shards {part + 1}/{len(pieces)}", flush=True)
    name = "model-ngram-int4.safetensors"
    tensors = {f"{ngram_prefix}.weight": weight, f"{ngram_prefix}.scale": scale}
    save_file(tensors, target / name, metadata={"format": "pt"})
    return dict.fromkeys(tensors, name)


def _convert_shard(source, target, names):
    if not any(EXPERT.fullmatch(name) for name in names):
        with safe_open(source, framework="pt", device="cpu") as shard:
            if len(names) == len(shard.keys()):
                copyfile(source, target)
                return dict.fromkeys(names, target.name)
    tensors = {}
    with safe_open(source, framework="pt", device="cpu") as shard:
        for name in names:
            if EXPERT.fullmatch(name):
                values = shard.get_slice(name)
                weight_shape, scale_shape = packed_shape(values.get_shape())
                weights = torch.empty(weight_shape, dtype=torch.uint8, device="cpu")
                scales = torch.empty(scale_shape, dtype=torch.bfloat16, device="cpu")
                for start in range(0, weight_shape[0], 16):
                    stop = start + 16
                    weight, scale = pack_int4(values[start:stop].to("cuda"))
                    weights[start:stop].copy_(weight)
                    scales[start:stop].copy_(scale)
                tensors[f"{name}.weight"] = weights
                tensors[f"{name}.scale"] = scales
            else:
                tensors[name] = shard.get_tensor(name)
    save_file(tensors, target, metadata={"format": "pt"})
    return dict.fromkeys(tensors, target.name)


def convert(source, target):
    from .vibe import verify_snapshot

    if torch.cuda.device_count() != 1:
        raise ValueError("Select one CUDA GPU for Qwen4 conversion with CUDA_VISIBLE_DEVICES")
    source = verify_snapshot(source)
    target = Path(target).absolute()
    if target.exists():
        raise FileExistsError(target)
    source_index = (source / INDEX).read_bytes()
    index = json.loads(source_index)
    if index.get("metadata", {}).get("qwen4_precision") is not None:
        raise ValueError("Select the original pinned BF16 Qwen4 snapshot for conversion")
    ngram, shards = [], defaultdict(list)
    for name, file in index["weight_map"].items():
        match = NGRAM.fullmatch(name)
        if match:
            prefix, part = match.groups()
            ngram.append((prefix, int(part), name, file))
        else:
            shards[file].append(name)
    with TemporaryDirectory(prefix=".qwen4-int4-", dir=target.parent) as stage:
        snapshot = Path(stage) / "snapshot"
        snapshot.mkdir()
        weight_map = _convert_table(source, snapshot, ngram)
        for number, (file, names) in enumerate(sorted(shards.items()), 1):
            weight_map.update(_convert_shard(source / file, snapshot / file, names))
            print(f"Prepared weight files {number}/{len(shards)}", flush=True)
        for relative in ("config.json", "generation_config.json", "tokenizer-compat/chat_template.jinja",
                         "tokenizer-compat/tokenizer.json", "tokenizer-compat/tokenizer_config.json"):
            path = snapshot / relative
            path.parent.mkdir(exist_ok=True)
            copyfile(source / relative, path)
        metadata = dict(qwen4_precision=PRECISION, base_weights_index_sha256=sha256(source_index).hexdigest())
        (snapshot / INDEX).write_text(json.dumps(dict(metadata=metadata, weight_map=weight_map), sort_keys=True) + "\n")
        snapshot.rename(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    print(convert(options.snapshot, options.out))


if __name__ == "__main__":
    main()
