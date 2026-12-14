# Install and run

All installation and run commands for this project live here. The
README describes what the project does; this file is the one to follow
when actually running it.

## CPU check

Use Python 3.12. The tests run a small native Qwen4 model, train with
ParticleGAN, reload RAW weights, and replay a signed merge.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --torch-backend cpu -e . pytest
python -m pytest -q
qwen4-sliders inspect
qwen4-sliders bind-check
```

## Native checkpoint and first run

Install in a separate CUDA-enabled Python 3.12 environment and select one
GPU. On an offline host, set `USE_HUB_KERNELS=NO` to use the local PyTorch
implementation of optional Transformers operations. The packed Qwen4 kernels
still run on CUDA.

The pinned BF16 checkpoint uses about 106 GiB of disk space. To run
it directly, use a GPU with at least 125 GiB free, such as an H200 or B200,
and a host with roughly 192 GB of RAM.

```bash
uv pip install --torch-backend auto .
export CUDA_VISIBLE_DEVICES=0
snapshot=$(hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920)
```

For a single 48 GB NVIDIA GPU, make the INT4 snapshot once. The converter
packs the routed experts and n-gram embedding in 64-weight groups on CUDA.
It writes about 34 GiB alongside the original checkpoint. The worker uses
the entire model on the selected GPU and computes in BF16. Adapters bind
to the snapshot used for training, including its precision.

```bash
packed="${snapshot}-int4"
python -m qwen4_sliders.quantize --snapshot "$snapshot" --out "$packed"
snapshot="$packed"
```

```bash
qwen4-vibe --snapshot "$snapshot" --prompt "Name three colors."
```

The training commands use the same flags as Inkling. Set `NANOGPT_API_KEY`
for the prompt writer and judge. Set `QWEN4_PROMPT_MODEL` to override the
default prompt writer. The selectable generator and critic rates, seed,
update count, and schedule horizon default to Inkling's recipe.
After GPU admission, Qwen4 keeps its model loaded while drafting additional
teaching prompts for that job.

```bash
qwen4-vibe --snapshot "$snapshot" --vibe "short rhyming couplets" --out ./runs/couplets
qwen4-vibe --snapshot "$snapshot" --prompt "Welcome a neighbor to the garden." \
  --adapter ./runs/couplets/slider.safetensors --strength 0
qwen4-vibe --snapshot "$snapshot" --prompt "Welcome a neighbor to the garden." \
  --adapter ./runs/couplets/slider.safetensors
```

`particle-text-vibe --model qwen-4-35b-a3b` uses the same workflow. Use
`--teacher-source` to continue a recorded teacher search, `--frozen-source`
to fit against verified teachers, and `--resume-fit` or `--fit-source`
to complete qualification and publication after a saved fit.

## Breaking-edge search (serving, Framework)

`qwen4-sliders alpha-search` bisects the slider strength where served
output breaks, driving the patched llama-server (the build carrying
`--particle-slider`) on a side port — never the production seat. Per
candidate strength it runs the two house probes (512-token greedy raw
completion; sampled sheep-riddle thinking probe, both seed 42) and lets
the core's `particle_sliders.alpha_breaking` judge the outputs and own
the bisect. The bracket is validated before halving: the `--lo` strength
must pass and the `--hi` strength must break.

```bash
qwen4-sliders alpha-search \
  --binary /path/to/patched/llama-server \
  --model /path/to/Qwen4-35B-A3B-UD-Q4_K_M.gguf \
  --slider /path/to/slider.gguf \
  --port 8311 --lo 0.5 --hi 1.0 --tolerance 0.0625 \
  --out-dir ./alpha-search-run --record ./alpha-search-record.json
```

Measured reference (kvothe on stock Qwen4): the edge brackets to
(0.6875, 0.75); 0.6875 is the highest passing strength.

## Merge trained Vibe sliders

```bash
particle-slider merge --model qwen-4-35b-a3b \
  --slider ./runs/first/slider.safetensors 1 \
  --slider ./runs/second/slider.safetensors -0.5 \
  --out ./runs/merged.safetensors
qwen4-vibe --snapshot "$snapshot" --prompt "Name three colors." \
  --adapter ./runs/merged.safetensors --strength 1
```

Merged Vibe adapters preserve the two routed branches and their signed
scales. The export binds to the same native checkpoint and targets.

## Paired-prompt Python experiment

`qwen4_sliders.training.build_game` accepts a loaded Qwen4 model, tokenizer,
and exact options for a frozen JSON cohort of `{"neutral": ..., "positive": ...}`
pairs. It supports the `last`, `all`, and explicit decoder-layer
choices. The paired experiment exports a `safetensors` file with a JSON
binding sidecar through `qwen4_sliders.merge.export_slider`.
`qwen4_sliders.merge.bind_export(tower, path)` restores the recorded
geometry for both new and pre-transfer exports. A standalone `build_game(..., checkpoint=full)`
restores the new game's FULL packet, including optimizer and RNG state.
Pre-transfer FULL packets retain their original pinned source environment.
