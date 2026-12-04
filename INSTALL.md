# Install and run

All installation and run commands for this project live here. The
README describes what the project does; this file is the one to follow
when actually running it.

## Machinery check (no checkpoint, no GPU)

The binding, layer plan and invariants are CPU-verifiable against a
Qwen4-shaped toy tower. Use Python 3.12.

```bash
python -m pip install -e .
python -m pytest tests/ -q
qwen4-sliders inspect
qwen4-sliders bind-check
```

`bind-check` attaches the default slider to the toy tower and verifies
that a fresh slider is the identity and strength 0 is bit-exact.
The full test suite additionally covers the `all` binding (20
projections over one shared bank), explicit layer choices, DeltaNet
layer rejection, export/merge round-trips and training-option
validation.

## Production environment (training)

Training binds the pinned production stack — ParticleGAN 0.12.0 and
Particle Sliders Core 0.15.3 — in a CUDA environment:

```bash
python -m pip install .
```

The checkpoint is about 110 GB of safetensors and must be resident
alongside training state; use a host with roughly 192 GB of memory.
A 121 GB host is too tight.

```bash
hf download Qwen/Qwen4-35B-A3B --local-dir ./model
```

No training run has been performed yet; the training entry point is
`qwen4_sliders.training.build_game`, driven by an exact options dict
(model, device, frozen prompt cohort with its SHA-256, step budget,
seed, batch, the three EMPF rates, and the layer choice) as validated
by `qwen4_sliders.training.validate_options`. The prompt cohort is a
JSON list of `{"neutral": ..., "positive": ...}` pairs; the response
being matched is the final-token last hidden state.

## Merge trained sliders

Exports from the same binding geometry blend with signed scales:

```python
from qwen4_sliders.merge import merge_exports
merge_exports([("first.safetensors", 1.0), ("second.safetensors", -0.5)],
              "merged.safetensors")
```

Each export is a safetensors file plus a `.json` sidecar carrying its
binding metadata; merging refuses exports whose geometry differs.
