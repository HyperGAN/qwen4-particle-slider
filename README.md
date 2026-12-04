# Qwen4 Particle Slider

Strength-controlled Particle Sliders for
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Alibaba's
multimodal MoE model (about 35B main parameters plus 20.5B of per-layer
n-gram embeddings and a 2B MTP module, about 3.8B active per token).
The binding follows the house pattern set by
[inkling-particle-slider](https://github.com/HyperGAN/inkling-particle-slider):
particle-routed projections on attention `q_proj` and `o_proj`, one
shared 128×4 particle bank, rank 8 / alpha 8 per projection, trained
with ParticleGAN — never with regression losses.

All installation and run commands live in [INSTALL.md](INSTALL.md);
this README describes what the project does and where its edges are.

## Where the sliders attach

Qwen4's text tower is not a uniform attention stack. Of its 40 layers,
30 are Gated DeltaNet (linear attention) and only 10 are full sparse
attention, at layers 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 — read from
the published model's `layer_types`. The DeltaNet layers have no
`q_proj`/`o_proj` to bind. The slider therefore attaches to the
full-attention layers only, and which of them is a configuration choice:

- **last** (default): layer 39 only — the template's last-layer binding.
- **all**: all 10 attention layers, one projection pair each, over the
  same shared bank — the distributed placement the house prefers when a
  behaviour is generated across layers rather than at one point.
- an explicit list of attention-layer indices.

Two invariants hold at every setting, and the test suite checks both:
a fresh slider is exactly the base model (every up-projection starts at
zero), and strength 0 is bit-exact against the base model (the
projection is skipped, not merely scaled down). The full reasoning,
including what is deliberately not bound, is in
[docs/DESIGN.md](docs/DESIGN.md).

## Training

Sliders here are trained with **ParticleGAN** through Particle Sliders
Core 0.15.3 / ParticleGAN 0.12.0: a conditional GAN with the stock EMPF
recipe and explicit continuous penalties, matching the distribution of
final-token hidden states (continuous vectors, width 2048) between
target-behaviour and slider-generated samples. MSE, KL and cosine are
evaluation diagnostics only — they never appear in a training objective
in this project.

**No Qwen4 slider has been trained yet.** This repo ships the binding,
the training wiring, the merge/export path and CPU-verified machinery.
A real fit needs the model's roughly 110 GB of safetensors on a host
that can hold them alongside training state — a 192 GB-class machine;
a 121 GB host is too tight — and a Transformers build with `qwen4_moe`
support, which landed on 2026-12-03. Anything claiming a trained Qwen4
slider result did not come from this repo at v0.1.0.

## Merging and deployment

Trained sliders for the same binding geometry merge into one export,
each source keeping its signed scale, and the export's strength control
scales the whole blend. A routed projection is input-dependent, so a
slider ships as a sidecar attached to the base checkpoint rather than
folded into its weights. The base model itself follows the documented
serving route — merged HF weights to GGUF through the llama.cpp master
converter (architecture `qwen4exp`) to the Framework seat — and
[docs/DESIGN.md](docs/DESIGN.md) records what a slider-aware GGUF would
still need.

[MIT license](LICENSE)
