# Qwen4 Particle Slider

Strength-controlled Particle Sliders for
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Alibaba's
multimodal MoE model. The text picker and `qwen4-vibe` use the same shared
Vibe workflow as [Inkling 2 Mini](https://github.com/HyperGAN/inkling-particle-slider).
Fresh training uses the `anima-2b-v2` formulation. A shared 256×4 particle
bank supplies rank-16 branches with width 96, alpha 8 and zero-initialized
up projections.

All installation and run commands live in [INSTALL.md](INSTALL.md);
this README describes what the project does and where its edges are.

## Where the sliders attach

Qwen4's decoder has 30 Gated DeltaNet layers and 10 indexed-attention layers at indices
3, 7, 11, 15, 19, 23, 27, 31, 35 and 39. Fresh adapters attach to the query, key, value
and output projections of all ten indexed-attention layers. The paired-prompt experiment
also accepts an explicit selection of indexed-attention layers. Older Vibe adapters
reload the four paths they originally used at layer 39. Fresh adapters and strength 0
preserve the base output. See [the binding design](docs/DESIGN.md).

## Training

Vibe judges native teacher replies, freezes the matched continuation positions, and uses
Core 0.16.0 and stock **ParticleGAN 0.16.2**, preset `unified_v17`, to fit the
distribution of continuous final-token hidden states. A shared width-128 paired critic
uses spectral normalization on its three linear layers and scores the generated/neutral
pair against the target/neutral pair under common noise (σ = 0.15). Each sampled
continuation position contributes one native hidden vector. Training writes RAW adapters
and selects strength on held-out replies. KL divergence and hidden-state distances are
evaluation diagnostics.

CPU tests cover native Qwen4 architecture fitting, checkpoint reload and signed merge
using a small synthetic model. A full-checkpoint run and held-out style qualification
are pending. See [installation and hardware](INSTALL.md).

## Merging and deployment

`particle-slider merge` keeps the signed contribution of each source in
one export. `qwen4-vibe --adapter` loads the merged or single adapter beside
the pinned base checkpoint. The routed branches run in the native PyTorch
model when the adapter is active.

[MIT license](LICENSE)
