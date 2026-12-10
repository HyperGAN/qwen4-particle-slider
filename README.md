# Qwen4 Particle Slider

Strength-controlled Particle Sliders for
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Alibaba's
multimodal MoE model. The text picker and `qwen4-vibe` use the same shared
Vibe workflow as [Inkling 2 Mini](https://github.com/HyperGAN/inkling-particle-slider).
Fresh training uses the `particle-joint2-r16-v1` formulation, the current
leaderboard winner. A shared 256×4 particle bank and one shared width-384
mixing net supply rank-16 branches with alpha 8 and zero-initialized up
projections. Archived `anima-2b-v2` (cycle28) adapters still load.

All installation and run commands live in [INSTALL.md](INSTALL.md);
this README describes what the project does and where its edges are.

## Where the sliders attach

Fresh adapters attach to 100 native linears across all 40 decoder layers.
Ten indexed-attention blocks expose four separate Q/K/V/O projections each.
Thirty Gated DeltaNet blocks expose a fused Q/K/V projection and an output projection
each. Their separate time, decay and output gates and their recurrent state use the
original model operations. Old adapters reload their recorded placements, including
four sites at layer 39 and the 40-site indexed-attention geometry. See
[the binding design](docs/DESIGN.md).

## Training

Vibe judges native teacher replies, freezes the matched continuation positions, and uses
Core 0.17.0 and stock **ParticleGAN 0.17.0**, preset `unified_v17`, to fit the
distribution of continuous final-token hidden states. The joint2 critic reads each
[candidate, target, neutral] triplet in one width-128 spectrally normalized encoder
and scores `0.5 * (J(c, t, n) - J(t, c, n))`, mean-pooled, so the target itself
scores exactly zero (σ = 0.15). Each sampled
continuation position contributes one native hidden vector. Training writes RAW adapters
and selects strength on held-out replies. KL divergence and hidden-state distances are
evaluation diagnostics.

A two-update Studio-backend smoke test on the pretrained 35B INT4 checkpoint
updated all 100 native projections. Reloaded RAW weights reproduced the trained
response and the unmodified response bit-for-bit at strengths one and zero.
The test used two training prompts. Held-out style quality remains unmeasured.
See the [checkpoint, settings and RAW digest](docs/qwen4-cycle28-35b-int4-proof.json);
that run predates the joint2 port and used the cycle28 profile.

## Merging and deployment

`particle-slider merge` keeps the signed contribution of each source in
one export. `qwen4-vibe --adapter` loads the merged or single adapter beside
the pinned base checkpoint. The routed branches run in the native PyTorch
model when the adapter is active.

[MIT license](LICENSE)

[Qwen4 Kvothe effect leaderboard](docs/leaderboards/kvothe.md)
