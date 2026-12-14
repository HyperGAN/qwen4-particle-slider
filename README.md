# Qwen4 Particle Slider

[Measured Modal capacity and held-out reply checks](docs/modal-training.md) cover the Sliders INT4 checkpoint, including the saved adapter and matched generation.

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
Core 0.18.0 and stock **ParticleGAN 0.18.0**, preset `unified_v20`, to fit the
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

### Local INT4 training and replay

A separate test exercised the Studio cycle28 profile on the pinned
`int4-experts-ple-g64-bf16-v1` checkpoint. Four prompt pairs supplied one
final hidden state per condition. Each job wrote a RAW, reloaded it,
selected a multiplier using only the training prompts and decoded six
unseen questions with a 28-token cap. We also generated without the
slider, at zero strength and at a fixed 2×. Every zero-strength token
sequence matched its unloaded control.

| Updates | CPU quota | Host cgroup limit | First update | Preparation | Fit and save | Replay | Total | Strict lists at selected strength |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 2 | 12 GiB | 83.32 s | 69.64 s | 146.32 s | 162.56 s | 378.52 s | 3/6 at 8× |
| 16 | 1 | 4 GiB | 72.57 s | 57.96 s | 127.83 s | 126.14 s | 311.93 s | 5/6 at 8× |
| 32 | 1 | 4 GiB | 100.04 s | 83.19 s | 282.84 s | 129.29 s | 495.32 s | 2/6 at 2× |

First update is measured from local launch and overlaps preparation and
fit. Replay includes the load, training-prompt calibration and decoding
with the slider attached. Total includes the unloaded comparison. A
strict answer has exactly three nonempty lines each starting with a
hyphen and space. Zero passed 0/6 in each run. The two 16-update fits
used the same questions and produced different answers. Treat the spread
as uncertainty. The benchmark does not isolate the effect of host size.

An RTX A6000 ran all three jobs. The smaller host used no swap and a
35 GiB PyTorch cap. Training and replay both reserved up to 34,210 MiB
and sampled process VRAM reached 34,536 MiB. File-backed pages filled
the cgroup allowance without an OOM. Keep the GPU and host admission
checks. These measurements cover short INT4 text jobs only. Full BF16,
longer replies, joint2 and Modal hardware require their own trials.

[Measurements, prompts and per-mode token hashes](docs/local-text-boxes.json)

## Merging and deployment

`particle-slider merge` keeps the signed contribution of each source in
one export. `qwen4-vibe --adapter` loads the merged or single adapter beside
the pinned base checkpoint. The routed branches run in the native PyTorch
model when the adapter is active.

[MIT license](LICENSE)

[Qwen4 Kvothe effect leaderboard](docs/leaderboards/kvothe.md)
