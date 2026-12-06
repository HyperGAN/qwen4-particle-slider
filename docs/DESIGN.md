# Design — Qwen4 particle sliders

## The architecture, as verified

Facts read from the published `Qwen/Qwen4-35B-A3B` `config.json`
(`text_config`) on 2026-12-03, and locked in
`src/qwen4_sliders/model-lock.json`:

- 40 decoder layers, hidden size 2048, vocab 248,320, native context
  1,048,576.
- `full_attention_interval = 4`; `layer_types` gives full attention at
  **[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]** and Gated DeltaNet
  (`linear_attention`) at the other 30.
- Indexed attention has 16 query heads with head dimension 256. The gated
  `q_proj` maps 2048→8192, combining 4096 query and 4096 gate channels.
  There are two KV heads. The output projection maps 4096→2048.
- MoE: 256 experts, 8 per token, plus a shared expert.
- Per-layer n-gram embeddings (PLE) attach at the second decoder layer; the MTP module
  is a single full-attention layer of its own. Neither is a slider
  target in this design.

## Binding decisions

Fresh Vibe and paired-prompt runs use the shared cycle28 input-routed
branch. All ten indexed-attention blocks contribute Q, K, V and O projections
to one 256×4 bank. The branch rank is 16, its MLP width is 96 and its alpha
is 8. The gated Q projection keeps its full native output dimension. The
Qwen4 chat tokenizer formats both teacher and student prompts with thinking
disabled. Strength zero skips the adapter, and the fresh up-projections
start at zero.

Vibe identifies pre-transfer RAW artifacts from their original metadata and
loads their four rank-8 projections at layer 39. The standalone experiment
also supports explicit indexed-attention subsets. Its original q/o-only
exports reload at the layer indices, rank and alpha in their JSON sidecar.

## Open question: sliders on the DeltaNet layers

30 of 40 layers are Gated DeltaNet. They have no q_proj/o_proj; their
analogous surfaces are the linear-attention projections (in/q/k/v and
the output/gate projections of the recurrent mixer). Whether a routed
particle projection belongs there — and on which surface — is a real
design question this repo deliberately does **not** answer by
invention:

- The house pattern is defined on attention projections; transplanting
  it onto a recurrent mixer's internals changes what the delta means
  (the DeltaNet state is carried across positions, so a per-position
  increment interacts with the recurrence, not just the local output).
- A behaviour generated mostly in the DeltaNet layers may be
  unreachable from the 10 attention layers alone; that is an empirical
  question a first `last` vs `all` comparison informs.

Until that is decided on evidence, the binding rejects non-attention
layers with an explicit error rather than silently attaching somewhere
approximate.

## Training

ParticleGAN 0.16.2 and Particle Sliders Core 0.16.0 train on the native
continuous-vector response with continuous penalties. The learner
sees the neutral prompt, and the teacher sees the style cue plus the
same prompt and continuation token history. The response is the
2048-wide final-token hidden state at a sampled continuation offset. The
width-128 spectral-normalized critic compares the candidate/neutral pair
with the target/neutral pair under common noise at sigma 0.15. The RAW export contains the
adapter and particle bank. Held-out replies determine publication.

The CPU suite verifies an optimizer update, exact RAW reload, and signed
merged replay on small native Qwen4 layers. The published checkpoint
requires a GPU and host sized for the resident model and training state.

## Deployment route, and its known gap

The native PyTorch model loads a Vibe adapter beside the pinned
checkpoint. The routed projection depends on each token's input, so
serving it through GGUF would require a matching projection runtime.
