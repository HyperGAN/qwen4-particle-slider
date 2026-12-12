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

Fresh Vibe and paired-prompt runs use one shared 256×4 particle bank across
all 40 decoder layers, plus one shared width-384 mixing net. Each joint2
shared-net branch uses rank 16, its own width-16 router and alpha 8. Strength zero bypasses the branch. The fresh up-projections start at
zero. Qwen4's chat tokenizer formats teacher and student prompts with thinking
disabled.

| Decoder block | Blocks | Native paths per block | Branches |
| --- | ---: | --- | ---: |
| Indexed attention | 10 | `self_attn.{q_proj,k_proj,v_proj,o_proj}` | 40 |
| Gated DeltaNet | 30 | `linear_attn.{in_proj_qkv,out_proj}` | 60 |

In a recurrent block the routed branch edits the output of the fused Q/K/V
linear using its native input. The original causal depthwise convolution
processes that output and splits its channels as Q, K and V. The host applies
the original time/decay and norm gates and the DeltaNet update before
`out_proj`. This placement leaves `in_proj_a`, `in_proj_b`, `in_proj_z`,
the convolution and the recurrent cache under the frozen host's ownership.
The indexed query projection retains Qwen4's usual joint query/gate width.

Vibe recreates historical rank-8 final-block adapters and rank-16 adapters
trained on the ten indexed blocks using the target list in their RAW or merged
archive. The standalone experiment accepts subsets of decoder layers and
reloads each sidecar's layer indices, rank and alpha.

## Training

ParticleGAN 0.18.0 and Particle Sliders Core 0.18.0 train on the native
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
