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
- Full attention: 16 query heads × head_dim 256 (q_proj 2048→4096),
  2 KV heads, o_proj 4096→2048.
- MoE: 256 experts, 8 per token, plus a shared expert.
- Per-layer n-gram embeddings (PLE) attach at layer 2; the MTP module
  is a single full-attention layer of its own. Neither is a slider
  target in this design.

## Binding decisions

1. **Attention q/o only, on full-attention layers.** This is the house
   binding (inkling-particle-slider binds the last layer's attention
   q_proj + o_proj) generalised to Qwen4's sparse attention layout.
2. **Layer set is configuration, defaulting to `last`.** The template's
   shipped binding is last-layer; the deloop handoff argues the gain
   is generated across layers and a single point only patches the
   exit. Qwen4 has exactly 10 candidate layers, so `all` (10 layers,
   20 projections, one shared bank) is cheap to express and is the
   configuration a first serious fit should compare against `last`.
3. **One shared 128×4 bank, rank 8 / alpha 8 per projection** —
   identical geometry to the family standard, so checkpoints and
   merge semantics carry over.
4. **Zero start and bit-exact strength-0**, enforced by construction
   (zero-initialised up-projections; strength 0 skips the projection
   entirely) and pinned by tests.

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

ParticleGAN only (Core 0.15.3 / ParticleGAN 0.12.0, EMPF preset,
continuous-vector response domain, explicit continuous penalties).
The response is the final-token last hidden state, width 2048. The
critic is training-only machinery and never ships. Evaluation may
measure KL / MSE / cosine against held-out states — as diagnostics,
never as objectives.

The training wiring (`qwen4_sliders.training`) is written against the
core API exactly as the inkling template's backend uses it. It is not
executed by this repo's tests: the core is not installed in the
machinery-check environment, and a real run needs the ~110 GB
checkpoint on a 192 GB-class host. That gap is stated, not hidden.

## Deployment route, and its known gap

Intended route for a trained slider:

    slider export + HF checkpoint
      -> core inference backend serves the pair
      -> base weights merge/convert for the seat:
         HF -> GGUF via the llama.cpp master converter (qwen4exp)
         -> Framework :8300

The gap: a routed particle projection is input-dependent, so it has
no exact static fold into GGUF weights, and llama.cpp has no
projection runtime. Serving a Qwen4 slider *on the seat* therefore
needs one of: a llama.cpp-side runtime for the projection, a
core-served inference path in front of the seat, or an approximation
(distilling the routed delta into static weights) that would have to
be measured before it could be claimed. None of these is shipped in
v0.1.0; the base-model half of the route (GGUF conversion of
Qwen4-35B-A3B itself) is already proven — it is what the seat runs.
