# Qwen4 Kvothe effect leaderboard

## Matched refit 3debd70e-ed8f-423c-8cb5-7e8d4f18fbab (attempt 1)

The two arms used the same 16 teachers, 48 frozen rows, 448 updates and training seed 1. The prespecified primary comparison was strength one. 8 independent prompts were scored by Jev 1.14 with arm and strength hidden.

| Strength | Incumbent gain | Challenger gain | Paired difference | Comparable prompts | Incumbent broken | Challenger broken | Shared off broken |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | -0.0541 | +0.1294 | +0.1834 | 8/8 | 0 | 0 | 0 |
| 1 | -0.0734 | +0.4539 | +0.5379 | 7/8 | 0 | 1 | 0 |
| 1.25 | -0.0259 | +0.6594 | +0.6853 | 8/8 | 0 | 0 | 0 |

Gain is the on-minus-off effect score among intact responses. The paired difference uses prompts where both on responses and the shared off response are intact. [Prompt-level scores, RAW hashes and denominators](kvothe/3debd70e-ed8f-423c-8cb5-7e8d4f18fbab-attempt-1.json)

