# Qwen4 INT4 on an isolated Modal worker

The [measured profile](modal-boxes.json) covers the Sliders **Qwen4 35B A3B**
text checkpoint at revision `849378c8db0d4537b7c6731738147378729d8920`.
It pairs the INT4 experts and BF16 compute path with Cycle28
(`anima-2b-v2`) for a short list-format exercise. Fresh Joint2 training
keeps its existing defaults. Longer generations, other representations
and multimodal jobs need their own measurements.

## Starting profile

Use **one A100-40GB with 1 physical CPU core and 2.5 GiB of host RAM** for
the recorded job `q4-a40-12`. The largest sampled device reading across setup,
training and attached generation was 34759 MiB. Sampling can miss brief
peaks. The host value is a Modal request and limit for this mounted snapshot.
Mapped file RSS and total checkpoint size can exceed that value.

- The first optimizer update took 122.41 s from submission, or 154.21 s
  from the start of app setup. The latter includes 31.81 s of setup.
- The 24 updates took 273.18 s of training time. Replay took 203.65 s,
  including controls and generation with the saved particle adapter attached.
  The two worker intervals cost an estimated $0.29898 together.
- The **whole app cost $0.36400** before credits. That includes both intervals
  and other work such as loading, teacher preparation and export. Add the
  separate $0.00806 and 256.62 s to stage an already uploaded snapshot
  from scratch. Upload time, persistent storage and later requests are separate.
- On [the selected panel](modal-panel.json), 6 of 6 held-out prompts
  returned exactly three hyphenated lines at 12×, against zero at
  strength zero. The selection rule used only the 8 training prompts.

## What replicated

The smallest A100 worker that completed the exercise used one core and
2.5 GiB. It took 574 s for a 575 s function limit. Leave room for runtime
variation. Panel C produced 6/6 on that A100 and 3/6 on the L40S with
the same prompts, update count and host settings. This failed the
cross-device criterion of five additional matches on **each** GPU.

Panel D independently trained on the same eight prompts, then tested six
unused questions. With two cores and 3.5 GiB on an A100, it reached its
first update in 109.4 s and cost $0.27071. Its 3/6 at 8×
fell short of the per-panel threshold. C and D produced different A100 adapter
hashes. These trials vary in queue time, worker hardware and held prompts.
A success here concerns short list formatting only.

## Replaying the same two exports

A separate A100-40GB worker with two cores and 3.5 GiB loaded the exact
C and D adapters without further training. Each kept its previously
selected strength. The worker generated 18 unloaded baselines and
24 pairs, with exact token agreement between every zero-strength reply
and the corresponding unloaded reply. This replay app cost $0.22068
in total, including model loading and $0.16471 in estimated replay
time. Count the extra app once if reproducing this comparison.

| Saved adapter | Questions | Zero | Active | Threshold |
| --- | --- | ---: | ---: | --- |
| C at 12× | E | 0/6 | 4/6 | Missed |
| D at 8× | E | 0/6 | 2/6 | Missed |
| C at 12× | D | 0/6 | 6/6 | Met |
| D at 8× | C | 0/6 | 3/6 | Missed |

Panel E was held back from all prior trials. C and D were reused to
compare the two exports across earlier question sets. The C export met
the threshold in its original run and on D. Its result on E fell short.
Use the measured box for capacity planning. A future fit or another
prompt set can give different results.

## Complete comparisons

Panel A used four teaching prompts and 16 updates. B kept this recipe
with six fresh questions. C and D used eight prompts, a revised teaching
instruction and 24 updates. Each call loaded the exported adapter into a
fresh mixer, checked zero strength against unloaded tokens on all six
questions and generated up to 28 tokens per answer. Both 2× and a scale
chosen by the highest mean first-token hyphen probability on training
prompts were evaluated. All zero-strength scores were 0/6. The score
requires exactly three lines beginning with a hyphen, space and item.
A leading hyphen alone earns no credit.

| Trial | Panel | GPU | CPU | GiB | Kernels | Submit to first (s) | Setup to first (s) | Chosen | 2× | Chosen score | App USD |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q4-l40-05 | A | L40S | 1 | 4 | built-in | 51.5 | 106.7 | 12× | 0/6 | 0/6 | 0.10985 |
| q4-a40-06 | A | A100-40GB | 2 | 3.5 | built-in | 85.2 | 89.3 | 8× | 0/6 | 4/6 | 0.18725 |
| q4-l40-07 | A | L40S | 1 | 3 | built-in | 58.0 | 61.5 | 4× | 0/6 | 0/6 | 0.13055 |
| q4-a40-08 | A | A100-40GB | 2 | 3.5 | pinned | 228.7 | 481.7 | 8× | 0/6 | 3/6 | 0.29082 |
| q4-l40-09 | A | L40S | 1 | 3 | pinned | 128.0 | 131.7 | 8× | 0/6 | 1/6 | 0.15689 |
| q4-l40-10 | A | L40S | 1 | 2.5 | built-in | 57.0 | 60.6 | 8× | 0/6 | 0/6 | 0.12801 |
| q4-a40-11 | B | A100-40GB | 2 | 3.5 | built-in | 67.4 | 109.7 | 8× | 0/6 | 2/6 | 0.13769 |
| q4-a40-12 | C | A100-40GB | 1 | 2.5 | built-in | 122.4 | 154.2 | 12× | 1/6 | 6/6 | 0.36400 |
| q4-l40-13 | C | L40S | 1 | 2.5 | built-in | 57.1 | 59.2 | 16× | 0/6 | 3/6 | 0.14781 |
| q4-a40-14 | D | A100-40GB | 2 | 3.5 | built-in | 109.4 | 138.7 | 8× | 0/6 | 3/6 | 0.27071 |

The built-in path disabled Hub kernels before imports. The pinned
comparison provided cached, revision-locked kernels in an offline worker.
The built-in path reached the first update sooner on the two matched A
comparisons. All prices cover a complete call before credits on the test
date. Earlier setup failures are excluded from these successful call prices.

[All prompts, responses, strength curves and measurements](modal-comparisons.json)
are checked by `python -m pytest -q tests/test_app_box.py`. The test
recomputes scores and charge estimates without cloud access.
