# Frame sampling and token compression for surgical video

Video-language models cannot read every frame of a long video, so they keep a few frames or compress the
visual tokens. Both shortcuts assume that **neighbouring frames are redundant**, an assumption developed
on everyday video. This repository tests it on surgical video, where a decisive action (a clip applied,
tissue cut) can last only a few frames.

* [`frame_sampling/`](frame_sampling): a controlled comparison of frame samplers for surgical action
  classification (dissect, grasp, clip, cut) on Cholec80.
* [`fre_res/`](fre_res): a reimplementation of Fre-Res, a frequency-domain video-token compression method,
  written from the paper's equations (no official code was released), with correctness checks against SciPy.

## 1. Does the way frames are sampled matter?

**Design.** 595 action clips from all 30 videos, balanced over the four actions (150 / 150 / 150 / 145).
Every frame is embedded once with a frozen SigLIP image encoder (cached). Three samplers keep the same number
of frames per clip at four budgets (stride k = 3, 5, 10, 30, about 30, 18, 9 and 3 frames per median clip):

* **evenly spaced**: every k-th frame;
* **random**: the same number of frames, chosen at random (repeated over several seeds);
* **cosine**: keep a frame only if it differs enough from the last kept one, with the threshold calibrated so
  that it keeps the same average number of frames.

Two trained classifiers read the kept frames: an **averaging model** (mean of the frame vectors, then
logistic regression; blind to frame order) and a **time-aware model** (a small transformer over the frame
vectors in time order). A third, untrained reader is a **zero-shot vision-language model** (Qwen3-VL) that
receives the kept frames in time order and answers with one action word (`sampling_vlm.py`). Folds are **grouped by video** (5-fold `StratifiedGroupKFold`), so clips from one video never
appear in both training and test sets; they look alike, and mixing them would inflate every score. The
script also prints the per-fold class counts and checks that no video is in both sets. Scores are macro-F1:
on the unbalanced data, always answering "dissect" gives 79% accuracy but only 0.22 macro-F1.

**Results (macro-F1).** Differences below about 0.02 are within noise for 595 clips.

Averaging model (reading all frames: 0.739)

| Sampler | k = 3 (~30 frames) | k = 5 (~18) | k = 10 (~9) | k = 30 (~3) |
|---|---|---|---|---|
| Evenly spaced | 0.742 | 0.746 | 0.735 | 0.720 |
| Random | 0.740 | 0.736 | 0.732 | 0.711 |
| Cosine | 0.734 | 0.748 | 0.729 | 0.725 |

Time-aware model (reading all frames: 0.797; random is the mean ± s.d. of 3 seeds)

| Sampler | k = 3 (~30 frames) | k = 5 (~18) | k = 10 (~9) | k = 30 (~3) |
|---|---|---|---|---|
| Evenly spaced | 0.777 | 0.774 | 0.756 | 0.764 |
| Random | 0.776 ± 0.014 | 0.744 ± 0.025 | 0.735 ± 0.016 | 0.680 ± 0.030 |
| Cosine | 0.762 | 0.781 | 0.756 | 0.691 |

**Reading.** The answer depends on the model. The averaging model barely notices the sampler: all three
stay within 0.014 at every budget, and keeping about 3 frames costs at most 0.028 against reading every frame.
The time-aware model separates the samplers as the budget shrinks: at about 3 frames, evenly spaced frames
reach 0.764 and random frames 0.680. That gap rests on three random seeds and needs confirmation.

**What the benchmark measures.** Across all 6,042 clips, mapping the annotated instrument to its usual action
(hook → dissect, grasper → grasp, clipper → clip, scissors → cut) is right 99.1% of the time, so the task is
largely instrument recognition, and an instrument is probably in view in most frames. That is a likely reason
the averaging model ignores the sampler, and a reason not to carry the result over to tasks that hinge on brief
events. `--oracle` adds a window oracle that keeps frames only inside the annotated action; it does no better
than blind sampling.

## 2. Fre-Res reimplementation

Fre-Res compresses video tokens by taking frame residuals against anchor frames, applying a temporal DCT and
keeping the first K coefficients, which assumes that energy concentrates at low temporal frequencies. The
parameter-free part of the method is implemented here; the trained Spatial-Guided Absorber is not, because
no weights were released. See [`fre_res/README.md`](fre_res/README.md) for what each stage maps to in the paper.

```bash
cd fre_res
python verify.py                                    # no data or model download needed
python run_on_video.py --frames demo_frames --encoder patch   # synthetic clip, no model download
```

`verify.py` checks that the DCT matches `scipy.fft.dct` (type II, orthonormal) and preserves energy, that the
truncation is a positional low-pass cut, that token counts reproduce the paper's figures (384 candidates,
285 P-tokens, 317 total), that smooth motion and noise separate as expected, and that anchor promotion fires
on a scene cut. `trace_tokens.py` maps each compressed token back to its source frames and image region.

On three 64-frame surgical sequences (two from Cholec80, one from JIGSAWS), the first five DCT coefficients
held about 35% of the residual energy, against 87.3% reported for everyday video. The two numbers are not
directly comparable, because our residual trajectories are longer (56 frames). Matched on the share of the
spectrum kept, our sequences hold about 68% to 75%: below the report, but much closer. The event-aware anchors
never fired: the largest cosine distance between neighbouring frames was 0.049, against a threshold of 0.3.
These are measurements on three sequences, not an evaluation on a task. The like-for-like test is
`run_on_video.py --encoder hf --num-frames 24` (16 residual frames) on many more clips.

## Running the frame-sampling study

Cholec80 is distributed by its creators under their own terms of use and is **not included**. The script
expects action clips and annotations in this layout:

```
data/cholec80_clips/
  cholec80_01/
    <clip>.mp4
    annotation/<clip>.json      # {"action": "dissect" | "grasp" | "clip" | "cut", ...}
  cholec80_02/
  ...
```

```bash
pip install -r requirements.txt
python frame_sampling/sampling_classification.py --dry-run                  # list clips, folds and budgets
python frame_sampling/sampling_classification.py --per-class 150             # averaging model
python frame_sampling/sampling_classification.py --per-class 150 --temporal  # add the time-aware model
python frame_sampling/sampling_vlm.py --per-class 50 --model Qwen/Qwen3-VL-2B-Instruct   # zero-shot VLM
python frame_sampling/make_example_figure.py --n 5 --out fig_clips.pdf      # example frames per action
```

Frame embeddings are cached on the first run and reused, so each frame is encoded once however many
samplers are compared. `sampling_vlm.py` saves every answer as it goes and resumes if restarted.

## Acknowledgements

Work done as a research intern at the ARCADE Lab, Johns Hopkins University (supervisor Prof. Lalith Kumar
Seenivasan, PI Prof. Mathias Unberath). Fre-Res: *Frequency-Residual Video Token Compression for Efficient
Video MLLMs*, arXiv:2605.16366.
