# Frame sampling and token compression for surgical video

Video-language models read only a few frames of a long video, or compress its visual tokens. Both shortcuts
assume that **neighbouring frames are redundant**, an assumption developed on everyday video. This repository
tests it on surgical video, where a decisive action, such as a clip applied or tissue cut, can last only a few
frames.

*Research internship project, ARCADE Lab, Johns Hopkins University (supervisor Prof. Lalithkumar Seenivasan,
PI Prof. Mathias Unberath), June to September 2026. Study design, code and experiments by Weitao Wang. A
first-author manuscript is in preparation.*

```mermaid
flowchart LR
    A["Surgical video<br/>Cholec80 action clips"] --> B["Keep a few frames<br/>evenly, random, similarity"]
    A --> C["Compress tokens<br/>Fre-Res, reimplemented"]
    B --> D["Model<br/>SigLIP + classifier, or a VLM"]
    C --> E["Test the low-frequency<br/>assumption"]
    D --> F["Action<br/>dissect, grasp, clip, cut"]
```

## Key findings

* **≤ 0.014 macro-F1:** the sampler barely matters for an order-blind model that averages SigLIP features.
* **0.764 vs 0.680:** at about 3 frames per clip, evenly spaced frames beat random ones for a time-aware transformer (3 seeds, one architecture; needs confirmation).
* **99.1%:** the annotated instrument predicts the action label, so the benchmark largely measures instrument recognition, a possible shortcut.
* **About 70% vs 87.3%:** Fre-Res's low-frequency energy share on three surgical sequences, against the share reported for everyday video.

![Macro-F1 by sampler and frame budget](figures/sampling_results.png)

*Macro-F1 by sampler and frame budget (595 Cholec80 clips, 5-fold cross-validation grouped by video). Dashed
line: the same model reading every frame. Error bars: s.d. over 3 seeds of random sampling.*

## Why it matters

Surgical video is increasingly recorded for training, review and skill assessment, and video-language models are
being built to read it. The moments that decide an outcome, such as a clip placed on the wrong duct or an
instrument touching tissue it should not, can last a fraction of a second, while a model typically sees only a
few hundred of the hundreds of thousands of frames in an operation. Whether frame selection and token compression
keep those moments is therefore a question about safety, not only efficiency.

![How three samplers pick frames from the same clip](figures/samplers_illustration.png)

*Illustration, not data: with the same budget, evenly spaced, random and similarity-based sampling keep different
frames, and a brief event can fall between them. In the Cholec80 study below, this did not give any sampler a
consistent advantage, because the action label is usually predictable from the instrument in view.*

## What I implemented, and what is not here

| Part | Status |
| --- | --- |
| Frame-sampling study: samplers, cached SigLIP features, both classifiers, video-grouped CV, zero-shot VLM runner | Implemented here |
| Fre-Res training-free stages: frame residuals, temporal DCT, low-pass truncation, energy-based token filtering, anchor promotion | Reimplemented from the paper's equations; checked against SciPy |
| Token-to-frame tracing tool | Implemented here |
| Fre-Res Spatial-Guided Absorber (trained module) | Not implemented: no weights were released |
| End-to-end evaluation of Fre-Res inside a video-language model | Not done |
| Cholec80 data | Not included (distributed by its creators under their own terms) |

## 1. Does the way frames are sampled matter?

**Design.** 595 action clips from 30 videos, balanced over the four actions (150 / 150 / 150 /
145). Every frame is embedded once with a frozen SigLIP image encoder. Three samplers keep the same number of
frames per clip at four budgets (stride 3, 5, 10, 30; about 30, 18, 9 and 3 frames per median clip):
**evenly spaced** (every k-th frame), **random** (repeated over seeds), and **cosine** (keep a frame only if it
differs enough from the last kept one, calibrated to keep the same average number).

Two trained readers, an **averaging model** (mean of frame vectors, then logistic regression; blind to order) and
a **time-aware model** (a small transformer over the frames in time order), plus a **zero-shot vision-language
model** (Qwen3-VL) that answers with one action word. Folds are grouped by video (5-fold
`StratifiedGroupKFold`), so clips from one video never sit in both training and test sets. Scores are macro-F1:
on the unbalanced data, always answering "dissect" gives 79% accuracy but only 0.22 macro-F1.

<details>
<summary>Full results tables (macro-F1)</summary>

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

Differences below about 0.02 are within noise for 595 clips.

</details>

**Why the averaging model ignores the sampler.** Across all 6,042 clips, mapping the annotated instrument to its
usual action (hook → dissect, grasper → grasp, clipper → clip, scissors → cut) is right 99.1% of the time. The
task is therefore largely instrument recognition, and an instrument is probably in view in most frames. A window
oracle that keeps frames only inside the annotated action (`--oracle`) does no better than blind sampling.

## 2. Fre-Res reimplementation

Fre-Res compresses video tokens by taking frame residuals against anchor frames, applying a temporal DCT and
keeping the first K coefficients, which assumes that energy concentrates at low temporal frequencies. Its
training-free stages are reimplemented here; see [`fre_res/README.md`](fre_res/README.md) for how each stage maps
to the paper.

```mermaid
flowchart LR
    A["Frame features<br/>from a vision encoder"] --> B["I/P split<br/>uniform anchors +<br/>event-aware promotion"]
    B --> C["Residuals<br/>P-frame minus nearest<br/>preceding anchor"]
    C --> D["Temporal DCT<br/>per pooled<br/>4x4 position"]
    D --> E["Keep first K<br/>coefficients<br/>(low-pass)"]
    E --> F["Energy filter<br/>drop near-zero<br/>P-tokens"]
    F --> G["Compressed tokens<br/>+ frequency<br/>summaries"]
    G -.-> H["Spatial-Guided Absorber<br/>trained module,<br/>not reimplemented"]
    classDef missing stroke-dasharray: 5 5,color:#777,fill:#fafafa
    class H missing
```

In the paper's compact setting, the reimplementation reproduces the token counts exactly: 384 candidates, 285
P-tokens after energy filtering, 317 tokens in total.

* **Correctness.** `verify.py` checks that the DCT matches `scipy.fft.dct` (type II, orthonormal) and preserves
  energy, that truncation is a positional low-pass cut, that the token counts match, and that anchor promotion
  fires on a scene cut.
* **The assumption on surgical video.** On three 64-frame surgical sequences (two from Cholec80, one from
  JIGSAWS), matched on the share of the spectrum kept, the kept coefficients hold about 68% to 75% of residual
  energy, against 87.3% reported for everyday video. The event-aware anchors never fired: the largest cosine
  distance between neighbouring frames was 0.049, against a threshold of 0.3.

## Limitations

* One dataset, four action classes, 595 balanced clips; differences below about 0.02 macro-F1 are within noise.
* For the averaging model the samplers do not differ meaningfully; the time-aware gap at about 3 frames comes
  from 3 seeds and one small architecture.
* Because labels follow the instrument, this benchmark cannot test whether sampling misses brief tool–tissue
  events; that needs a task where timing matters.
* The Fre-Res energy measurements cover three sequences, and the trained part of Fre-Res is not reproduced.

## Next steps

* Test sampling on a task where timing decides the answer, such as detecting the moment a clip is applied in
  untrimmed video, so instrument identity alone cannot solve it.
* Repeat the time-aware comparison with more seeds and more architectures before treating the 3-frame gap as a
  finding.
* Measure Fre-Res's energy concentration on many more clips at matched sequence length, and evaluate it end to
  end inside a video-language model.

## Repository structure

```
frame_sampling/
  sampling_classification.py   samplers, SigLIP feature cache, averaging and time-aware models, grouped CV
  sampling_vlm.py              zero-shot Qwen3-VL runner on the same clips and budgets
  make_example_figure.py       example frames per action
fre_res/
  freres.py                    training-free Fre-Res stages
  verify.py                    correctness checks, no data needed
  run_on_video.py              energy measurement on a frame folder
  trace_tokens.py              maps compressed tokens back to frames and regions
  demo_frames/                 synthetic clip for the demo
figures/                       figure used in this README
```

## Reproduce

<details>
<summary>Data layout, commands and tested environment</summary>

Cholec80 must be obtained from its creators. The study expects action clips and annotations in this layout:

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
cd fre_res && python verify.py && python run_on_video.py --frames demo_frames --encoder patch
```

Frame embeddings are cached on the first run, so each frame is encoded once however many samplers are compared.
`sampling_vlm.py` saves every answer as it goes and resumes if restarted.

**Tested environment.** The checks above (`verify.py`, the synthetic-frame demo, the scripts' `--help`) were last
re-run on 12 December 2026 with Python 3.13, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1, PyTorch 2.15.0
(CPU), matplotlib 3.11.2, Pillow 13.0 and OpenCV 5.0. The SigLIP and Qwen3-VL runs also need Hugging Face
`transformers` and a GPU; the reported experiments were run on the lab's GPU server.

</details>

## References

* Fre-Res: *Frequency-Residual Video Token Compression for Efficient Video MLLMs*, [arXiv:2605.16366](https://arxiv.org/abs/2605.16366).
* Cholec80: A. P. Twinanda et al., *EndoNet: A Deep Architecture for Recognition Tasks on Laparoscopic Videos*, IEEE Transactions on Medical Imaging, 2016, [arXiv:1602.03012](https://arxiv.org/abs/1602.03012).
