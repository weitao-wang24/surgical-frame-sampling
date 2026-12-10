# Fre-Res reimplementation — compression pipeline

Reimplementation of the token-compression pipeline from **Fre-Res:
Frequency-Residual Video Token Compression for Efficient Video MLLMs**
(arXiv:2605.16366). No official code was released, so this is written from the
paper text.

## What is and isn't here

**Implemented** — the whole parameter-free path, which is most of the method:

| Stage | Paper |
|---|---|
| I/P frame selection (uniform backbone + event-aware promotion at τ=0.3) | Sec 3.3 |
| Residual against nearest preceding anchor, `ΔF_t = F_t − F_a(t)` | Sec 3.3 |
| Spatial pooling to a 4×4 grid | Sec 3.4 |
| Type-II 1D-DCT along the temporal axis | Sec 3.3 |
| Low-pass truncation to the first K coefficients | Sec 3.3 |
| Energy-based filtering of near-zero P-Tokens | Sec 3.4 |
| Global frequency-summary tokens | Sec 3.4 |
| 3×3 block pruning on anchor frames | Fig 2 |

**Not implemented — and can't be:** the **Spatial-Guided Absorber**. It's a
cross-attention module with learnable weights, and no checkpoint was released.
Everything above is deterministic math and reproduces exactly; the Absorber
would have to be randomly initialised, which would run but mean nothing. So the
pipeline stops at the compressed token set.

Practically: this reproduces *how the tokens are built*, not *the paper's
accuracy numbers*. Those need the trained Absorber.

## Running it

```bash
python verify.py                              # correctness checks, no data needed
python run_on_video.py --frames /path/to/frames_dir
python run_on_video.py --video clip.mp4 --num-frames 64
```

`run_on_video.py` loads only a vision encoder, not a full VLM — so it's light
and needs no Absorber weights. Set `HF_HOME` to a roomy folder
first if the model cache does not fit in your home directory.

## What verify.py checks

1. DCT matches `scipy.fft.dct` type-II orthonormal to ~1e-15, and preserves
   energy (Parseval) — which is what makes "% of energy in the first K
   coefficients" meaningful at all.
2. Truncation is a **positional** low-pass cut, not top-k by magnitude: a
   deliberately planted large high-frequency coefficient gets dropped.
3. Token counts reproduce Sec 3.4 exactly: 384 candidates → 285 P-Tokens
   → 285 + 8 summaries + 24 static = **317**, matching the paper.
4. Low-frequency concentration separates smooth motion from noise, with the
   noise control landing on its theoretical floor of k/T.
5. Event-aware promotion fires on a scene cut and stays quiet on a static clip.

## What a real run produces

Example on a 64-frame clip (patch encoder, no download needed):

```
--- low-frequency energy concentration (Fig 1 claim) ---
  this video:     39.3% of residual energy in first 5 coeffs
  random noise:    9.0%  (control, same shape)
  paper:          87.3% +- 4.2% real video, ~31% noise

--- anchor threshold calibration ---
  frame-to-frame cosine distance: mean 0.0035, max 0.2226 (frame 40)
  frames exceeding tau=0.3: 0
  -> a cut IS present at frame 40 (63x the mean) but sits under tau

--- compression ---
  candidates_before_energy_filter: 384
  p_tokens_after_filter: 285
  reduction: 36864 -> 805  (97.8% fewer tokens)
```

Two things that came out of running it:

**τ=0.3 is encoder-dependent.** On the patch encoder a deliberate scene cut
spikes to 63× the mean frame-to-frame distance — clearly detected — but only
reaches 0.2226, so τ=0.3 never fires and event-aware anchors become dead
weight. Raw pixel patches are all non-negative, so cosine distances compress
toward zero; the paper's 0.3 is calibrated for a *trained* latent space where
features are zero-centred and spread out. `run_on_video.py` now prints this
diagnostic so you can see whether τ is sane for whatever encoder you use
before trusting the anchor selection.

**The energy measurement responds the right way.** Same generator, cut and
position-reset removed: 39.3% → **52.1%**. Discontinuity costs ~13 points,
which is the direction the paper's temporal-smoothness assumption predicts.
Both sit below 87.3% because raw pixels aren't a trained latent space — the
absolute number only means something with `--encoder hf`.

## Two things worth raising

**1. The paper's arithmetic doesn't close in the "compact 16-frame setting".**
Sec 3.4 gives 8 groups × 3 coeffs × 16 positions = 384. But 16 frames minus 8
anchors leaves 8 P-frames; split into 8 temporal groups that's *one frame per
group*, and a length-1 DCT yields exactly one coefficient — so K=3 isn't
attainable and two thirds of those 384 would be structural zeros.

For 8 groups × K=3 to be well-defined you need ≥3 P-frames per group, so ≥24
P-frames. Either the temporal branch samples more densely than the anchor
branch (consistent with the paper's own pitch of cheap dense temporal
coverage), or the 16 frames aren't split 8/8. The text doesn't settle it.
`verify.py` uses 64 frames → 8 anchors + 56 P-frames → 8 groups of 7, keeping 3
of 7: self-consistent, involves real truncation, and reproduces 384 → 317
exactly.

**2. The 87.3% claim is the one to test on our own data.** `verify.py` uses
synthetic smooth trajectories, which are smooth by construction — so their
energy concentrating proves the code works, not that the assumption holds.
`run_on_video.py` runs the same measurement on real encoder features and prints
the comparison. If surgical video lands well below ~87%, that's a genuine
finding rather than a bug: fast instrument motion and scope cuts are exactly
the failure mode the paper flags in its own limitations.

## Inferred details

Marked `[INFERRED]` in the source. The paper doesn't specify these, so they're
flagged rather than silently trusted:

- DCT applied per-channel independently (standard reading of "1D-DCT along the
  temporal axis")
- Mean-pooling for both spatial pooling and the frame vector used in cosine
  distance
- Contiguous, near-equal temporal grouping
- The energy-filter rule — the paper reports the outcome (384 → ~285) but not
  the threshold, so both a `keep_ratio` and a relative-threshold mode are
  provided
- Which token survives each 3×3 anchor block (closest to block mean)

## Files

- `freres.py` — the pipeline
- `verify.py` — correctness checks, runs standalone
- `run_on_video.py` — real video + real vision encoder
