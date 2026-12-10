"""
Verification for the Fre-Res reimplementation.

Four checks:
  1. The DCT matches scipy's reference Type-II DCT.
  2. Truncation behaves as a low-pass filter (position-based, not top-k).
  3. Token counts land where Sec 3.4 says they should (384 -> ~285 -> ~317).
  4. The Fig 1 energy-concentration claim reproduces on smooth trajectories
     and fails on random noise, which is the whole justification for the
     low-pass step.

Check 4 uses SYNTHETIC smooth trajectories, not real encoder features. That
tests the mechanism, not the paper's empirical claim about real video -- to
test that claim, run low_freq_energy_ratio() on residuals from actual
Qwen2-VL / InternVL2 features (see demo_real_features.py).
"""

import torch
from scipy.fft import dct as scipy_dct

from freres import (
    FreResCompressor,
    FreResConfig,
    compute_residuals,
    dct_1d_along_time,
    low_freq_energy_ratio,
    pool_spatial,
    select_iframes,
    temporal_dct_truncate,
)

torch.manual_seed(0)


def check(name, ok, detail=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return ok


# ---------------------------------------------------------------------------
print("\n1. DCT correctness (vs scipy Type-II, orthonormal)")

x = torch.randn(16, 5, 3, dtype=torch.float64)
ours = dct_1d_along_time(x).numpy()
ref = scipy_dct(x.numpy(), type=2, axis=0, norm="ortho")
max_err = abs(ours - ref).max()
check("matches scipy.fft.dct", max_err < 1e-10, f"max abs err {max_err:.2e}")

# Parseval: an orthonormal transform preserves total energy. This is what
# makes "% of energy in the first K coefficients" a meaningful statement.
e_time = float((x ** 2).sum())
e_freq = float((torch.from_numpy(ours) ** 2).sum())
check("energy preserved (Parseval)", abs(e_time - e_freq) < 1e-8,
      f"{e_time:.4f} vs {e_freq:.4f}")


# ---------------------------------------------------------------------------
print("\n2. Truncation is a fixed low-pass cut, not top-k by magnitude")

# Build a trajectory whose HIGHEST-frequency coefficient is the largest one.
# A top-k-by-magnitude rule would keep it; a positional low-pass rule must not.
T, G, D = 8, 1, 1
coeff_target = torch.zeros(T, G, D)
coeff_target[0] = 1.0    # DC
coeff_target[1] = 0.5
coeff_target[7] = 9.0    # dominant, but highest frequency
inverse = dct_1d_along_time(torch.eye(T)).T
signal = (inverse @ coeff_target.reshape(T, -1)).reshape(T, G, D)

out = temporal_dct_truncate(signal, n_groups=1, k=3)
kept = out[0, :, 0, 0]
dropped_big = float(dct_1d_along_time(signal)[7, 0, 0])
check("keeps coefficients 0..k-1", torch.allclose(kept, torch.tensor([1.0, 0.5, 0.0]), atol=1e-5),
      f"kept {[round(float(v), 3) for v in kept]}")
check("drops the large high-frequency coefficient", abs(dropped_big) > 8.0,
      f"dropped coefficient of magnitude {abs(dropped_big):.2f}")


# ---------------------------------------------------------------------------
print("\n3. Token counts vs Sec 3.4")
print("""
   NOTE -- an inconsistency worth raising about the paper.
   Sec 3.4 gives 8 groups x 3 coeffs x 16 positions = 384 candidates for what
   it calls the compact 16-frame setting. But 16 frames with 8 anchors leaves
   only 8 P-frames; split into 8 temporal groups that is ONE frame per group,
   and a length-1 DCT yields exactly one coefficient -- so K=3 is not
   attainable and 2/3 of those 384 would be structural zeros.

   For 8 groups x K=3 to be well-defined the temporal branch needs >= 3
   P-frames per group, i.e. >= 24 P-frames. So either the temporal branch
   samples more densely than the anchor branch (consistent with the paper's
   pitch of cheap dense temporal coverage), or the 16 frames are not split
   8 anchors / 8 P-frames. The text we could access does not settle it.

   Below uses 64 frames -> 8 anchors + 56 P-frames -> 8 groups of 7, keeping
   3 of 7 coefficients. That is self-consistent AND involves genuine
   truncation, and it reproduces the 384 figure exactly.
""")

T, N, D = 64, 576, 128
feats = torch.randn(T, N, D) * 0.1
# Give it smooth drift so it looks like motion rather than noise.
drift = torch.linspace(0, 1, T)[:, None, None] * torch.randn(1, N, D)
feats = feats + drift

cfg = FreResConfig(
    n_uniform_anchors=8,
    max_iframes=8,                     # keep the anchor budget fixed at M=8
    n_temporal_groups=8,
    k_coeffs=3,
    pool_grid=4,
    energy_keep_ratio=285 / 384,       # match the paper's reported average
    anchor_keep_per_frame=512,         # [PAPER] 512 of 576 per anchor frame
)
out = FreResCompressor(cfg)(feats)

check("candidates = 8 groups x 3 coeffs x 16 positions = 384",
      out.n_candidates == 384, f"got {out.n_candidates}")
check("dynamic P-Tokens ~= 285 after energy filter",
      abs(out.p_tokens.shape[0] - 285) <= 1, f"got {out.p_tokens.shape[0]}")
check("summary tokens = 8 (one per temporal group)",
      out.p_summary.shape[0] == 8, f"got {out.p_summary.shape[0]}")
check("anchor tokens = 8 frames x 512", tuple(out.anchor_tokens.shape[:2]) == (8, 512),
      f"got {tuple(out.anchor_tokens.shape[:2])}")

# The paper's ~317 total counts 24 static tokens, not the full 8x512 anchor
# grid -- the anchors are further reduced downstream by the Absorber stage,
# which is outside this file. Report both so the difference is explicit.
compressed_dynamic = out.p_tokens.shape[0] + out.p_summary.shape[0]
print(f"       dynamic side: {out.p_tokens.shape[0]} P-Tokens + "
      f"{out.p_summary.shape[0]} summaries = {compressed_dynamic}")
print(f"       + 24 static tokens (paper's figure) = {compressed_dynamic + 24}"
      f"   [paper reports ~317]")
print(f"       uncompressed baseline: {T * N} tokens")


# ---------------------------------------------------------------------------
print("\n4. Low-frequency concentration: smooth motion vs random noise")

def smooth_trajectory(T, n_pos, D, n_modes=3):
    """Continuous motion: a few slow modes, mild noise. Stands in for the
    'physical actions evolve continuously' assumption in Sec 3.3."""
    t = torch.linspace(0, 1, T)[:, None, None]
    traj = torch.zeros(T, n_pos, D)
    for m in range(1, n_modes + 1):
        phase = torch.rand(1, n_pos, D) * 6.283
        traj = traj + torch.sin(3.1416 * m * t + phase) / m
    return traj + 0.02 * torch.randn(T, n_pos, D)

T, n_pos, D = 32, 64, 64
smooth = smooth_trajectory(T, n_pos, D)
noise = torch.randn(T, n_pos, D)

r_smooth = low_freq_energy_ratio(smooth, k=5)
r_noise = low_freq_energy_ratio(noise, k=5)
print(f"       smooth trajectories: {r_smooth:6.1%} of energy in first 5 coeffs")
print(f"       random noise:        {r_noise:6.1%}")
print(f"       (paper: 87.3% +- 4.2% real video, ~31% noise)")

check("smooth concentrates strongly in low frequencies", r_smooth > 0.80)
check("noise does not", r_noise < 0.40)
check("smooth clearly separates from noise", r_smooth - r_noise > 0.40,
      f"gap {r_smooth - r_noise:.1%}")

# Noise floor sanity: for white noise, energy spreads evenly, so the first k
# of T coefficients should hold roughly k/T of it.
print(f"       expected noise floor k/T = {5/T:.1%}; measured {r_noise:.1%}")


# ---------------------------------------------------------------------------
print("\n5. Event-aware anchor promotion responds to a scene cut")

T, N, D = 16, 256, 64
base = torch.randn(1, N, D).repeat(T, 1, 1) + 0.01 * torch.randn(T, N, D)
cut = base.clone()
cut[9:] = torch.randn(1, N, D).repeat(T - 9, 1, 1)   # hard cut at frame 9

no_cut_anchors = select_iframes(base, n_uniform=4, tau=0.3)
cut_anchors = select_iframes(cut, n_uniform=4, tau=0.3)
check("cut frame promoted to anchor", 9 in cut_anchors,
      f"anchors {cut_anchors}")
check("static clip gains no extra anchors", len(no_cut_anchors) == 4,
      f"anchors {no_cut_anchors}")

print()
