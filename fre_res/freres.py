"""
Fre-Res: Frequency-Residual Video Token Compression
Reimplementation of the compression pipeline from arXiv:2605.16366

SCOPE OF THIS FILE
------------------
This implements the *parameter-free* part of Fre-Res: everything from raw
vision-encoder features down to the compressed token set. Specifically:

    I/P frame selection  ->  residual computation  ->  spatial pooling
    ->  temporal 1D-DCT  ->  low-pass truncation  ->  energy filtering
    ->  summary tokens

None of the above has learnable weights, so it can be reproduced exactly from
the paper. The Spatial-Guided Absorber (which fuses P-Tokens back into anchor
tokens via cross-attention) DOES have learnable weights that were never
released, so it is deliberately NOT part of this file.

PAPER-SPECIFIED vs INFERRED
---------------------------
Marked inline as [PAPER] or [INFERRED]. Every [INFERRED] item is an
implementation detail the paper does not state explicitly; they are flagged so
they can be revisited rather than silently trusted.
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# DCT
# ---------------------------------------------------------------------------

def dct_matrix(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Orthonormal Type-II DCT matrix of size (n, n).

    [PAPER] Sec 3.3 specifies "Type-II 1D Discrete Cosine Transform".

    Row k is the k-th cosine basis: X[k] = sum_t x[t] * cos(pi/n * (t+0.5) * k)
    Orthonormal scaling makes the transform energy-preserving (Parseval), which
    is what lets us talk about "% of energy captured by the first K
    coefficients" in the frequency domain at all.
    """
    t = torch.arange(n, device=device, dtype=dtype)
    k = torch.arange(n, device=device, dtype=dtype)
    m = torch.cos(math.pi / n * (t[None, :] + 0.5) * k[:, None])
    scale = torch.full((n,), math.sqrt(2.0 / n), device=device, dtype=dtype)
    scale[0] = math.sqrt(1.0 / n)
    return m * scale[:, None]


def dct_1d_along_time(x: torch.Tensor) -> torch.Tensor:
    """Apply Type-II DCT along dim 0 (time).

    x: [T, ...]  ->  [T, ...] of DCT coefficients.

    [INFERRED] The transform is applied independently per channel (and per
    spatial position). The paper does not spell this out, but it is the
    standard reading of "1D-DCT along the temporal axis": each scalar
    trajectory over time gets its own transform.
    """
    T = x.shape[0]
    D = dct_matrix(T, device=x.device, dtype=x.dtype)
    flat = x.reshape(T, -1)
    return (D @ flat).reshape(x.shape)


# ---------------------------------------------------------------------------
# Step 1 — I/P frame selection
# ---------------------------------------------------------------------------

def select_iframes(
    feats: torch.Tensor,
    n_uniform: int = 8,
    tau: float = 0.3,
    max_iframes: Optional[int] = None,
) -> List[int]:
    """Pick anchor (I) frames; every other frame is a P-frame.

    [PAPER] Sec 3.3: "We establish a uniform backbone of evenly-spaced
    I-frames supplemented by event-aware I-frames: a frame t is promoted to an
    I-frame if its cosine distance to the previous frame in latent space
    exceeds a threshold tau=0.3, otherwise it is treated as a P-frame."

    Args:
        feats: [T, N, D] per-frame token features from the vision encoder.
        n_uniform: size of the evenly-spaced backbone (M in the paper; 8 in
            the compact 16-frame setting).
        tau: event-aware promotion threshold.
        max_iframes: optional cap, so a chaotic clip cannot blow the budget by
            promoting nearly every frame. [INFERRED] The paper describes
            anchor density as budget-controlled but does not give this rule;
            when the cap binds we keep the highest-distance promotions.

    Returns:
        Sorted list of I-frame indices. Frame 0 is always an anchor (a P-frame
        needs a preceding anchor to be a residual against).
    """
    T = feats.shape[0]
    if T == 0:
        return []

    # Uniform backbone. linspace over [0, T-1] keeps anchors evenly spread and
    # always includes frame 0.
    n_uniform = max(1, min(n_uniform, T))
    backbone = torch.linspace(0, T - 1, steps=n_uniform).round().long().tolist()
    iframes = set(int(i) for i in backbone)
    iframes.add(0)

    # Event-aware promotion: cosine distance between consecutive frames,
    # measured on the frame-level mean of token features.
    # [INFERRED] The paper says "cosine distance to the previous frame in
    # latent space" without specifying how a frame's many tokens collapse to
    # one vector; mean-pooling is the natural default.
    frame_vec = feats.mean(dim=1)                       # [T, D]
    frame_vec = F.normalize(frame_vec, dim=-1)
    cos_sim = (frame_vec[1:] * frame_vec[:-1]).sum(-1)  # [T-1]
    cos_dist = 1.0 - cos_sim

    promoted = [(float(cos_dist[i - 1]), i) for i in range(1, T)
                if float(cos_dist[i - 1]) > tau and i not in iframes]

    if max_iframes is not None:
        room = max(0, max_iframes - len(iframes))
        promoted.sort(reverse=True)          # keep the biggest jumps first
        promoted = promoted[:room]

    iframes.update(i for _, i in promoted)
    return sorted(iframes)


def nearest_preceding_iframe(t: int, iframes: List[int]) -> int:
    """a(t) in the paper: the nearest I-frame at or before t."""
    prev = iframes[0]
    for i in iframes:
        if i <= t:
            prev = i
        else:
            break
    return prev


# ---------------------------------------------------------------------------
# Step 2 — residuals
# ---------------------------------------------------------------------------

def compute_residuals(
    feats: torch.Tensor,
    iframes: List[int],
) -> Tuple[torch.Tensor, List[int], List[int]]:
    """Residual of every P-frame against its nearest preceding anchor.

    [PAPER] Sec 3.3: "The temporal information of each P-frame is then
    encapsulated in the residual dF_t = F_t - F_a(t), where a(t) denotes the
    nearest preceding I-frame."

    Note each P-frame is differenced against the SAME anchor until the next
    anchor appears -- this is not a frame-to-frame chain.

    Returns:
        residuals: [P, N, D] for the P P-frames.
        p_indices: frame index of each residual.
        anchor_of_p: anchor index used for each residual.
    """
    iset = set(iframes)
    p_indices = [t for t in range(feats.shape[0]) if t not in iset]
    if not p_indices:
        empty = feats.new_zeros((0,) + feats.shape[1:])
        return empty, [], []

    anchor_of_p = [nearest_preceding_iframe(t, iframes) for t in p_indices]
    residuals = feats[p_indices] - feats[anchor_of_p]
    return residuals, p_indices, anchor_of_p


# ---------------------------------------------------------------------------
# Step 3 — spatial pooling
# ---------------------------------------------------------------------------

def pool_spatial(residuals: torch.Tensor, grid: int = 4) -> torch.Tensor:
    """Pool per-frame token grids down to grid x grid.

    [PAPER] Sec 3.4 (compact setting): "pool residuals onto a 4x4 spatial
    grid". This is what keeps the P-Token count small: the temporal DCT then
    runs once per pooled position rather than once per original token.

    [INFERRED] Average pooling. The paper does not name the operator; mean is
    the standard choice and preserves the residual's linearity (the pooled
    residual equals the residual of the pooled features).

    residuals: [P, N, D] with N a perfect square (e.g. 576 = 24x24)
    returns:   [P, grid*grid, D]
    """
    P, N, D = residuals.shape
    side = int(math.isqrt(N))
    if side * side != N:
        raise ValueError(
            f"token count {N} is not a perfect square; pass features whose "
            "per-frame tokens form a square grid, or pool them yourself"
        )
    x = residuals.reshape(P, side, side, D).permute(0, 3, 1, 2)   # [P, D, s, s]
    x = F.adaptive_avg_pool2d(x, (grid, grid))                    # [P, D, g, g]
    return x.permute(0, 2, 3, 1).reshape(P, grid * grid, D)


# ---------------------------------------------------------------------------
# Step 4/5 — temporal grouping, DCT, low-pass truncation
# ---------------------------------------------------------------------------

def group_indices(n_items: int, n_groups: int) -> List[List[int]]:
    """Split P-frames into contiguous temporal groups, as evenly as possible.

    [PAPER] Sec 3.4 uses "8 temporal groups" in the compact setting.
    [INFERRED] Contiguous, near-equal splitting. The paper does not define the
    grouping rule; contiguity is required for a temporal DCT to be meaningful.
    """
    n_groups = max(1, min(n_groups, n_items)) if n_items else 0
    if n_items == 0:
        return []
    base, extra = divmod(n_items, n_groups)
    out, start = [], 0
    for g in range(n_groups):
        size = base + (1 if g < extra else 0)
        out.append(list(range(start, start + size)))
        start += size
    return out


def temporal_dct_truncate(
    pooled: torch.Tensor,
    n_groups: int = 8,
    k: int = 3,
) -> torch.Tensor:
    """Per group, per spatial position: DCT over time, keep first k coeffs.

    [PAPER] Sec 3.3: "We apply the Type-II 1D Discrete Cosine Transform
    (1D-DCT) along the temporal axis and retain the first K low-frequency
    coefficients as P-Tokens, where K is determined by the remaining token
    budget B_freq."

    The truncation is a fixed low-pass cut by POSITION -- always coefficients
    0..k-1 -- not a top-k by magnitude. K is also capped by the group's length
    (a 2-frame group cannot yield 3 coefficients).

    pooled:  [P, G, D]  pooled residuals (G = grid*grid positions)
    returns: [n_groups, k, G, D]  zero-padded where a group was shorter than k
    """
    P, G, D = pooled.shape
    groups = group_indices(P, n_groups)
    out = pooled.new_zeros(len(groups), k, G, D)

    for gi, idx in enumerate(groups):
        seg = pooled[idx]                     # [t, G, D]
        coeffs = dct_1d_along_time(seg)       # [t, G, D]
        keep = min(k, coeffs.shape[0])
        out[gi, :keep] = coeffs[:keep]        # low-pass: positions 0..keep-1
    return out


# ---------------------------------------------------------------------------
# Step 6 — energy filtering
# ---------------------------------------------------------------------------

def energy_filter(
    coeffs: torch.Tensor,
    keep_ratio: Optional[float] = None,
    rel_threshold: float = 1e-3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Drop whole P-Tokens whose energy is negligible.

    [PAPER] Sec 3.4: "...producing up to 8x3x16=384 candidate P-Tokens before
    energy-based filtering. After removing near-zero-energy positions, the
    number of dynamic P-Tokens is reduced to approximately 285 on average."

    This is a SECOND, different filter from the low-pass truncation above:
    truncation drops high-frequency coefficients *within* a position; this
    drops entire positions that barely moved (static background).

    [INFERRED] The paper reports the outcome (384 -> ~285) but not the rule.
    Two options are provided:
      - keep_ratio: keep the top fraction by energy (use ~285/384 = 0.742 to
        match the paper's reported average).
      - rel_threshold: keep tokens whose energy exceeds this fraction of the
        maximum token energy (content-adaptive; count varies per clip).

    coeffs:  [n_groups, k, G, D]
    returns: (kept [M, D], mask [n_groups*k*G] bool)
    """
    n_groups, k, G, D = coeffs.shape
    flat = coeffs.reshape(-1, D)                    # [n_groups*k*G, D]
    energy = flat.pow(2).sum(-1)                    # [n_groups*k*G]

    if keep_ratio is not None:
        n_keep = max(1, int(round(keep_ratio * flat.shape[0])))
        idx = torch.topk(energy, n_keep).indices
        mask = torch.zeros_like(energy, dtype=torch.bool)
        mask[idx] = True
    else:
        peak = energy.max()
        mask = energy > (rel_threshold * peak) if peak > 0 else energy > 0

    return flat[mask], mask


# ---------------------------------------------------------------------------
# Step 7 — summary tokens
# ---------------------------------------------------------------------------

def summary_tokens(coeffs: torch.Tensor) -> torch.Tensor:
    """One global frequency-summary token per temporal group.

    [PAPER] Sec 3.4: P_summary is "the globally pooled low-frequency spectrum
    serving as a global frequency summary token, computed by averaging the
    retained low-frequency DCT coefficients across all P-frames in the GoP".

    Averaged over the k kept coefficients and all G spatial positions, leaving
    one token per group -- so it describes overall motion for that window
    rather than motion at any particular location.

    coeffs:  [n_groups, k, G, D]
    returns: [n_groups, D]
    """
    return coeffs.mean(dim=(1, 2))


# ---------------------------------------------------------------------------
# Anchor branch — static token pruning
# ---------------------------------------------------------------------------

def prune_anchor_tokens(
    anchor_feats: torch.Tensor,
    block: int = 3,
    keep_per_frame: Optional[int] = None,
) -> torch.Tensor:
    """Parameter-free block pruning on anchor frames.

    [PAPER] Fig 2 caption: the Raw Anchor Branch "applies parameter-free 3x3
    block pruning to preserve 512 out of 576 tokens per frame".

    [INFERRED] The paper does not state which token survives each block. We
    keep the token closest to its block mean (the most representative one)
    and, when keep_per_frame is set, restore the highest-variance tokens until
    the count matches -- 576 -> 512 is a mild prune, not a 9x reduction, so a
    naive "one per 3x3 block" would be far too aggressive.

    anchor_feats: [M, N, D]
    returns:      [M, keep, D]
    """
    M, N, D = anchor_feats.shape
    side = int(math.isqrt(N))
    if side * side != N:
        raise ValueError(f"token count {N} is not a perfect square")

    x = anchor_feats.reshape(M, side, side, D)
    pad = (-side) % block
    if pad:
        x = F.pad(x.permute(0, 3, 1, 2), (0, pad, 0, pad)).permute(0, 2, 3, 1)
    ps = x.shape[1]
    nb = ps // block

    blocks = x.reshape(M, nb, block, nb, block, D).permute(0, 1, 3, 2, 4, 5)
    blocks = blocks.reshape(M, nb * nb, block * block, D)

    centre = blocks.mean(dim=2, keepdim=True)
    dist = (blocks - centre).pow(2).sum(-1)              # [M, B, block*block]
    pick = dist.argmin(dim=-1)                          # closest to mean
    kept = torch.gather(
        blocks, 2, pick[..., None, None].expand(-1, -1, 1, D)
    ).squeeze(2)                                        # [M, B, D]

    if keep_per_frame is None or keep_per_frame <= kept.shape[1]:
        return kept if keep_per_frame is None else kept[:, :keep_per_frame]

    # Restore extra tokens by within-block variance until we hit the target.
    flat = anchor_feats                                  # [M, N, D]
    chosen = torch.zeros(M, N, dtype=torch.bool, device=anchor_feats.device)
    var = flat.var(dim=-1)                               # [M, N]
    order = var.argsort(dim=-1, descending=True)
    need = keep_per_frame
    for m in range(M):
        chosen[m, order[m, :need]] = True
    return torch.stack([flat[m][chosen[m]] for m in range(M)], dim=0)


# ---------------------------------------------------------------------------
# Provenance — where did each token come from
# ---------------------------------------------------------------------------

@dataclass
class TokenOrigin:
    """Where one candidate P-Token came from, so it can be checked by eye.

    The compressed tokens are otherwise anonymous vectors. This records enough
    to walk any of them back to a specific region of specific frames, which is
    what makes the energy filter auditable rather than just a percentage.
    """
    flat_index: int          # position in the flattened candidate array
    group: int               # which temporal group
    coeff: int               # which DCT coefficient (0 = lowest frequency)
    grid_row: int            # row in the pooled grid
    grid_col: int            # column in the pooled grid
    frames: List[int]        # original frame indices in this group
    energy: float = 0.0      # energy of this candidate
    kept: bool = False       # survived the energy filter?

    @property
    def frame_span(self) -> str:
        return f"{self.frames[0]}-{self.frames[-1]}" if self.frames else "-"

    def pixel_box(self, image_size: int, grid: int) -> Tuple[int, int, int, int]:
        """(left, top, right, bottom) of this grid cell in an image_size image."""
        cell = image_size / grid
        return (int(self.grid_col * cell), int(self.grid_row * cell),
                int((self.grid_col + 1) * cell), int((self.grid_row + 1) * cell))


def build_provenance(
    coeffs: torch.Tensor,
    p_indices: List[int],
    n_groups: int,
    grid: int,
    mask: Optional[torch.Tensor] = None,
) -> List[TokenOrigin]:
    """Label every candidate P-Token with its frame range and grid cell.

    The flattening in energy_filter is coeffs.reshape(-1, D) on a tensor shaped
    [n_groups, k, G, D], so flat index i decomposes as:
        group = i // (k * G),  coeff = (i // G) % k,  position = i % G
    and position maps to the pooled grid in row-major order.
    """
    n_g, k, G, D = coeffs.shape
    groups = group_indices(len(p_indices), n_groups)
    energies = coeffs.reshape(-1, D).pow(2).sum(-1)

    out = []
    for i in range(n_g * k * G):
        g = i // (k * G)
        c = (i // G) % k
        pos = i % G
        frames = [p_indices[j] for j in groups[g]] if g < len(groups) else []
        out.append(TokenOrigin(
            flat_index=i, group=g, coeff=c,
            grid_row=pos // grid, grid_col=pos % grid,
            frames=frames,
            energy=float(energies[i]),
            kept=bool(mask[i]) if mask is not None else False,
        ))
    return out


def position_summary(origins: List[TokenOrigin], grid: int) -> List[dict]:
    """Aggregate per grid cell: how often it survived, and its mean energy.

    Answers the question the per-token view cannot: is a given region of the
    frame consistently informative across the whole clip, or only occasionally?
    """
    cells = {}
    for o in origins:
        key = (o.grid_row, o.grid_col)
        c = cells.setdefault(key, {"row": o.grid_row, "col": o.grid_col,
                                   "total": 0, "kept": 0, "energy": 0.0})
        c["total"] += 1
        c["kept"] += int(o.kept)
        c["energy"] += o.energy
    for c in cells.values():
        c["keep_rate"] = c["kept"] / c["total"] if c["total"] else 0.0
        c["mean_energy"] = c["energy"] / c["total"] if c["total"] else 0.0
    return sorted(cells.values(), key=lambda c: -c["keep_rate"])


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

@dataclass
class FreResConfig:
    """Compact 16-frame setting from Sec 3.4 unless overridden."""
    n_uniform_anchors: int = 8      # [PAPER] M = 8 anchors
    tau: float = 0.3                # [PAPER] event-aware promotion threshold
    max_iframes: Optional[int] = None
    pool_grid: int = 4              # [PAPER] 4x4 spatial grid
    n_temporal_groups: int = 8      # [PAPER] 8 temporal groups
    k_coeffs: int = 3               # [PAPER] K = 3 low-frequency coefficients
    energy_keep_ratio: Optional[float] = None
    energy_rel_threshold: float = 1e-3
    anchor_block: int = 3           # [PAPER] 3x3 block pruning
    anchor_keep_per_frame: Optional[int] = None


@dataclass
class FreResOutput:
    p_tokens: torch.Tensor          # [M_dyn, D] surviving dynamic P-Tokens
    p_summary: torch.Tensor         # [n_groups, D] global frequency summaries
    anchor_tokens: torch.Tensor     # [M, keep, D] pruned anchor tokens
    iframes: List[int] = field(default_factory=list)
    p_indices: List[int] = field(default_factory=list)
    n_candidates: int = 0           # P-Tokens before energy filtering
    origins: List['TokenOrigin'] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return (self.p_tokens.shape[0]
                + self.p_summary.shape[0]
                + self.anchor_tokens.shape[0] * self.anchor_tokens.shape[1])


class FreResCompressor:
    """End-to-end parameter-free Fre-Res compression.

    Input is whatever your vision encoder produces: [T, N, D].
    Output is the compressed token set, ready to be handed to the (unreleased)
    Spatial-Guided Absorber, or inspected on its own.
    """

    def __init__(self, config: Optional[FreResConfig] = None):
        self.cfg = config or FreResConfig()

    @torch.no_grad()
    def __call__(self, feats: torch.Tensor) -> FreResOutput:
        cfg = self.cfg
        if feats.dim() != 3:
            raise ValueError(f"expected [T, N, D], got {tuple(feats.shape)}")

        iframes = select_iframes(
            feats, cfg.n_uniform_anchors, cfg.tau, cfg.max_iframes
        )
        residuals, p_idx, _ = compute_residuals(feats, iframes)

        anchors = prune_anchor_tokens(
            feats[iframes], cfg.anchor_block, cfg.anchor_keep_per_frame
        )

        if residuals.shape[0] == 0:
            D = feats.shape[-1]
            return FreResOutput(
                p_tokens=feats.new_zeros(0, D),
                p_summary=feats.new_zeros(0, D),
                anchor_tokens=anchors,
                iframes=iframes,
                stats={"note": "no P-frames; every frame became an anchor"},
            )

        pooled = pool_spatial(residuals, cfg.pool_grid)
        coeffs = temporal_dct_truncate(
            pooled, cfg.n_temporal_groups, cfg.k_coeffs
        )
        kept, mask = energy_filter(
            coeffs, cfg.energy_keep_ratio, cfg.energy_rel_threshold
        )

        n_cand = int(mask.numel())
        origins = build_provenance(
            coeffs, p_idx, cfg.n_temporal_groups, cfg.pool_grid, mask
        )
        return FreResOutput(
            p_tokens=kept,
            p_summary=summary_tokens(coeffs),
            anchor_tokens=anchors,
            iframes=iframes,
            p_indices=p_idx,
            n_candidates=n_cand,
            origins=origins,
            stats={
                "n_frames": int(feats.shape[0]),
                "n_anchors": len(iframes),
                "n_pframes": len(p_idx),
                "candidates_before_energy_filter": n_cand,
                "p_tokens_after_filter": int(kept.shape[0]),
                "tokens_uncompressed": int(feats.shape[0] * feats.shape[1]),
            },
        )


# ---------------------------------------------------------------------------
# Analysis helper — the Figure 1 claim
# ---------------------------------------------------------------------------

def low_freq_energy_ratio(trajectories: torch.Tensor, k: int = 5) -> float:
    """Fraction of total DCT energy held by the first k coefficients.

    [PAPER] Sec 3.3 / Fig 1: "the first 5 DCT coefficients capture 87.3% +-
    4.2% of total residual energy on average, versus only ~31% for random
    noise". This is the check that justifies the low-pass truncation, so it is
    worth running on your own features before trusting the compression.

    trajectories: [T, ...] any tensor whose dim 0 is time.
    """
    coeffs = dct_1d_along_time(trajectories)
    energy = coeffs.pow(2)
    total = energy.sum()
    if total <= 0:
        return 0.0
    return float(energy[:k].sum() / total)
