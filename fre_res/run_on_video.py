"""
Run the Fre-Res compression pipeline on real video frames.

This is the part that actually tests the paper's central empirical claim.
verify.py shows the mechanism is implemented correctly, but it uses synthetic
smooth trajectories -- which are smooth by construction, so of course their
energy concentrates. The claim worth checking is the one about REAL video:

    "the first 5 DCT coefficients capture 87.3% +- 4.2% of total residual
     energy ... versus only ~31% for random noise"   [Sec 3.3 / Fig 1]

If real surgical video lands near 87%, the low-pass truncation is justified on
this data. If it lands much lower, that is a finding: it would mean the
temporal-smoothness assumption holds less well here than on the benchmarks the
paper used, which is exactly the concern about fast instrument motion and
scope cuts.

USAGE
-----
    # frames already extracted (e.g. by ffmpeg)
    python run_on_video.py --frames /path/to/frames_dir

    # or straight from a video file
    python run_on_video.py --video /path/to/clip.mp4 --num-frames 64

Set HF_HOME to a roomy folder first if the model cache does not fit in your home directory.
"""

import argparse
import glob
import os

import torch

from freres import (
    FreResCompressor,
    FreResConfig,
    compute_residuals,
    low_freq_energy_ratio,
    pool_spatial,
    select_iframes,
)


def load_frames(frames_dir=None, video=None, num_frames=64):
    """Return a list of PIL images, uniformly sampled."""
    from PIL import Image

    if frames_dir:
        paths = sorted(
            glob.glob(os.path.join(frames_dir, "*.jpg"))
            + glob.glob(os.path.join(frames_dir, "*.png"))
        )
        if not paths:
            raise SystemExit(f"no .jpg/.png found in {frames_dir}")
        if len(paths) > num_frames:
            step = len(paths) / num_frames
            paths = [paths[int(i * step)] for i in range(num_frames)]
        print(f"loaded {len(paths)} frames from {frames_dir}")
        return [Image.open(p).convert("RGB") for p in paths]

    # Decode directly. If this errors, extract frames with ffmpeg instead:
    #   ffmpeg -i clip.mp4 -vf fps=2 frames/frame_%04d.jpg
    import decord

    vr = decord.VideoReader(video)
    idx = torch.linspace(0, len(vr) - 1, num_frames).round().long().tolist()
    print(f"decoded {len(idx)} of {len(vr)} frames from {video}")
    return [Image.fromarray(vr[i].asnumpy()) for i in idx]


@torch.no_grad()
def encode_patches(images, patch_grid=24, device="cpu"):
    """Local stand-in encoder: raw image patches as feature vectors.

    Needs no download, so the pipeline can be exercised end to end on a machine
    with no HF access, or as a quick sanity check before pulling a real model.

    Each frame is resized to a patch_grid x patch_grid layout of patches and
    each patch is flattened into a feature vector. That is genuinely what a ViT
    patch embedding starts from, minus the learned projection and attention --
    so residual/DCT behaviour is representative, but the absolute energy-ratio
    number will differ from a trained encoder's latent space. For the Fig 1
    comparison you want a real encoder.
    """
    import numpy as np

    feats = []
    side = patch_grid * 8               # 8x8 pixels per patch
    for img in images:
        arr = torch.from_numpy(
            np.asarray(img.resize((side, side)), dtype="float32") / 255.0
        )                                                # [side, side, 3]
        p = arr.reshape(patch_grid, 8, patch_grid, 8, 3)
        p = p.permute(0, 2, 1, 3, 4).reshape(patch_grid * patch_grid, 8 * 8 * 3)
        feats.append(p)
    feats = torch.stack(feats)
    print(f"features (patch encoder): {tuple(feats.shape)}  "
          f"(frames, tokens/frame, dim)")
    return feats


@torch.no_grad()
def encode_frames(images, model_id, device, batch_size=8):
    """Frames -> [T, N, D] vision-encoder features.

    Uses the vision tower only; no language model is loaded, so this is far
    lighter than running the full VLM and needs no Absorber weights.

    Dual-tower models (SigLIP, CLIP) fail if called through the top-level
    forward with only pixel_values -- their forward() expects input_ids for
    the text side too. Pulling out .vision_model (or falling back to the
    model's own get_image_features) avoids that branch entirely.
    """
    from transformers import AutoImageProcessor, AutoModel

    print(f"loading vision encoder: {model_id}")
    processor = AutoImageProcessor.from_pretrained(model_id)
    full_model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float32)
    full_model = full_model.to(device).eval()

    # Prefer the vision tower directly if this is a dual-tower model
    # (SigLIP, CLIP, BLIP, ...). Plain vision-only models (DINOv2, ViT) have
    # no such attribute and are used as-is.
    model = getattr(full_model, "vision_model", full_model)

    feats = []
    for i in range(0, len(images), batch_size):
        batch = images[i:i + batch_size]
        inputs = processor(images=batch, return_tensors="pt").to(device)
        # Dual-tower processors still return input_ids/attention_mask for the
        # text side even when no text was given -- only pixel_values is
        # relevant for the vision tower, so drop the rest.
        vision_inputs = {"pixel_values": inputs["pixel_values"]}
        out = model(**vision_inputs)
        h = out.last_hidden_state          # [B, N(+1), D]
        if h.shape[1] % int(h.shape[1] ** 0.5) ** 2 != 0:
            h = h[:, 1:]                   # drop CLS so tokens form a square
        feats.append(h.float().cpu())
    feats = torch.cat(feats, dim=0)
    print(f"features: {tuple(feats.shape)}  (frames, tokens/frame, dim)")
    return feats


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--frames", help="directory of extracted frames")
    src.add_argument("--video", help="video file")
    ap.add_argument("--num-frames", type=int, default=64)
    ap.add_argument("--model", default="google/siglip-base-patch16-224",
                    help="any HF vision encoder; SigLIP2 and the Qwen-VL "
                         "vision towers both work")
    ap.add_argument("--encoder", choices=["hf", "patch"], default="hf",
                    help="'hf' downloads a real vision encoder (needed for a "
                         "meaningful Fig 1 number); 'patch' uses local raw "
                         "patches, no download, for checking the pipeline runs")
    ap.add_argument("--anchors", type=int, default=8)
    ap.add_argument("--max-anchors", type=int, default=None,
                    help="cap on total anchors. Must exceed --anchors or "
                         "event-aware promotion has no free slots and only "
                         "the uniform backbone survives. Defaults to 1.5x.")
    ap.add_argument("--groups", type=int, default=8)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.max_anchors is None:
        args.max_anchors = max(args.anchors + 1, int(args.anchors * 1.5))

    images = load_frames(args.frames, args.video, args.num_frames)
    if args.encoder == "patch":
        feats = encode_patches(images, patch_grid=24, device=args.device)
        print("  (patch encoder: pipeline check only -- use --encoder hf for "
              "a meaningful Fig 1 comparison)")
    else:
        feats = encode_frames(images, args.model, args.device)

    # ---- the empirical check -------------------------------------------
    # Residuals first, since the claim is about RESIDUAL energy, not raw
    # feature energy.
    iframes = select_iframes(feats, args.anchors, tau=0.3, max_iframes=args.max_anchors)
    residuals, p_idx, _ = compute_residuals(feats, iframes)
    pooled = pool_spatial(residuals, args.grid)

    real_ratio = low_freq_energy_ratio(pooled, k=5)
    noise_ratio = low_freq_energy_ratio(torch.randn_like(pooled), k=5)

    print("\n--- low-frequency energy concentration (Fig 1 claim) ---")
    print(f"  this video:    {real_ratio:6.1%} of residual energy in first 5 coeffs")
    print(f"  random noise:  {noise_ratio:6.1%}  (control, same shape)")
    print(f"  paper:          87.3% +- 4.2% real video, ~31% noise")
    if real_ratio >= 0.83:
        print("  -> consistent with the paper; truncation is well justified here")
    elif real_ratio >= 0.60:
        print("  -> weaker than the paper's benchmarks but still clearly "
              "structured; truncation costs more here than reported")
    else:
        print("  -> notably weaker than the paper. Worth investigating: fast "
              "instrument motion or scope cuts would do this, and it is the "
              "exact failure mode the paper flags in its limitations")

    # ---- is tau calibrated for this encoder? -----------------------------
    # tau=0.3 is stated for the paper's trained latent space. A different
    # encoder has a different feature scale, so the same number can be far too
    # strict or too loose. Report the actual distribution rather than assume.
    import torch.nn.functional as Fn
    fv = Fn.normalize(feats.mean(dim=1), dim=-1)
    dists = 1.0 - (fv[1:] * fv[:-1]).sum(-1)
    n_fire = int((dists > 0.3).sum())
    peak, peak_at = float(dists.max()), int(dists.argmax()) + 1

    print("\n--- anchor threshold calibration ---")
    print(f"  frame-to-frame cosine distance: mean {float(dists.mean()):.4f}, "
          f"max {peak:.4f} (frame {peak_at})")
    print(f"  frames exceeding tau=0.3: {n_fire}")
    if n_fire == 0 and peak > 8 * float(dists.mean()):
        print(f"  -> tau=0.3 never fires here, yet frame {peak_at} spikes to "
              f"{peak / max(float(dists.mean()), 1e-9):.0f}x the mean -- a cut "
              f"IS present but sits under the threshold. tau is calibrated for "
              f"the paper's latent space; recalibrate it for this encoder "
              f"(e.g. mean + 5*std) or event-aware anchors are dead weight.")
    elif n_fire > len(dists) // 3:
        print("  -> tau fires on a third of all frames; too loose for this "
              "encoder, anchors will eat the whole budget")
    else:
        print("  -> tau=0.3 behaves sensibly on this encoder")

    # ---- compression ----------------------------------------------------
    cfg = FreResConfig(
        n_uniform_anchors=args.anchors,
        max_iframes=args.max_anchors,
        n_temporal_groups=args.groups,
        k_coeffs=args.k,
        pool_grid=args.grid,
        energy_keep_ratio=285 / 384,
        anchor_keep_per_frame=None,
    )
    out = FreResCompressor(cfg)(feats)

    print("\n--- compression ---")
    for key, val in out.stats.items():
        print(f"  {key}: {val}")
    anchor_total = out.anchor_tokens.shape[0] * out.anchor_tokens.shape[1]
    compressed = out.p_tokens.shape[0] + out.p_summary.shape[0] + anchor_total
    baseline = out.stats["tokens_uncompressed"]
    print(f"  anchor tokens kept: {anchor_total}")
    print(f"  total after compression: {compressed}")
    print(f"  reduction: {baseline} -> {compressed}  "
          f"({100 * (1 - compressed / baseline):.1f}% fewer tokens)")
    print(f"  anchors chosen at frames: {out.iframes}")


if __name__ == "__main__":
    main()
