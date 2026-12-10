"""
Trace compressed tokens back to the video regions they came from.

The compression stats say 384 candidates became 285 tokens. That number alone
can't tell you whether the filter kept the right ones. This maps every token
back to a frame range and a grid cell so the decision can be checked by eye:

  - pick a SURVIVING token, look at that region in those frames, confirm
    something actually moves there
  - pick a DROPPED token, look at the same, confirm it really is static
  - check whether the same cells win across the whole clip, or whether the
    ranking drifts

USAGE
-----
    python trace_tokens.py --frames demo_frames --encoder patch
    python trace_tokens.py --frames demo_frames --encoder patch --overlay out/
"""

import argparse
import os

import torch

from freres import (
    FreResCompressor,
    FreResConfig,
    position_summary,
)
from run_on_video import encode_frames, encode_patches, load_frames


def draw_overlay(images, origins, grid, out_dir, top_n=6):
    """Write frames with kept/dropped grid cells drawn on top.

    Green = this cell survived the filter for the group covering this frame.
    Red   = it was dropped. Only frames at the centre of each group are
    written, since the decision is per-group, not per-frame.
    """
    from PIL import ImageDraw

    os.makedirs(out_dir, exist_ok=True)

    by_group = {}
    for o in origins:
        by_group.setdefault(o.group, []).append(o)

    written = []
    for g, items in sorted(by_group.items())[:top_n]:
        frames = items[0].frames
        if not frames:
            continue
        mid = frames[len(frames) // 2]
        if mid >= len(images):
            continue

        img = images[mid].convert("RGB").copy()
        W, H = img.size
        d = ImageDraw.Draw(img, "RGBA")

        # Grade each cell by how many of its k coefficients survived. Binary
        # "any kept" turns almost everything green at a 74% keep rate and
        # hides the actual gradient.
        cells = {}
        for o in items:
            key = (o.grid_row, o.grid_col)
            c = cells.setdefault(key, {"kept": 0, "total": 0})
            c["kept"] += int(o.kept)
            c["total"] += 1

        for (r, c), info in cells.items():
            frac = info["kept"] / info["total"] if info["total"] else 0.0
            l, t = int(c * W / grid), int(r * H / grid)
            rr, bb = int((c + 1) * W / grid), int((r + 1) * H / grid)
            # red (none kept) -> green (all kept)
            fill = (int(220 - 160 * frac), int(60 + 140 * frac), 70, 90)
            edge = (int(200 - 160 * frac), int(40 + 140 * frac), 60, 255)
            d.rectangle([l, t, rr - 1, bb - 1], fill=fill, outline=edge, width=2)
            d.text((l + 4, t + 4), f"{info['kept']}/{info['total']}",
                   fill=(255, 255, 255, 255))

        d.rectangle([0, 0, W, 18], fill=(0, 0, 0, 180))
        d.text((5, 4), f"group {g}  frames {frames[0]}-{frames[-1]}  "
                       f"n/k coefficients kept", fill=(255, 255, 255, 255))

        path = os.path.join(out_dir, f"group{g:02d}_frame{mid:04d}.png")
        img.save(path)
        written.append(path)
    return written


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--frames", help="directory of extracted frames")
    src.add_argument("--video", help="video file")
    ap.add_argument("--num-frames", type=int, default=64)
    ap.add_argument("--encoder", choices=["hf", "patch"], default="patch")
    ap.add_argument("--model", default="google/siglip-base-patch16-224")
    ap.add_argument("--anchors", type=int, default=8)
    ap.add_argument("--groups", type=int, default=8)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--overlay", help="directory to write annotated frames into")
    ap.add_argument("--show", type=int, default=8, help="rows per table")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    images = load_frames(args.frames, args.video, args.num_frames)
    if args.encoder == "patch":
        feats = encode_patches(images, patch_grid=24, device=args.device)
    else:
        feats = encode_frames(images, args.model, args.device)

    cfg = FreResConfig(
        n_uniform_anchors=args.anchors,
        max_iframes=max(args.anchors + 1, int(args.anchors * 1.5)),
        n_temporal_groups=args.groups,
        k_coeffs=args.k,
        pool_grid=args.grid,
        energy_keep_ratio=285 / 384,
    )
    out = FreResCompressor(cfg)(feats)
    origins = out.origins

    kept = [o for o in origins if o.kept]
    dropped = [o for o in origins if not o.kept]
    kept.sort(key=lambda o: -o.energy)
    dropped.sort(key=lambda o: o.energy)

    print(f"\n{len(origins)} candidates -> {len(kept)} kept, {len(dropped)} dropped")

    hdr = f"{'idx':>5} {'grp':>4} {'coef':>5} {'cell':>7} {'frames':>9} {'energy':>12}"
    print(f"\n--- strongest SURVIVING tokens (check: this region should move) ---")
    print(hdr)
    for o in kept[:args.show]:
        print(f"{o.flat_index:>5} {o.group:>4} {o.coeff:>5} "
              f"{f'({o.grid_row},{o.grid_col})':>7} {o.frame_span:>9} {o.energy:>12.4f}")

    print(f"\n--- weakest DROPPED tokens (check: this region should be static) ---")
    print(hdr)
    for o in dropped[:args.show]:
        print(f"{o.flat_index:>5} {o.group:>4} {o.coeff:>5} "
              f"{f'({o.grid_row},{o.grid_col})':>7} {o.frame_span:>9} {o.energy:>12.4f}")

    # Energy distribution. The keep/drop decision is a ranking on this, so if
    # one group dwarfs the rest, "285 kept" says more about that group than
    # about which regions carry information.
    energies = torch.tensor([o.energy for o in origins])
    print(f"\n--- energy distribution across candidates ---")
    print(f"  min {energies.min():.4f}   median {energies.median():.4f}   "
          f"mean {energies.mean():.4f}   max {energies.max():.4f}")
    if energies.median() > 0:
        print(f"  max / median ratio: {energies.max() / energies.median():.0f}x")

    print(f"\n{'group':>7} {'frames':>9} {'mean E':>10} {'max E':>10} {'kept':>8}")
    by_group = {}
    for o in origins:
        by_group.setdefault(o.group, []).append(o)
    for g, items in sorted(by_group.items()):
        es = torch.tensor([o.energy for o in items])
        n_kept = sum(o.kept for o in items)
        span = items[0].frame_span
        print(f"{g:>7} {span:>9} {es.mean():>10.4f} {es.max():>10.4f} "
              f"{f'{n_kept}/{len(items)}':>8}")

    group_means = torch.tensor([torch.tensor([o.energy for o in v]).mean()
                                for v in by_group.values()])
    top, rest = group_means.max(), group_means.median()
    if rest > 0 and top / rest > 20:
        hot = max(by_group.items(),
                  key=lambda kv: sum(o.energy for o in kv[1]) / len(kv[1]))
        print(f"\n  -> group {hot[0]} (frames {hot[1][0].frame_span}) carries "
              f"{top / rest:.0f}x the median group's energy. The filter ranks "
              f"globally, so that one event effectively decides the cut and the "
              f"remaining groups are separated by very small differences.")

    # Per-cell view: is the same region informative throughout, or does it drift?
    print(f"\n--- per grid cell, across the whole clip ---")
    print(f"{'cell':>7} {'kept':>12} {'keep rate':>10} {'mean energy':>13}")
    cells = position_summary(origins, args.grid)
    for c in cells:
        cell_label = f"({c['row']},{c['col']})"
        kept_label = f"{c['kept']}/{c['total']}"
        print(f"{cell_label:>7} {kept_label:>12} "
              f"{c['keep_rate']:>9.0%} {c['mean_energy']:>13.4f}")

    always = sum(1 for c in cells if c["keep_rate"] == 1.0)
    never = sum(1 for c in cells if c["keep_rate"] == 0.0)
    print(f"\n  {always} of {len(cells)} cells kept in every group, "
          f"{never} dropped in every group")
    if always + never == len(cells):
        print("  -> the filter picks the same regions throughout; the decision is "
              "driven by fixed layout, not by what happens over time")
    else:
        print("  -> which regions survive changes over the clip, i.e. the filter "
              "is tracking motion rather than a fixed mask")

    if args.overlay:
        paths = draw_overlay(images, origins, args.grid, args.overlay)
        print(f"\nwrote {len(paths)} annotated frames to {args.overlay}/")
        for p in paths:
            print(f"  {p}")


if __name__ == "__main__":
    main()
