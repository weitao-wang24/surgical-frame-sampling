"""Example-frames figure for the paper: real frames from the action clips.

For each action (dissect, grasp, clip, cut) it picks one clip (the one whose length is
closest to the median length of that action, so the choice is deterministic) and shows
`--n` frames kept by evenly spaced selection. With `--random` a second row per action
shows one random draw (same number of frames, seed `--seed`).

    python make_example_figure.py --root /path/to/endoscopic_dataset_preprocessed \
        --n 5 --out fig_clips.pdf
    python make_example_figure.py --root ... --n 5 --random --out fig_clips_random.pdf

Needs numpy, matplotlib and opencv-python (cv2). Frames are shown at their original
resolution, not the 224x224 squashed version the models see. Use only frames you are
allowed to publish (Cholec80 is CC BY-NC-SA 4.0 and must be credited, Twinanda et al. 2017).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sampling_classification import CLASSES, DEFAULT_ROOT, find_clips  # noqa: E402


def frame_count(path):
    import cv2
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def read_at(path, idx):
    """RGB frames at the given indices (original resolution)."""
    import cv2
    cap = cv2.VideoCapture(path)
    out = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"could not read frame {i} of {path}")
        out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--n", type=int, default=5, help="frames kept per clip")
    ap.add_argument("--random", action="store_true", help="add a random-draw row per action")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="fig_clips.pdf")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    clips, _, _ = find_clips(args.root)
    rng = np.random.default_rng(args.seed)
    rows = []
    for c in CLASSES:
        group = [x for x in clips if x["label"] == c]
        if not group:
            continue
        lens = np.array([frame_count(x["path"]) for x in group])
        pick = group[int(np.argmin(np.abs(lens - np.median(lens))))]
        T = frame_count(pick["path"])
        even = np.linspace(0, T - 1, args.n).round().astype(int)
        rows.append((c, pick, T, "evenly spaced", even))
        if args.random:
            rows.append((c, pick, T, "random", np.sort(rng.choice(T, size=args.n, replace=False))))

    fig, axs = plt.subplots(len(rows), args.n, figsize=(6.5, 0.95 * len(rows) + 0.3), squeeze=False,
                            gridspec_kw=dict(wspace=0.03, hspace=0.12, left=0.14, right=0.995,
                                             top=0.97, bottom=0.01))
    for r, (c, pick, T, kind, idx) in enumerate(rows):
        frames = read_at(pick["path"], idx)
        for j in range(args.n):
            ax = axs[r, j]
            ax.imshow(frames[j])
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.5)
            ax.set_title(f"{idx[j]}", fontsize=6, pad=1.5)
        label = c if kind == "evenly spaced" and not args.random else f"{c}\n({kind})"
        axs[r, 0].set_ylabel(label, fontsize=7, rotation=0, ha="right", va="center", labelpad=4)
        print(f"{c}: {pick['video']}/{pick['stem']}  T={T}  {kind}: {idx.tolist()}")
    fig.savefig(args.out, dpi=300)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
