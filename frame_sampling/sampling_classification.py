"""
Does the way frames are sampled change action-classification performance?  (v2)

WHAT CHANGED SINCE v1  (supervisor feedback, 5 Nov)
-------------------------------------------------
  1. Strides 3, 5, 10, 30 (default). Frame budgets come from the REAL clip
     lengths (the script prints how many frames each stride keeps per clip),
     not from a 600-frame assumption.
  2. Random always gets exactly the same budget as uniform, so uniform vs.
     random is a one-to-one comparison at every stride.
  3. NEW sampler "cosine": keep frame 0, then keep a frame only if its cosine
     similarity to the last KEPT frame is below a threshold (so near-duplicate
     frames are skipped). By default (--cosine auto) one threshold per stride is
     calibrated so the cosine sampler keeps the same AVERAGE number of frames
     as uniform at that stride. Or give thresholds yourself: --cosine 0.99,0.97
  4. NEW table of train/test sizes per fold: videos and clips per class
     (clip counts per class and fold). Also checks no video is in both train and test.
  5. NEW (optional, --temporal) video-level classifier WITH temporal modelling:
     the kept frame embeddings, in time order, go through a small transformer
     (time position added), then one prediction per clip. v1 only averaged the
     frames, which ignores order.

WHAT THIS DOES
--------------
Task: classify each Cholec80 clip's ACTION (dissect / grasp / clip / cut) from
the frames a sampler keeps. One label and one prediction per clip (video level).

  1. Pick clips from  <root>/cholec80_NN/annotation/*.json  (label = "action")
     and the matching  <root>/cholec80_NN/<same name>.mp4 .
  2. Embed EVERY frame of each chosen clip with SigLIP (cached to disk, so each
     frame is embedded once, no matter how many samplers are compared).
  3. For each sampler, keep some frames and classify the clip, scored with
     cross-validation GROUPED BY VIDEO (clips from one video never sit in both
     train and test; they look alike, so mixing them would inflate every score).
       logreg   : average the kept frame vectors, then logistic regression
                  (ignores frame order)
       temporal : small transformer over the kept frame vectors (--temporal)

SAMPLERS (for each stride s)
  all frames      reference: nothing dropped
  uniform         every s-th frame, starting at frame 0 .. s-1 (all s offsets
                  are run for logreg, so "uniform" gets a spread too)
  random          the SAME number of frames as uniform, chosen at random,
                  --seeds different seeds
  cosine          similarity-based, see above (deterministic: one number)
  oracle          (--oracle, logreg only) every s-th frame INSIDE the annotated
                  action window. Uses the label file, so it is an upper bound,
                  NOT a sampler you could deploy.

READ THE NUMBERS WITH CARE
  * Classes are balanced by capping each at --per-class clips. On the full data
    "always guess dissect" scores 79%; here chance macro-F1 is about 0.25.
  * "cut" has only 145 clips in total, "clip" 185.
  * The +- is the spread across sampling variants only (offsets / seeds). It
    does NOT include the uncertainty from having ~600 clips (about +-0.02).
  * Differences smaller than that spread are not differences.
  * The temporal model has untuned hyper-parameters and a fixed number of
    epochs (no early stopping on the test fold). It is a first video-level
    baseline on frozen SigLIP features, not a finished model.
  * K here is the stride (every s-th frame), as defined for this study. It is not
    Fre-Res's K (DCT components kept).

USAGE
    python sampling_classification.py --dry-run
    # same 595 clips and folds as before; embeddings are reused from the cache
    python sampling_classification.py --per-class 150 --oracle
    # add the temporal (video-level) model; slower
    python sampling_classification.py --per-class 150 --temporal

Needs: numpy, scikit-learn, pillow, and torch + transformers (+ decord, or
opencv). Frame embeddings are cached in --cache and reused: point
--cache at the folder the first run used (default emb_cache_siglip next to where
you ran it) and no frame is embedded twice.
"""

import argparse
import csv
import glob
import json
import math
import os
import random
import sys
import time
import warnings

import numpy as np

DEFAULT_ROOT = "data/cholec80_clips"     # see README for the expected layout
CLASSES = ["dissect", "grasp", "clip", "cut"]
SIZE = 224


# ---------------------------------------------------------------------------
# Clip list
# ---------------------------------------------------------------------------

def find_clips(root, only_videos=None):
    """One dict per annotated clip that has a matching mp4 next to its folder."""
    clips, missing, other = [], 0, 0
    pattern = os.path.join(root, "cholec80_*", "annotation", "*.json")
    for ann in sorted(glob.glob(pattern)):
        video = ann.split(os.sep)[-3]
        if only_videos and video not in only_videos:
            continue
        stem = os.path.splitext(os.path.basename(ann))[0]
        mp4 = os.path.join(os.path.dirname(os.path.dirname(ann)), stem + ".mp4")
        if not os.path.exists(mp4):
            missing += 1
            continue
        try:
            with open(ann) as f:
                j = json.load(f)
        except Exception:
            continue
        if j.get("action") not in CLASSES:
            other += 1
            continue
        win = None                       # action window as a FRACTION of the clip
        a, r = j.get("affordance_range"), j.get("action_range")
        if a and r and a["end"] > a["start"]:
            length = a["end"] - a["start"]
            win = ((r["start"] - a["start"]) / length, (r["end"] - a["start"]) / length)
        clips.append(dict(video=video, stem=stem, path=mp4, label=j["action"], win=win))
    return clips, missing, other


def cap_per_class(clips, per_class, seed):
    rng = random.Random(seed)
    out = []
    for c in CLASSES:
        group = [x for x in clips if x["label"] == c]
        rng.shuffle(group)
        out += group if per_class <= 0 else group[:per_class]
    return sorted(out, key=lambda x: (x["video"], x["stem"]))


# ---------------------------------------------------------------------------
# Decoding and embedding (needs the video libraries / the model)
# ---------------------------------------------------------------------------

def read_frames(path, chunk=64):
    """All frames of a clip as uint8 [n, 224, 224, 3] (squashed like SigLIP does)."""
    from PIL import Image

    def small(rgb):
        return np.asarray(Image.fromarray(rgb).resize((SIZE, SIZE), Image.BICUBIC))

    try:
        try:
            import torch  # noqa: F401  -- import before decord (reverse order segfaulted)
        except Exception:
            pass
        import decord
        vr = decord.VideoReader(path)
        n = len(vr)
        out = []
        for i in range(0, n, chunk):
            batch = vr.get_batch(list(range(i, min(n, i + chunk)))).asnumpy()
            out += [small(f) for f in batch]
        del vr
        return np.stack(out)
    except Exception:           # decord missing or failing -> fall back to OpenCV
        pass
    import cv2
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        out.append(small(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not out:
        raise RuntimeError("no frames decoded")
    return np.stack(out)


class FakeEmbedder:
    """Tiny model-free embedder, ONLY to test the pipeline without a model."""
    name = "fake"

    def __call__(self, frames):
        n = len(frames)
        v = frames.reshape(n, 8, SIZE // 8, 8, SIZE // 8, 3).mean(axis=(2, 4)).reshape(n, -1)
        v = v.astype(np.float32) / 255.0
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)


class SiglipEmbedder:
    """Mean of the SigLIP vision tower's tokens,
    L2-normalised. fp16 on GPU, fp32 on CPU."""

    def __init__(self, model_id, device, batch_size):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        if device == "auto":
            device = "cpu"
            if torch.cuda.is_available():
                free, _ = torch.cuda.mem_get_info()
                if free > 3e9:
                    device = "cuda"
                else:
                    print(f"GPU has only {free / 1e9:.1f} GB free; using CPU (slow).")
        self.torch, self.device, self.bs = torch, device, batch_size
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.name = "siglip"
        print(f"loading {model_id} on {device} ...")
        self.proc = AutoImageProcessor.from_pretrained(model_id)
        full = AutoModel.from_pretrained(model_id, torch_dtype=self.dtype).to(device).eval()
        self.tower = getattr(full, "vision_model", full)

    def __call__(self, frames):
        from PIL import Image
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(frames), self.bs):
                imgs = [Image.fromarray(f) for f in frames[i:i + self.bs]]
                px = self.proc(images=imgs, return_tensors="pt")["pixel_values"]
                h = self.tower(pixel_values=px.to(self.device, self.dtype)).last_hidden_state
                h = torch.nn.functional.normalize(h.float().mean(dim=1), dim=-1)
                out.append(h.cpu().numpy())
        return np.concatenate(out)


def embed_clips(clips, embedder, cache_dir):
    """List of float32 arrays [T_i, D], one per clip. Cached per clip on disk."""
    os.makedirs(cache_dir, exist_ok=True)
    embs, keep, t0, n_frames = [], [], time.time(), 0
    for k, c in enumerate(clips):
        f = os.path.join(cache_dir, f"{c['video']}__{c['stem']}.npy")
        try:
            if os.path.exists(f):
                e = np.load(f).astype(np.float32)
            else:
                e = embedder(read_frames(c["path"]))
                np.save(f, e.astype(np.float16))
        except Exception as ex:
            print(f"  skipped {c['video']}/{c['stem']}: {ex}")
            continue
        embs.append(e)
        keep.append(c)
        n_frames += len(e)
        if (k + 1) % 20 == 0 or k + 1 == len(clips):
            print(f"  embedded {k + 1}/{len(clips)} clips, {n_frames} frames, "
                  f"{time.time() - t0:.0f}s")
    return embs, keep


# ---------------------------------------------------------------------------
# Samplers: each returns the (sorted) frame indices to keep for a clip
# ---------------------------------------------------------------------------

def uniform_idx(T, s, offset=0):
    idx = np.arange(offset, T, s)
    return idx if len(idx) else np.array([T // 2])


def random_idx(T, s, rng):
    k = len(range(0, T, s))               # same budget as uniform at offset 0
    return np.sort(rng.choice(T, size=min(k, T), replace=False))


def oracle_idx(T, s, win):
    """Every s-th frame inside the annotated action window (upper bound)."""
    if win is None:
        return uniform_idx(T, s)
    a = min(max(int(math.floor(win[0] * T)), 0), T - 1)
    b = min(max(int(math.ceil(win[1] * T)), a + 1), T)
    idx = np.arange(a, b, s)
    return idx if len(idx) else np.array([(a + b) // 2])


def cosine_idx(en, thr):
    """Keep frame 0; keep frame t only if its cosine similarity to the last KEPT
    frame is below `thr` (it looks different enough). `en` = L2-normalised
    embeddings [T, D]. Deterministic. A lower thr keeps fewer frames."""
    keep = [0]
    last = en[0]
    for t in range(1, len(en)):
        if float(en[t] @ last) < thr:
            keep.append(t)
            last = en[t]
    return np.array(keep)


def cosine_kept_fraction(EN, thr):
    return float(np.mean([len(cosine_idx(e, thr)) / len(e) for e in EN]))


def calibrate_cosine(EN, target, iters=22):
    """Threshold at which the cosine sampler keeps `target` of the frames on
    average (bisection; the kept fraction grows with the threshold)."""
    lo, hi = -1.0, 1.0 + 1e-6
    for _ in range(iters):
        mid = (lo + hi) / 2
        if cosine_kept_fraction(EN, mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------------------
# Splits and train/test table
# ---------------------------------------------------------------------------

def make_splits(y, groups, folds, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y, groups))


def fold_table(y, groups, splits, out_dir):
    """Print and save: per fold, how many videos and clips (per class) are in
    train and test. Also asserts no video appears on both sides."""
    for tr, te in splits:
        both = set(groups[tr]) & set(groups[te])
        assert not both, f"videos in both train and test: {sorted(both)}"
    rows = []
    print("\ntrain / test sizes per fold (clips per class: " + ", ".join(CLASSES) + ")")
    print(f"{'fold':<6}{'split':<7}{'videos':>7}{'clips':>7}  " + "".join(f"{c:>8}" for c in CLASSES))
    for k, (tr, te) in enumerate(splits, 1):
        for name, ix in (("train", tr), ("test", te)):
            counts = [int(np.sum(y[ix] == c)) for c in range(len(CLASSES))]
            rows.append(dict(fold=k, split=name, videos=len(set(groups[ix])),
                             clips=len(ix), **dict(zip(CLASSES, counts))))
            r = rows[-1]
            print(f"{k:<6}{name:<7}{r['videos']:>7}{r['clips']:>7}  "
                  + "".join(f"{r[c]:>8}" for c in CLASSES))
    n_test = sum(r["clips"] for r in rows if r["split"] == "test")
    print(f"every clip is tested exactly once: {n_test} test clips over {len(splits)} folds "
          f"(= {len(y)} clips); no video is in both train and test.")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "fold_counts.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _metrics(y, pred):
    from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
    labels = list(range(len(CLASSES)))
    m = dict(macro_f1=f1_score(y, pred, average="macro", labels=labels),
             bal_acc=balanced_accuracy_score(y, pred))
    for c, r in zip(CLASSES, recall_score(y, pred, average=None, labels=labels)):
        m["recall_" + c] = r
    return m


def score(E, y, splits, pick, C):
    """logreg on the MEAN of the kept frames. pick(i) -> kept frame indices of
    clip i. Returns (metrics, kept fraction)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    idxs = [pick(i) for i in range(len(E))]
    X = np.stack([E[i][ix].mean(axis=0) for i, ix in enumerate(idxs)])
    kept = float(np.mean([len(ix) / len(E[i]) for i, ix in enumerate(idxs)]))
    pred = np.full(len(y), -1)
    for tr, te in splits:
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        pred[te] = clf.predict(X[te])
    return _metrics(y, pred), kept


def pick_device(device):
    import torch
    if device != "auto":
        return device
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if free > 2e9:
            return "cuda"
        print(f"GPU has only {free / 1e9:.1f} GB free; temporal model on CPU.")
    return "cpu"


def build_temporal_net(d_in, n_classes, d_model=128, heads=4, layers=2, p=0.2):
    """Frozen frame vectors in time order -> small transformer -> ONE prediction
    per clip. Each frame also gets its relative position in the clip (0..1)."""
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Dropout(p), nn.Linear(d_in, d_model))
            self.tim = nn.Linear(8, d_model)
            layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=2 * d_model,
                                               dropout=p, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_classes))

        def forward(self, x, t, pad):          # x [B,L,D]  t [B,L] in 0..1  pad [B,L] True = padding
            ks = torch.arange(1, 5, device=t.device, dtype=t.dtype)
            ang = 2 * math.pi * t.unsqueeze(-1) * ks
            tf = torch.cat([ang.sin(), ang.cos()], dim=-1)
            h = self.enc(self.inp(x) + self.tim(tf), src_key_padding_mask=pad)
            valid = (~pad).unsqueeze(-1).to(h.dtype)
            return self.out((h * valid).sum(1) / valid.sum(1).clamp(min=1))

    return Net()


def score_temporal(E, y, splits, pick, args):
    """Video-level classifier WITH temporal modelling on the kept frames.
    Same folds as logreg. Fixed number of epochs, no early stopping on test."""
    import torch
    import torch.nn as nn

    dev = args.tdevice
    idxs = [pick(i) for i in range(len(E))]
    seqs = [E[i][ix] for i, ix in enumerate(idxs)]
    tpos = [ix / max(len(E[i]) - 1, 1) for i, ix in enumerate(idxs)]
    kept = float(np.mean([len(ix) / len(E[i]) for i, ix in enumerate(idxs)]))
    d = E[0].shape[1]
    pred = np.full(len(y), -1)

    def batch(ids, mu, sd):
        L = max(len(seqs[i]) for i in ids)
        x = np.zeros((len(ids), L, d), np.float32)
        t = np.zeros((len(ids), L), np.float32)
        pad = np.ones((len(ids), L), bool)
        for j, i in enumerate(ids):
            n = len(seqs[i])
            x[j, :n] = (seqs[i] - mu) / sd
            t[j, :n] = tpos[i]
            pad[j, :n] = False
        return (torch.from_numpy(x).to(dev), torch.from_numpy(t).to(dev),
                torch.from_numpy(pad).to(dev))

    for k, (tr, te) in enumerate(splits):
        allf = np.concatenate([seqs[i] for i in tr])
        mu, sd = allf.mean(0), allf.std(0) + 1e-6          # from TRAIN clips only
        torch.manual_seed(args.seed * 1000 + k)
        net = build_temporal_net(d, len(CLASSES)).to(dev)
        cnt = np.bincount(y[tr], minlength=len(CLASSES)).astype(np.float32)
        w = torch.tensor(len(tr) / (len(CLASSES) * np.maximum(cnt, 1)), device=dev)
        lossf = nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        rng = np.random.default_rng(args.seed * 1000 + k)
        for _ in range(args.epochs):
            net.train()
            perm = rng.permutation(tr)
            for b in range(0, len(perm), 32):
                ids = perm[b:b + 32]
                x, t, pad = batch(ids, mu, sd)
                loss = lossf(net(x, t, pad), torch.from_numpy(y[ids]).long().to(dev))
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            for b in range(0, len(te), 64):
                ids = te[b:b + 64]
                x, t, pad = batch(ids, mu, sd)
                pred[ids] = net(x, t, pad).argmax(1).cpu().numpy()
    return _metrics(y, pred), kept


def mean_std(rows, key):
    v = np.array([r[key] for r in rows])
    return v.mean(), v.std()


# ---------------------------------------------------------------------------
# Everything after the embeddings (kept separate so it can be tested on its own)
# ---------------------------------------------------------------------------

def evaluate(E, y, groups, chosen, args):
    strides = [int(s) for s in str(args.strides).split(",")]
    splits = make_splits(y, groups, args.folds, args.seed)
    fold_table(y, groups, splits, args.out)

    lens = np.array([len(e) for e in E])
    print(f"\nframes kept per clip (median clip = {int(np.median(lens))} frames, "
          f"25 fps = {np.median(lens) / 25:.1f} s):")
    for s in strides:
        k = np.array([len(range(0, T, s)) for T in lens])
        print(f"  stride {s:>2} (= {25 / s:.1f} frames per second): median {int(np.median(k))} "
              f"frames per clip, {k.sum() / lens.sum():.0%} of all frames")

    # ---- cosine sampler: thresholds ----
    EN = [e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8) for e in E]
    nb = np.concatenate([np.sum(en[1:] * en[:-1], axis=1) for en in EN if len(en) > 1])
    print(f"\ncosine similarity between neighbouring frames: median {np.median(nb):.4f}, "
          f"5th percentile {np.percentile(nb, 5):.4f}")
    cos_specs = []                                   # (stride label, threshold)
    mode = str(args.cosine).strip().lower()
    if mode == "auto":
        for s in strides:
            target = float(np.mean([len(range(0, T, s)) / T for T in lens]))
            thr = calibrate_cosine(EN, target)
            cos_specs.append((s, thr))
            print(f"  cosine threshold for the stride-{s} budget: {thr:.4f} "
                  f"(keeps {cosine_kept_fraction(EN, thr):.0%}; uniform keeps {target:.0%})")
    elif mode != "none":
        for t in mode.split(","):
            thr = float(t)
            cos_specs.append((0, thr))
            print(f"  cosine threshold {thr}: keeps {cosine_kept_fraction(EN, thr):.0%} of frames")

    rows = []                                        # one row per (model, sampler, variant)

    def run(model, family, s, variant, pick):
        if model == "logreg":
            m, kept = score(E, y, splits, pick, args.C)
        else:
            m, kept = score_temporal(E, y, splits, pick, args)
        rows.append(dict(model=model, family=family, stride=s, variant=variant, kept=kept, **m))

    def all_idx(i):
        return np.arange(len(E[i]))

    print("\nscoring with logistic regression on the mean of the kept frames "
          "(same folds for every sampler) ...")
    run("logreg", "all", 1, 0, all_idx)
    for s in strides:
        for off in range(s):
            run("logreg", "uniform", s, off,
                lambda i, s=s, off=off: uniform_idx(len(E[i]), s, off))
        for seed in range(args.seeds):
            run("logreg", "random", s, seed,
                lambda i, s=s, seed=seed: random_idx(len(E[i]), s, np.random.default_rng([seed, i])))
        if args.oracle:
            run("logreg", "oracle", s, 0,
                lambda i, s=s: oracle_idx(len(E[i]), s, chosen[i]["win"]))
    for s, thr in cos_specs:
        run("logreg", "cosine", s, thr, lambda i, thr=thr: cosine_idx(EN[i], thr))

    if args.temporal:
        args.tdevice = pick_device(args.device)
        print(f"\nscoring with the temporal model (device {args.tdevice}, {args.epochs} epochs, "
              f"{args.temporal_seeds} random seeds per stride, uniform at offset 0) ...")
        run("temporal", "all", 1, 0, all_idx)
        for s in strides:
            run("temporal", "uniform", s, 0, lambda i, s=s: uniform_idx(len(E[i]), s, 0))
            for seed in range(args.temporal_seeds):
                run("temporal", "random", s, seed,
                    lambda i, s=s, seed=seed: random_idx(len(E[i]), s, np.random.default_rng([seed, i])))
        for s, thr in cos_specs:
            run("temporal", "cosine", s, thr, lambda i, thr=thr: cosine_idx(EN[i], thr))

    # ---- report ----
    def report(model, title):
        R = [r for r in rows if r["model"] == model]

        def pr(fam, s=None, variant=None):
            return [r for r in R if r["family"] == fam and (s is None or r["stride"] == s)
                    and (variant is None or abs(r["variant"] - variant) < 1e-12)]

        print(f"\n{title}\nchance: macro-F1 about {1 / len(CLASSES):.2f}. "
              f"{args.folds}-fold CV grouped by video, {len(E)} clips.\n")
        head = f"{'sampler':<36}{'kept':>6}  {'macro-F1':>16}  {'balanced acc':>16}"
        print(head)
        print("-" * len(head))

        def line(name, rs):
            if not rs:
                return
            f1, f1s = mean_std(rs, "macro_f1")
            ba, bas = mean_std(rs, "bal_acc")
            kept = np.mean([r["kept"] for r in rs])
            sd = (lambda m, s: f"{m:.3f} ± {s:.3f}") if len(rs) > 1 else (lambda m, s: f"{m:.3f}")
            print(f"{name:<36}{kept:>5.0%}  {sd(f1, f1s):>16}  {sd(ba, bas):>16}")

        line("all frames", pr("all"))
        for s in strides:
            u = pr("uniform", s)
            line(f"stride {s}: uniform" + (f", {s} offsets" if len(u) > 1 else ", offset 0"), u)
            line(f"stride {s}: random, {len(pr('random', s))} seeds", pr("random", s))
            for cs, thr in cos_specs:
                if cs == s:
                    line(f"stride {s}: cosine, thr {thr:.4f}", pr("cosine", s, thr))
            line(f"stride {s}: ORACLE (upper bound)", pr("oracle", s))
        for cs, thr in cos_specs:
            if cs == 0:
                line(f"cosine, thr {thr:.4f}", pr("cosine", 0, thr))

        print("\nrecall per class (mean over variants):")
        print(f"{'sampler':<36}" + "".join(f"{c:>9}" for c in CLASSES))

        def rline(name, rs):
            if rs:
                print(f"{name:<36}" + "".join(f"{np.mean([r['recall_' + c] for r in rs]):>9.2f}"
                                              for c in CLASSES))
        rline("all frames", pr("all"))
        for s in strides:
            rline(f"stride {s}: uniform", pr("uniform", s))
            rline(f"stride {s}: random", pr("random", s))
            for cs, thr in cos_specs:
                if cs == s:
                    rline(f"stride {s}: cosine", pr("cosine", s, thr))

    report("logreg", "RESULTS: mean of kept frames + logistic regression (ignores frame order)")
    if args.temporal:
        report("temporal", "RESULTS: temporal model on kept frames (video-level, uses frame order)")

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "results.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {path} ({len(rows)} rows)")
    return rows


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default="cls_out_v2")
    ap.add_argument("--cache", default=None, help="frame-embedding cache folder")
    ap.add_argument("--per-class", type=int, default=150,
                    help="max clips per class (0 = all). 40 is a quick first run")
    ap.add_argument("--strides", default="3,5,10,30")
    ap.add_argument("--seeds", type=int, default=20, help="random-sampler seeds (logreg)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--C", type=float, default=1.0, help="logistic regression C (untuned)")
    ap.add_argument("--cosine", default="auto",
                    help="auto = one threshold per stride matching its budget; "
                         "none; or a comma list of thresholds, e.g. 0.99,0.97")
    ap.add_argument("--oracle", action="store_true", help="also run the oracle upper bound")
    ap.add_argument("--temporal", action="store_true",
                    help="also run the video-level temporal model (needs torch; slower)")
    ap.add_argument("--temporal-seeds", type=int, default=3,
                    help="random-sampler seeds for the temporal model")
    ap.add_argument("--epochs", type=int, default=40, help="temporal model epochs (fixed)")
    ap.add_argument("--videos", default=None, help="comma list, e.g. cholec80_09,cholec80_19")
    ap.add_argument("--embedder", default="siglip", choices=["siglip", "fake"])
    ap.add_argument("--model", default="google/siglip-base-patch16-224")
    ap.add_argument("--device", default="auto", help="auto / cuda / cpu")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0, help="clip subset + fold assignment")
    ap.add_argument("--dry-run", action="store_true", help="count clips only; no decoding")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    only = set(args.videos.split(",")) if args.videos else None
    clips, missing, other = find_clips(args.root, only)
    print(f"annotated clips with a matching mp4: {len(clips)} "
          f"(json without mp4: {missing}, other action labels: {other})")
    if not clips:
        sys.exit("no clips found - check --root and that <name>.mp4 sits next to annotation/")
    chosen = cap_per_class(clips, args.per_class, args.seed)
    print("chosen per class:", {c: sum(x["label"] == c for x in chosen) for c in CLASSES},
          "| videos:", len({x["video"] for x in chosen}))
    if args.dry_run:
        return

    if args.embedder == "fake":
        embedder = FakeEmbedder()
    else:
        embedder = SiglipEmbedder(args.model, args.device, args.batch_size)
    cache = args.cache or f"emb_cache_{embedder.name}"
    print("embedding every frame of the chosen clips (cached in", cache + ") ...")
    E, chosen = embed_clips(chosen, embedder, cache)
    if not E:
        sys.exit("no clip could be decoded and embedded - see the 'skipped' lines above")
    y = np.array([CLASSES.index(c["label"]) for c in chosen])
    groups = np.array([c["video"] for c in chosen])
    print(f"{len(E)} clips, {sum(len(e) for e in E)} frames, "
          f"median clip length {int(np.median([len(e) for e in E]))} frames")
    evaluate(E, y, groups, chosen, args)


if __name__ == "__main__":
    main()
