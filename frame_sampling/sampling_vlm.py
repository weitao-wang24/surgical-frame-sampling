"""
Uniform vs. random vs. cosine frame sampling, judged by a REAL VLM (zero-shot).

WHAT THIS DOES
--------------
Same 595 Cholec80 clips and the same samplers as sampling_classification.py.
For every clip and every sampler, the kept frames are given to a
vision-language model (default Qwen3-VL-4B-Instruct) IN TIME ORDER, with the
question "which action: dissect, grasp, clip or cut?". The one-word answer is
the prediction. No training, so there is no train/test split: all 595 clips are
test clips.

SAMPLERS (for each stride s, default 3, 5, 10, 30)
  uniform   every s-th frame (offset 0)
  random    the same number of frames, chosen at random (--seeds seeds;
            seed 0 picks exactly the frames v2's random seed 0 picked)
  cosine    near-duplicate frames skipped; threshold calibrated so it keeps
            the same average number of frames as uniform (needs the SigLIP
            cache from v2, emb_cache_siglip)

READ THE NUMBERS WITH CARE
  * Zero-shot: the VLM never saw labelled examples. Its score answers "how well
    does an off-the-shelf VLM name the action from these frames", not "how well
    can a model be trained to".
  * Check the predicted-label distribution printed at the end: a VLM that
    answers "dissect" for everything gets a high count but a macro-F1 near 0.25.
  * Frames are passed as an ordered list of images (Qwen-VL's multi-image input),
    at 224 x 224.
  * With 595 clips the score is uncertain by about +-0.02.

USAGE
    python sampling_vlm.py --per-class 10 --strides 10 --out vlm_test   # quick test
    nohup python sampling_vlm.py > run_vlm.log 2>&1 &                    # full run
It saves every answer as it goes (predictions.csv) and resumes if restarted.
"""

import argparse
import csv
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sampling_classification as base  # noqa: E402

CLASSES = base.CLASSES
PROMPT = ("These are {n} frames from a short laparoscopic cholecystectomy video clip, "
          "shown in time order. Which surgical action does the instrument perform in this "
          "clip: dissect, grasp, clip, or cut? Answer with exactly one word: "
          "dissect, grasp, clip, or cut.")


def parse(text):
    """First action word in the answer -> class index, or -1 if none."""
    t = text.lower()
    hits = [(t.find(c), k) for k, c in enumerate(CLASSES) if c in t]
    return min(hits)[1] if hits else -1


class QwenVL:
    def __init__(self, model_id):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        print(f"loading {model_id} ...")
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda").eval()

    def _answer(self, frames):
        from PIL import Image
        imgs = [Image.fromarray(f) for f in frames]
        content = [{"type": "image"} for _ in imgs]
        content.append({"type": "text", "text": PROMPT.format(n=len(imgs))})
        text = self.proc.apply_chat_template([{"role": "user", "content": content}],
                                             tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], images=imgs, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=8, do_sample=False)
        return self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:],
                                      skip_special_tokens=True)[0].strip()

    def __call__(self, frames):
        """Returns (answer, number of frames actually used). The GPU is shared, so on
        out-of-memory the frames are thinned (evenly) by half and the call is retried."""
        torch = self.torch
        while True:
            try:
                return self._answer(frames), len(frames)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(frames) <= 6:
                    print("  out of memory even with 6 frames: no answer for this prompt")
                    return "", 0
                keep = np.linspace(0, len(frames) - 1, len(frames) // 2).round().astype(int)
                frames = frames[keep]
                print(f"  out of memory: retrying with {len(frames)} frames")


class FakeVLM:
    """Only to test the pipeline without a model."""
    def __init__(self):
        self.rng = np.random.default_rng(0)

    def __call__(self, frames):
        return CLASSES[self.rng.integers(len(CLASSES))], len(frames)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=base.DEFAULT_ROOT)
    ap.add_argument("--per-class", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0, help="clip subset (same as v2)")
    ap.add_argument("--strides", default="3,5,10,30")
    ap.add_argument("--seeds", type=int, default=1, help="random-sampler seeds")
    ap.add_argument("--cosine", default="auto", choices=["auto", "none"])
    ap.add_argument("--cache", default="emb_cache_siglip", help="SigLIP cache from v2 (for cosine)")
    ap.add_argument("--max-frames", type=int, default=48,
                    help="most frames given to the VLM in one prompt (longer lists are thinned "
                         "evenly; the GPU is shared and has little free memory)")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--fake", action="store_true", help="no model; test the pipeline")
    ap.add_argument("--out", default="cls_out_vlm")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    clips, _, _ = base.find_clips(args.root)
    chosen = base.cap_per_class(clips, args.per_class, args.seed)
    strides = [int(s) for s in args.strides.split(",")]
    print(f"{len(chosen)} clips, strides {strides}, {args.seeds} random seed(s), cosine {args.cosine}")

    # cosine thresholds, calibrated on the SigLIP cache exactly as in v2
    EN, cos_thr = {}, {}
    if args.cosine == "auto":
        for c in chosen:
            f = os.path.join(args.cache, f"{c['video']}__{c['stem']}.npy")
            if os.path.exists(f):
                e = np.load(f).astype(np.float32)
                EN[c["stem"] + c["video"]] = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
        if len(EN) < len(chosen):
            print(f"SigLIP cache found for {len(EN)}/{len(chosen)} clips; cosine sampler skipped. "
                  f"Run v2 first or point --cache at emb_cache_siglip.")
            EN = {}
        else:
            ens = list(EN.values())
            lens = [len(e) for e in ens]
            for s in strides:
                target = float(np.mean([len(range(0, T, s)) / T for T in lens]))
                cos_thr[s] = base.calibrate_cosine(ens, target)
                print(f"  cosine threshold for stride {s}: {cos_thr[s]:.4f}")

    os.makedirs(args.out, exist_ok=True)
    pred_path = os.path.join(args.out, "predictions.csv")
    done = set()
    if os.path.exists(pred_path):
        with open(pred_path) as f:
            for r in csv.DictReader(f):
                done.add((r["video"], r["stem"], r["sampler"]))
        print(f"resuming: {len(done)} answers already saved")
    fields = ["video", "stem", "label", "sampler", "stride", "n_frames", "n_requested",
              "answer", "pred"]
    new_file = not os.path.exists(pred_path)
    fout = open(pred_path, "a", newline="")
    w = csv.DictWriter(fout, fieldnames=fields)
    if new_file:
        w.writeheader()

    vlm = FakeVLM() if args.fake else QwenVL(args.model)
    t0 = time.time()
    for i, c in enumerate(chosen):
        jobs = []
        for s in strides:
            jobs.append((f"s{s}_uniform", s, "uniform", 0))
            for seed in range(args.seeds):
                jobs.append((f"s{s}_random{seed}", s, "random", seed))
            if s in cos_thr:
                jobs.append((f"s{s}_cosine", s, "cosine", 0))
        jobs = [j for j in jobs if (c["video"], c["stem"], j[0]) not in done]
        if not jobs:
            continue
        try:
            frames = base.read_frames(c["path"])
        except Exception as ex:
            print(f"  skipped {c['video']}/{c['stem']}: {ex}")
            continue
        T = len(frames)
        for name, s, kind, seed in jobs:
            if kind == "uniform":
                idx = base.uniform_idx(T, s, 0)
            elif kind == "random":
                idx = base.random_idx(T, s, np.random.default_rng([seed, i]))
            else:
                en = EN[c["stem"] + c["video"]]
                idx = base.cosine_idx(en[:T], cos_thr[s])
            n_req = len(idx)
            if n_req > args.max_frames:                       # thin evenly, keep time order
                idx = idx[np.linspace(0, n_req - 1, args.max_frames).round().astype(int)]
            ans, n_used = vlm(frames[idx])
            w.writerow(dict(video=c["video"], stem=c["stem"], label=c["label"], sampler=name,
                            stride=s, n_frames=n_used, n_requested=n_req,
                            answer=ans.replace("\n", " "), pred=parse(ans)))
        fout.flush()
        if (i + 1) % 10 == 0 or i + 1 == len(chosen):
            print(f"  {i + 1}/{len(chosen)} clips, {time.time() - t0:.0f}s")
    fout.close()
    report(pred_path)


def report(pred_path):
    from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
    with open(pred_path) as f:
        rows = list(csv.DictReader(f))
    labels = list(range(len(CLASSES)))
    samplers = sorted({r["sampler"] for r in rows},
                      key=lambda n: (int(n.split("_")[0][1:]), n))
    print(f"\nRESULTS: zero-shot VLM, {len({(r['video'], r['stem']) for r in rows})} clips "
          f"(chance macro-F1 about 0.25)\n")
    head = (f"{'sampler':<18}{'frames':>7}{'macro-F1':>10}{'bal acc':>9}{'no answer':>11}   "
            + "".join(f"{c:>8}" for c in CLASSES) + "   predicted as (dissect/grasp/clip/cut)")
    print(head)
    print("-" * len(head))
    for sm in samplers:
        rs = [r for r in rows if r["sampler"] == sm]
        y = np.array([CLASSES.index(r["label"]) for r in rs])
        p = np.array([int(r["pred"]) for r in rs])
        f1 = f1_score(y, p, average="macro", labels=labels)
        ba = balanced_accuracy_score(y, p)
        rec = recall_score(y, p, average=None, labels=labels)
        dist = "/".join(str(int(np.sum(p == k))) for k in labels)
        nfr = np.median([int(r["n_frames"]) for r in rs])
        print(f"{sm:<18}{nfr:>7.0f}{f1:>10.3f}{ba:>9.3f}{int(np.sum(p < 0)):>11}   "
              + "".join(f"{x:>8.2f}" for x in rec) + f"   {dist}")
    print("\n(columns dissect..cut = recall per class; 'frames' = median frames per clip)")
    thin = sum(int(r["n_requested"]) > int(r["n_frames"]) for r in rows)
    print(f"prompts where the frame list was thinned (frame cap or out-of-memory): "
          f"{thin} of {len(rows)}")


if __name__ == "__main__":
    main()
