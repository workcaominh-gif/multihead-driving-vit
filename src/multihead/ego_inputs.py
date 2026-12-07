"""Ego-state inputs for the FCW student, computed from the video by comma.ai openpilot (v0.11.0 driving_vision, MIT).

Question: does the frozen ViT-S student (student_vits_kd.pt) score better on the Nexar test, with fewer false alarms,
when a small head also sees our speed, acceleration, turn rate, openpilot's path and lead car?
Training clips carry no telemetry, so every input comes from the video the same way the app computes it on the phone
(OpenpilotModel.swift: narrow 910 px / wide 455 px virtual views, the frame now and 0.2 s before, pose = speed + rates).

  python ego_inputs.py extract    --data work/nexar --split OUT/split.json --out OUT/ego      # openpilot per cached frame
  python ego_inputs.py speedcheck --cache work/clips224 --ego OUT/ego --out OUT/ego          # shortcut risk (trap 2)
  python ego_inputs.py features   --cache work/clips224 --weights OUT/student_vits_kd.pt --out OUT/ego
  python ego_inputs.py train      --cache work/clips224 --ego OUT/ego --data work/nexar --out OUT/ego

Frames are exactly the student's: the same rows (fcw_student.train_rows / test_rows) and the same frame indices
(decode_rgb's rule), so ego row k belongs to cached frame k. Camera: focal = 0.625 x width (800 px at 1280, about 77°
horizontal field of view; Nexar does not publish its intrinsics) and the horizon at mid-height; both are assumptions,
the same for every clip.
"""

import argparse
import base64
import hashlib
import json
import pickle
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, "work")
import fcw_student as S  # noqa: E402

OP_URL = "https://media.githubusercontent.com/media/commaai/openpilot/v0.11.0/selfdrive/modeld/models/driving_vision.onnx"
X_IDXS = np.array([192 * (i / 32) ** 2 for i in range(33)])
NAMES = ["speed", "speed_logstd", "yaw_rate", "lat_speed", "path_10m", "path_48m", "path_108m", "lane_width_10m",
         "lane_prob", "lead_prob", "lead_x", "lead_v", "lead_a", "edge_gap_10m"]
F = len(NAMES)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- openpilot

def maps(W, H, fm, cxm, cym, focal, horizon=0.5):
    import cv2  # noqa: F401
    th = np.arctan((horizon * H - H / 2) / focal)
    c, s = np.cos(th), np.sin(th)
    u, v = np.meshgrid(np.arange(512.0), np.arange(256.0))
    x, y = (u - cxm) / fm, (v - cym) / fm
    yy, zz = y * c + s, -y * s + c
    return (W / 2 + focal * x / zz).astype(np.float32), (H / 2 + focal * yy / zz).astype(np.float32)


def pack(bgr, m):
    import cv2
    img = cv2.remap(bgr, m[0], m[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV_I420)
    y = yuv[:256]
    return np.stack([y[0::2, 0::2], y[0::2, 1::2], y[1::2, 0::2], y[1::2, 1::2],
                     yuv[256:320].reshape(128, 256), yuv[320:384].reshape(128, 256)])


def decode(o, sl):
    sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    def mdn(name, shape):
        raw = o[sl[name]]; n = raw.size // 2
        return raw[:n].reshape(shape), np.exp(np.clip(raw[n:2 * n], -20, 11)).reshape(shape)
    lanes, _ = mdn("lane_lines", (4, 33, 2)); lane_p = sig(o[sl["lane_lines_prob"]])[1::2]
    edges, _ = mdn("road_edges", (2, 33, 2))
    lead, _ = mdn("lead", (3, 6, 4)); lead_p = sig(o[sl["lead_prob"]])
    pose, pose_std = mdn("pose", (6,))
    centre = (lanes[1, :, 0] + lanes[2, :, 0]) / 2
    at = lambda arr, d: float(np.interp(d, X_IDXS, arr))  # noqa: E731
    return [pose[0], np.log(pose_std[0] + 1e-6), pose[5], pose[1],
            at(centre, 10), at(centre, 48), at(centre, 108), at(lanes[2, :, 0] - lanes[1, :, 0], 10),
            float(min(lane_p[1], lane_p[2])), float(lead_p[0]), lead[0, 0, 0], lead[0, 0, 2], lead[0, 0, 3],
            at(edges[1, :, 0] - edges[0, :, 0], 10)]


def frame_indices(path, end, n):
    """decode_rgb's rule: (fps, wanted frame indices in order)."""
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(3)), int(cap.get(4))
    cap.release()
    if isinstance(end, tuple):
        _, index, count = end
        rng = random.Random(int(hashlib.sha256(f"{Path(path).stem}:{index}".encode()).hexdigest()[:8], 16))
        duration = total / fps
        lo, hi = max(n / S.FPS + 0.3, index * duration / count), (index + 1) * duration / count - 0.2
        end = rng.uniform(lo, hi) if hi > lo else duration - 0.2
    last = total - 1 if end is None else max(0, min(total - 1, int(round(end * fps))))
    want = sorted({int(round(last - k * fps / S.FPS)) for k in range(n) if last - k * fps / S.FPS >= 0})
    return fps, want, W, H


def packed_clip(row):
    """Per wanted frame: (narrow old+new, wide old+new) packed inputs, or None."""
    import cv2
    fps, want, W, H = frame_indices(row["path"], row["end"], row["n"])
    if len(want) < S.FRAMES:
        return None
    back = int(round(0.2 * fps))
    need = sorted(set(want) | {max(0, w - back) for w in want})
    f = 0.625 * W
    N, Wd = maps(W, H, 910, 256, 47.6, f), maps(W, H, 455, 256, 151.8, f)
    cap = cv2.VideoCapture(row["path"]); cap.set(cv2.CAP_PROP_POS_FRAMES, need[0])
    got, at, wanted = {}, need[0], set(need)
    while at <= need[-1]:
        ok, bgr = cap.read()
        if not ok:
            break
        if at in wanted:
            got[at] = (pack(bgr, N), pack(bgr, Wd))
        at += 1
    cap.release()
    out = []
    for w in want:
        if w not in got:
            break
        old = got.get(max(0, w - back), got[w])
        out.append((np.concatenate([old[0], got[w][0]])[None], np.concatenate([old[1], got[w][1]])[None]))
    return out if len(out) >= S.FRAMES else None


def extract(a):
    import onnx
    import onnxruntime as ort
    import urllib.request
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model = Path("work/driving_vision.onnx")
    if not model.exists():
        urllib.request.urlretrieve(OP_URL, model)
    meta = {p.key: p.value for p in onnx.load(str(model)).metadata_props}
    sl = pickle.loads(base64.b64decode(meta["output_slices"]))
    sess = ort.InferenceSession(str(model), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    log("openpilot on", sess.get_providers()[0])
    split = json.load(open(a.split))
    rows = S.train_rows(a.data, split) + S.test_rows(a.data)
    if a.limit:
        random.Random(0).shuffle(rows); rows = rows[: a.limit]
    done_file = out / "ego.json"
    ego = json.loads(done_file.read_text()) if done_file.exists() else {}
    todo = [r for r in rows if f"{r['split']}_{r['id']}_{r['index']}" not in ego]
    log(f"clips: {len(rows)}, to do: {len(todo)}")
    started = time.time()
    with ThreadPoolExecutor(a.workers) as pool:
        for s in range(0, len(todo), 64):
            chunk = todo[s:s + 64]
            for r, frames in zip(chunk, pool.map(packed_clip, chunk)):
                key = f"{r['split']}_{r['id']}_{r['index']}"
                if frames is None:
                    ego[key] = None; continue
                rowsF = []
                for img, big in frames:
                    o = sess.run(None, {"img": img, "big_img": big})[0][0].astype(np.float32)
                    rowsF.append([float(v) for v in decode(o, sl)])
                ego[key] = rowsF
            done = min(s + 64, len(todo)); rate = done / (time.time() - started)
            log(f"{done}/{len(todo)} clips, {rate:.2f}/s, {(len(todo) - done) / max(rate, 1e-9) / 60:.0f} min left")
            if done % 320 < 64 or done == len(todo):
                done_file.write_text(json.dumps(ego))
    done_file.write_text(json.dumps(ego))
    log("saved", done_file)


# ----------------------------------------------------------------------------- windows

def load(cache, ego_dir, parts):
    ego = json.loads((Path(ego_dir) / "ego.json").read_text())
    clips = {}
    for p in parts:
        cs = []
        for c in S.load_cache(cache, p):
            e = ego.get(f"{c['split']}_{c['id']}_{c['index']}")
            if e is not None and len(e) == c["frames"]:
                c["ego"] = np.asarray(e, np.float32); cs.append(c)
        clips[p] = cs
    return clips


def summary(e, end):
    """The 16-frame window ending at `end`: last and mean of each input, speed slope (acceleration, m/s^2),
    lead-distance slope (closing, m/s), largest |turn rate|."""
    w = e[[max(0, end - S.FRAMES + 1 + j) for j in range(S.FRAMES)]]
    t = np.arange(S.FRAMES) / S.FPS
    slope = lambda v: float(np.polyfit(t, v, 1)[0])  # noqa: E731
    return np.r_[w[-1], w.mean(0), slope(w[:, 0]), slope(w[:, 10]), np.abs(w[:, 2]).max()].astype(np.float32)


SUMMARY = [f"{n}_last" for n in NAMES] + [f"{n}_mean" for n in NAMES] + ["accel", "lead_closing", "yaw_abs_max"]


def speedcheck(a):
    """Does any ego input alone separate the classes? AUC far from 0.5 = the head could learn a shortcut."""
    from sklearn.metrics import roc_auc_score
    clips = load(a.cache, a.ego, ["train", "val", "test", "test-public", "test-private"])
    report = {}
    # 1. Training windows as the student is trained: late collision windows vs normal-driving windows.
    tr = clips["train"] + clips["val"]
    pos = [summary(c["ego"], e) for c, ends, y, _ in S._plan(tr) if y == 1 for e in ends[-1:]]
    neg = [summary(c["ego"], c["frames"] - 1) for c in tr if c["label"] == 0]
    # 2. The official test as it is scored: each clip's last frame.
    te = clips["test-public"] + clips["test-private"]
    tp = [summary(c["ego"], c["frames"] - 1) for c in te if c["label"] == 1]
    tn = [summary(c["ego"], c["frames"] - 1) for c in te if c["label"] == 0]
    for name, P, N in (("train late-vs-normal", pos, neg), ("official test", tp, tn)):
        P, N = np.array(P), np.array(N)
        y = np.r_[np.ones(len(P)), np.zeros(len(N))]
        rows = {}
        for k, f in enumerate(SUMMARY):
            x = np.r_[P[:, k], N[:, k]]
            auc = roc_auc_score(y, x)
            rows[f] = dict(auc=round(float(max(auc, 1 - auc)), 3), pos_median=round(float(np.median(P[:, k])), 2),
                           neg_median=round(float(np.median(N[:, k])), 2))
        report[name] = dict(n_pos=len(P), n_neg=len(N), inputs=rows)
        top = sorted(rows.items(), key=lambda kv: -kv[1]["auc"])[:8]
        log(f"== {name}: {len(P)} collision / {len(N)} normal; strongest single inputs (AUC, median collision vs normal):")
        for f, r in top:
            log(f"   {f:18s} AUC {r['auc']:.3f}   {r['pos_median']:8.2f} vs {r['neg_median']:8.2f}")
        sp = rows["speed_last"]
        log(f"   speed (km/h) median collision {sp['pos_median'] * 3.6:.0f} vs normal {sp['neg_median'] * 3.6:.0f}, AUC {sp['auc']:.3f}")
    (Path(a.out) / "speedcheck.json").write_text(json.dumps(report, indent=1))
    log("saved", Path(a.out) / "speedcheck.json")


# ----------------------------------------------------------------------------- student features, heads

def features(a):
    """Pooled ViT-S features (384) of every window the heads use, from the frozen student."""
    import torch
    clips = {p: S.load_cache(a.cache, p) for p in ["train", "val", "test", "test-public", "test-private"]}
    device = torch.device("cuda")
    model = S.Student(None, code_dir="work").to(device)
    model.load_state_dict(torch.load(a.weights, map_location=device))
    model.eval()
    items = [(c, e) for p in clips for c in clips[p] for e in range(S.FRAMES - 1, c["frames"])]
    log(f"windows: {len(items)}")
    feats, arrays, started = {}, {}, time.time()
    with torch.no_grad():
        for s in range(0, len(items), 64):
            part = items[s:s + 64]
            x = np.stack([S._window(arrays.setdefault(c["array"], np.load(c["array"], mmap_mode="r")), e) for c, e in part])
            with torch.autocast("cuda"):
                f = model.features(S.prep(torch.from_numpy(x).to(device))).float().cpu().numpy()
            for (c, e), v in zip(part, f):
                feats[f"{c['split']}_{c['id']}_{c['index']}|{e}"] = v.astype(np.float16)
            if (s // 64) % 100 == 0:
                rate = (s + len(part)) / (time.time() - started)
                log(f"{s + len(part)}/{len(items)} windows, {rate:.0f}/s, {(len(items) - s) / rate / 60:.0f} min left")
    keys = list(feats)
    np.savez(Path(a.out) / "student_features.npz", keys=np.array(keys), feats=np.stack([feats[k] for k in keys]))
    log("saved", Path(a.out) / "student_features.npz")


def train(a):
    """Three heads on the same windows: video only, video + ego, ego only. Best epoch by validation mAP;
    then the official Nexar test (fcw_student.official)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    from sklearn.metrics import average_precision_score, roc_auc_score
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    clips = load(a.cache, a.ego, ["train", "val", "test", "test-public", "test-private"])
    z = np.load(Path(a.out) / "student_features.npz")
    index = {k: i for i, k in enumerate(z["keys"])}
    FE = z["feats"].astype(np.float32)
    key = lambda c, e: f"{c['split']}_{c['id']}_{c['index']}|{e}"  # noqa: E731

    def rows(items):
        v = np.stack([FE[index[key(c, e)]] for c, e in items])
        g = np.stack([summary(c["ego"], e) for c, e in items])
        return v, g

    plan = S._plan(clips["train"])
    tr = [(c, e, y, d) for c, ends, y, d in plan for e in ends]
    Vtr, Gtr = rows([(c, e) for c, e, _, _ in tr])
    Ytr = np.array([y for _, _, y, _ in tr], np.float32)
    # Each clip-label group contributes its draws per epoch, spread over its windows (as train_student samples).
    Wtr = np.array([d / len(ends) for c, ends, y, d in plan for _ in ends], np.float32)
    mu, sd = Gtr.mean(0), Gtr.std(0) + 1e-6
    vm, vs = Vtr.mean(0), Vtr.std(0) + 1e-6
    norm = lambda v, g: (np.clip((v - vm) / vs, -6, 6), np.clip((g - mu) / sd, -6, 6))  # noqa: E731

    def val_sets(cs):
        neg = [(c, c["frames"] - 1) for c in cs if c["label"] == 0]
        cuts = {cut: [(c, S._frame_at(c, cut)) for c in cs if c["label"] == 1] for cut in (0.5, 1.0, 1.5)}
        return neg, cuts

    class Head(nn.Module):
        def __init__(self, use_v, use_g):
            super().__init__()
            self.use_v, self.use_g = use_v, use_g
            n = (384 if use_v else 0) + (len(SUMMARY) + 1 if use_g else 0)
            self.net = nn.Sequential(nn.Linear(n, 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, 1))

        def forward(self, v, g, drop=0.0):
            parts = []
            if self.use_v: parts.append(v)
            if self.use_g:
                keep = (torch.rand(len(g), 1, device=g.device) >= drop).float()
                parts += [g * keep, keep]  # the flag tells the head when the ego inputs are hidden
            return self.net(torch.cat(parts, 1)).reshape(-1)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    T = lambda x: torch.from_numpy(np.asarray(x, np.float32)).to(dev)  # noqa: E731
    v_tr, g_tr = norm(Vtr, Gtr)
    vneg, vcuts = val_sets(clips["val"])

    def score(head, items):
        if not items: return np.zeros(0)
        v, g = norm(*rows(items))
        head.eval()
        with torch.no_grad():
            return torch.sigmoid(head(T(v), T(g))).cpu().numpy()

    def val_metrics(head, neg, cuts):
        n = score(head, neg); aps, aucs = [], []
        for cut, items in cuts.items():
            p = score(head, items); y = np.r_[np.ones(len(p)), np.zeros(len(n))]; s = np.r_[p, n]
            aps.append(average_precision_score(y, s)); aucs.append(roc_auc_score(y, s))
        return float(np.mean(aps)), float(np.mean(aucs))

    report = {}
    te = clips["test-public"] + clips["test-private"]
    for name, use_v, use_g in (("video", True, False), ("video+ego", True, True), ("ego", False, True)):
        head = Head(use_v, use_g).to(dev)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
        best, state = -1, None
        for epoch in range(a.epochs):
            head.train()
            order = np.random.permutation(len(Ytr))
            for s in range(0, len(order), 512):
                i = order[s:s + 512]
                logit = head(T(v_tr[i]), T(g_tr[i]), drop=0.3 if (use_v and use_g) else 0.0)
                loss = (Fn.binary_cross_entropy_with_logits(logit, T(Ytr[i]), reduction="none") * T(Wtr[i])).sum() / T(Wtr[i]).sum()
                opt.zero_grad(); loss.backward(); opt.step()
            m, auc = val_metrics(head, vneg, vcuts)
            if m > best:
                best, state, best_epoch = m, {k: v.clone() for k, v in head.state_dict().items()}, epoch + 1
        head.load_state_dict(state)
        hneg, hcuts = val_sets(clips["test"])
        held = val_metrics(head, hneg, hcuts)
        scores = dict(zip([c["id"] for c in te], map(float, score(head, [(c, c["frames"] - 1) for c in te]))))
        row = S.official(scores, a.data + "/solution.csv")
        row.update(val_mAP=round(best, 4), best_epoch=best_epoch, heldout_mAP=round(held[0], 4), heldout_AUC=round(held[1], 4))
        report[name] = {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
        torch.save(state, Path(a.out) / f"head_{name.replace('+', '_')}.pt")
        log(name, json.dumps(report[name]))
    (Path(a.out) / "heads_report.json").write_text(json.dumps(report, indent=1))
    log("saved", Path(a.out) / "heads_report.json")


# ----------------------------------------------------------------------------- end-to-end fine-tune with the inputs

LATERAL = [k for base in (0, F) for k in (base + 2, base + 3, base + 4, base + 5, base + 6)]  # flip with the picture


def finetune(a):
    """The baseline student recipe (fcw_ssl.distill = notebook cell 3.6: K710 ViT-S init, BADAS-Open soft labels at
    T = 4 with alpha 0.6, hard labels only for the last 25 % of steps, batch 8, lr 3e-4, LLRD 0.75, 2 warm-up epochs,
    cosine, flip + photometric, best epoch by validation mAP) with one change: the head sees the pooled video features
    AND the ego summary (projected to 32), the ego inputs hidden for 30 % of the samples (plus a flag), and lateral
    inputs negated when the picture is flipped. Resumable: a checkpoint on Drive after every epoch; `--stop-after`
    ends this run after that many epochs (two runs of 10 for the 1-hour cap)."""
    import math
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    from huggingface_hub import hf_hub_download
    from sklearn.metrics import average_precision_score, roc_auc_score
    import os
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    out = Path(a.out); dev = torch.device("cuda")
    clips = load(a.cache, a.ego, ["train", "val", "test-public", "test-private"])
    log({p: (len(c), sum(x["label"] for x in c)) for p, c in clips.items()})
    G = {}
    for p in clips:
        for c in clips[p]:
            for e in range(S.FRAMES - 1, c["frames"]):
                G[(c["split"], c["id"], c["index"], e)] = summary(c["ego"], e)
    gk = lambda c, e: G[(c["split"], c["id"], c["index"], e)]  # noqa: E731
    tr_g = np.stack([gk(c, e) for c in clips["train"] for e in range(S.FRAMES - 1, c["frames"])])
    mu, sd = tr_g.mean(0), tr_g.std(0) + 1e-6

    class EgoStudent(nn.Module):
        def __init__(self, init):
            super().__init__()
            self.s = S.Student(init, code_dir="work")
            self.register_buffer("mu", torch.tensor(mu)); self.register_buffer("sd", torch.tensor(sd))
            self.ego = nn.Sequential(nn.Linear(len(SUMMARY) + 1, 64), nn.GELU(), nn.Linear(64, 32), nn.GELU())
            self.head = nn.Linear(384 + 32, 1)
            nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

        def forward(self, x, g, drop=0.0):
            v = self.s.features(x)
            g = ((g - self.mu) / self.sd).clamp(-6, 6)
            keep = (torch.rand(len(g), 1, device=g.device) >= drop).float()
            return self.head(torch.cat([v, self.ego(torch.cat([g * keep, keep], 1))], 1)).reshape(-1)

        def groups(self, lr):
            gs = self.s.groups(lr)
            gs.append(dict(params=list(self.ego.parameters()) + list(self.head.parameters()), lr=lr, weight_decay=0.05))
            return gs

    init = hf_hub_download("OpenGVLab/VideoMAE2", "distill/vit_s_k710_dl_from_giant.pth", local_dir="work/videomae2")
    model = EgoStudent(init).to(dev)
    model.s.net.with_cp = True
    log(f"init: tensors loaded {model.s.loaded}")
    soft_json = json.load(open(Path(a.drive) / "teacher_soft_train.json"))
    soft = {(k.split("|")[0], int(k.split("|")[1]), int(k.split("|")[2])): v for k, v in soft_json.items()}
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    plan = S._plan(clips["train"])
    plan = [(c, [e for e in ends if (c["id"], c["index"], e) in soft] or ends, y, d) for c, ends, y, d in plan]
    arrays = {c["array"]: np.load(c["array"], mmap_mode="r") for p in clips for c in clips[p]}
    opt = torch.optim.AdamW(model.groups(a.lr))
    batch, epochs, warmup, alpha, T = a.batch, a.epochs, 2, 0.6, 4.0
    steps_epoch = math.ceil(sum(p[3] for p in plan) / batch); total = epochs * steps_epoch
    peak = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler()
    ck, best_file = out / f"{a.name}_ckpt.pt", out / f"{a.name}.pt"
    state = dict(epoch=0, step=0, best=-1.0, best_epoch=0, history=[])
    if ck.exists():
        c = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); scaler.load_state_dict(c["scaler"])
        state = c["state"]; random.setstate(c["py_rng"]); np.random.set_state(c["np_rng"]); torch.set_rng_state(c["torch_rng"].cpu())
        log(f"resumed after epoch {state['epoch']} (best val mAP {state['best']:.4f} at epoch {state['best_epoch']})")

    def prep_train(x, g):
        x = x.float() / 255
        flip = torch.rand(x.shape[0], device=x.device) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1, 1), torch.flip(x, dims=[3]), x)
        x = S.photometric(x)
        g = g.clone(); g[:, LATERAL] = torch.where(flip.view(-1, 1), -g[:, LATERAL], g[:, LATERAL])
        return ((x - S.MEAN.to(x.device)) / S.STD.to(x.device)).permute(0, 4, 1, 2, 3), g

    @torch.no_grad()
    def score(items, bs=32):
        model.eval(); outv = []
        for s in range(0, len(items), bs):
            part = items[s:s + bs]
            x = torch.from_numpy(np.stack([S._window(arrays[c["array"]], e) for c, e in part])).to(dev)
            g = torch.from_numpy(np.stack([gk(c, e) for c, e in part])).to(dev)
            with torch.autocast("cuda"):
                outv.append(torch.sigmoid(model(S.prep(x), g).float()).cpu().numpy())
        return np.concatenate(outv)

    def validate(cs):
        neg = score([(c, c["frames"] - 1) for c in cs if c["label"] == 0]); aps, aucs = [], []
        for cut in (0.5, 1.0, 1.5):
            pos = score([(c, S._frame_at(c, cut)) for c in cs if c["label"] == 1])
            y, s = np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]
            aps.append(average_precision_score(y, s)); aucs.append(roc_auc_score(y, s))
        return float(np.mean(aps)), float(np.mean(aucs))

    started, run_epochs = time.time(), 0
    while state["epoch"] < epochs and run_epochs < a.stop_after:
        epoch = state["epoch"]; model.train()
        samples = [(c, random.choice(ends), y) for c, ends, y, d in plan for _ in range(d)]
        random.shuffle(samples); running = 0.0
        for s in range(0, len(samples), batch):
            part, step = samples[s:s + batch], state["step"]
            scale = ((step + 1) / (warmup * steps_epoch) if step < warmup * steps_epoch else
                     0.5 * (1 + math.cos(math.pi * (step - warmup * steps_epoch) / max(1, total - warmup * steps_epoch))))
            for gr, p in zip(opt.param_groups, peak):
                gr["lr"] = p * max(scale, 0.01)
            x = torch.from_numpy(np.stack([S._window(arrays[c["array"]], e) for c, e, _ in part])).to(dev)
            g = torch.from_numpy(np.stack([gk(c, e) for c, e, _ in part])).to(dev)
            y = torch.tensor([v for _, _, v in part], device=dev)
            x, g = prep_train(x, g)
            with torch.autocast("cuda"):
                z = model(x, g, drop=0.3).float()
                loss = Fn.binary_cross_entropy_with_logits(z, y)
                if step < 0.75 * total:
                    p_t = torch.tensor([soft.get((c["id"], c["index"], e), v) for c, e, v in part], device=dev).clamp(1e-4, 1 - 1e-4)
                    z_t = torch.log(p_t) - torch.log1p(-p_t)
                    q_t, q_s = torch.sigmoid(z_t / T), torch.sigmoid(z / T)
                    kl = q_t * (torch.log(q_t) - torch.log(q_s.clamp(1e-6))) + (1 - q_t) * (torch.log1p(-q_t) - torch.log((1 - q_s).clamp(1e-6)))
                    loss = (1 - alpha) * loss + alpha * T ** 2 * kl.mean()
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); scaler.step(opt); scaler.update()
            running += loss.item() * len(part); state["step"] += 1
        m, auc = validate(clips["val"])
        state["epoch"] += 1; run_epochs += 1
        state["history"].append(dict(epoch=state["epoch"], loss=round(running / len(samples), 4), val_mAP=round(m, 4), val_AUC=round(auc, 4)))
        if m > state["best"]:
            state.update(best=m, best_epoch=state["epoch"]); torch.save(model.state_dict(), best_file)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), state=state,
                        py_rng=random.getstate(), np_rng=np.random.get_state(), torch_rng=torch.get_rng_state()), ck)
        log(f"{a.name} epoch {state['epoch']}/{epochs} loss {running / len(samples):.4f} val mAP {m:.4f} AUC {auc:.4f} "
            f"| best {state['best']:.4f} @ {state['best_epoch']} | {(time.time() - started) / 60:.1f} min this run")
    if state["epoch"] >= epochs:
        model.load_state_dict(torch.load(best_file, map_location=dev))
        te = clips["test-public"] + clips["test-private"]
        vals = score([(c, c["frames"] - 1) for c in te])
        scores = {c["id"]: float(v) for c, v in zip(te, vals)}
        json.dump(scores, open(out / f"{a.name}_test.json", "w"))
        row = S.official(scores, a.data + "/solution.csv")
        row.update(best_epoch=state["best_epoch"], val_mAP=round(state["best"], 4), history=state["history"])
        (out / f"report_{a.name}.json").write_text(json.dumps(row, indent=1))
        log("FINAL " + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items() if k != "history"}))
    else:
        log(f"stopped after epoch {state['epoch']} of {epochs}; run again to resume")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("--data", default="work/nexar"); e.add_argument("--split", required=True)
    e.add_argument("--out", required=True); e.add_argument("--workers", type=int, default=8); e.add_argument("--limit", type=int, default=0)
    s = sub.add_parser("speedcheck"); s.add_argument("--cache", default="work/clips224"); s.add_argument("--ego", required=True); s.add_argument("--out", required=True)
    f = sub.add_parser("features"); f.add_argument("--cache", default="work/clips224"); f.add_argument("--weights", required=True); f.add_argument("--out", required=True)
    t = sub.add_parser("train"); t.add_argument("--cache", default="work/clips224"); t.add_argument("--ego", required=True)
    t.add_argument("--data", default="work/nexar"); t.add_argument("--out", required=True); t.add_argument("--epochs", type=int, default=40)
    ft = sub.add_parser("finetune"); ft.add_argument("--cache", default="work/clips224"); ft.add_argument("--ego", required=True)
    ft.add_argument("--data", default="work/nexar"); ft.add_argument("--drive", required=True); ft.add_argument("--out", required=True)
    ft.add_argument("--name", default="student_vits_kd_ego"); ft.add_argument("--epochs", type=int, default=20)
    ft.add_argument("--stop-after", type=int, default=10); ft.add_argument("--batch", type=int, default=8); ft.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()
    {"extract": extract, "speedcheck": speedcheck, "features": features, "train": train, "finetune": finetune}[a.cmd](a)
