"""ONE multitask run: gen0 ViT-S student (encoder UNFROZEN, existing risk head and loss kept) + all Hydra heads, trained jointly on
  stage 1  BDD100K human labels   (KeyframeClips: det / lane / drivable as static clips; MOTClips: real motion, human tracks, looming)
  stage 2  VN pseudo-labels       (PseudoWindows: shards from pseudo_label.py + the raw video)
  replay   original VN risk clips (RiskReplay: the cached 224 px clips of vn_finetune, hard BCE exactly as fcw_student.train_student)
mixed per batch by --mix. docs/hydra_plan.md sections 4 and 8.

KEEPING THE RISK HEAD. Unfreezing the encoder can move it. Three guards: (1) RiskReplay batches keep the risk BCE alive;
(2) a frozen copy of gen0 at 224 px anchors the risk logit on EVERY sample (MSE, --anchor-weight 0.5; the 256 px input is resized down
for the anchor); (3) per-epoch risk validation with fcw_student.validate on the same clips, logged next to the head metrics. If
risk AP drops by more than --risk-tolerance (0.005 = the loop gate) the epoch is flagged in metrics.jsonl (the run continues).

PER-HEAD VALIDATION every epoch (metrics.jsonl, one json line per epoch + a printed table):
  bdd/ and vn/ prefixes. det: precision / recall / F1 at IoU 0.5, conf 0.3, per road class recall; lane IoU; drivable IoU and accuracy;
  depth AbsRel and delta1 (vn only: teacher metric depth); corridor IoU; entry accuracy, any-entry recall and false-alarm rate;
  looming MAE (1/s) at box centres. The "vn/*" numbers measure agreement with the TEACHERS on held-out VN sources (5 % of sources
  by hash), which is the retire-the-old-model gate (head matches teacher), not accuracy against humans.
RESUMABLE: <run>/last.pt (model, optimiser, step, epoch, best) written atomically each epoch and every --save-every steps and mirrored to
--mirror (Drive); re-running the same command resumes. bf16 autocast on CUDA.

  python train_hydra.py --run work/hydra_run --mirror $D/hydra/run1 --checkpoint $D/jepa/vn_ft/vn_jepa_prod.pt --size 256 \
      --bdd work/bdd100k --pseudo $D/hydra/labels --raw-root $D/loop/raw --risk-cache work/vn224 --epochs 12 --steps 1500
  python train_hydra.py --selftest        CPU: tiny synthetic BDD tree + synthetic shards + random weights, 3 steps, 1 validation pass
"""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent), "work"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import bdd_dataset as BD  # noqa: E402
import heads as H  # noqa: E402
from schema import CLIP_FRAMES, LABEL_RES  # noqa: E402


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- datasets


def read_clip(path, i_end, size):
    """16 frames of the 8 fps grid ending at grid frame i_end (source frame round(i*fps/8)), squashed to size x size RGB."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i0 = max(0, i_end - CLIP_FRAMES + 1)
    at = int(round(i0 * fps / 8))
    cap.set(cv2.CAP_PROP_POS_FRAMES, at)
    out = []
    for i in range(i0, i_end + 1):
        want = int(round(i * fps / 8))
        while at < want:
            cap.grab()
            at += 1
        ok, f = cap.read()
        at += 1
        if not ok:
            break
        out.append(BD.squash(f, size))
    cap.release()
    if not out:
        raise RuntimeError(f"cannot read {path} @ {i_end}")
    while len(out) < CLIP_FRAMES:
        out.insert(0, out[0])
    return out[-CLIP_FRAMES:]


class PseudoWindows(torch.utils.data.Dataset):
    """Windows from pseudo_label.py shards. Label confidence filtering happens here: boxes >= min_conf, drivable ignore band
    (written by the labeller), entry / corridor masked when the path was unsure, windows flagged `dropped` (locked frames) never used."""

    def __init__(self, shards_dir, raw_root, size, split="train", val_frac=0.05, min_conf=0.4, limit=None, seed=0):
        self.dir, self.raw, self.size, self.min_conf, self.cache = Path(shards_dir), Path(raw_root), size, min_conf, {}
        self.files, self.items = sorted((self.dir / "shards").glob("*.npz")), []
        for fi, f in enumerate(self.files):
            src = f.name.split("__")[0]
            val = int(hashlib.sha1(src.encode()).hexdigest()[:6], 16) % 100 < val_frac * 100
            if (split == "val") != val:
                continue
            z = self._load(fi)
            for w in range(len(z["t_end"])):
                if not z["dropped"][w]:
                    self.items.append((fi, w))
        random.Random(seed).shuffle(self.items)
        if limit:
            self.items = self.items[:limit]

    def _load(self, fi):
        if fi not in self.cache:
            if len(self.cache) > 6:
                self.cache.pop(next(iter(self.cache)))
            z = np.load(self.files[fi], allow_pickle=False)
            self.cache[fi] = {k: z[k] for k in z.files}
        return self.cache[fi]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        fi, w = self.items[i]
        z = self._load(fi)
        meta = json.loads(str(z["meta"]))
        path = self.raw / f"{meta['source']}.mp4"
        if not path.exists():
            path = Path(meta.get("path", path))
        s = BD.empty_sample(self.size)
        s["video"] = BD.to_video(read_clip(path, int(round(float(z["t_end"][w]) * 8)), self.size))
        sel = (z["box_win"] == w) & (z["boxes"][:, 1] >= self.min_conf) if len(z["box_win"]) else np.zeros(0, bool)
        b = z["boxes"][sel]
        s.update(det_boxes=b[:, 3:7].astype(np.float32), det_cls=b[:, 0].astype(np.int64), det_loom=b[:, 8].astype(np.float32),
                 det_tl=np.where(b[:, 0] == 8, b[:, 9], -1).astype(np.int64), has_det=True, det_class_valid=np.ones(10, bool))
        dep = z["depth"][w].astype(np.float32)
        if (dep > 0.1).mean() > 0.5:
            s.update(depth=dep, has_depth=True)
        lane, drv = z["lane"][w].astype(np.float32) / 255.0, z["drivable"][w].astype(np.int64)
        if lane.max() > 0:
            s.update(lane=lane, has_lane=True)
        if (drv != 255).mean() > 0.3:
            s.update(drivable=drv, has_drivable=True)
        if float(z["path_conf"][w]) >= 0.3 and int(z["entry_cls"][w]) >= 0:
            s.update(corridor=z["corridor"][w].astype(np.float32) / 255.0, has_corridor=True, entry_cls=int(z["entry_cls"][w]))
        return s


class RiskReplay(torch.utils.data.Dataset):
    """Cached 224 px clips of the original risk training (fcw_student.load_cache + _plan): hard BCE labels, the existing recipe."""

    def __init__(self, cache_dir, size, parts=("train",), seed=0):
        import fcw_student as S
        self.S, self.size, clips = S, size, []
        for p in parts:
            clips += S.load_cache(cache_dir, p)
        self.samples = [(c, e, y) for c, ends, y, draws in S._plan(clips) for e in random.Random(seed).sample(ends, min(len(ends), 3)) for _ in range(draws)]
        self.arrays = {}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        c, e, y = self.samples[i]
        arr = self.arrays.setdefault(c["array"], np.load(c["array"], mmap_mode="r"))
        x = torch.from_numpy(np.ascontiguousarray(self.S._window(arr, e)))[None]
        v = self.S.prep(x, train=True)[0]
        if self.size != 224:
            v = F.interpolate(v, size=(self.size, self.size), mode="bilinear", align_corners=False)
        s = BD.empty_sample(self.size)
        s.update(video=v, risk=float(y), has_risk=True)
        return s


class Flip(torch.utils.data.Dataset):
    """Horizontal flip of video and every label (as fcw_student.prep flips for risk)."""

    def __init__(self, ds, p=0.5):
        self.ds, self.p = ds, p

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        s = self.ds[i]
        if random.random() < self.p:
            s["video"] = torch.flip(s["video"], dims=[-1])
            if len(s["det_boxes"]):
                b = s["det_boxes"].copy()
                s["det_boxes"] = np.stack([1 - b[:, 2], b[:, 1], 1 - b[:, 0], b[:, 3]], 1)
            for k in ("lane", "drivable", "depth", "corridor"):
                s[k] = np.ascontiguousarray(s[k][:, ::-1])
        return s


class MixDataset(torch.utils.data.Dataset):
    """Random draw from named datasets with weights (a batch therefore mixes human static, human motion, VN pseudo and risk replay)."""

    def __init__(self, named, weights, length):
        self.names = [n for n in named if len(named[n])]
        self.ds, self.w, self.n = [named[n] for n in self.names], [weights[n] for n in self.names], length

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        d = random.choices(self.ds, self.w)[0]
        return d[random.randrange(len(d))]


# ----------------------------------------------------------------------------- validation


def iou_boxes(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-9)


@torch.no_grad()
def evaluate(model, loader, device, max_batches=None):
    model.eval()
    acc = dict(tp=0, fp=0, fn=0, cls_tp=np.zeros(10), cls_n=np.zeros(10), lane_i=0, lane_u=0, drv_i=0, drv_u=0, drv_ok=0, drv_n=0,
               d_rel=[], d_d1=[], cor_i=0, cor_u=0, e_ok=0, e_n=0, e_any_tp=0, e_any_pos=0, e_any_fp=0, e_any_neg=0, loom=[])
    for bi, batch in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        x = batch["video"].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x)
        out = {k: ({kk: vv.float() for kk, vv in v.items()} if isinstance(v, dict) else v.float()) for k, v in out.items()}
        if "det" in out:
            dets = H.decode_det(out["det"], thr=0.3)
            for b in range(len(dets)):
                if not batch["has_det"][b]:
                    continue
                gts = [(int(c), bx.tolist()) for c, bx in zip(batch["det_cls"][b], batch["det_boxes"][b]) if batch["det_class_valid"][b][int(c)]]
                used = set()
                for (c, s, *bx) in dets[b]:
                    if not batch["det_class_valid"][b][c]:
                        continue
                    m = [(iou_boxes(bx, g[1]), j) for j, g in enumerate(gts) if g[0] == c and j not in used]
                    best = max(m, default=(0, -1))
                    if best[0] >= 0.5:
                        used.add(best[1]); acc["tp"] += 1; acc["cls_tp"][c] += 1
                    else:
                        acc["fp"] += 1
                acc["fn"] += len(gts) - len(used)
                for c, _ in gts:
                    acc["cls_n"][c] += 1
            for b in range(len(dets)):   # looming MAE at GT centres
                if batch["has_det"][b] and "vz" in out:
                    for bx, lm in zip(batch["det_boxes"][b], batch["det_loom"][b]):
                        if float(lm) == float(lm):
                            vm = out["vz"][b, 0]
                            cy, cx = int((bx[1] + bx[3]) / 2 * vm.shape[0]), int((bx[0] + bx[2]) / 2 * vm.shape[1])
                            acc["loom"].append(abs(float(vm[min(cy, vm.shape[0] - 1), min(cx, vm.shape[1] - 1)]) - float(lm)))
        m = batch["has_lane"]
        if m.any():
            p = torch.sigmoid(out["lane"][m.to(device), 0]) > 0.5
            t = H.resize_to(batch["lane"][m][:, None].to(device), p.shape[-2:], "area")[:, 0] > 0.15
            acc["lane_i"] += int((p & t).sum()); acc["lane_u"] += int((p | t).sum())
        m = batch["has_drivable"]
        if m.any():
            p = out["drivable"][m.to(device)].argmax(1)
            t = H.resize_to(batch["drivable"][m][:, None].float().to(device), p.shape[-2:], "nearest")[:, 0].long()
            v = t != 255
            pd, td = (p == 0) & v, (t == 0) & v
            acc["drv_i"] += int((pd & td).sum()); acc["drv_u"] += int((pd | td).sum())
            acc["drv_ok"] += int(((p == t) & v).sum()); acc["drv_n"] += int(v.sum())
        m = batch["has_depth"]
        if m.any() and "depth" in out:
            pr = out["depth"][m.to(device), 0].exp()
            t = H.resize_to(batch["depth"][m][:, None].to(device), pr.shape[-2:], "nearest")[:, 0]
            v = t > 0.1
            if v.any():
                r = (pr[v] - t[v]).abs() / t[v]
                acc["d_rel"].append(float(r.mean()))
                acc["d_d1"].append(float((torch.max(pr[v] / t[v], t[v] / pr[v]) < 1.25).float().mean()))
        m = batch["has_corridor"]
        if m.any() and "corridor" in out:
            p = torch.sigmoid(out["corridor"][m.to(device), 0]) > 0.5
            t = H.resize_to(batch["corridor"][m][:, None].to(device), p.shape[-2:], "area")[:, 0] > 0.5
            acc["cor_i"] += int((p & t).sum()); acc["cor_u"] += int((p | t).sum())
        ec = batch["entry_cls"]
        if "entry" in out and (ec >= 0).any():
            pc, tc = out["entry"].argmax(1).cpu(), ec
            v = tc >= 0
            acc["e_ok"] += int(((pc == tc) & v).sum()); acc["e_n"] += int(v.sum())
            acc["e_any_tp"] += int(((pc > 0) & (tc > 0)).sum()); acc["e_any_pos"] += int((tc > 0).sum())
            acc["e_any_fp"] += int(((pc > 0) & (tc == 0)).sum()); acc["e_any_neg"] += int((tc == 0).sum())
    r = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
    P, R = r(acc["tp"], acc["tp"] + acc["fp"]), r(acc["tp"], acc["tp"] + acc["fn"])
    return dict(det_precision=P, det_recall=R, det_f1=None if not P or not R else round(2 * P * R / (P + R), 4),
                det_recall_by_class={H_name: r(acc["cls_tp"][i], acc["cls_n"][i]) for i, H_name in enumerate(__import__("schema").DET_CLASSES) if acc["cls_n"][i]},
                lane_iou=r(acc["lane_i"], acc["lane_u"]), drivable_iou=r(acc["drv_i"], acc["drv_u"]), drivable_acc=r(acc["drv_ok"], acc["drv_n"]),
                depth_absrel=round(float(np.mean(acc["d_rel"])), 4) if acc["d_rel"] else None, depth_delta1=round(float(np.mean(acc["d_d1"])), 4) if acc["d_d1"] else None,
                corridor_iou=r(acc["cor_i"], acc["cor_u"]), entry_acc=r(acc["e_ok"], acc["e_n"]), entry_any_recall=r(acc["e_any_tp"], acc["e_any_pos"]),
                entry_any_false_alarm=r(acc["e_any_fp"], acc["e_any_neg"]), looming_mae=round(float(np.mean(acc["loom"])), 4) if acc["loom"] else None)


class RiskView(torch.nn.Module):
    """Adapter so fcw_student.validate (224 px, model(x) -> risk logit) can score the unfrozen net unchanged."""

    def __init__(self, model, size):
        super().__init__()
        self.model, self.size = model, size

    def forward(self, x):
        if self.size != 224:
            B, C, T = x.shape[:3]
            x = F.interpolate(x.flatten(1, 2), size=(self.size, self.size), mode="bilinear", align_corners=False).reshape(B, C, T, self.size, self.size)
        return self.model.net(x).reshape(-1)


# ----------------------------------------------------------------------------- run


def atomic_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def lr_scale(step, total, warm):
    return (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="work/hydra_run")
    ap.add_argument("--mirror", default="")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--code-dir", default=os.environ.get("VIDEOMAE_DIR", "work"))
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--bdd", default="")
    ap.add_argument("--pseudo", default="")
    ap.add_argument("--raw-root", default="")
    ap.add_argument("--risk-cache", default="")
    ap.add_argument("--mix", default="bdd_kf=1,bdd_mot=2,vn=2,risk=1")
    ap.add_argument("--weights", default="", help="per-head loss weights, e.g. det=1,lane=1,depth=0.5,entry=0.3")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps", type=int, default=1500, help="optimiser steps per epoch")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-mult", type=float, default=10.0)
    ap.add_argument("--anchor-weight", type=float, default=0.5)
    ap.add_argument("--risk-tolerance", type=float, default=0.005)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-batches", type=int, default=60)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--device", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    mix = {k: float(v) for k, v in (x.split("=") for x in a.mix.split(","))}
    lw = {k: float(v) for k, v in (x.split("=") for x in a.weights.split(",") if x)}
    # data
    train, val = {}, {}
    if a.bdd:
        train["bdd_kf"] = Flip(BD.KeyframeClips(a.bdd, "train", a.size))
        train["bdd_mot"] = Flip(BD.MOTClips(a.bdd, "train", a.size))
        vs = [d for d in (BD.KeyframeClips(a.bdd, "val", a.size, limit=600), BD.MOTClips(a.bdd, "val", a.size, limit=600)) if len(d)]
        if vs:
            val["bdd"] = torch.utils.data.ConcatDataset(vs)
    if a.pseudo:
        train["vn"] = Flip(PseudoWindows(a.pseudo, a.raw_root, a.size, "train"))
        v = PseudoWindows(a.pseudo, a.raw_root, a.size, "val", limit=600)
        if len(v):
            val["vn"] = v
    risk_val = []
    if a.risk_cache:
        train["risk"] = Flip(RiskReplay(a.risk_cache, a.size, ("train",)), p=0.0)
        import fcw_student as S
        risk_val = S.load_cache(a.risk_cache, "val")
    say({k: len(v) for k, v in train.items()}, "val", {k: len(v) for k, v in val.items()}, "risk val clips", len(risk_val))
    assert train, "no training data: give --bdd and/or --pseudo"
    loader = torch.utils.data.DataLoader(MixDataset(train, mix, a.steps * a.batch), batch_size=a.batch, shuffle=False, num_workers=a.workers,
                                         collate_fn=BD.collate, drop_last=True, persistent_workers=a.workers > 0, pin_memory=dev.type == "cuda")
    vloaders = {k: torch.utils.data.DataLoader(v, batch_size=a.batch, num_workers=min(4, a.workers), collate_fn=BD.collate) for k, v in val.items()}
    # model
    net = H.build_net(a.size, a.checkpoint or None, a.code_dir)
    model = H.Hydra(net).to(dev)
    anchor = None
    if a.anchor_weight > 0:
        anchor = H.build_net(224, a.checkpoint or None, a.code_dir).to(dev).eval()
        for p in anchor.parameters():
            p.requires_grad_(False)
    opt = H.build_optimizer(model, a.lr, a.head_mult)
    base_lr = [g["lr"] for g in opt.param_groups]
    total, warm = a.epochs * a.steps, max(1, a.steps // 3)
    epoch, step, best, base_risk = 0, 0, {}, None
    last = run / "last.pt"
    if not last.exists() and a.mirror and (Path(a.mirror) / "last.pt").exists():
        shutil.copy(Path(a.mirror) / "last.pt", last)
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        epoch, step, best, base_risk = ck["epoch"], ck["step"], ck.get("best", {}), ck.get("base_risk")
        say(f"RESUMED at epoch {epoch} step {step}")
    rv = RiskView(model, a.size)
    if risk_val and base_risk is None:
        import fcw_student as S
        base_risk = S.validate(RiskView(H.Hydra(copy.deepcopy(net)).to(dev), a.size) if False else rv, risk_val, dev)
        say("risk validation before training:", base_risk)

    def save(tag_epoch):
        ck = dict(model=model.state_dict(), opt=opt.state_dict(), epoch=tag_epoch, step=step, best=best, base_risk=base_risk, args=vars(a))
        atomic_save(ck, last)
        if a.mirror:
            Path(a.mirror).mkdir(parents=True, exist_ok=True)
            shutil.copy(last, Path(a.mirror) / "last.pt.tmp")
            os.replace(Path(a.mirror) / "last.pt.tmp", Path(a.mirror) / "last.pt")

    while epoch < a.epochs:
        model.train()
        t0, agg, n = time.time(), {}, 0
        for batch in loader:
            sc = lr_scale(step, total, warm)
            for g, p in zip(opt.param_groups, base_lr):
                g["lr"] = p * max(sc, 0.01)
            batch["video"] = batch["video"].to(dev, non_blocking=True)
            for k, v in batch.items():
                if torch.is_tensor(v) and k != "video":
                    batch[k] = v.to(dev)
            batch["det_boxes"] = [t.to(dev) for t in batch["det_boxes"]]
            batch["det_cls"], batch["det_tl"], batch["det_loom"] = ([t.to(dev) for t in batch[k]] for k in ("det_cls", "det_tl", "det_loom"))
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = model(batch["video"])
            out = {k: ({kk: vv.float() for kk, vv in v.items()} if isinstance(v, dict) else v.float()) for k, v in out.items()}
            total_loss, parts = H.multitask_loss(out, batch, lw)
            if anchor is not None:
                with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    xa = batch["video"] if a.size == 224 else F.interpolate(batch["video"].flatten(1, 2), size=(224, 224), mode="bilinear", align_corners=False).reshape(batch["video"].shape[0], 3, CLIP_FRAMES, 224, 224)
                    za = anchor(xa).reshape(-1).float()
                la = F.mse_loss(out["risk"], za)
                total_loss = total_loss + a.anchor_weight * la
                parts["risk_anchor"] = float(la)
            opt.zero_grad(set_to_none=True)
            total_loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            step += 1
            n += 1
            if not math.isfinite(float(total_loss)):
                raise FloatingPointError(f"non-finite loss at step {step}: {parts}")
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
            if step % 50 == 0:
                say(f"step {step}/{total} loss {float(total_loss):.3f} gn {float(gn):.2f} " + " ".join(f"{k}={v:.3f}" for k, v in parts.items()))
            if step % a.save_every == 0:
                save(epoch)
        epoch += 1
        rec = dict(epoch=epoch, step=step, minutes=round((time.time() - t0) / 60, 1), train_loss={k: round(v / max(n, 1), 4) for k, v in agg.items()})
        for name, vl in vloaders.items():
            rec[name] = evaluate(model, vl, dev, a.val_batches)
        if risk_val:
            import fcw_student as S
            rv_now = S.validate(rv, risk_val, dev)
            rec["risk"] = rv_now
            key = next((k for k in rv_now if "ap" in k.lower()), None)
            if key and base_risk and key in base_risk and rv_now[key] < base_risk[key] - a.risk_tolerance:
                rec["risk_regressed"] = f"{key}: {base_risk[key]} -> {rv_now[key]}"
                say("WARNING risk regressed", rec["risk_regressed"])
        with open(run / "metrics.jsonl", "a") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
        if a.mirror:
            Path(a.mirror).mkdir(parents=True, exist_ok=True)
            shutil.copy(run / "metrics.jsonl", Path(a.mirror) / "metrics.jsonl")
        say(f"EPOCH {epoch}/{a.epochs} " + json.dumps(rec, default=float)[:1500])
        save(epoch)
    say("TRAINING DONE")


# ----------------------------------------------------------------------------- CPU self test


def selftest():
    import tempfile
    import pseudo_label as PL
    tmp = Path(tempfile.mkdtemp(prefix="hydra_st_"))
    BD.synth_tree(tmp / "bdd")
    vid = tmp / "raw" / "srcA.mp4"
    vid.parent.mkdir()
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 8, (160, 96))
    for i in range(160):
        w.write(np.random.default_rng(i).integers(0, 255, (96, 160, 3), dtype=np.uint8))
    w.release()
    PL.main_args = None
    sys.argv = ["pseudo_label.py", "--stub", "--video", str(vid), "--out", str(tmp / "pl"), "--seg-s", "10"]
    PL.main()
    # shards were written under source "local_srcA": the dataset reads the raw video by that id
    shutil.copy(vid, tmp / "raw" / "local_srcA.mp4")
    size = 64
    pw = PseudoWindows(tmp / "pl", tmp / "raw", size, "train", val_frac=0.0)
    s = pw[0]
    assert s["video"].shape == (3, CLIP_FRAMES, size, size) and s["has_det"]
    train = dict(bdd_kf=Flip(BD.KeyframeClips(tmp / "bdd", "train", size)), bdd_mot=Flip(BD.MOTClips(tmp / "bdd", "train", size, stride=7)), vn=Flip(pw))
    loader = torch.utils.data.DataLoader(MixDataset(train, dict(bdd_kf=1, bdd_mot=2, vn=2), 12), batch_size=4, collate_fn=BD.collate)
    net = H.build_net(224, None, os.environ.get("VIDEOMAE_DIR", "work"))
    # tiny input sizes are not valid for the fixed pos-embed grid: run the self-test at 224 with the real net on 64 px data upsampled
    model = H.Hydra(net)
    opt = H.build_optimizer(model, 1e-4)
    for i, batch in enumerate(loader):
        batch["video"] = F.interpolate(batch["video"].flatten(1, 2), size=(224, 224), mode="bilinear", align_corners=False).reshape(batch["video"].shape[0], 3, CLIP_FRAMES, 224, 224)
        tl, parts = H.train_step(model, opt, batch)
        say("step", i, round(tl, 3), {k: round(v, 3) for k, v in parts.items()})
        assert math.isfinite(tl)
        if i == 2:
            break
    vloader = torch.utils.data.DataLoader(torch.utils.data.ConcatDataset([BD.KeyframeClips(tmp / "bdd", "train", 224), PseudoWindows(tmp / "pl", tmp / "raw", 224, "train", val_frac=0.0)]), batch_size=2, collate_fn=BD.collate)
    m = evaluate(model, vloader, torch.device("cpu"), max_batches=2)
    say("validation keys", sorted(m))
    atomic_save(dict(model=model.state_dict(), epoch=1, step=3), tmp / "last.pt")
    ck = torch.load(tmp / "last.pt", weights_only=False)
    model.load_state_dict(ck["model"])
    say("TRAIN SELFTEST OK (CPU, random weights, synthetic data)")


if __name__ == "__main__":
    main()
