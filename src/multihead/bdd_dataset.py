"""BDD100K (human labels) -> the student's 16-frame clip format. STAGE 1 of docs/hydra_plan.md.

Official layout after unzipping (docs: github.com/bdd100k/bdd100k doc/source/download.rst and format.rst, checked 24/11/2026;
the bytes themselves are not on this machine and nothing here has run on real BDD files, only on the synthetic tree of --selftest):

  ROOT/images/100k/{train,val}/<name>.jpg                1280x720, ONE frame per video (the 10th second)
  ROOT/labels/det_20/det_{train,val}.json                list of {name, attributes{weather,scene,timeofday}, labels[
                                                          {id, category, attributes{occluded,truncated,trafficLightColor}, box2d{x1,y1,x2,y2}}]}
  ROOT/labels/drivable/masks/{train,val}/<name>.png      1 channel: 0 direct, 1 alternative, 2 background
  ROOT/labels/lane/masks/{train,val}/<name>.png          1 channel: 255 background, else (cat 0..7) + (direction << 5) + (style << 4)
                                                         (checked in bdd100k/label/to_mask.py: set_lane_color, back_color=255)
  ROOT/labels/sem_seg/masks/{train,val}/<name>.png       19 classes, 255 ignore                [not used by a head yet]
  ROOT/images/track/{train,val}/<video>/<video>-%07d.jpg 5 fps frames of ~40 s videos (MOT 2020, 2,000 videos 1.4K/200/400)
  ROOT/labels/box_track_20/{train,val}/<video>.json      list of frames {name, videoName, frameIndex, labels[{id, category,
                                                          box2d, attributes}]}; one label id per object per video (Scalabel)

HOW KEYFRAME-ONLY LABELS BECOME 16-FRAME CLIPS (heads.py masks missing labels, never zeros):
  KeyframeClips (100k det / lane / drivable): there is no video, so the clip is the labelled image repeated 16 times (mode
      "static"). Per-frame heads learn from it; clip-level heads (risk, entry, looming) are masked. A static clip is out of
      distribution for a video encoder: mix with MOTClips in every batch (hydra_plan.md: >= 1/2 MOT) and do not train
      the temporal heads on static clips.
  MOTClips (human tracks): the last frame of a clip is a labelled frame e; the 15 frames before it are real frames. MOT is 5 fps,
      the student 8 fps. fps_mode "resample8" (default) takes frame round(e - (15 - k) * 5/8) for k = 0..15, so some frames repeat
      (3 of every 8): motion is right in time, jerky in texture. "native5" takes 16 consecutive 5 fps frames (3.2 s, speed
      mismatch of 1.6x), use it only to measure the cost of resampling. Det labels exist for classes 0..7 only
      (det_class_valid masks light and sign); looming comes from the object's own human track over the last 1 s; corridor entry
      needs an ego path that BDD does not have, so it is masked unless a `corridor_fn(frame_image)` -> polygon (a teacher) is given.
  Weather / scene / time-of-day tags come from det_20 attributes (per image), MOT frames carry none (tags -1).

  python bdd_dataset.py --selftest          builds a synthetic tree, loads every dataset, collates, runs heads.multitask_loss masks
"""
import argparse
import json
import os
import random
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from schema import (CLIP_FRAMES, DET_CLASSES, LABEL_RES, TAG_SCENE, TAG_TIME, TAG_WEATHER, TL_COLOURS)  # noqa: E402
import corridor as C  # noqa: E402

CAT_ID = {"pedestrian": 0, "person": 0, "rider": 1, "car": 2, "truck": 3, "bus": 4, "train": 5, "motorcycle": 6, "motor": 6,
          "bicycle": 7, "bike": 7, "traffic light": 8, "traffic sign": 9}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)
IW, IH = 1280, 720


def tag_index(vocab, v):
    return vocab.index(v) if v in vocab else len(vocab) - 1   # last entry is "undefined"


def squash(img_bgr, size):
    return cv2.cvtColor(cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def to_video(frames_rgb):
    """list of S x S x 3 uint8 -> 3 x T x S x S float normalised (what fcw_student.prep produces)."""
    x = torch.from_numpy(np.stack(frames_rgb)).permute(3, 0, 1, 2).float() / 255.0
    return (x - MEAN) / STD


def parse_labels(labels, W=IW, H=IH):
    boxes, cls, tl, ids = [], [], [], []
    for lb in labels or []:
        b = lb.get("box2d")
        c = CAT_ID.get(lb.get("category"))
        if b is None or c is None:
            continue
        x1, y1, x2, y2 = b["x1"] / W, b["y1"] / H, b["x2"] / W, b["y2"] / H
        if x2 - x1 <= 0.002 or y2 - y1 <= 0.002:
            continue
        boxes.append([x1, y1, x2, y2])
        cls.append(c)
        col = (lb.get("attributes") or {}).get("trafficLightColor", "none")
        tl.append(TL_COLOURS.get(col, 0) if c == 8 else -1)
        ids.append(str(lb.get("id", len(ids))))
    return (np.array(boxes, np.float32).reshape(-1, 4), np.array(cls, np.int64), np.array(tl, np.int64), ids)


def lane_target(path, res=LABEL_RES):
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        return None
    if m.ndim == 3:
        m = m[..., 0]
    return cv2.resize((m != 255).astype(np.float32), (res, res), interpolation=cv2.INTER_AREA)   # soft fraction per cell


def drivable_target(path, res=LABEL_RES):
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        return None
    if m.ndim == 3:
        m = m[..., 0]
    oh = np.stack([cv2.resize((m == c).astype(np.float32), (res, res), interpolation=cv2.INTER_AREA) for c in range(3)])
    return oh.argmax(0).astype(np.int64)


def empty_sample(size):
    R = LABEL_RES
    return dict(risk=float("nan"), has_risk=False, det_boxes=np.zeros((0, 4), np.float32), det_cls=np.zeros(0, np.int64),
                det_tl=np.zeros(0, np.int64), det_loom=np.zeros(0, np.float32), has_det=False,
                det_class_valid=np.zeros(10, bool), lane=np.zeros((R, R), np.float32), has_lane=False,
                drivable=np.full((R, R), 255, np.int64), has_drivable=False, depth=np.zeros((R, R), np.float32), has_depth=False,
                corridor=np.zeros((R, R), np.float32), has_corridor=False, entry_cls=-1, tags=np.full(3, -1, np.int64))


class KeyframeClips(torch.utils.data.Dataset):
    """100k-image det / lane / drivable keyframes as static 16-frame clips (see module docstring)."""

    def __init__(self, root, split="train", size=256, tasks=("det", "lane", "drivable"), limit=None, seed=0):
        self.root, self.split, self.size, self.tasks = Path(root), split, size, tasks
        det_js = self.root / f"labels/det_20/det_{split}.json"
        self.det = {r["name"].rsplit(".", 1)[0]: r for r in json.loads(det_js.read_text())} if det_js.exists() else {}
        names = sorted(self.det) or sorted(p.stem for p in (self.root / f"images/100k/{split}").glob("*.jpg"))
        names = [n for n in names if (self.root / f"images/100k/{split}/{n}.jpg").exists()]
        random.Random(seed).shuffle(names)
        self.names = names[:limit] if limit else names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        img = cv2.imread(str(self.root / f"images/100k/{self.split}/{n}.jpg"))
        s = empty_sample(self.size)
        s["video"] = to_video([squash(img, self.size)] * CLIP_FRAMES)
        r = self.det.get(n)
        if r is not None:
            a = r.get("attributes") or {}
            s["tags"] = np.array([tag_index(TAG_WEATHER, a.get("weather")), tag_index(TAG_SCENE, a.get("scene")),
                                  tag_index(TAG_TIME, a.get("timeofday"))], np.int64)
            if "det" in self.tasks:
                b, c, tl, _ = parse_labels(r.get("labels"), img.shape[1], img.shape[0])
                s.update(det_boxes=b, det_cls=c, det_tl=tl, det_loom=np.full(len(c), np.nan, np.float32), has_det=True,
                         det_class_valid=np.ones(10, bool))
        if "lane" in self.tasks:
            t = lane_target(self.root / f"labels/lane/masks/{self.split}/{n}.png")
            if t is not None:
                s.update(lane=t, has_lane=True)
        if "drivable" in self.tasks:
            t = drivable_target(self.root / f"labels/drivable/masks/{self.split}/{n}.png")
            if t is not None:
                s.update(drivable=t, has_drivable=True)
        return s


class MOTClips(torch.utils.data.Dataset):
    """MOT 2020 videos (5 fps, human tracks). One item = a labelled end frame e with 15 real frames before it."""

    def __init__(self, root, split="train", size=256, fps_mode="resample8", stride=5, min_end=10, corridor_fn=None, limit=None,
                 seed=0, future_s=3.0):
        self.root, self.split, self.size, self.mode = Path(root), split, size, fps_mode
        self.corridor_fn, self.future = corridor_fn, int(round(future_s * 5))
        self.videos, self.items = {}, []
        ldir = self.root / f"labels/box_track_20/{split}"
        files = sorted(ldir.glob("*.json")) if ldir.is_dir() else []
        for f in files:
            frames = json.loads(f.read_text())
            frames = frames if isinstance(frames, list) else frames.get("frames", [])
            frames.sort(key=lambda r: r.get("frameIndex", 0))
            if len(frames) < min_end + 2:
                continue
            vid = frames[0].get("videoName") or f.stem
            self.videos[vid] = frames
            lo = min_end if fps_mode == "resample8" else CLIP_FRAMES - 1
            self.items += [(vid, e) for e in range(lo, len(frames), stride)]
        random.Random(seed).shuffle(self.items)
        if limit:
            self.items = self.items[:limit]

    def __len__(self):
        return len(self.items)

    def image(self, vid, frame):
        name = frame.get("name") or f"{vid}-{frame.get('frameIndex', 0) + 1:07d}.jpg"
        for p in (self.root / f"images/track/{self.split}/{vid}/{name}", self.root / f"images/track/{self.split}/{name}"):
            if p.exists():
                return cv2.imread(str(p))
        return None

    def clip_indices(self, e):
        if self.mode == "native5":
            return [e - (CLIP_FRAMES - 1) + k for k in range(CLIP_FRAMES)]
        return [max(0, int(round(e - (CLIP_FRAMES - 1 - k) * 5.0 / 8.0))) for k in range(CLIP_FRAMES)]

    def __getitem__(self, i):
        vid, e = self.items[i]
        frames = self.videos[vid]
        imgs = [self.image(vid, frames[j]) for j in self.clip_indices(e)]
        if any(im is None for im in imgs):
            raise FileNotFoundError(f"missing frames for {vid} @ {e}")
        s = empty_sample(self.size)
        s["video"] = to_video([squash(im, self.size) for im in imgs])
        b, c, tl, ids = parse_labels(frames[e].get("labels"), imgs[-1].shape[1], imgs[-1].shape[0])
        keep = [k for k, cc in enumerate(c) if cc < 8]
        b, c, tl, ids = b[keep], c[keep], tl[keep], [ids[k] for k in keep]
        # looming from the same human track over the previous 5 frames (1 s)
        past = {}
        for j in range(max(0, e - 5), e + 1):
            for lb in frames[j].get("labels") or []:
                bb = lb.get("box2d")
                if bb:
                    past.setdefault(str(lb["id"]), []).append((j / 5.0, (bb["y2"] - bb["y1"]) / imgs[-1].shape[0]))
        lm = np.array([C.loom([h for _, h in past.get(t, [])], [tt for tt, _ in past.get(t, [])]) for t in ids], np.float32)
        cv = np.zeros(10, bool)
        cv[:8] = True
        s.update(det_boxes=b, det_cls=c, det_tl=tl, det_loom=lm, has_det=True, det_class_valid=cv)
        if self.corridor_fn is not None:
            polys = [self.corridor_fn(self.image(vid, frames[min(e + k, len(frames) - 1)])) for k in range(self.future + 1)]
            fr = []
            for k in range(self.future + 1):
                d = {}
                for lb in frames[min(e + k, len(frames) - 1)].get("labels") or []:
                    bb = lb.get("box2d")
                    if bb and CAT_ID.get(lb.get("category"), 9) < 8:
                        d[str(lb["id"])] = [bb["x1"] / IW, bb["y1"] / IH, bb["x2"] / IW, bb["y2"] / IH]
                fr.append(d)
            res = C.entry_label(fr, polys, fps=5)
            s.update(entry_cls=res["cls"])
            if polys[0] is not None:
                s.update(corridor=C.rasterise(polys[0]).astype(np.float32) / 255.0, has_corridor=True)
        return s


def collate(samples):
    t = torch.as_tensor
    out = dict(
        video=torch.stack([s["video"] for s in samples]),
        risk=torch.tensor([s["risk"] for s in samples], dtype=torch.float32), has_risk=torch.tensor([s["has_risk"] for s in samples]),
        det_boxes=[t(s["det_boxes"]) for s in samples], det_cls=[t(s["det_cls"]) for s in samples],
        det_tl=[t(s["det_tl"]) for s in samples], det_loom=[t(s["det_loom"]) for s in samples],
        has_det=torch.tensor([s["has_det"] for s in samples]), det_class_valid=torch.stack([t(s["det_class_valid"]) for s in samples]),
        lane=torch.stack([t(s["lane"]) for s in samples]).float(), has_lane=torch.tensor([s["has_lane"] for s in samples]),
        drivable=torch.stack([t(s["drivable"]) for s in samples]), has_drivable=torch.tensor([s["has_drivable"] for s in samples]),
        depth=torch.stack([t(s["depth"]) for s in samples]).float(), has_depth=torch.tensor([s["has_depth"] for s in samples]),
        corridor=torch.stack([t(s["corridor"]) for s in samples]).float(), has_corridor=torch.tensor([s["has_corridor"] for s in samples]),
        entry_cls=torch.tensor([s["entry_cls"] for s in samples]), tags=torch.stack([t(s["tags"]) for s in samples]))
    return out


class Mixed(torch.utils.data.Dataset):
    """Round-robin of several datasets so every batch has both static keyframe clips and real MOT motion."""

    def __init__(self, *datasets, weights=None):
        self.ds, self.w = datasets, weights or [1] * len(datasets)
        self.n = max(len(d) for d in datasets) * len(datasets)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        k = random.choices(range(len(self.ds)), self.w)[0]
        return self.ds[k][i % len(self.ds[k])]


# ----------------------------------------------------------------------------- self test


def synth_tree(root, size=(1280, 720)):
    rng = np.random.default_rng(0)
    root = Path(root)
    for sub in ("images/100k/train", "labels/det_20", "labels/drivable/masks/train", "labels/lane/masks/train",
                "images/track/train/vidA", "labels/box_track_20/train"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    det = []
    for k in range(3):
        n = f"img{k}"
        cv2.imwrite(str(root / f"images/100k/train/{n}.jpg"), rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
        det.append(dict(name=n + ".jpg", attributes=dict(weather="rainy", scene="city street", timeofday="night"),
                        labels=[dict(id=1, category="car", box2d=dict(x1=400, y1=300, x2=600, y2=450), attributes={}),
                                dict(id=2, category="traffic light", box2d=dict(x1=800, y1=50, x2=830, y2=110),
                                     attributes=dict(trafficLightColor="red"))]))
        if k < 2:
            lane = np.full((size[1], size[0]), 255, np.uint8)
            lane[:, 600:604] = 6 + (1 << 4)
            cv2.imwrite(str(root / f"labels/lane/masks/train/{n}.png"), lane)
            cv2.imwrite(str(root / f"labels/drivable/masks/train/{n}.png"), np.where(np.arange(size[1])[:, None] > 400, 0, 2).astype(np.uint8).repeat(size[0], 1))
    (root / "labels/det_20/det_train.json").write_text(json.dumps(det))
    frames = []
    for j in range(30):
        cv2.imwrite(str(root / f"images/track/train/vidA/vidA-{j + 1:07d}.jpg"), rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
        h = 100 + 4 * j
        frames.append(dict(name=f"vidA-{j + 1:07d}.jpg", videoName="vidA", frameIndex=j,
                           labels=[dict(id="7", category="car", box2d=dict(x1=500, y1=400 - h, x2=700, y2=400), attributes={})]))
    (root / "labels/box_track_20/train/vidA.json").write_text(json.dumps(frames))


def selftest():
    sys.path.insert(0, str(HERE))
    import heads as H
    tmp = tempfile.mkdtemp(prefix="bddsynth_")
    synth_tree(tmp)
    kf = KeyframeClips(tmp, "train", size=64)
    mot = MOTClips(tmp, "train", size=64, stride=7)
    print("keyframes", len(kf), "mot items", len(mot), "indices@e=20:", mot.clip_indices(20)[-6:])
    a = [kf[i] for i in range(len(kf))]
    assert sum(s["has_lane"] for s in a) == 2 and all(s["has_det"] for s in a)
    assert a[0]["det_class_valid"].all() and list(a[0]["tags"]) == [3, 0, 1]
    assert 8 in a[0]["det_cls"] and 1 in a[0]["det_tl"], "traffic-light colour red must be 1"
    m = [mot[i] for i in range(len(mot))]
    assert not m[0]["det_class_valid"][8:].any() and np.isfinite(m[0]["det_loom"]).all() and m[0]["det_loom"][0] > 0, m[0]["det_loom"]
    batch = collate(a[:2] + m[:2])
    print("video", tuple(batch["video"].shape), "has_det", batch["has_det"].tolist(), "has_lane", batch["has_lane"].tolist(),
          "loom", [float(x) for x in batch["det_loom"][2]])
    # lane thin line survives the 64 x 64 area downsample as a soft target
    assert 0.0 < float(a[0]["lane"].max()) <= 1.0
    B, R = 4, LABEL_RES
    out = dict(risk=torch.zeros(B), det=dict(heat=torch.zeros(B, 10, 8, 8), ltrb=torch.ones(B, 4, 8, 8) * 0.05, tl=torch.zeros(B, 4, 8, 8)),
               lane=torch.zeros(B, 1, R, R), drivable=torch.zeros(B, 3, R, R), vz=torch.zeros(B, 1, 4, 4))
    total, parts = H.multitask_loss(out, batch)
    print("loss parts", {k: round(v, 3) for k, v in parts.items()})
    assert np.isfinite(float(total)) and parts["risk"] == 0.0 and parts["lane"] > 0
    print("BDD DATASET SELFTEST OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        print(__doc__)
