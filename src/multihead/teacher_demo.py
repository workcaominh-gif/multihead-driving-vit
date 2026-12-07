"""Teacher-stack demo render (verification of the labels the world model will learn; NOT training).

Runs on a Colab GPU runtime (see teacher_demo_setup.sh) over one real Vietnamese dashcam clip and draws every teacher layer:
  GeoCalib   per-clip focal + gravity -> horizon line
  Depth Pro  metric depth (fallback: none, layer flagged)
  YOLO11x + BoT-SORT (ReID on)  boxes with stable track ids
  3D         box centre + median depth + GeoCalib intrinsics -> (lateral X, distance Z) in metres, velocity from the track history
  Ego-motion DPVO if importable, else "VO fallback": OpenCV LK flow + PnP on Depth Pro points (metric), clearly labelled
  Road/lanes TwinLiteNet+ (weights path given) else SegFormer-Cityscapes road mask (fallback, no lane markings)
  Traffic lights  detector class + HSV colour of the crop (heuristic)
Future dots at +0.5/1/1.5 s are a constant-velocity extrapolation of the track, NOT a model output.

  python teacher_demo.py --clip work/tdemo/clip.mp4 --start 3 --dur 20 --out work/tdemo/out [--twin-weights /path/medium.pth]
Outputs: teacher_demo_20s.mp4 (H.264, yuv420p, faststart, 1280 wide), teacher_demo_sheet.png, teacher_demo_meta.json
"""
import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

LOG = "work/jobs/tdemo.log"
COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorbike", 5: "bus", 7: "truck", 9: "tlight"}
COL = {0: (80, 80, 255), 1: (255, 200, 0), 2: (60, 220, 60), 3: (0, 165, 255), 5: (255, 0, 255), 7: (255, 255, 0), 9: (0, 255, 255)}
ST = {}      # teacher -> status string for the legend


def log(msg):
    print(msg, flush=True)
    try:
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        open(LOG, "a").write(time.strftime("%H:%M:%S ") + msg + "\n")
    except Exception:
        pass


def ver(pkg):
    try:
        from importlib.metadata import version
        return version(pkg)
    except Exception:
        return "?"


# ---------------------------------------------------------------- frames
def read_frames(path, start, dur, fps_out, width=1280):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps / fps_out))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
    n_src = int(dur * fps)
    frames = []
    for i in range(n_src):
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            h, w = f.shape[:2]
            frames.append(cv2.resize(f, (width, int(round(h * width / w)))) if w != width else f)
    cap.release()
    return frames, fps / step


# ---------------------------------------------------------------- teachers
def run_geocalib(frames, dev):
    import torch
    from geocalib import GeoCalib
    m = GeoCalib().to(dev)
    idx = np.linspace(0, len(frames) - 1, 8).astype(int)
    fs, gs = [], []
    for i in idx:
        rgb = cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(dev)
        r = m.calibrate(t)
        fs.append(float(r["camera"].f[0].mean()))
        gs.append(r["gravity"].vec3d[0].detach().cpu().numpy())
    g = np.median(np.stack(gs), 0)
    g /= np.linalg.norm(g)
    f = float(np.median(fs))
    ST["calib"] = f"GeoCalib {ver('geocalib')}  f={f:.0f}px (spread {np.std(fs):.0f})"
    return f, g


class Depth:
    def __init__(self, dev):
        import torch
        import depth_pro
        os.chdir("work/tdemo")
        self.torch = torch
        self.dev = dev
        self.model, self.tf = depth_pro.create_model_and_transforms(device=dev, precision=torch.half)
        self.model.eval()
        ST["depth"] = f"Depth Pro {ver('depth_pro')} (metric)"

    def __call__(self, bgr, f):
        torch = self.torch
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            r = self.model.infer(self.tf(rgb), f_px=torch.tensor(float(f), device=self.dev))
        return r["depth"].float().cpu().numpy().astype(np.float32)


class Road:
    """TwinLiteNet+ if weights exist, else SegFormer-Cityscapes road mask."""

    def __init__(self, dev, twin_code, twin_w):
        import torch
        self.torch, self.dev, self.kind = torch, dev, None
        if twin_w and os.path.exists(twin_w):
            sys.path.insert(0, twin_code)
            from model.model import TwinLiteNetPlus

            class Cfg:
                config = "medium"
            net = TwinLiteNetPlus(Cfg())
            st = torch.load(twin_w, map_location="cpu")
            net.load_state_dict({k.removeprefix("module."): v for k, v in st.items()}, strict=True)
            self.net, self.kind = net.to(dev).eval(), "twin"
            ST["lanes"] = f"TwinLiteNet+ medium ({Path(twin_w).name}): lanes (yellow) + drivable (green)"
            return
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        name = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
        self.proc = SegformerImageProcessor.from_pretrained(name)
        self.net = SegformerForSemanticSegmentation.from_pretrained(name).to(dev).eval()
        self.kind = "seg"
        ST["lanes"] = "FALLBACK SegFormer-b2 Cityscapes road mask (TwinLiteNet+ weights unavailable); NO lane markings"

    def __call__(self, bgr):
        torch = self.torch
        H, W = bgr.shape[:2]
        if self.kind == "twin":
            canvas = np.full((384, 640, 3), 114, np.uint8)
            canvas[12:372] = cv2.resize(bgr, (640, 360))
            x = torch.from_numpy(canvas[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255).to(self.dev)
            with torch.no_grad():
                drv, lane = self.net(x)
            lane = torch.softmax(lane, 1)[0, 1].cpu().numpy()[12:372]
            drv = torch.softmax(drv, 1)[0, 1].cpu().numpy()[12:372]
            return cv2.resize(drv, (W, H)) > 0.5, cv2.resize(lane, (W, H)) > 0.5
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inp = self.proc(images=rgb, return_tensors="pt").to(self.dev)
        with torch.no_grad():
            lg = self.net(**inp).logits
        lg = torch.nn.functional.interpolate(lg, size=(H, W), mode="bilinear")
        return (lg.argmax(1)[0] == 0).cpu().numpy(), None      # Cityscapes id 0 = road


def make_tracker_yaml(path):
    import ultralytics
    src = Path(ultralytics.__file__).parent / "cfg/trackers/botsort.yaml"
    txt = src.read_text()
    out = []
    for ln in txt.splitlines():
        if ln.startswith("with_reid"):
            ln = "with_reid: True"
        elif ln.startswith("model:"):
            ln = "model: auto"
        out.append(ln)
    Path(path).write_text("\n".join(out) + "\n")
    return str(path)


def light_colour(bgr, b):
    x0, y0, x1, y1 = [int(v) for v in b]
    crop = bgr[max(0, y0):y1, max(0, x0):x1]
    if crop.size == 0:
        return "?"
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    bright = (hsv[..., 2] > 170) & (hsv[..., 1] > 90)
    h = hsv[..., 0]
    cnt = {"red": int((bright & ((h < 10) | (h > 168))).sum()), "yellow": int((bright & (h >= 15) & (h < 35)).sum()),
           "green": int((bright & (h >= 40) & (h < 95)).sum())}
    k = max(cnt, key=cnt.get)
    return k if cnt[k] >= 4 else "off/?"


# ---------------------------------------------------------------- ego motion
class VO:
    """Metric ego-motion from consecutive frames: LK tracks of corners, 3D from Depth Pro at frame t, PnP-RANSAC to frame t+1."""

    def __init__(self, K):
        self.K = K
        self.dpvo = False
        try:
            import dpvo  # noqa: F401
            self.dpvo = True
        except Exception:
            pass
        ST["ego"] = "DPVO importable but NOT wired (VO fallback used)" if self.dpvo else "VO fallback (OpenCV LK+PnP on Depth Pro pts; DPVO not installed)"

    def step(self, g0, g1, d0, mask_dyn):
        H, W = g0.shape
        m = np.full((H, W), 255, np.uint8)
        m[: int(0.30 * H)] = 0                      # sky / far buildings
        m[mask_dyn] = 0
        p0 = cv2.goodFeaturesToTrack(g0, 600, 0.01, 8, mask=m)
        if p0 is None or len(p0) < 20:
            return None
        p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(21, 21), maxLevel=3)
        ok = st[:, 0] == 1
        p0, p1 = p0[ok, 0], p1[ok, 0]
        z = d0[p0[:, 1].astype(int).clip(0, H - 1), p0[:, 0].astype(int).clip(0, W - 1)]
        good = (z > 2) & (z < 60)
        p0, p1, z = p0[good], p1[good], z[good]
        if len(z) < 12:
            return None
        f, cx, cy = self.K[0, 0], self.K[0, 2], self.K[1, 2]
        P = np.stack([(p0[:, 0] - cx) * z / f, (p0[:, 1] - cy) * z / f, z], 1).astype(np.float64)
        okp, rvec, tvec, inl = cv2.solvePnPRansac(P, p1.astype(np.float64), self.K, None, reprojectionError=2.5, iterationsCount=200)
        if not okp or inl is None or len(inl) < 10:
            return None
        R, _ = cv2.Rodrigues(rvec)
        C = -R.T @ tvec[:, 0]                       # camera motion in frame-t coordinates
        yaw = float(np.arctan2(R[0, 2], R[2, 2]))   # rotation about the vertical (y) axis
        return C, yaw


# ---------------------------------------------------------------- 3D / tracks
class Tracks:
    def __init__(self, fps):
        self.fps = fps
        self.h = defaultdict(list)     # id -> [(frame, X, Z, Yb)]
        self.v = {}                    # id -> smoothed (vx, vz) relative to the camera

    def add(self, i, k, X, Z, Yb):
        self.h[i].append((k, X, Z, Yb))

    def vel(self, i, k, win=1.0):
        pts = [p for p in self.h[i] if k - p[0] <= win * self.fps]
        if len(pts) < max(8, int(0.7 * self.fps)):
            return None
        t = np.array([(p[0] - k) / self.fps for p in pts])
        out = []
        for c in (1, 2):
            y = np.array([p[c] for p in pts])
            out.append(np.polyfit(t, y, 1)[0])
        prev = self.v.get(i)
        v = np.array(out)
        v = v if prev is None else 0.5 * prev + 0.5 * v
        self.v[i] = v
        return v


def put(img, txt, org, col, scale=0.5, th=1, bg=(0, 0, 0)):
    (w, h), b = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x - 2, y - h - 3), (x + w + 2, y + b), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def topdown(objs, ego_sp, size=260, zmax=40.0, xmax=15.0):
    p = np.full((size, size, 3), 30, np.uint8)
    for r in (10, 20, 30, 40):
        y = int(size - 14 - r / zmax * (size - 28))
        cv2.line(p, (0, y), (size, y), (70, 70, 70), 1)
        cv2.putText(p, f"{r}m", (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
    cv2.line(p, (size // 2, 0), (size // 2, size), (70, 70, 70), 1)
    cv2.rectangle(p, (size // 2 - 4, size - 22), (size // 2 + 4, size - 8), (255, 255, 255), -1)

    def pos(X, Z):
        return int(size / 2 + X / xmax * (size / 2 - 6)), int(size - 14 - Z / zmax * (size - 28))
    for o in objs:
        if o["Z"] is None or not (0 < o["Z"] < zmax * 1.3):
            continue
        u, v = pos(o["X"], o["Z"])
        c = COL.get(o["cls"], (200, 200, 200))
        if o.get("vel") is not None:
            for tt in (0.5, 1.0, 1.5):
                a, b = pos(o["X"] + o["vel"][0] * tt, o["Z"] + o["vel"][1] * tt)
                cv2.circle(p, (a, b), 1, c, -1)
        cv2.circle(p, (u, v), 4, c, -1)
        cv2.putText(p, str(o["id"]), (u + 5, v - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    cv2.putText(p, "top-down (m), CV dots", (4, size - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
    return p


def render(frame, k, f, cx, cy, g, objs, drv, lane, ego, tlights, fps):
    out = frame.copy()
    H, W = out.shape[:2]
    if drv is not None:
        out[drv] = (0.7 * out[drv] + 0.3 * np.array([0, 200, 0])).astype(np.uint8)
    if lane is not None:
        out[lane] = (0.4 * out[lane] + 0.6 * np.array([0, 255, 255])).astype(np.uint8)
    # horizon: ray . g = 0
    if abs(g[1]) > 1e-3:
        pts = []
        for u in (0, W - 1):
            v = cy - (g[2] + g[0] * (u - cx) / f) * f / g[1]
            pts.append((u, int(v)))
        cv2.line(out, pts[0], pts[1], (255, 255, 255), 1, cv2.LINE_AA)
        put(out, "horizon (GeoCalib)", (W // 2 - 70, max(14, min(H - 4, (pts[0][1] + pts[1][1]) // 2 - 4))), (255, 255, 255), 0.4)
    for o in objs:
        c = COL.get(o["cls"], (200, 200, 200))
        x0, y0, x1, y1 = [int(v) for v in o["box"]]
        cv2.rectangle(out, (x0, y0), (x1, y1), c, 2)
        if o["cls"] == 9:
            put(out, f"light {o['colour']}*", (x0, y0 - 4), c, 0.45)
            continue
        d = f"{o['Z']:.0f}m" if o["Z"] is not None else "?m"
        sp = f"{o['speed']:.1f}m/s" if o.get("speed") is not None else "--"
        put(out, f"#{o['id']} {COCO[o['cls']]} {d} {sp}", (x0, max(14, y0 - 4)), c, 0.45)
        if o.get("vel") is not None and o["Z"]:
            bx, by = (x0 + x1) // 2, y1
            Yb = o["Yb"]
            def proj(X, Z, Y=Yb):
                return int(f * X / Z + cx), int(f * Y / Z + cy)
            for tt, rad in ((0.5, 3), (1.0, 4), (1.5, 5)):
                Zf = o["Z"] + o["vel"][1] * tt
                if Zf > 1.5:
                    cv2.circle(out, proj(o["X"] + o["vel"][0] * tt, Zf), rad, (0, 0, 255), -1, cv2.LINE_AA)
                    cv2.circle(out, proj(o["X"] + o["vel"][0] * tt, Zf), rad + 1, (255, 255, 255), 1, cv2.LINE_AA)
            Zf = o["Z"] + o["vel"][1]
            if Zf > 1.5:
                cv2.arrowedLine(out, (bx, by), proj(o["X"] + o["vel"][0], Zf), (0, 0, 255), 2, cv2.LINE_AA, tipLength=0.25)
    # top-down inset, bottom right
    td = topdown(objs, ego[0])
    out[H - td.shape[0] - 10:H - 10, W - td.shape[1] - 10:W - 10] = td
    # legend, top left
    lines = ["TEACHER STACK DEMO (labels, not a model)"]
    for key, name in (("calib", "calib"), ("depth", "depth"), ("det", "detect+track"), ("ego", "ego"), ("lanes", "road/lanes")):
        lines.append(f"{name}: {ST.get(key, 'MISSING')}")
    lines.append("3D: box centre + depth + GeoCalib K | lights: heuristic colour (*)")
    lines.append("red dots/arrow: CV extrapolation +0.5/1/1.5 s, NOT model")
    for i, ln in enumerate(lines):
        miss = "MISSING" in ln or "FALLBACK" in ln or "fallback" in ln
        put(out, ln, (8, 18 + 17 * i), (0, 200, 255) if miss else (255, 255, 255), 0.42, bg=(20, 20, 20))
    put(out, f"ego speed {ego[0]:.1f} m/s ({ego[0] * 3.6:.0f} km/h)  yaw rate {np.degrees(ego[1]):+.1f} deg/s  [VO]", (8, H - 12), (0, 255, 0), 0.5)
    put(out, f"t={k / fps:4.1f}s", (W - 90, 20), (255, 255, 255), 0.5)
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="work/tdemo/clip.mp4")
    ap.add_argument("--start", type=float, default=3.0)
    ap.add_argument("--dur", type=float, default=20.0)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--out", default="work/tdemo/out")
    ap.add_argument("--yolo", default="yolo11x.pt")
    ap.add_argument("--twin-code", default="work/tdemo/TwinLiteNetPlus")
    ap.add_argument("--twin-weights", default="")
    a = ap.parse_args()
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log("step 2/7 - read clip")
    frames, fps = read_frames(a.clip, a.start, a.dur, a.fps)
    H, W = frames[0].shape[:2]
    n = len(frames)
    log(f"step 3/7 - GeoCalib on {n} frames {W}x{H}")
    try:
        f, g = run_geocalib(frames, dev)
    except Exception as e:
        f, g = 0.8 * W, np.array([0.0, 1.0, 0.0])
        ST["calib"] = f"MISSING: GeoCalib failed ({type(e).__name__}); assumed f={f:.0f}px, level horizon"
        log(ST["calib"])
    cx, cy = W / 2, H / 2
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], np.float64)
    log("step 4/7 - load Depth Pro, YOLO11x+BoT-SORT, road net")
    try:
        depth = Depth(dev)
    except Exception as e:
        depth = None
        ST["depth"] = f"MISSING: Depth Pro failed ({type(e).__name__}: {str(e)[:60]})"
        log(ST["depth"])
    from ultralytics import YOLO
    yolo = YOLO(a.yolo)
    ty = make_tracker_yaml(out / "botsort_reid.yaml")
    ST["det"] = f"YOLO11x (ultralytics {ver('ultralytics')}) + BoT-SORT ReID"
    try:
        road = Road(dev, a.twin_code, a.twin_weights)
    except Exception as e:
        road = None
        ST["lanes"] = f"MISSING: road net failed ({type(e).__name__}: {str(e)[:60]})"
        log(ST["lanes"])
    vo = VO(K)
    tr = Tracks(fps)
    rows, ego_hist = [], []
    prev = None
    t0 = time.time()
    for k, fr in enumerate(frames):
        d = depth(fr, f) if depth is not None else None
        r = yolo.track(fr, persist=True, tracker=ty, conf=0.25, classes=list(COCO), imgsz=1280, verbose=False, device=0 if dev == "cuda" else "cpu")[0]
        objs = []
        if r.boxes is not None and r.boxes.id is not None:
            B = r.boxes.xyxy.cpu().numpy()
            C = r.boxes.cls.cpu().numpy().astype(int)
            I = r.boxes.id.cpu().numpy().astype(int)
            moto = [b for b, c in zip(B, C) if c == 3]
            for b, c, i in zip(B, C, I):
                if c == 0 and any(min(b[2], m[2]) - max(b[0], m[0]) > 0.5 * (b[2] - b[0]) and min(b[3], m[3]) - max(b[1], m[1]) > 0.5 * (b[3] - b[1]) for m in moto):
                    continue            # rider on a motorbike: keep the bike only
                o = dict(id=int(i), cls=int(c), box=b.tolist(), Z=None, X=None, Yb=None, vel=None, speed=None)
                if c == 9:
                    o["colour"] = light_colour(fr, b)
                elif d is not None:
                    bw, bh = b[2] - b[0], b[3] - b[1]
                    xs, xe = int(b[0] + 0.3 * bw), int(b[0] + 0.7 * bw)
                    ys, ye = int(b[1] + 0.4 * bh), int(b[1] + 0.9 * bh)
                    patch = d[max(0, ys):max(ys + 1, ye), max(0, xs):max(xs + 1, xe)]
                    if patch.size:
                        Z = float(np.median(patch))
                        if 1.0 < Z < 120:
                            ub = (b[0] + b[2]) / 2
                            o["Z"], o["X"] = Z, (ub - cx) * Z / f
                            o["Yb"] = (b[3] - cy) * Z / f
                            tr.add(o["id"], k, o["X"], Z, o["Yb"])
                objs.append(o)
        # ego-motion
        dyn = np.zeros((H, W), bool)
        for o in objs:
            if o["cls"] != 9:
                x0, y0, x1, y1 = [int(v) for v in o["box"]]
                dyn[max(0, y0):y1, max(0, x0):x1] = True
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        res = vo.step(prev[0], gray, prev[1], prev[2]) if (prev is not None and prev[1] is not None) else None
        if res is not None:
            Cm, yaw = res
            ego_hist.append((float(np.linalg.norm(Cm) * fps), yaw * fps))
        elif ego_hist:
            ego_hist.append(ego_hist[-1])
        else:
            ego_hist.append((0.0, 0.0))
        w = np.array(ego_hist[-15:])
        ego = (float(np.median(w[:, 0])), float(np.median(w[:, 1])))
        prev = (gray, d, dyn)
        # velocities (relative to camera) -> absolute adds ego forward speed
        for o in objs:
            if o["Z"] is not None:
                v = tr.vel(o["id"], k)
                if v is not None and np.hypot(v[0], v[1] + ego[0]) < 30:     # drop depth-noise outliers
                    o["vel"] = v.tolist()
                    o["speed"] = float(np.hypot(v[0], v[1] + ego[0]))
        drv, lane = road(fr) if road is not None else (None, None)
        rows.append((fr, k, objs, drv, lane, ego))
        if k % 20 == 0:
            el = time.time() - t0
            log(f"step 5/7 - teachers frame {k}/{n}  ego={ego[0]:.1f} m/s  ETA {el / (k + 1) * (n - k - 1) / 60:.1f} min")
    log("step 6/7 - render")
    mp4 = out / "teacher_demo_20s.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", f"{fps:g}", "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium", "-movflags", "+faststart", str(mp4)]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    shots = []
    pick = set(np.linspace(0, n - 1, 6).astype(int).tolist())
    for fr, k, objs, drv, lane, ego in rows:
        im = render(fr, k, f, cx, cy, g, objs, drv, lane, ego, None, fps)
        pr.stdin.write(im.tobytes())
        if k in pick:
            shots.append(cv2.resize(im, (640, int(640 * H / W))))
    pr.stdin.close()
    pr.wait()
    while len(shots) < 6:
        shots.append(shots[-1])
    sheet = np.vstack([np.hstack(shots[:3]), np.hstack(shots[3:6])])
    cv2.imwrite(str(out / "teacher_demo_sheet.png"), sheet)
    ids = {o["id"] for _, _, objs, _, _, _ in rows for o in objs if o["cls"] != 9}
    meta = dict(status=ST, f_px=f, gravity=g.tolist(), frames=n, fps=fps, unique_track_ids=len(ids),
                versions={p: ver(p) for p in ("ultralytics", "geocalib", "depth_pro", "torch", "transformers", "opencv-python")},
                ego_speed_median=float(np.median([r[5][0] for r in rows])), secs=time.time() - t0)
    (out / "teacher_demo_meta.json").write_text(json.dumps(meta, indent=1))
    log("step 7/7 - done " + json.dumps(meta)[:300])


if __name__ == "__main__":
    main()
