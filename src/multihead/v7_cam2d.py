"""Plain 2-D camera view of the v7 heads on a phone video: blue path ribbon, speed and P(hard brake), drawn on the camera frame itself.

Every number on screen is a RAW model output for the 16-frame window ending at that frame: no smoothing, no tracking, no clamping.
  * ribbon: the path3 head (ego positions at +0.5/1/1.5/2/3 s, metres), projected with the camera the model itself estimated (focal head + horizon
    head, 1.3 m mount, same calibration as v8_scene_video). The only drawing step is a cubic through the 5 points so the ribbon is a smooth band.
  * speed: the ego speed head (m/s -> km/h).
  * brake: the brake head, P(hard brake > 3 m/s2 starting within 0.5 / 1 / 2 s), plus its predicted peak deceleration; the strip at the bottom is
    P(within 1 s) over the last 10 s.
Scene cuts (crash compilations, --cuts) clear the 16-frame window; the 15 frames after a cut show "warming up" instead of outputs.

  python v7_cam2d.py --video V.mp4 --ckpt EMA --tag NAME --out DIR [--cuts] [--limit N]
"""
import argparse
import collections
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, "work"]
import gt_eval as E  # noqa: E402
import reality_view as RV  # noqa: E402
import v8_scene_video as SV  # noqa: E402
import world as W  # noqa: E402

UP = 3                                   # display = 3x the 384x224 model input (same crop), so the model camera scales exactly
DW, DH = 384 * UP, 224 * UP
BLUE = np.array([255, 140, 40], np.float32)   # BGR


def hires_frames(path, start=0.0, seconds=None):
    vf = f"fps=10,crop='min(iw,ih*3/2)':ih,scale={384 * UP}:{256 * UP}:flags=area,crop={DW}:{DH}:0:{16 * UP}"
    cmd = ["ffmpeg", "-loglevel", "error", "-ss", str(start)] + (["-t", str(seconds)] if seconds else []) + ["-i", path, "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    n = DW * DH * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(DH, DW, 3)
    p.wait()


def project(P, K, Tinv):
    """vehicle frame (x fwd, y left, z up) -> display pixels; Waymo camera axes (x fwd, y left, z up)"""
    pc = P @ Tinv[:3, :3].T + Tinv[:3, 3]
    x = np.maximum(pc[:, 0], 1e-3)
    uv = np.stack([K[2] - K[0] * pc[:, 1] / x, K[3] - K[1] * pc[:, 2] / x], -1) * UP
    return uv, pc[:, 0]


def draw_ribbon(img, path3, K, Tinv, width=1.8):
    pts = np.vstack([[0.0, 0.0], np.stack([path3[:, 0], -path3[:, 1]], -1)])
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    if seg[-1] < 1.5:
        return
    cx, cy = np.polyfit(seg, pts[:, 0], 3), np.polyfit(seg, pts[:, 1], 3)
    s = np.linspace(0, seg[-1], 60)
    c = np.stack([np.polyval(cx, s), np.polyval(cy, s)], -1)
    tg = np.gradient(c, axis=0)
    tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-6)
    nrm = np.stack([-tg[:, 1], tg[:, 0]], -1) * width / 2
    lay = np.zeros(img.shape[:2], np.float32)
    for i in range(len(c) - 1):
        q = np.array([[*(c[i] + nrm[i]), 0.0], [*(c[i + 1] + nrm[i + 1]), 0.0], [*(c[i + 1] - nrm[i + 1]), 0.0], [*(c[i] - nrm[i]), 0.0]])
        uv, z = project(q, K, Tinv)
        if (z < 1.0).any():
            continue
        cv2.fillConvexPoly(lay, uv.astype(np.int32), 1.0 - 0.6 * i / len(c), cv2.LINE_AA)
    a = cv2.GaussianBlur(lay, (0, 0), 1.5)[..., None] * 0.55
    img[:] = (img.astype(np.float32) * (1 - a) + BLUE * a).astype(np.uint8)


def brake_col(p):
    return (80, 200, 90) if p < 0.3 else ((40, 180, 250) if p < 0.6 else (60, 60, 240))


def panel(img, x0, y0, w, h, alpha=0.55):
    sub = img[y0:y0 + h, x0:x0 + w]
    sub[:] = (sub.astype(np.float32) * (1 - alpha)).astype(np.uint8)


def hud(img, r, hist, tag):
    F = cv2.FONT_HERSHEY_DUPLEX
    panel(img, 16, 16, 300, 196)
    cv2.putText(img, f"{r['speed'] * 3.6:.0f}", (32, 92), F, 2.4, (245, 247, 250), 3, cv2.LINE_AA)
    cv2.putText(img, "km/h  (speed head)", (32, 122), F, 0.55, (200, 205, 215), 1, cv2.LINE_AA)
    cv2.putText(img, f"peak decel next 2 s: {r['decel']:.1f} m/s2", (32, 156), F, 0.55, (200, 205, 215), 1, cv2.LINE_AA)
    cv2.putText(img, "blue = path head, next 3 s", (32, 186), F, 0.55, (255, 190, 120), 1, cv2.LINE_AA)
    x0 = DW - 336
    panel(img, x0, 16, 320, 160)
    cv2.putText(img, "P(hard brake) within", (x0 + 16, 46), F, 0.6, (230, 232, 238), 1, cv2.LINE_AA)
    for k, (lab, p) in enumerate(zip(("0.5 s", "1 s", "2 s"), r["brake"])):
        y = 70 + k * 34
        cv2.putText(img, lab, (x0 + 16, y + 18), F, 0.6, (220, 222, 228), 1, cv2.LINE_AA)
        cv2.rectangle(img, (x0 + 80, y), (x0 + 240, y + 22), (90, 90, 95), 1)
        cv2.rectangle(img, (x0 + 80, y), (x0 + 80 + int(160 * float(p)), y + 22), brake_col(float(p)), -1)
        cv2.putText(img, f"{100 * float(p):.0f}%", (x0 + 250, y + 18), F, 0.6, (240, 242, 246), 1, cv2.LINE_AA)
    # 10-s strip of P(within 1 s)
    sh, sy = 70, DH - 86
    panel(img, 16, sy, DW - 32, sh)
    if len(hist) > 1:
        xs = np.linspace(24, DW - 24, hist.maxlen)[-len(hist):]
        ys = sy + sh - 8 - np.array(hist) * (sh - 16)
        for i in range(len(hist) - 1):
            cv2.line(img, (int(xs[i]), int(ys[i])), (int(xs[i + 1]), int(ys[i + 1])), brake_col(hist[i + 1]), 2, cv2.LINE_AA)
    cv2.putText(img, "P(hard brake within 1 s), last 10 s", (24, sy + 18), F, 0.5, (210, 212, 220), 1, cv2.LINE_AA)
    tw = cv2.getTextSize(tag, F, 0.45, 1)[0][0]
    cv2.putText(img, tag, (DW - 24 - tw, sy + 18), F, 0.45, (190, 192, 200), 1, cv2.LINE_AA)


@torch.no_grad()
def infer(model, clips, dev):
    x = W.prep_video(torch.from_numpy(np.stack(clips)).to(dev), train=False)
    cam = torch.zeros(len(clips), dtype=torch.long, device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o = model(x, cam=cam)
    return [dict(speed=float(o["speed"][b].float()), brake=torch.sigmoid(o["brake"][b].float()).cpu().numpy(), decel=float(o["decel"][b].float()),
                 path3=o["path3"][b].float().cpu().numpy()) for b in range(len(clips))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cuts", action="store_true")
    ap.add_argument("--cut-thr", type=float, default=30.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--label", default="v7 world model ep18 (EMA), raw head outputs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    model, meta = E.load_ema(a.ckpt, "work", dev)
    model.eval()
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", a.video], capture_output=True, text=True).stdout.split()
    src_w, src_h = [int(x) for x in pr[0].split("x")]
    ca = SimpleNamespace(video=a.video, fit="crop", start=0.0, seconds=None, cam_height=1.3, cam_x=1.5, pitch_stride=20, max_pitch_deg=8.0)
    K, ext, f1280, pitch = SV.calibrate(model, ca, src_w, src_h, dev)
    K, Tinv = np.asarray(K, np.float64), np.linalg.inv(np.asarray(ext, np.float64))
    mp4 = os.path.join(a.out, f"{a.tag}.mp4")
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{DW}x{DH}", "-r", "10", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4], stdin=subprocess.PIPE)
    buf, hist, diffs = collections.deque(maxlen=W.FRAMES), collections.deque(maxlen=100), collections.deque(maxlen=30)
    pend, prev_g, cuts, fi, t0, rec = [], None, [], 0, time.time(), []
    tag = f"{a.label} | focal {f1280:.0f}px@1280"

    def flush():
        clips = [c for _, c, _ in pend if c is not None]
        outs = iter(infer(model, clips, dev)) if clips else iter(())
        for img, c, k in pend:
            img = img.copy()
            if c is None:
                cv2.putText(img, "new scene: warming up (16-frame window)", (32, DH // 2), cv2.FONT_HERSHEY_DUPLEX, 0.9, (240, 240, 240), 2, cv2.LINE_AA)
            else:
                r = next(outs)
                draw_ribbon(img, r["path3"], K, Tinv)
                hist.append(float(r["brake"][1]))
                hud(img, r, hist, tag)
                rec.append([k, r["speed"], *[float(x) for x in r["brake"]], r["decel"]])
            enc.stdin.write(np.ascontiguousarray(img).tobytes())
        pend.clear()

    for hi in hires_frames(a.video):
        fi += 1
        if a.limit and fi > a.limit:
            break
        lo = cv2.resize(hi, (384, 224), interpolation=cv2.INTER_AREA)[..., ::-1]
        g = cv2.resize(cv2.cvtColor(hi, cv2.COLOR_BGR2GRAY), (48, 28), interpolation=cv2.INTER_AREA).astype(np.float32)
        if a.cuts and prev_g is not None:
            d = float(np.abs(g - prev_g).mean())
            if d > a.cut_thr and d > 3.0 * (np.median(diffs) if len(diffs) else 0.0):
                cuts.append(fi)
                buf.clear()
                hist.clear()
            else:
                diffs.append(d)
        prev_g = g
        buf.append(lo)
        pend.append((hi, np.stack(list(buf)) if len(buf) == W.FRAMES else None, fi))
        if len(pend) >= a.batch:
            flush()
        if fi % 300 == 0:
            print(f"{time.strftime('%H:%M:%S')} frame {fi} {fi / (time.time() - t0):.1f} fps cuts {len(cuts)}", flush=True)
    flush()
    enc.stdin.close()
    enc.wait()
    s = np.array(rec)
    small = os.path.join(a.out, f"{a.tag}_small.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4, "-vf", "scale=960:-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p", "-movflags", "+faststart", small])
    notes = dict(video=a.video, ckpt=a.ckpt, epoch=meta.get("epoch"), frames=fi, cuts=cuts, focal_px_at_1280=f1280, pitch_down_deg=float(np.degrees(pitch)),
                 mean_speed_kmh=float(s[:, 1].mean() * 3.6), p_brake_1s_mean=float(s[:, 3].mean()), p_brake_1s_frac_over_0_5=float((s[:, 3] > 0.5).mean()), render_s=round(time.time() - t0, 1))
    np.save(os.path.join(a.out, f"{a.tag}_heads.npy"), s.astype(np.float32))       # frame, speed m/s, P(0.5/1/2 s), decel
    with open(os.path.join(a.out, f"{a.tag}_notes.json"), "w") as f:
        json.dump(notes, f, indent=1)
    print("DONE", json.dumps(notes), flush=True)


if __name__ == "__main__":
    main()
