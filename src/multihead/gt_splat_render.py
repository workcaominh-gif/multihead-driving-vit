"""Gaussian-splat renderer for the world model (run v5+): the model sees the last 16 frames, predicts one Gaussian per 4x4 pixel cell of the last frame
(centre = predicted depth along the pixel ray + offset, colour, opacity, scale, rotation) and gsplat re-renders them.

  python gt_splat_render.py --ckpt $G/v5/run/last.pt --waymo-val work/vw --out $G/v5/splat [--seconds 20] [--shift 1.5 1.0 0]
Writes OUT/splat_<run>_20s.mp4 (1280x720: real | same-view re-render | novel view (camera 1.5 m left, 1 m up) | splats coloured by depth in the novel view;
H.264 yuv420p faststart), OUT/splat_<run>_sheet.png (contact sheet) and OUT/splat_<run>_metrics.json (PSNR / SSIM of the same-view re-render against the real
frame, and PSNR of the renders into the +-0.6 s frames with moving objects masked, over val windows).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent), "work"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import gt_data as G  # noqa: E402
import gt_eval as E  # noqa: E402
import gt_render as R  # noqa: E402
import splat as S  # noqa: E402
import world as W  # noqa: E402

H, Wd = W.H_IN, W.W_IN


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


@torch.no_grad()
def gaussians_for(model, frames, ts, K, dev):
    clips = np.stack([frames[t - W.FRAMES + 1:t + 1] for t in ts])
    x = W.prep_video(torch.from_numpy(clips).to(dev), train=False)
    B = len(ts)
    rinv = torch.eye(3, device=dev)[None].repeat(B, 1, 1)
    Kt = torch.as_tensor(K, dtype=torch.float32, device=dev)[None].repeat(B, 1)
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
        out = model(x, src=torch.from_numpy(clips[:, -1]).to(dev), gcam=(rinv, Kt))
    return out["gs"]


def view_mat(shift):
    """source camera -> a camera displaced by `shift` = (right, down, forward) metres in the source frame (OpenCV axes)"""
    M = torch.eye(4)
    M[:3, 3] = -torch.tensor(shift, dtype=torch.float32)
    return M


@torch.no_grad()
def render_views(g, b, K, dev, mats, depth_color=False):
    Kt = torch.as_tensor(K, dtype=torch.float32, device=dev)
    colors = g["colors"][b]
    if depth_color:
        inv = (1.0 / g["means"][b, :, 2].clamp(min=0.5)).clamp(0, 1.0)             # near = warm
        u8 = (inv.sqrt() * 255).byte().cpu().numpy().reshape(-1, 1)
        bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO).reshape(-1, 3)[:, ::-1].copy()
        colors = torch.from_numpy(bgr).float().div(255).to(dev)
    rgb, alpha = S.rasterize(g["means"][b], g["quats"][b], g["scales"][b], g["opac"][b], colors, mats.to(dev), Kt, H=H, W=Wd, scale=1.0)
    return rgb.clamp(0, 1), alpha


def to_u8(t):
    return (t.clamp(0, 1) * 255).byte().cpu().numpy()


def panel(img, title):
    img = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
    cv2.putText(img, title, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def psnr(a, b, m=None):
    e = ((a - b) ** 2).mean(-1)
    e = (e * m).sum() / max(float(m.sum()), 1.0) if m is not None else e.mean()
    return float(-10 * np.log10(max(float(e), 1e-8)))


@torch.no_grad()
def metrics(model, ds, dev, max_segs=6, stride=10, bs=4):
    P, Sm, Pn, per = [], [], [], []
    segs = [i for i, sg in enumerate(ds.segs) if sg.has_pose and not sg.static][:max_segs]
    for si in segs:
        sg = ds.segs[si]
        frames = E.read_frames(sg)
        ts = list(range(W.FRAMES - 1, sg.n - 8, stride))
        sp, ss, sn = [], [], []
        for i in range(0, len(ts), bs):
            tb = ts[i:i + bs]
            g = gaussians_for(model, frames, tb, sg.K, dev)
            for j, t in enumerate(tb):
                tg = G.render_targets(sg, t)
                I = torch.eye(4)[None]
                rgb, _ = render_views(g, j, sg.K, dev, I)
                pr = rgb[0].permute(2, 0, 1)[None]
                real = torch.from_numpy(frames[t]).to(dev).permute(2, 0, 1)[None].float() / 255
                sp.append(psnr(pr[0].permute(1, 2, 0).cpu().numpy(), real[0].permute(1, 2, 0).cpu().numpy()))
                ss.append(float(S.ssim_map(pr, real).mean()))
                Kh = torch.as_tensor(tg["rK"] * 2.0, device=dev)
                rr, _ = S.rasterize(g["means"][j], g["quats"][j], g["scales"][j], g["opac"][j], g["colors"][j], torch.from_numpy(tg["rrel"]).to(dev), Kh)
                for k in (1, 2):                                                      # earlier / later frame, moving objects masked
                    sn.append(psnr(rr[k].cpu().numpy(), tg["rtgt"][k].astype(np.float32) / 255, tg["rmask"][k].astype(np.float32)))
        per.append(dict(seg=Path(sg.ann_path).name[:24], same_view_psnr=round(float(np.mean(sp)), 3), same_view_ssim=round(float(np.mean(ss)), 4),
                        other_frame_psnr=round(float(np.mean(sn)), 3), windows=len(sp)))
        P += sp
        Sm += ss
        Pn += sn
        say("metrics", per[-1])
    return dict(same_view_psnr=round(float(np.mean(P)), 3), same_view_ssim=round(float(np.mean(Sm)), 4), other_frame_psnr_masked=round(float(np.mean(Pn)), 3),
                windows=len(P), per_segment=per)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--run", default="v5")
    ap.add_argument("--waymo-val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--code-dir", default="work")
    ap.add_argument("--seconds", type=int, default=20)
    ap.add_argument("--shift", type=float, nargs=3, default=[-1.5, -1.0, 0.0], help="novel camera (right, down, forward) m: default 1.5 m left, 1 m up")
    ap.add_argument("--max-segs", type=int, default=6)
    ap.add_argument("--seg-index", type=int, default=-1, help="index into the posed val drives; -1 = longest")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, meta = E.load_ema(a.ckpt, a.code_dir, dev)
    say("loaded", meta)
    ds = G.GTDataset(a.waymo_val, train=False)
    # Waymo drives are ~20 s (<= 199 frames), so "seconds*10 + 20" frames never exists: take the longest posed drive
    # (or --seg-index) and render as much of it as there is
    cand = [i for i, sg in enumerate(ds.segs) if sg.has_pose and not sg.static]
    si = cand[a.seg_index] if a.seg_index >= 0 else max(cand, key=lambda i: ds.segs[i].n)
    sg = ds.segs[si]
    frames = E.read_frames(sg)
    ts = list(range(W.FRAMES - 1, min(sg.n - 1, a.seconds * 10 + W.FRAMES - 1)))
    mats = torch.stack([torch.eye(4), view_mat(a.shift)])
    imgs = []
    for i in range(0, len(ts), 4):
        tb = ts[i:i + 4]
        g = gaussians_for(model, frames, tb, sg.K, dev)
        for j, t in enumerate(tb):
            same, _ = render_views(g, j, sg.K, dev, mats[:1])
            nov, al = render_views(g, j, sg.K, dev, mats[1:])
            dep, al2 = render_views(g, j, sg.K, dev, mats[1:], depth_color=True)
            dep = dep * al2 + (1 - al2) * 0.12
            top = np.hstack([panel(frames[t][:, :, ::-1].copy(), "real"), panel(to_u8(same[0])[:, :, ::-1].copy(), "model re-render (same view)")])
            bot = np.hstack([panel(to_u8(nov[0])[:, :, ::-1].copy(), f"novel view ({-a.shift[0]:.1f} m left, {-a.shift[1]:.1f} m up)"),
                             panel(to_u8(dep[0])[:, :, ::-1].copy(), "splats by depth (warm = near)")])
            imgs.append(np.vstack([top, bot]))
    R.encode(imgs, out / f"splat_{a.run}_20s.mp4", 10, size=(1280, 720))
    R.sheet(imgs, out / f"splat_{a.run}_sheet.png")
    say("wrote video", len(imgs), "frames")
    rep = dict(run=a.run, **meta, video_segment=Path(sg.ann_path).name, shift_right_down_fwd=a.shift, **metrics(model, ds, dev, a.max_segs))
    (out / f"splat_{a.run}_metrics.json").write_text(json.dumps(rep, indent=1))
    say("metrics", {k: v for k, v in rep.items() if k != "per_segment"})


if __name__ == "__main__":
    main()
