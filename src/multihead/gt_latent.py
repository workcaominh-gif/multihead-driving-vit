"""Latent-space panel (640x720) drawn next to the annotated frame: what the encoder groups together, how surprised it is, and where the situation sits.

1. encoder features: PCA (fit once per video) of the patch tokens of the current clip's last temporal slot (14x24x384) -> RGB
2. surprise: 1 - cos(predicted future latent at t, pooled tokens of the clip ending t + 1 s), the same target as world_train.py (mean of tokens())
3. world-state map: 2-D PCA of the pooled head input z over all windows; trajectory coloured by ego speed, GT hard-brake windows ringed red
"""
import cv2
import numpy as np

import gt_render as R

PW, PH = 640, 720
BG = (22, 22, 22)


def pca_fit(x, k):
    mu = x.mean(0)
    _, _, vt = np.linalg.svd(x - mu, full_matrices=False)
    return mu, vt[:k]


class LatentPanel:
    def __init__(self, res, fps, speed, brake, seed=0):
        """res: run_windows output (needs lat_tok, lat_z, lat_pool, latent per window); speed / brake: GT per window (nan / -1 unknown)"""
        n = len(res)
        self.n, self.fps = n, fps
        self.speed = np.asarray(speed, np.float32)
        self.brake = np.asarray(brake)
        pool = np.stack([r["lat_pool"] for r in res])
        pred = np.stack([r["latent"] for r in res])
        s = np.full(n, np.nan, np.float32)
        for i in range(n - fps):                                   # target = pooled tokens of the window one second later (same encoder pass)
            a, b = pred[i], pool[i + fps]
            s[i] = 1 - float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
        self.surprise = s
        ok = np.isfinite(s)
        self.thr = float(np.nanmean(s) + 1.5 * np.nanstd(s)) if ok.sum() > 3 else np.inf
        self.spikes = ok & (s > self.thr)
        rng = np.random.default_rng(seed)
        toks = np.stack([r["lat_tok"].reshape(-1, r["lat_tok"].shape[-1]) for r in res])        # n x 336 x 384
        samp = toks[:, rng.choice(toks.shape[1], 48, replace=False)].reshape(-1, toks.shape[-1])
        self.mu, self.vt = pca_fit(samp, 3)
        pr = (samp - self.mu) @ self.vt.T
        self.lo, self.hi = np.percentile(pr, 2, 0), np.percentile(pr, 98, 0)
        z = np.stack([r["lat_z"] for r in res])
        self.zmu, zv = pca_fit(z, 2)
        xy = (z - self.zmu) @ zv.T
        self.xy = xy.astype(np.float32)
        self.toks = toks

    def feat_rgb(self, i):
        pr = (self.toks[i] - self.mu) @ self.vt.T
        c = np.clip((pr - self.lo) / (self.hi - self.lo + 1e-8), 0, 1).reshape(14, 24, 3)
        return (cv2.resize((c * 255).astype(np.uint8), (480, 270), interpolation=cv2.INTER_CUBIC))

    def save(self, path):
        np.savez_compressed(path, surprise=self.surprise, xy=self.xy, speed=self.speed, brake=self.brake, spike=self.spikes, fps=self.fps, spike_thr=self.thr)

    def draw(self, i):
        p = np.zeros((PH, PW, 3), np.uint8)
        p[:] = BG
        R.txt(p, "1. Encoder features (PCA->RGB)", (12, 20), 0.5, (255, 255, 255))
        R.txt(p, "same colour = model sees the same kind of thing", (12, 38), 0.42, (190, 190, 190))
        p[46:316, 80:560] = cv2.cvtColor(self.feat_rgb(i), cv2.COLOR_RGB2BGR)
        cv2.rectangle(p, (80, 46), (560, 316), (255, 255, 255), 1)
        # --- surprise
        y0, y1 = 352, 500
        R.txt(p, "2. Surprise = 1 - cos(predicted +1 s latent, actual)", (12, 332), 0.5)
        R.txt(p, "spikes (red): the world did something unexpected", (12, 346), 0.4, (190, 190, 190))
        x0, x1 = 40, PW - 14
        top = max(float(np.nanmax(self.surprise)) if np.isfinite(self.surprise).any() else 1e-3, 1e-3) * 1.1
        xs = lambda k: int(x0 + (x1 - x0) * k / max(1, self.n - 1))
        ys = lambda v: int(y1 - (y1 - y0 - 12) * min(v / top, 1))
        cv2.rectangle(p, (x0, y0 + 4), (x1, y1), (60, 60, 60), 1)
        if np.isfinite(self.thr):
            cv2.line(p, (x0, ys(self.thr)), (x1, ys(self.thr)), (80, 80, 200), 1, cv2.LINE_AA)
        v = np.isfinite(self.surprise)
        if v.sum() > 1:
            pts = np.array([(xs(k), ys(self.surprise[k])) for k in np.where(v)[0]], np.int32)
            cv2.polylines(p, [pts], False, (230, 200, 90), 2, cv2.LINE_AA)
        for k in np.where(self.spikes)[0]:
            cv2.circle(p, (xs(k), ys(self.surprise[k])), 4, (40, 40, 235), -1, cv2.LINE_AA)
        cv2.line(p, (xs(i), y0 + 4), (xs(i), y1), (255, 255, 255), 2)
        cur = self.surprise[i]
        R.txt(p, f"now {cur:.3f}" if np.isfinite(cur) else "now n/a", (x1 - 90, y0 + 20), 0.45, (255, 255, 255))
        R.txt(p, "0", (22, y1), 0.38, (170, 170, 170))
        R.txt(p, f"{top:.2f}", (4, y0 + 14), 0.36, (170, 170, 170))
        R.txt(p, f"time 0-{(self.n - 1) / self.fps:.0f} s", (x0, y1 + 14), 0.38, (170, 170, 170))
        # --- world-state map
        R.txt(p, "3. World-state map (PCA of pooled z): similar situations sit close together", (12, 534), 0.45)
        R.txt(p, "line = trajectory, colour = ego speed; red ring = GT hard brake", (12, 550), 0.4, (190, 190, 190))
        mx0, mx1, my0, my1 = 20, PW - 20, 562, PH - 14
        lo, hi = self.xy.min(0), self.xy.max(0)
        mp = lambda q: (int(mx0 + (mx1 - mx0) * (q[0] - lo[0]) / (hi[0] - lo[0] + 1e-8)), int(my1 - (my1 - my0) * (q[1] - lo[1]) / (hi[1] - lo[1] + 1e-8)))
        cv2.rectangle(p, (mx0, my0), (mx1, my1), (60, 60, 60), 1)
        sp = np.nan_to_num(self.speed, nan=0.0)
        cmax = max(float(np.percentile(sp, 98)), 1.0)
        col = cv2.applyColorMap((np.clip(sp / cmax, 0, 1) * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
        P = [mp(q) for q in self.xy]
        for k in range(self.n - 1):
            cv2.line(p, P[k], P[k + 1], tuple(int(c) for c in col[k]), 2 if k < i else 1, cv2.LINE_AA)
        for k in np.where(self.brake == 1)[0]:
            cv2.circle(p, P[k], 6, (40, 40, 235), 2, cv2.LINE_AA)
        cv2.circle(p, P[i], 9, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(p, P[i], 9, (0, 0, 0), 2, cv2.LINE_AA)
        R.txt(p, f"speed 0-{cmax:.0f} m/s (blue-red)  now {sp[i]:.1f}", (mx0 + 6, my0 + 16), 0.4)
        return p


def side_by_side(img, panel):
    return np.hstack([img, panel])


def panel_sheet(panels, path, k=4):
    sel = [panels[int(j)] for j in np.linspace(0, len(panels) - 1, k)]
    cv2.imwrite(str(path), np.hstack(sel))
