"""v7.2: train ONLY the motion and focal readouts (+ 2-parameter brake calibration) on a FROZEN v7 ep18 trunk.  See docs/v72_plan_2026-11-25.md.

Frozen: encoder, t_fuse, spat, decoders, detector, depth, seg, path, splats, latent target (the whole model is eval(); no module but the two copied heads is in an optimiser).
Because the heads are MLPs on the pooled vector z (out['lat_z']), z is cached (detached, no augmentation except real-pixel crops) and the heads train on the cache.
motion / focal feed NOTHING else in world.py (grep: only the output dict, the loss and metrics), so depth / recall / matched position are bit-identical to v7 ep18.

phases: extract (GPU)  ->  fit (CPU/GPU, seconds)  ->  eval on untouched test drives  ->  save immutable checkpoints (local + Drive).
env: V72_OUT (Drive dir), V72_SMOKE=1 (tiny), V72_HOURS (cap, default 2.5)
"""
import argparse, copy, json, os, sys, time
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as Fn

os.environ.setdefault("BDD_MOTION", "1")
import gt_eval as E, gt_data7 as D7, gt_val_split as VS, world as W

T0 = time.time()
SC = torch.tensor([10, 3, 1, 0.1, 0.1, 0.3])             # per-component scale of the motion head output (same as world.py)
CROPS_TRAIN = (1.0, 0.85, 0.70)
CROPS_EVAL = (1.0, 0.925, 0.775, 0.60)                    # .925 / .775 = intermediate scales never trained; .60 = beyond the trained range


def say(*a):
    print(time.strftime("%H:%M:%S"), f"[{(time.time() - T0) / 60:5.1f}m]", *a, flush=True)


def euler_np(R):
    return np.array([np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])])


def rot_t(e):                                              # e [...,3] = (roll, pitch, yaw); R = Rz Ry Rx (same convention as gt_data.euler)
    r, p, y = e[..., 0], e[..., 1], e[..., 2]
    cr, sr, cp, sp, cy, sy = r.cos(), r.sin(), p.cos(), p.sin(), y.cos(), y.sin()
    R = torch.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, -sp, cp * sr, cp * cr], -1)
    return R.reshape(*e.shape[:-1], 3, 3)


def compose_t(a, b):                                       # a, b [...,6] (xyz, rpy) -> a o b
    Ra, Rb = rot_t(a[..., 3:]), rot_t(b[..., 3:])
    t = a[..., :3] + (Ra @ b[..., :3, None])[..., 0]
    R = Ra @ Rb
    e = torch.stack([torch.atan2(R[..., 2, 1], R[..., 2, 2]), -torch.asin(R[..., 2, 0].clamp(-1, 1)), torch.atan2(R[..., 1, 0], R[..., 0, 0])], -1)
    return torch.cat([t, e], -1), R


class Items(torch.utils.data.Dataset):
    """window = (seg index, t, cam, crop fraction, seed). Real-pixel crop of the stored 448x768 frame, resized back to the input size (NO border fill)."""
    def __init__(self, ds, items):
        self.ds, self.items = ds, items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        si, t, cam, c, seed = self.items[i]
        sg = self.ds.segs[si]
        clip = self.ds.read_clip(sg, t, cam)
        h, w = clip.shape[1:3]
        s = self.ds.build(sg, t, cam, video=clip)
        foc = float(s["focal"])
        if c < 0.999:
            r = np.random.default_rng(seed)
            cw, ch = int(round(c * w)), int(round(c * h))
            x0, y0 = int(r.integers(0, w - cw + 1)), int(r.integers(0, h - ch + 1))
            clip = np.stack([cv2.resize(np.ascontiguousarray(f[y0:y0 + ch, x0:x0 + cw]), (w, h), interpolation=cv2.INTER_LINEAR) for f in clip])
            foc = foc / c                                    # fx' / W_out for a crop of width fraction c
        mo = np.asarray(s["motion"], np.float32)
        return dict(video=np.ascontiguousarray(clip), motion=mo, mw=np.asarray(s.get("motion_w", np.ones(6, np.float32)), np.float32), mok=np.bool_(s["motion_ok"]),
                    focal=np.float32(foc), brake=np.asarray(self.ds.brake(sg, t)[0], np.float32), row=np.int64(i))


@torch.no_grad()
def extract(model, ds, items, dev, bs=8, workers=6, tag=""):
    dl = torch.utils.data.DataLoader(Items(ds, items), batch_size=bs, shuffle=False, num_workers=workers, prefetch_factor=3 if workers else None)
    cols = {k: [] for k in ("z", "focal_v7", "motion_v7", "brake_logit", "motion", "mw", "mok", "focal", "brake")}
    t0 = time.time()
    for n, b in enumerate(dl):
        x = W.prep_video(b["video"].to(dev), train=False)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            out = model(x)
        cols["z"].append(out["lat_z"].float().cpu()); cols["focal_v7"].append(out["focal"].float().cpu()); cols["motion_v7"].append(out["motion"].float().cpu())
        cols["brake_logit"].append(out["brake"].float().cpu())
        for k in ("motion", "mw", "mok", "focal", "brake"):
            cols[k].append(b[k])
        if n % 40 == 0:
            say(f"extract {tag} {n * bs}/{len(items)}  {(n + 1) * bs / (time.time() - t0):.1f} win/s")
    return {k: torch.cat(v).numpy() for k, v in cols.items()}


def pick_waymo_train(ds, npairs, rng, nseg):
    segs = [i for i, s in enumerate(ds.segs) if s.waymo and s.full and s.has_pose and not s.static]
    rng.shuffle(segs)
    segs = segs[:nseg]
    per = max(1, npairs // max(len(segs), 1))
    pairs = []
    for si in segs:
        sg = ds.segs[si]
        F = sg.fps
        lo, hi = max(W.FRAMES - 1, F), sg.n - 3 * sg.fps - 2 - F
        if hi <= lo:
            continue
        for t in rng.choice(np.arange(lo, hi), size=min(per, hi - lo), replace=False):
            pairs.append((si, int(t)))
    return pairs


def gt_rel(sg, a, b):
    T = np.linalg.inv(sg.pose[a]) @ sg.pose[b]
    return np.concatenate([T[:3, 3], euler_np(T[:3, :3])]).astype(np.float32)


def huber(x, y, beta=1.0):
    return Fn.smooth_l1_loss(x, y, beta=beta, reduction="none")


def fit_heads(model, tr, pairs_gt, dev, steps, epoch_steps, bsz=8, lr=1e-4, outdir=None, tag="", val=None):
    mh, fh = copy.deepcopy(model.motion).float().to(dev), copy.deepcopy(model.focal).float().to(dev)
    for m in (mh, fh):
        m.requires_grad_(True)
        m.train()
    opt = torch.optim.AdamW([dict(params=mh.parameters(), lr=lr), dict(params=fh.parameters(), lr=lr)], weight_decay=1e-4)   # fresh state, one group per head
    sc = SC.to(dev)
    z = torch.from_numpy(tr["z"]).to(dev)
    mo, mw, mok = torch.from_numpy(np.nan_to_num(tr["motion"])).to(dev), torch.from_numpy(tr["mw"]).to(dev), torch.from_numpy(tr["mok"]).to(dev)
    fo, src = torch.from_numpy(tr["focal"]).to(dev), tr["src"]
    wi, bi = np.where(src == 0)[0], np.where(src == 1)[0]
    fi = np.where((src == 0) & np.isfinite(tr["focal"]) & (tr["focal"] > 0))[0]
    pa, pb, pgt = pairs_gt
    pa, pb, pgt = torch.as_tensor(pa).to(dev), torch.as_tensor(pb).to(dev), torch.from_numpy(pgt).to(dev)
    rng = np.random.default_rng(0)
    hist, ckpts = [], []
    for st in range(1, steps + 1):
        nw, nb = (6, 2) if len(bi) else (bsz, 0)
        idx = np.concatenate([rng.choice(wi, nw), rng.choice(bi, nb) if nb else np.zeros(0, int)])
        pm = mh(z[idx]) * sc
        ok = mok[idx]
        lm = (huber(pm / sc, mo[idx] / sc) * mw[idx]).sum(-1)                 # per-valid-component Huber (BDD: forward + yaw only, mw = 0 elsewhere)
        lm = lm[ok].mean() if ok.any() else pm.sum() * 0
        flat = ok & (mo[idx][:, 2].abs() < 0.1) & (mw[idx][:, 2] > 0)         # v7.1 flat-road term kept (weight .3)
        if flat.any():
            lm = lm + 0.3 * huber(pm[flat][:, [2, 4]] / torch.tensor([0.1, 0.01], device=dev), mo[idx][flat][:, [2, 4]] / torch.tensor([0.1, 0.01], device=dev)).mean()
        k = rng.choice(len(pa), 4)                                              # composed pose over two contiguous 1 s windows (2 s), slopes included
        ma, mb_ = mh(z[pa[k]]) * sc, mh(z[pb[k]]) * sc
        comp, Rp = compose_t(ma, mb_)
        g = pgt[k]
        Rg = rot_t(g[:, 3:])
        Re = Rp.transpose(-1, -2) @ Rg
        rv = torch.stack([Re[:, 2, 1] - Re[:, 1, 2], Re[:, 0, 2] - Re[:, 2, 0], Re[:, 1, 0] - Re[:, 0, 1]], -1) / 2
        lc = huber((comp[:, :3] - g[:, :3]) / torch.tensor([20., 6., 2.], device=dev), torch.zeros(4, 3, device=dev)).sum(-1).mean() \
            + huber(rv / torch.tensor([0.2, 0.2, 0.6], device=dev), torch.zeros(4, 3, device=dev)).sum(-1).mean()
        fidx = rng.choice(fi, bsz)
        pf = fh(z[fidx])[:, 0].float().clamp(-1.5, 1.5)
        lf = huber(pf * 5, torch.log(fo[fidx]) * 5).mean()                    # target log(fx' / W_out), calibrated Waymo only
        loss = lm + 0.2 * lc + lf
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if st % 100 == 0:
            hist.append((st, float(lm), float(lc), float(lf)))
            say(f"fit step {st}/{steps} motion {float(lm):.4f} composed {float(lc):.4f} focal {float(lf):.4f}")
        if st % epoch_steps == 0:
            ep = st // epoch_steps
            ck = dict(motion={k: v.cpu() for k, v in mh.state_dict().items()}, focal={k: v.cpu() for k, v in fh.state_dict().items()}, step=st, epoch=ep, lr=lr, bsz=bsz)
            save_new(ck, os.path.join(outdir, f"motion_head_ep{ep:02d}.pt"))
            ckpts.append(ep)
    return mh.eval(), fh.eval(), hist, ckpts


def save_new(obj, path):
    if os.path.exists(path):
        raise FileExistsError(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(obj, path)


def load_heads(model, ck, dev):
    mh, fh = copy.deepcopy(model.motion).to(dev), copy.deepcopy(model.focal).to(dev)
    mh.load_state_dict(ck["motion"]); fh.load_state_dict(ck["focal"])
    return mh.eval(), fh.eval()


def chain_eval(ev, mh, dev, key="v72"):
    """compose the 1 s motion predictions of contiguous windows (spacing = fps) per drive from the first window's start; drift vs GT pose."""
    out = []
    for d in ev["drives"]:
        rows = d["chain_rows"]
        if len(rows) < 3:
            continue
        if key == "v7":
            m = torch.from_numpy(ev["motion_v7"][rows])
        else:
            with torch.no_grad():
                m = (mh(torch.from_numpy(ev["z"][rows]).to(dev)) * SC.to(dev)).cpu()
        P = torch.zeros(6)
        res = []
        for j in range(len(rows)):
            P, _ = compose_t(P, m[j])
            g = torch.from_numpy(d["gt_cum"][j])
            res.append(torch.cat([P[:3] - g[:3], torch.tensor([float(P[3] - g[3]), float(P[4] - g[4]), float(((P[5] - g[5]) + np.pi) % (2 * np.pi) - np.pi)])]).numpy())
        res = np.array(res)
        dist = np.linalg.norm(d["gt_cum"][:, :2], axis=-1)
        out.append(dict(name=d["name"], n=len(rows), dist_m=float(dist[-1]), net_dz_over_dist=float(abs(d["gt_cum"][-1, 2]) / max(dist[-1], 1.0)),
                        end_err_xy=float(np.linalg.norm(res[-1, :2])), end_err_z=float(res[-1, 2]), end_err_pitch_deg=float(np.degrees(res[-1, 4])), end_err_yaw_deg=float(np.degrees(res[-1, 5])),
                        end_err_pct_path=float(100 * np.linalg.norm(res[-1, :3]) / max(dist[-1], 1.0)), mean_err_z=float(res[:, 2].mean()), max_abs_z=float(np.abs(res[:, 2]).max())))
    return out


def summarize_chain(rs):
    def agg(sub):
        if not sub:
            return None
        f = lambda k: np.array([r[k] for r in sub])
        return dict(n_drives=len(sub), end_err_xy_median=round(float(np.median(f("end_err_xy"))), 3), end_err_pct_path_median=round(float(np.median(f("end_err_pct_path"))), 3),
                    signed_vertical_end_mean=round(float(f("end_err_z").mean()), 3), signed_vertical_end_median=round(float(np.median(f("end_err_z"))), 3), vertical_abs_end_median=round(float(np.median(np.abs(f("end_err_z")))), 3),
                    pitch_end_signed_mean_deg=round(float(f("end_err_pitch_deg").mean()), 3), pitch_end_abs_median_deg=round(float(np.median(np.abs(f("end_err_pitch_deg")))), 3),
                    yaw_end_abs_median_deg=round(float(np.median(np.abs(f("end_err_yaw_deg")))), 3), dist_median_m=round(float(np.median(f("dist_m"))), 1))
    flat = [r for r in rs if r["net_dz_over_dist"] < 0.01]
    grade = [r for r in rs if r["net_dz_over_dist"] >= 0.01]
    return dict(all=agg(rs), flat=agg(flat), grade=agg(grade))


def fit_platt(l, y, iters=200):
    """p = sigmoid(a l + b), a = exp(theta) > 0, plain unweighted BCE (LBFGS)."""
    l, y = torch.tensor(l, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
    th = torch.tensor([0.0, float(np.log(max(y.mean().item(), 1e-4) / (1 - y.mean().item() + 1e-9)) - l.mean().item())], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([th], lr=0.5, max_iter=iters, line_search_fn="strong_wolfe")

    def clo():
        opt.zero_grad()
        loss = Fn.binary_cross_entropy_with_logits(th[0].exp() * l + th[1], y)
        loss.backward()
        return loss
    opt.step(clo)
    return float(th[0].exp()), float(th[1])


def brake_metrics(p, y, bins=10):
    p, y = np.asarray(p, np.float64), np.asarray(y, np.float64)
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    o = np.argsort(p)
    ch = np.array_split(o, bins) if len(p) >= bins else [o]
    rel = [dict(mean_p=round(float(p[c].mean()), 5), event_rate=round(float(y[c].mean()), 5), n=int(len(c))) for c in ch if len(c)]
    pos, neg = p[y == 1], p[y == 0]
    roc = float("nan")
    if len(pos) and len(neg):
        r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1.0
        roc = float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
    return dict(n=int(len(p)), prevalence=round(float(y.mean()), 5), mean_p=round(float(p.mean()), 5), nll=round(float(-(y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean()), 5),
                brier=round(float(((p - y) ** 2).mean()), 5), brier_climatology=round(float(y.mean() * (1 - y.mean())), 5), roc_auc=round(roc, 4),
                pr_auc=round(float(E.average_precision(p, y)), 4) if y.sum() else None, ece=round(float(sum(r["n"] * abs(r["mean_p"] - r["event_rate"]) for r in rel) / len(p)), 5), reliability=rel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="data/world_gt/v7/run/ema_ep18.pt")
    ap.add_argument("--train-w", default="work/v72tw"); ap.add_argument("--train-b", default="work/v72tb")
    ap.add_argument("--val", default="work/v71val"); ap.add_argument("--bdd-val", default="work/v71bval")
    ap.add_argument("--split", default="data/world_gt/v7/val_split.json")
    ap.add_argument("--out", default=os.environ.get("V72_OUT", "data/world_gt/v7_2"))
    ap.add_argument("--local", default="work/v72out")
    ap.add_argument("--pairs", type=int, default=2400); ap.add_argument("--train-segs", type=int, default=120); ap.add_argument("--bdd-win", type=int, default=2000)
    ap.add_argument("--focal-crop-frac", type=float, default=0.5)
    ap.add_argument("--dev-segs", type=int, default=40); ap.add_argument("--test-segs", type=int, default=60)
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--epoch-steps", type=int, default=500)
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    smoke = os.environ.get("V72_SMOKE") == "1"
    if smoke:
        a.pairs, a.train_segs, a.bdd_win, a.dev_segs, a.test_segs, a.steps, a.epoch_steps = 16, 4, 16, 3, 3, 200, 100
    dev = "cuda"
    cap = float(os.environ.get("V72_CAP_GB", "0"))
    if cap:
        torch.cuda.set_per_process_memory_fraction(cap * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory)
    os.makedirs(a.local, exist_ok=True)
    model, meta = E.load_ema(a.ckpt, "work", dev)
    model.eval(); model.keep = True
    for p in model.parameters():
        p.requires_grad_(False)
    say("model loaded", meta, "trainable params in trunk:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    rng = np.random.default_rng(0)
    # ------------------------------------------------------------------ train features
    dsw = D7.GT7Dataset(a.train_w, train=False, latent=False, cams=(0,))
    pairs = pick_waymo_train(dsw, a.pairs, rng, a.train_segs)
    say(f"waymo train segs {len(dsw.segs)}, {len(pairs)} pairs")
    items, pa, pb, pgt = [], [], [], []
    for (si, t) in pairs:
        sg = dsw.segs[si]; F = sg.fps
        pa.append(len(items)); items.append((si, t, 0, 1.0, 0))
        pb.append(len(items)); items.append((si, t + F, 0, 1.0, 0))
        pgt.append(gt_rel(sg, t - F, t + F))
    nfull = len(items)
    for j, (si, t) in enumerate(pairs[: int(len(pairs) * a.focal_crop_frac)]):          # real-pixel crops of the same windows (focal only)
        for c in CROPS_TRAIN[1:]:
            items.append((si, t, 0, c, 1000 + 7 * j + int(c * 100)))
    trw = extract(model, dsw, items, dev, a.bs, a.workers, "waymo-train")
    trw["src"] = np.zeros(len(items), np.int8)
    dsb = D7.GT7Dataset(a.train_b, train=False, latent=False, cams=(0,))
    bi = []
    for si, sg in enumerate(dsb.segs):
        if sg.static or getattr(sg, "bdd_mo", None) is None:
            continue
        ts = [t for t in range(max(sg.fps, W.FRAMES - 1), sg.n - 3 * sg.fps - 1) if np.isfinite(sg.bdd_mo[t, 0])]
        if ts:
            bi += [(si, int(t)) for t in rng.choice(ts, size=min(max(1, a.bdd_win // 60), len(ts)), replace=False)]
    rng.shuffle(bi)
    bi = [(si, t, 0, 1.0, 0) for si, t in bi[: a.bdd_win]]
    say(f"bdd train segs {len(dsb.segs)}, {len(bi)} windows")
    trb = extract(model, dsb, bi, dev, a.bs, a.workers, "bdd-train")
    trb["src"] = np.ones(len(bi), np.int8)
    tr = {k: np.concatenate([trw[k], trb[k]]) for k in trw}
    tr["focal"][tr["src"] == 1] = np.nan
    np.savez_compressed(os.path.join(a.local, "train_feats.npz"), **tr, pa=np.array(pa), pb=np.array(pb), pgt=np.array(pgt))
    # ------------------------------------------------------------------ eval features (untouched Waymo val drives: dev for the brake fit, test for every report)
    dsv = D7.GT7Dataset(a.val, train=False, latent=False, cams=(0,))
    man = VS.load_or_make(a.val, a.split)
    ev = dict(drives=[])
    items, rows = [], []
    for part, lim in (("dev", a.dev_segs), ("test", a.test_segs)):
        names = set(man[part])
        sl = [i for i, s in enumerate(dsv.segs) if s.name in names and s.has_pose][:lim]
        for si in sl:
            sg = dsv.segs[si]; F = sg.fps; h = max(1, F // 2)
            lo = max(W.FRAMES - 1, F)
            ts = list(range(lo, sg.n - 3 * sg.fps - 1, h))
            if len(ts) < 3:
                continue
            r0 = len(items)
            for t in ts:
                items.append((si, t, 0, 1.0, 0))
            chain_t = ts[::2]                                # spacing F when h = F / 2 (fps even)
            cr = [r0 + 2 * j for j in range(len(chain_t))]
            gt = np.array([gt_rel(sg, lo - F, t) for t in chain_t])
            ev["drives"].append(dict(part=part, name=sg.name, rows=list(range(r0, len(items))), chain_rows=cr, gt_cum=gt, ts=ts, fps=F))
    say(f"eval windows (brake + chain): {len(items)} in {len(ev['drives'])} drives")
    e1 = extract(model, dsv, items, dev, a.bs, a.workers, "val-chain")
    nf = min(300, sum(len(d["rows"]) for d in ev["drives"] if d["part"] == "test"))
    test_rows = [(i, it) for d in ev["drives"] if d["part"] == "test" for i, it in zip(d["rows"], [items[r] for r in d["rows"]])]
    fit_items = [it for _, it in test_rows[:: max(1, len(test_rows) // nf)]][:nf]
    fe = {}
    for c in CROPS_EVAL:
        its = [(si, t, 0, c, 5000 + k) for k, (si, t, _, _, _) in enumerate(fit_items)]
        fe[c] = extract(model, dsv, its, dev, a.bs, a.workers, f"focal-eval-{c}")
    ev.update(e1)
    # BDD val: window-level motion + a look at what the "120 s" segment is
    dbv = D7.GT7Dataset(a.bdd_val, train=False, latent=False, cams=(0,))
    bd = []
    for si, sg in enumerate(dbv.segs):
        if not sg.static:
            bd.append(dict(name=sg.name, n=int(sg.n), fps=float(sg.fps), seconds=round(sg.n / sg.fps, 1), has_mo=getattr(sg, "bdd_mo", None) is not None))
    say("BDD val video segments:", json.dumps(bd[:12]), "... total", len(bd))
    bit = []
    for si, sg in enumerate(dbv.segs):
        if sg.static or getattr(sg, "bdd_mo", None) is None:
            continue
        bit += [(si, t, 0, 1.0, 0) for t in range(max(sg.fps, W.FRAMES - 1), sg.n - 3 * sg.fps - 1, sg.fps)][:25]
    bit = bit[: (12 if smoke else 400)]
    ebd = extract(model, dbv, bit, dev, a.bs, a.workers, "bdd-val") if bit else None
    np.savez_compressed(os.path.join(a.local, "eval_feats.npz"), **{f"ev_{k}": v for k, v in ev.items() if isinstance(v, np.ndarray)})
    say("extraction done; fitting heads")
    # ------------------------------------------------------------------ fit
    odir = a.out
    os.makedirs(odir, exist_ok=True)
    pgt_a = np.array(pgt, np.float32)
    mh, fh, hist, ckpts = fit_heads(model, tr, (np.array(pa), np.array(pb), pgt_a), dev, a.steps, a.epoch_steps, a.bs, 1e-4, odir)
    # select the epoch by DEV-drive composed vertical + xy drift (test untouched)
    best, bestv = None, 1e9
    devd = [d for d in ev["drives"] if d["part"] == "dev"]
    tstd = [d for d in ev["drives"] if d["part"] == "test"]
    sel = {}
    for ep in ckpts:
        ck = torch.load(os.path.join(odir, f"motion_head_ep{ep:02d}.pt"), weights_only=False)
        m_, _ = load_heads(model, ck, dev)
        r = chain_eval(dict(ev, drives=devd), m_, dev)
        v = float(np.median([x["end_err_pct_path"] for x in r])) if r else 1e9
        sel[ep] = round(v, 3)
        if v < bestv:
            best, bestv = ep, v
    say("epoch selection on dev drives (median end error % path):", sel, "-> epoch", best)
    ck = torch.load(os.path.join(odir, f"motion_head_ep{best:02d}.pt"), weights_only=False)
    mh, fh = load_heads(model, ck, dev)
    save_new(dict(focal={k: v.cpu() for k, v in fh.state_dict().items()}, from_epoch=best, crops=CROPS_TRAIN), os.path.join(odir, "focal_head.pt"))
    R = dict(selected_epoch=best, dev_selection=sel, fit_hist=hist, args=vars(a), meta=meta, minutes=round((time.time() - T0) / 60, 1))
    # ------------------------------------------------------------------ eval: motion chain
    for nm, key, m_ in (("v7_ep18", "v7", None), ("v7_2", "v72", mh)):
        r = chain_eval(dict(ev, drives=tstd), m_, dev, key)
        R.setdefault("motion_chain_test", {})[nm] = dict(summary=summarize_chain(r), per_drive=r)
    # window-level motion errors (Waymo test) per component, both heads
    rows_t = np.array([r for d in tstd for r in d["rows"]])
    with torch.no_grad():
        m72 = (mh(torch.from_numpy(ev["z"][rows_t]).to(dev)) * SC.to(dev)).cpu().numpy()
    gtm, okm = ev["motion"][rows_t], ev["mok"][rows_t]
    comp_names = ["fwd", "lat", "vert", "roll", "pitch", "yaw"]
    R["motion_window_test_mae"] = {nm: {c: round(float(np.abs(pm[okm, i] - gtm[okm, i]).mean()), 5) for i, c in enumerate(comp_names)} for nm, pm in (("v7_ep18", ev["motion_v7"][rows_t]), ("v7_2", m72))}
    R["motion_window_test_signed_vertical_pitch"] = {nm: dict(vert_bias=round(float((pm[okm, 2] - gtm[okm, 2]).mean()), 5), pitch_bias=round(float((pm[okm, 4] - gtm[okm, 4]).mean()), 6)) for nm, pm in (("v7_ep18", ev["motion_v7"][rows_t]), ("v7_2", m72))}
    if ebd is not None:
        with torch.no_grad():
            mb7 = (mh(torch.from_numpy(ebd["z"]).to(dev)) * SC.to(dev)).cpu().numpy()
        okb = ebd["mok"].astype(bool)
        R["bdd_val_windows"] = dict(n=int(okb.sum()), segments=bd[:20], fwd_mae={"v7_ep18": round(float(np.abs(ebd["motion_v7"][okb, 0] - ebd["motion"][okb, 0]).mean()), 4), "v7_2": round(float(np.abs(mb7[okb, 0] - ebd["motion"][okb, 0]).mean()), 4)},
                                    yaw_mae={"v7_ep18": round(float(np.abs(ebd["motion_v7"][okb, 5] - ebd["motion"][okb, 5]).mean()), 5), "v7_2": round(float(np.abs(mb7[okb, 5] - ebd["motion"][okb, 5]).mean()), 5)})
    # ------------------------------------------------------------------ eval: focal
    R["focal_test"] = {}
    for c in CROPS_EVAL:
        d = fe[c]
        gt = d["focal"].astype(np.float64)
        with torch.no_grad():
            p72 = fh(torch.from_numpy(d["z"]).to(dev))[:, 0].float().clamp(-1.5, 1.5).exp().cpu().numpy()
        p7 = d["focal_v7"]
        const = np.median(tr["focal"][(tr["src"] == 0) & np.isfinite(tr["focal"])][:nfull])
        lg = lambda p: round(float(np.median(np.abs(np.log(p / gt))) * 100), 2)
        R["focal_test"][str(c)] = dict(n=int(len(gt)), seen_in_training=c in CROPS_TRAIN, gt_median=round(float(np.median(gt)), 4), v7_median_pred=round(float(np.median(p7)), 4), v7_2_median_pred=round(float(np.median(p72)), 4),
                                       v7_median_abs_log_err_pct=lg(p7), v7_2_median_abs_log_err_pct=lg(p72), const_train_median_err_pct=lg(np.full_like(gt, const)))
    R["focal_second_camera"] = "none: BDD has no calibration; Waymo side cameras share the lens model with the front camera (not independent). No genuinely different calibrated camera in the data."
    # ------------------------------------------------------------------ brake calibration (dev drives, natural prevalence) -> test
    bl, bys = ev["brake_logit"], ev["brake"]
    drow = np.array([r for d in devd for r in d["rows"]])
    trow = rows_t
    cal = dict(horizons_s=[0.5, 1.0, 2.0], params={}, fit_on="dev drives (natural prevalence, windows every 0.5 s, unweighted BCE, a>0)", head_epoch=best)
    R["brake_test"] = {}
    for k, hz in enumerate(cal["horizons_s"]):
        okd = bys[drow, k] >= 0
        a_, b_ = fit_platt(bl[drow][okd, k], bys[drow][okd, k])
        cal["params"][str(hz)] = dict(a=a_, b=b_, n_dev=int(okd.sum()), dev_prevalence=float(bys[drow][okd, k].mean()))
        okt = bys[trow, k] >= 0
        lt, yt = bl[trow][okt, k].astype(np.float64), bys[trow][okt, k]
        R["brake_test"][str(hz)] = dict(raw_v7=brake_metrics(1 / (1 + np.exp(-lt)), yt), calibrated=brake_metrics(1 / (1 + np.exp(-(a_ * lt + b_))), yt))
    json.dump(cal, open(os.path.join(a.local, "brake_calib.json"), "w"), indent=1)
    save_new(cal, os.path.join(odir, "brake_calib.json")) if False else None
    p = os.path.join(odir, "brake_calib.json")
    if os.path.exists(p):
        p = os.path.join(odir, f"brake_calib_{time.strftime('%H%M%S')}.json")
    json.dump(cal, open(p, "w"), indent=1)
    rp = os.path.join(odir, f"results_{time.strftime('%H%M%S')}.json")
    json.dump(R, open(rp, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    json.dump(R, open(os.path.join(a.local, "results.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    say("DONE", rp)
    print("V72_END", flush=True)


if __name__ == "__main__":
    main()
