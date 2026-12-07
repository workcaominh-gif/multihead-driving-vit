"""v7.4: controlled probe on FROZEN v7 ep18 features: does zoom augmentation hurt a readout, and does giving the exact augmented intrinsics repair it?

  --phase extract   one forward pass per (window, view) of the frozen trunk; caches f (t_fuse output, 384x14x24), z (pooled), v7's own outputs, labels and the exact view
                    geometry (A, K' = A K).  Views: native, 3 deterministic centre views (image scale 0.80 = seen zoom-out, 1/0.85 = 1.176 and 1/0.70 = 1.43 = crops beyond
                    the v7 training range 0.65-1.11).  Train windows additionally get 2 random v7-style augmented views (scale log-U[.65,1.11], rot +-3, shift +-4%/6%).
  --phase fit       Step 0.2 cross-crop consistency of v7's own heads (dev) + three private readouts per head (near depth / speed / path3), fresh init, identical clips,
                    steps, batch and optimiser:  A native only | B native + zoom views | C = B + exact K' as input (pooled: fx/W fy/H cx/W cy/H + skew; depth: per-cell rays K'^-1 [u v 1]).
                    Epoch selected on DEV drives (native + seen-scale views only), ONE evaluation on the locked test.  Immutable checkpoints under world_gt/v7_4/.
Frozen: whole World model eval(), requires_grad False; the optimiser holds only the private readout.  No teacher models.
"""
import argparse, copy, json, os, sys, time
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as Fn

os.environ.setdefault("WORLD_V7", "1")
import gt_eval as E, gt_data7 as D7, gt_val_split as VS, world as W

T0 = time.time()
CAP = {}
VIEWS = [("native", 1.0), ("zoomout0.80", 0.80), ("crop0.85", 1 / 0.85), ("crop0.70", 1 / 0.70)]        # (name, image scale)
SEEN = (0, 1)                                                                                           # views allowed for dev selection
E2I = np.array([[1, 0, -0.5], [0, 1, -0.5], [0, 0, 1]], np.float64)
I2E = np.linalg.inv(E2I)


def say(*a):
    print(time.strftime("%H:%M:%S"), f"[{(time.time() - T0) / 60:5.1f}m]", *a, flush=True)


def save_new(obj, path):
    if os.path.exists(path):
        raise FileExistsError(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(obj, path)


# ------------------------------------------------------------------------------------------------ geometry / views
def make_A(sc, ang=0.0, dx=0.0, dy=0.0):
    A = cv2.getRotationMatrix2D((W.W_IN / 2, W.H_IN / 2), ang, sc)        # same construction as gt_data.augment (scale = 1/z)
    A[0, 2] += dx * W.W_IN
    A[1, 2] += dy * W.H_IN
    return A


class Views(torch.utils.data.Dataset):
    """item = (seg index, t, window id, view id, scale, angle, dx, dy); view id 0 / sc 1 = native."""
    def __init__(self, ds, items):
        self.ds, self.items = ds, items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        si, t, wid, vid, sc, ang, dx, dy = self.items[i]
        sg = self.ds.segs[si]
        clip = self.ds.read_clip(sg, t, 0)
        s = self.ds.build(sg, t, 0, video=clip)
        k = clip.shape[1] // W.H_IN
        depth = np.asarray(s["depth"], np.float32)
        hz, rl = float(s["horizon"]), float(s["roll"])
        K = sg.cam_K[0]
        K3 = np.array([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1]], np.float64)
        A = make_A(sc, ang, dx, dy)
        if vid > 0 or sc != 1.0 or ang != 0.0:
            A8 = A.copy()
            A8[:, 2] = A[:, :2] @ np.array([0.5, 0.5]) + A[:, 2] / 8.0 - 0.5
            depth = cv2.warpAffine(np.ascontiguousarray(depth), A8, (48, 28), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
            Ak = A * np.array([[1, 1, k]], np.float64) if k > 1 else A
            bm = cv2.BORDER_CONSTANT if sc < 1.0 else cv2.BORDER_REPLICATE                    # zoomed out: black frame, as in training
            clip = np.stack([cv2.warpAffine(np.ascontiguousarray(f), Ak, (W.W_IN * k, W.H_IN * k), flags=cv2.INTER_LINEAR, borderMode=bm) for f in clip])
            scv = np.array([W.W_IN, W.H_IN], np.float32)
            hz = float(((np.array([[0.5, hz]], np.float32) * scv) @ A[:, :2].T + A[:, 2])[0, 1] / W.H_IN)
            rl = rl + float(np.radians(ang))
        Kp = I2E @ np.vstack([A, [0, 0, 1]]) @ E2I @ K3                                       # exact augmented intrinsics (edge convention, 224x384 frame)
        return dict(video=np.ascontiguousarray(clip), depth=depth, speed=np.float32(s["speed"]), path3=np.asarray(s["path3"], np.float32), path3_ok=np.bool_(s["path3_ok"]),
                    horizon=np.float32(hz), roll=np.float32(rl), Kp=Kp.reshape(9).astype(np.float32), A=A.reshape(6).astype(np.float32),
                    wid=np.int64(wid), vid=np.int64(vid), seg=np.int64(si))


def pick_train(ds, nseg, per, rng, naug):
    segs = [i for i, s in enumerate(ds.segs) if s.waymo and s.full and not s.static and s.has_pose]
    rng.shuffle(segs)
    items, wid = [], 0
    for si in segs[:nseg]:
        sg = ds.segs[si]
        lo, hi = W.FRAMES - 1, sg.n - 3 * sg.fps - 1
        if hi <= lo:
            continue
        for t in rng.choice(np.arange(lo, hi), size=min(per, hi - lo), replace=False):
            items.append((si, int(t), wid, 0, 1.0, 0.0, 0.0, 0.0))
            for v in range(naug):
                items.append((si, int(t), wid, 10 + v, float(np.exp(rng.uniform(np.log(0.65), np.log(1.11)))), float(rng.uniform(-3, 3)),
                              float(rng.uniform(-0.04, 0.04)), float(rng.uniform(-0.06, 0.06))))
            wid += 1
    return items


def pick_eval(ds, names, per, limit):
    items, wid = [], 0
    sl = [i for i, s in enumerate(ds.segs) if s.name in names and s.has_pose][:limit]
    for si in sl:
        sg = ds.segs[si]
        lo, hi = W.FRAMES - 1, sg.n - 3 * sg.fps - 1
        if hi <= lo:
            continue
        for t in np.linspace(lo, hi - 1, per).astype(int):
            for v, (_, sc) in enumerate(VIEWS):
                items.append((si, int(t), wid, v, sc, 0.0, 0.0, 0.0))
            wid += 1
    return items


@torch.no_grad()
def extract(model, ds, items, dev, bs, workers, tag, path):
    dl = torch.utils.data.DataLoader(Views(ds, items), batch_size=bs, shuffle=False, num_workers=workers, prefetch_factor=3 if workers else None)
    cols, t0 = {}, time.time()
    for n, b in enumerate(dl):
        x = W.prep_video(b["video"].to(dev), train=False)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            out = model(x)
        add = dict(f=CAP["f"].to(torch.bfloat16).cpu(), z=out["lat_z"].float().cpu(), v7_depth=out["depth"].float().cpu(), v7_speed=out["speed"].float().cpu(),
                   v7_path3=out["path3"].float().cpu(), v7_horizon=out["horizon"].float().cpu(), v7_roll=out["roll"].float().cpu())
        for k in ("depth", "speed", "path3", "path3_ok", "horizon", "roll", "Kp", "A", "wid", "vid", "seg"):
            add[k] = b[k]
        for k, v in add.items():
            cols.setdefault(k, []).append(v)
        if n % 40 == 0:
            say(f"extract {tag} {n * bs}/{len(items)} {(n + 1) * bs / (time.time() - t0):.1f} it/s")
    cols = {k: torch.cat(v) for k, v in cols.items()}
    torch.save(cols, path)
    say("saved", path, {k: tuple(v.shape) for k, v in cols.items() if k in ("f", "z", "depth")})
    return cols


def run_extract(a, dev):
    model, meta = E.load_ema(a.ckpt, a.code_dir, dev)
    model.eval(); model.keep = True
    for p in model.parameters():
        p.requires_grad_(False)
    model.t_fuse.register_forward_hook(lambda m, i, o: CAP.__setitem__("f", o.detach()))
    os.makedirs(a.cache, exist_ok=True)
    rng = np.random.default_rng(0)
    man = VS.load_or_make(a.waymo_val, a.split)
    dsv = D7.GT7Dataset(a.waymo_val, train=False, latent=False, cams=(0,))
    for part, per, lim in (("dev", a.dev_per, a.dev_drives), ("test", a.test_per, a.test_drives)):
        items = pick_eval(dsv, set(man[part]), per, lim)
        say(part, "windows", len(items) // len(VIEWS), "items", len(items))
        extract(model, dsv, items, dev, a.bs, a.workers, part, os.path.join(a.cache, f"{part}.pt"))
    dst = D7.GT7Dataset(a.train, train=False, latent=False, cams=(0,))
    items = pick_train(dst, a.train_segs, a.train_per, rng, 2)
    say("train items", len(items), "windows", len(items) // 3)
    extract(model, dst, items, dev, a.bs, a.workers, "train", os.path.join(a.cache, "train.pt"))
    print("V74_EXTRACT_END", flush=True)


# ------------------------------------------------------------------------------------------------ readouts
class DepthHead(nn.Module):
    """same architecture as the trunk's up / tower / depth (28x48 log depth from the 14x24 fusion map), fresh weights; C adds 2 ray channels to the input."""
    def __init__(self, cin=384, rays=False, width=128):
        super().__init__()
        self.rays = rays
        self.up = nn.Sequential(nn.ConvTranspose2d(cin + (2 if rays else 0), 192, 2, 2), nn.GroupNorm(8, 192), nn.GELU(), W.conv_gn(192, width))
        self.tower = nn.Sequential(W.conv_gn(width, width), W.conv_gn(width, width))
        self.depth = nn.Conv2d(width, 1, 1)

    def forward(self, f, Kp=None):
        if self.rays:
            f = torch.cat([f, cell_rays(Kp.float(), f.device).to(f.dtype)], 1)
        d = self.depth(self.tower(self.up(f)))
        return Fn.interpolate(d, size=(28, 48), mode="bilinear", align_corners=False)[:, 0] if d.shape[-1] != 48 else d[:, 0]      # RES=2: up() gives 56x96, the label grid is 28x48


def cell_rays(Kp, dev):
    K = Kp.view(-1, 3, 3)
    jj, ii = torch.meshgrid(torch.arange(28, device=dev), torch.arange(48, device=dev), indexing="ij")      # f is 28x48 (stride 8 of the 224x384 label frame)
    pts = torch.stack([(ii.float() + 0.5) * 8, (jj.float() + 0.5) * 8, torch.ones(28, 48, device=dev)], 0).reshape(3, -1)
    r = torch.linalg.inv(K) @ pts
    return (r[:, :2] / r[:, 2:3]).reshape(-1, 2, 28, 48)


class MLP(nn.Module):
    def __init__(self, din, dout, kind):
        super().__init__()
        self.kind = kind
        self.net = nn.Sequential(nn.Linear(din, 256), nn.GELU(), nn.Linear(256, dout))

    def forward(self, x):
        o = self.net(x)
        return Fn.softplus(o[:, 0]) * 10.0 if self.kind == "speed" else o.reshape(-1, 5, 2) * 10.0


def kfeat(Kp):
    K = Kp.view(-1, 3, 3)
    return torch.stack([K[:, 0, 0] / W.W_IN, K[:, 1, 1] / W.H_IN, K[:, 0, 2] / W.W_IN, K[:, 1, 2] / W.H_IN, K[:, 0, 1] / W.W_IN, K[:, 1, 0] / W.H_IN], 1)


def depth_stats(pl, dg):
    """pl log-depth [N,28,48], dg labels -> dict of AbsRel (all / 0-10 / 10-20 / 20-40 / 40+) pooled over returns"""
    ok = torch.isfinite(dg) & (dg > 0.5)
    p, g = pl.exp()[ok].double(), dg[ok].double()
    r = (p - g).abs() / g
    out = dict(absrel=float(r.mean()), n=int(ok.sum()))
    for nm, lo, hi in (("0-10", 0, 10), ("10-20", 10, 20), ("20-40", 20, 40), ("40+", 40, 1e9)):
        m = (g >= lo) & (g < hi)
        out[nm] = float(r[m].mean()) if m.any() else None
    return out


def speed_stats(p, g):
    ok = torch.isfinite(g)
    return dict(mae=float((p[ok] - g[ok]).abs().mean()), n=int(ok.sum()))


def path_stats(p, g, ok):
    e = (p[ok] - g[ok]).norm(dim=-1)
    return dict(ade=float(e.mean()), fde3=float(e[:, -1].mean()), n=int(ok.sum()))


class Pack:
    def __init__(self, d, dev):
        self.d, self.dev = d, dev
        self.n = len(d["vid"])
        self.view = d["vid"].clone()
        self.view[self.view >= 10] = 99                                          # random training views

    def sel(self, views):
        return torch.isin(self.view, torch.tensor(views))


@torch.no_grad()
def predict(head, kind, P, idx, cond, norm, dev, bs=64):
    out = []
    head.eval()
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        if kind == "depth":
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                out.append(head(P.d["f"][j].to(dev), P.d["Kp"][j].to(dev) if cond else None).float().cpu())
        else:
            x = (P.d["z"][j].to(dev) - norm["zm"]) / norm["zs"]
            if cond:
                x = torch.cat([x, (kfeat(P.d["Kp"][j].to(dev)) - norm["km"]) / norm["ks"]], 1)
            out.append(head(x).float().cpu())
    return torch.cat(out)


def eval_view(kind, pred, d, idx):
    if kind == "depth":
        return depth_stats(pred, d["depth"][idx])
    if kind == "speed":
        return speed_stats(pred, d["speed"][idx])
    return path_stats(pred, d["path3"][idx], d["path3_ok"][idx])


def score(kind, st):
    return st["0-10"] if kind == "depth" else st["mae"] if kind == "speed" else st["ade"]


def fit_one(kind, variant, tr, dv, dev, a, outdir):
    """variant A | B | C.  Returns the selected head, its config and dev-selection table."""
    cond = variant == "C"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    use = tr.sel([0]) if variant == "A" else torch.ones(tr.n, dtype=torch.bool)
    rows = torch.nonzero(use)[:, 0].numpy()
    norm = None
    if kind == "depth":
        head = DepthHead(384, cond).to(dev)
        steps, bs, lr = a.depth_steps, a.depth_bs, 3e-4
        lab = tr.d["depth"]
        okr = np.array([bool(torch.isfinite(lab[i]).any()) for i in rows])
        rows = rows[okr]
    else:
        nat = tr.sel([0])
        zm, zs = tr.d["z"][nat].mean(0).to(dev), tr.d["z"][nat].std(0).clamp(min=1e-3).to(dev)
        kf = kfeat(tr.d["Kp"].to(dev))
        norm = dict(zm=zm, zs=zs, km=kf.mean(0), ks=kf.std(0).clamp(min=1e-3))
        head = MLP(896 + (6 if cond else 0), 1 if kind == "speed" else 10, kind).to(dev)
        steps, bs, lr = a.pool_steps, 128, 1e-3
        good = torch.isfinite(tr.d["speed"]) if kind == "speed" else tr.d["path3_ok"].all(-1) if tr.d["path3_ok"].dim() > 1 else tr.d["path3_ok"]
        rows = rows[good[rows].numpy()]
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.05)
    ep_steps = steps // a.epochs
    dvi = torch.nonzero(dv.sel(list(SEEN)))[:, 0]
    sel, hist = {}, []
    head.train()
    for st in range(1, steps + 1):
        j = torch.from_numpy(rng.choice(rows, bs))
        if kind == "depth":
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                p = head(tr.d["f"][j].to(dev), tr.d["Kp"][j].to(dev) if cond else None)
            dg = tr.d["depth"][j].to(dev)
            ok = torch.isfinite(dg) & (dg > 0.5)
            loss = Fn.smooth_l1_loss(p.float()[ok], torch.log(dg[ok])) if ok.any() else p.sum() * 0
        else:
            x = (tr.d["z"][j].to(dev) - norm["zm"]) / norm["zs"]
            if cond:
                x = torch.cat([x, (kfeat(tr.d["Kp"][j].to(dev)) - norm["km"]) / norm["ks"]], 1)
            p = head(x)
            if kind == "speed":
                loss = Fn.smooth_l1_loss(p, tr.d["speed"][j].to(dev))
            else:
                ok = tr.d["path3_ok"][j].to(dev)
                loss = Fn.smooth_l1_loss(p[ok], tr.d["path3"][j].to(dev)[ok]) if ok.any() else p.sum() * 0
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if st % 500 == 0:
            hist.append((st, float(loss)))
        if st % ep_steps == 0:
            ep = st // ep_steps
            pred = predict(head, kind, dv, dvi, cond, norm, dev)
            v = score(kind, eval_view(kind, pred, dv.d, dvi))
            sel[ep] = round(v, 5)
            head.train()
            save_new(dict(head={k: x.cpu() for k, x in head.state_dict().items()}, kind=kind, variant=variant, epoch=ep, step=st, dev_score=v, norm={k: x.cpu() for k, x in norm.items()} if norm else None,
                          cond=cond, rows=len(rows), steps=steps, bs=bs, lr=lr), os.path.join(outdir, f"{variant}_{kind}_ep{ep:02d}.pt"))
    best = min(sel, key=sel.get)
    ck = torch.load(os.path.join(outdir, f"{variant}_{kind}_ep{best:02d}.pt"), weights_only=False)
    head.load_state_dict(ck["head"])
    say(f"{kind} {variant}: dev (native+seen views) {sel} -> ep{best}, train rows {len(rows)}")
    return head.eval(), cond, norm, dict(selected_epoch=best, dev_selection=sel, train_rows=int(len(rows)), steps=steps, batch=bs, fit_hist=hist)


# ------------------------------------------------------------------------------------------------ Step 0.2 cross-crop consistency of v7's own heads
def consistency(d):
    N = len(d["vid"]) // len(VIEWS)
    V = len(VIEWS)
    sc = torch.tensor([s for _, s in VIEWS], dtype=torch.float64)
    ix = lambda v: torch.arange(N) * V + v
    res = {}
    dg0 = d["depth"][ix(0)]
    ok0 = torch.isfinite(dg0) & (dg0 > 0.5)
    jj, ii = torch.meshgrid(torch.arange(28), torch.arange(48), indexing="ij")
    # native depth cell (i, j) -> cell of view v through that view's A (same A8 construction as the label warp); visible in ALL views
    cells, vis = [], torch.ones_like(ok0)
    for v in range(V):
        A = d["A"][ix(v)].double().reshape(N, 2, 3)
        i_ = torch.round(A[:, 0, 0, None, None] * ii + A[:, 0, 1, None, None] * jj + (A[:, 0, :2] @ torch.tensor([0.5, 0.5], dtype=torch.float64) + A[:, 0, 2] / 8.0 - 0.5)[:, None, None]).long()
        j_ = torch.round(A[:, 1, 0, None, None] * ii + A[:, 1, 1, None, None] * jj + (A[:, 1, :2] @ torch.tensor([0.5, 0.5], dtype=torch.float64) + A[:, 1, 2] / 8.0 - 0.5)[:, None, None]).long()
        inb = (i_ >= 0) & (i_ < 48) & (j_ >= 0) & (j_ < 28)
        cells.append((i_.clamp(0, 47), j_.clamp(0, 27)))
        vis &= inb
    vis &= ok0
    n = torch.arange(N)[:, None, None].expand(-1, 28, 48)
    pd = []
    for v in range(V):
        pl = d["v7_depth"][ix(v)]
        pd.append(pl[n, cells[v][1], cells[v][0]].double())
    g = dg0.double()
    base = pd[0]
    near = g < 10
    res["depth"] = dict(n_returns=int(vis[ok0].sum()), n_windows=N, views={})
    for v in range(V):
        rel = (pd[v].exp() - g).abs() / g
        dis = (pd[v] - base).abs()
        d_ = dict(absrel_vs_gt_all=float(rel[vis].mean()), absrel_vs_gt_0_10=float(rel[vis & near].mean()), logdiff_vs_native_mean=float(dis[vis].mean()), logdiff_vs_native_0_10=float(dis[vis & near].mean()),
                  median_ratio_to_native=float(torch.median((pd[v] - base)[vis]).exp()))
        res["depth"]["views"][VIEWS[v][0]] = d_
    spd, gs = [d["v7_speed"][ix(v)] for v in range(V)], d["speed"][ix(0)]
    okS = torch.isfinite(gs)
    p3, g3, ok3 = [d["v7_path3"][ix(v)] for v in range(V)], d["path3"][ix(0)], d["path3_ok"][ix(0)]
    hz = []
    for v in range(V):                                                       # horizon back to native 224-px rows (view = pure scale about the centre)
        hz.append((d["v7_horizon"][ix(v)] * W.H_IN - W.H_IN / 2) / sc[v].float() + W.H_IN / 2)
    gh = d["horizon"][ix(0)] * W.H_IN
    okH = torch.isfinite(gh)
    rl, gr = [d["v7_roll"][ix(v)] for v in range(V)], d["roll"][ix(0)]
    okR = torch.isfinite(gr)
    for nm, key in (("speed", None), ("path3", None), ("horizon", None), ("roll", None)):
        res[nm] = {}
    for v in range(V):
        nmv = VIEWS[v][0]
        res["speed"][nmv] = dict(mae_vs_gt=float((spd[v][okS] - gs[okS]).abs().mean()), disagree_vs_native=float((spd[v][okS] - spd[0][okS]).abs().mean()))
        res["path3"][nmv] = dict(ade_vs_gt=float((p3[v][ok3] - g3[ok3]).norm(dim=-1).mean()), disagree_vs_native=float((p3[v][ok3] - p3[0][ok3]).norm(dim=-1).mean()))
        gview = d["horizon"][ix(v)] * W.H_IN
        res["horizon"][nmv] = dict(err_native_px=float((hz[v][okH] - gh[okH]).abs().mean()), err_in_view_px=float((d["v7_horizon"][ix(v)][okH] * W.H_IN - gview[okH]).abs().mean()),
                                   disagree_vs_native_px=float((hz[v][okH] - hz[0][okH]).abs().mean()))
        res["roll"][nmv] = dict(err_deg=float((rl[v][okR] - gr[okR]).abs().mean() * 180 / np.pi), disagree_vs_native_deg=float((rl[v][okR] - rl[0][okR]).abs().mean() * 180 / np.pi))
    return res


def run_fit(a, dev):
    tr = Pack(torch.load(os.path.join(a.cache, "train.pt")), dev)
    dv = Pack(torch.load(os.path.join(a.cache, "dev.pt")), dev)
    R = dict(args=vars(a), views=[v[0] for v in VIEWS])
    R["step0_2_consistency_dev"] = consistency(dv.d)
    say("consistency", json.dumps(R["step0_2_consistency_dev"])[:600])
    json.dump(R, open(os.path.join(a.out_local, "partial_consistency.json"), "w"), indent=1)
    te = Pack(torch.load(os.path.join(a.cache, "test.pt")), dev)
    R["step0_2_consistency_test"] = consistency(te.d)
    nt = len(te.d["vid"]) // len(VIEWS)
    outdir = os.path.join(a.out, "ck")
    res = {}
    for kind in ("depth", "speed", "path3"):
        for variant in ("A", "B", "C"):
            head, cond, norm, info = fit_one(kind, variant, tr, dv, dev, a, outdir)
            rv = {}
            for v in range(len(VIEWS)):
                idx = torch.nonzero(te.view == v)[:, 0]
                pred = predict(head, kind, te, idx, cond, norm, dev)
                rv[VIEWS[v][0]] = eval_view(kind, pred, te.d, idx)
            res.setdefault(kind, {})[variant] = dict(info, test=rv)
            say(kind, variant, "test native:", rv["native"], "crop0.70:", rv["crop0.70"])
    base = {}
    for kind, key in (("depth", "v7_depth"), ("speed", "v7_speed"), ("path3", "v7_path3")):
        base[kind] = {}
        for v in range(len(VIEWS)):
            idx = torch.nonzero(te.view == v)[:, 0]
            base[kind][VIEWS[v][0]] = eval_view(kind, te.d[key][idx], te.d, idx)
    R["v7_own_heads_test"], R["probe"], R["n_test_windows"] = base, res, nt
    R["minutes"] = round((time.time() - T0) / 60, 1)
    os.makedirs(a.out, exist_ok=True)
    rp = os.path.join(a.out, f"results_v74_{time.strftime('%H%M%S')}.json")
    json.dump(R, open(rp, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    # one tracker file per variant (+ v7 own heads on the same subsample), gt_eval7-shaped on the native view
    def tracker(tag, get):
        dpt, spd, pth = get("depth"), get("speed"), get("path3")
        doc = dict(run=tag, waymo_test=dict(n_windows=nt, depth=dict(absrel=dpt["absrel"], by_range={k: dict(absrel=dpt[k]) for k in ("0-10", "10-20", "20-40", "40+") if dpt[k] is not None}),
                                            speed_mae_ms=spd["mae"], path=dict(ade_m=pth["ade"], fde_m_at_3s=pth["fde3"])))
        p = os.path.join(a.out, f"tracker_{tag}.json")
        json.dump(doc, open(p, "w"), indent=1)
        return p
    for vr in ("A", "B", "C"):
        tracker(f"v7.4-{vr}", lambda k, vr=vr: res[k][vr]["test"]["native"])
    tracker("v7_ep18-sub", lambda k: base[k]["native"])
    say("DONE", rp)
    print("V74_END", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["extract", "fit"])
    ap.add_argument("--ckpt", default="data/world_gt/v7/run/ema_ep18.pt")
    ap.add_argument("--waymo-val", default="work/v71val"); ap.add_argument("--train", default="work/v71w")
    ap.add_argument("--split", default="data/world_gt/v7/val_split.json")
    ap.add_argument("--cache", default="work/v74cache")
    ap.add_argument("--out", default="data/world_gt/v7_4"); ap.add_argument("--out-local", default="work/v74out")
    ap.add_argument("--code-dir", default="work"); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--train-segs", type=int, default=100); ap.add_argument("--train-per", type=int, default=8)
    ap.add_argument("--dev-drives", type=int, default=12); ap.add_argument("--dev-per", type=int, default=12); ap.add_argument("--test-per", type=int, default=5); ap.add_argument("--test-drives", type=int, default=999)
    ap.add_argument("--depth-steps", type=int, default=2000); ap.add_argument("--depth-bs", type=int, default=16); ap.add_argument("--pool-steps", type=int, default=2000); ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args()
    if os.environ.get("V74_SMOKE") == "1":
        a.train_segs, a.train_per, a.dev_drives, a.dev_per, a.test_per, a.depth_steps, a.pool_steps, a.epochs = 3, 4, 2, 3, 2, 40, 40, 2
        a.test_drives = 3
        a.cache, a.out = a.cache + "_smoke", a.out + "_smoke"
    dev = "cuda"
    cap = float(os.environ.get("V74_CAP_GB", "0"))
    if cap:
        torch.cuda.set_per_process_memory_fraction(cap * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory)
    os.makedirs(a.out_local, exist_ok=True)
    run_extract(a, dev) if a.phase == "extract" else run_fit(a, dev)


if __name__ == "__main__":
    main()
