"""v7.5 step 1: private design-C heads on cached FROZEN v7 ep18 features.

  --phase extract   one forward pass per (window, view): f (14x24x384 fusion map), z (896), labels (speed, path3, horizon, roll, decel, motion) and the exact view geometry K';
                    native windows additionally cache the stride-4 detection map dd at the 3x3 cells around every labelled object (+ vel / dims / fut3d targets and v7's own prediction).
  --phase fit       pooled heads (speed, path3 [MLP long / MLP deep / conv on f], horizon, roll, decel) and the per-cell object head.  Fresh init, train K' with log-normal noise;
                    DEV selection uses K estimated by the v7.2 focal head (what the deployed bundle sees), native + zoom-out 0.80 views.  Immutable checkpoints; one record per epoch.
Reuses v74_probe.Views (view geometry / label warps) and its cached depth head decisions; depth = v7.3 head (not retrained).
Frozen trunk: eval(), requires_grad False; optimiser holds only the private readout.  No teacher models.
"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn

os.environ.setdefault("WORLD_V7", "1")
import gt_eval as E, gt_data7 as D7, gt_val_split as VS, world as W
import v74_probe as P4
import v75_heads as H

T0 = time.time()
CAP = {}


def say(*a):
    print(time.strftime("%H:%M:%S"), f"[{(time.time() - T0) / 60:5.1f}m]", *a, flush=True)


def save_new(obj, path):
    if os.path.exists(path):
        raise FileExistsError(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(obj, path)


class V75(torch.utils.data.Dataset):
    """v74 view geometry + decel / motion / object labels (objects only on the native view)."""
    def __init__(self, ds, items):
        self.base = P4.Views(ds, items)
        self.ds, self.items = ds, items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        d = self.base[i]
        si, t, wid, vid, sc, ang, dx, dy = self.items[i]
        sg = self.ds.segs[si]
        s = self.ds.build(sg, t, 0, video=d["video"])
        d["decel"] = np.float32(s["decel"]) if np.ndim(s["decel"]) == 0 else np.float32(np.asarray(s["decel"]).reshape(-1)[0])
        d["motion"] = np.asarray(s["motion"], np.float32)
        d["motion_ok"] = np.bool_(s["motion_ok"])
        v = np.asarray(s["obj_valid"], bool) & (vid == 0)
        d["obj_valid"], d["obj_box"], d["obj_cls"] = v, np.asarray(s["obj_box"], np.float32), np.asarray(s["obj_cls"], np.int64)
        d["obj_vel"], d["obj_dims"], d["obj_fut3d"] = np.asarray(s["obj_vel"], np.float32), np.asarray(s["obj_dims"], np.float32), np.asarray(s["obj_fut3d"], np.float32).reshape(-1, 6)
        return d


@torch.no_grad()
def extract(model, ds, items, dev, bs, workers, tag, path):
    dl = torch.utils.data.DataLoader(V75(ds, items), batch_size=bs, shuffle=False, num_workers=workers, prefetch_factor=3 if workers else None)
    cols, objs, t0, off = {}, {}, time.time(), 0
    for n, b in enumerate(dl):
        x = W.prep_video(b["video"].to(dev), train=False)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            out = model(x)
        add = dict(f=CAP["f"].to(torch.bfloat16).cpu(), z=out["lat_z"].float().cpu(), v7_speed=out["speed"].float().cpu(), v7_decel=out["decel"].float().cpu(),
                   v7_path3=out["path3"].float().cpu(), v7_horizon=out["horizon"].float().cpu(), v7_roll=out["roll"].float().cpu(), v7_motion=out["motion"].float().cpu(),
                   v7_focal=out["focal"].float().cpu())
        for k in ("speed", "path3", "path3_ok", "horizon", "roll", "decel", "motion", "motion_ok", "Kp", "A", "wid", "vid", "seg"):
            add[k] = b[k]
        for k, v in add.items():
            cols.setdefault(k, []).append(v)
        valid = b["obj_valid"].to(dev)
        if valid.any():
            _, ix, iy = W.heat_targets(b["obj_box"].to(dev), b["obj_cls"].to(dev), valid)
            bi, mi = valid.nonzero(as_tuple=True)
            DD, fe, cxs, cys = CAP["dd"], [], [], []
            xo, yo = ix[bi, mi], iy[bi, mi]
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    x_, y_ = (xo + dx).clamp(0, H.GW - 1), (yo + dy).clamp(0, H.GH - 1)
                    fe.append(DD[bi, :, y_, x_].to(torch.bfloat16).cpu()); cxs.append(x_.cpu()); cys.append(y_.cpu())
            rec = dict(feat=torch.stack(fe, 1), cx=torch.stack(cxs, 1), cy=torch.stack(cys, 1), win=(bi.cpu() + off), cls=b["obj_cls"][bi.cpu(), mi.cpu()],
                       vel=b["obj_vel"][bi.cpu(), mi.cpu()], dims=b["obj_dims"][bi.cpu(), mi.cpu()], fut=b["obj_fut3d"][bi.cpu(), mi.cpu()],
                       v7_vel=out["vel"][bi, :, yo, xo].float().cpu(), v7_dims=out["dims"][bi, :, yo, xo].float().cpu(), v7_fut=out["fut3d"][bi, :, yo, xo].float().cpu())
            for k, v in rec.items():
                objs.setdefault(k, []).append(v)
        off += len(b["vid"])
        if n % 40 == 0:
            say(f"extract {tag} {off}/{len(items)} {off / (time.time() - t0):.1f} it/s")
    cols = {k: torch.cat(v) for k, v in cols.items()}
    objs = {k: torch.cat(v) for k, v in objs.items()}
    torch.save(dict(cols=cols, objs=objs), path)
    say("saved", path, {k: tuple(v.shape) for k, v in cols.items() if k in ("f", "z")}, "objects", len(objs.get("win", [])))


def run_extract(a, dev):
    model, meta = E.load_ema(a.ckpt, a.code_dir, dev)
    model.eval(); model.keep = True
    for p in model.parameters():
        p.requires_grad_(False)
    model.t_fuse.register_forward_hook(lambda m, i, o: CAP.__setitem__("f", o.detach()))
    model.obj.register_forward_pre_hook(lambda m, ar: CAP.__setitem__("dd", ar[0].detach()))
    os.makedirs(a.cache, exist_ok=True)
    rng = np.random.default_rng(1)
    man = VS.load_or_make(a.waymo_val, a.split)
    dsv = D7.GT7Dataset(a.waymo_val, train=False, latent=False, cams=(0,))
    if not os.path.exists(os.path.join(a.cache, "dev.pt")):
        items = P4.pick_eval(dsv, set(man["dev"]), a.dev_per, a.dev_drives)
        say("dev items", len(items))
        extract(model, dsv, items, dev, a.bs, a.workers, "dev", os.path.join(a.cache, "dev.pt"))
    dst = D7.GT7Dataset(a.train, train=False, latent=False, cams=(0,))
    items = P4.pick_train(dst, a.train_segs, a.train_per, rng, 2)
    say("train items", len(items))
    extract(model, dst, items, dev, a.bs, a.workers, "train", os.path.join(a.cache, "train.pt"))
    print("V75_EXTRACT_END", flush=True)


# ------------------------------------------------------------------------------------------------ fit
def noisy_K(Kp, rng_t):
    K = Kp.clone().view(-1, 3, 3)
    s = torch.exp(torch.randn(len(K), device=K.device) * 0.05)
    K[:, 0, 0] *= s; K[:, 1, 1] *= s
    K[:, 0, 2] += torch.randn(len(K), device=K.device) * 0.01 * W.W_IN
    K[:, 1, 2] += torch.randn(len(K), device=K.device) * 0.01 * W.H_IN
    return K


def focal_head(model, path, dev):
    import copy
    fh = copy.deepcopy(model.focal).float().to(dev)
    fh.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["focal"])
    return fh.eval()


@torch.no_grad()
def est_from_z(fh, z, dev):
    out = []
    for i in range(0, len(z), 512):
        out.append(H.est_K(fh(z[i:i + 512].to(dev))[:, 0].float().clamp(-1.5, 1.5).exp()).cpu())
    return torch.cat(out)


def labels(kind, d, j):
    if kind == "speed":
        y = d["speed"][j]; ok = torch.isfinite(y)
    elif kind == "path3":
        y = d["path3"][j]; ok = d["path3_ok"][j]
    elif kind == "horizon":
        y = d["horizon"][j]; ok = torch.isfinite(y)
    elif kind == "roll":
        y = d["roll"][j]; ok = torch.isfinite(y)
    else:
        y = d["decel"][j]; ok = torch.isfinite(y)
    return y, ok


def loss_of(kind, p, y, ok):
    if not ok.any():
        return p.sum() * 0
    if kind == "speed" or kind == "decel":
        return Fn.smooth_l1_loss(p[ok], y[ok])
    if kind == "path3":
        return Fn.smooth_l1_loss(p[ok], y[ok])
    if kind == "horizon":
        return Fn.smooth_l1_loss((p[ok] - y[ok]) * W.H_IN / 4, torch.zeros_like(y[ok]))
    return Fn.smooth_l1_loss((p[ok] - y[ok]) * 20, torch.zeros_like(y[ok]))


def err_of(kind, p, y, ok):
    if not ok.any():
        return float("nan")
    if kind == "path3":
        return float((p[ok] - y[ok]).norm(dim=-1).mean())
    e = (p[ok] - y[ok]).abs().mean()
    return float(e * W.H_IN if kind == "horizon" else e * 180 / np.pi if kind == "roll" else e)


def fit_pooled(kind, variant, tr, dv, Kdv, dev, a, outdir):
    """variant: mlp | deep | conv.  Returns (head, info)."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    d, n = tr["cols"], len(tr["cols"]["vid"])
    conv = variant == "conv"
    head = (H.PathConv() if conv else H.Pooled(kind, deep=variant == "deep")).to(dev)
    zm, zs = d["z"].mean(0), d["z"].std(0).clamp(min=1e-3)
    kf = H.kvec(d["Kp"])
    if conv:
        head.km.copy_(kf.mean(0)); head.ks.copy_(kf.std(0).clamp(min=1e-3))
    else:
        head.zm.copy_(zm); head.zs.copy_(zs); head.km.copy_(kf.mean(0)); head.ks.copy_(kf.std(0).clamp(min=1e-3))
    head.to(dev)
    _, okall = labels(kind, d, torch.arange(n))
    okall = okall.all(-1) if okall.dim() > 1 else okall
    rows = torch.nonzero(okall)[:, 0].numpy()
    steps = a.conv_steps if conv else a.long_steps if variant == "deep" or kind == "path3" else a.pool_steps
    bs, lr = (64, 5e-4) if conv else (256, 1e-3)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.03)
    ep_steps = steps // a.epochs
    dvc = dv["cols"]
    dvi = torch.nonzero(torch.isin(dvc["vid"], torch.tensor([0, 1])))[:, 0]
    sel = {}
    for st in range(1, steps + 1):
        j = torch.from_numpy(rng.choice(rows, bs))
        K = noisy_K(d["Kp"][j].to(dev), None)
        y, ok = labels(kind, d, j)
        y, ok = y.to(dev), ok.to(dev)
        head.train()
        if conv:
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                p = head(d["f"][j].to(dev), K)
        else:
            p = head(d["z"][j].to(dev), K)
        loss = loss_of(kind, p.float(), y, ok)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if st % ep_steps == 0:
            ep = st // ep_steps
            head.eval()
            with torch.no_grad():
                ps = []
                for i in range(0, len(dvi), 128):
                    jj = dvi[i:i + 128]
                    if conv:
                        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                            ps.append(head(dvc["f"][jj].to(dev), Kdv[jj].to(dev)).float().cpu())
                    else:
                        ps.append(head(dvc["z"][jj].to(dev), Kdv[jj].to(dev)).float().cpu())
                pr = torch.cat(ps)
            y, ok = labels(kind, dvc, dvi)
            v = err_of(kind, pr, y, ok)
            sel[ep] = round(v, 5)
            save_new(dict(head={k: x.cpu() for k, x in head.state_dict().items()}, kind=kind, variant=variant, epoch=ep, step=st, dev_score=v, steps=steps), os.path.join(outdir, f"{kind}_{variant}_ep{ep:02d}.pt"))
    best = min(sel, key=sel.get)
    ck = torch.load(os.path.join(outdir, f"{kind}_{variant}_ep{best:02d}.pt"), weights_only=False)
    head.load_state_dict(ck["head"])
    say(f"{kind}/{variant}: dev {sel} -> ep{best}")
    return head.eval(), dict(selected_epoch=best, dev_selection=sel, dev_score=sel[best], steps=steps)


def fit_obj(tr, dv, Kdv, dev, a, outdir):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    o, d = tr["objs"], tr["cols"]
    cin = o["feat"].shape[-1]
    head = H.ObjHead(cin).to(dev)
    ff = o["feat"].float().reshape(-1, cin)
    head.dm.copy_(ff.mean(0)); head.ds.copy_(ff.std(0).clamp(min=1e-3))
    kf = H.kvec(d["Kp"])
    head.km.copy_(kf.mean(0)); head.ks.copy_(kf.std(0).clamp(min=1e-3))
    N = len(o["win"])
    steps, bs, lr = a.obj_steps, 256, 1e-3
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.03)
    wts = torch.tensor([0.4] * 9, device=dev); wts[4] = 1.0
    ep_steps = steps // a.epochs

    def forward_obj(oo, dd_, j, K):
        feat = oo["feat"][j].to(dev)                                    # [b,9,C]
        b_ = len(j)
        Kr = K[:, None].expand(b_, 9, 3, 3).reshape(-1, 3, 3)
        r = H.cell_rays(Kr, oo["cx"][j].to(dev).reshape(-1), oo["cy"][j].to(dev).reshape(-1))
        kv = H.kvec(Kr)
        return head.cells(feat.reshape(-1, cin), r, kv).reshape(b_, 9, 12)

    sel, hist = {}, []
    for st in range(1, steps + 1):
        j = torch.from_numpy(rng.choice(N, bs))
        K = noisy_K(d["Kp"][o["win"][j]].to(dev), None)
        head.train()
        p = forward_obj(o, d, j, K)
        vel, dims, fut = o["vel"][j].to(dev), o["dims"][j].to(dev), o["fut"][j].to(dev)
        lv, ld, lf = 0.0, 0.0, 0.0
        okv = torch.isfinite(vel).all(-1)
        okd = torch.isfinite(dims).all(-1)
        okf = torch.isfinite(fut).all(-1)
        if okv.any():
            lv = (Fn.smooth_l1_loss(p[okv][..., 0:3] / 5, (vel[okv] / 5)[:, None].expand(-1, 9, -1), reduction="none").sum(-1) * wts).sum(-1).mean()
        if okd.any():
            ld = (Fn.smooth_l1_loss(p[okd][..., 3:6], torch.log(dims[okd].clamp(min=0.05))[:, None].expand(-1, 9, -1), reduction="none").sum(-1) * wts).sum(-1).mean()
        if okf.any():
            lf = (Fn.smooth_l1_loss(p[okf][..., 6:12] / 5, (fut[okf] / 5)[:, None].expand(-1, 9, -1), reduction="none").sum(-1) * wts).sum(-1).mean()
        loss = lv + ld + lf
        if not torch.is_tensor(loss):
            continue
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if st % ep_steps == 0:
            ep = st // ep_steps
            head.eval()
            r = eval_obj(head, dv, Kdv, dev, forward_obj)
            sel[ep] = r
            say(f"obj ep{ep}", json.dumps(r))
            save_new(dict(head={k: x.cpu() for k, x in head.state_dict().items()}, epoch=ep, step=st, dev=r, cin=cin), os.path.join(outdir, f"obj_ep{ep:02d}.pt"))
    # selection: sum of the three private / v7 error ratios on dev
    best = min(sel, key=lambda e: sel[e]["vel_ratio"] + sel[e]["fut_ratio"] + sel[e]["dims_ratio"])
    ck = torch.load(os.path.join(outdir, f"obj_ep{best:02d}.pt"), weights_only=False)
    head.load_state_dict(ck["head"])
    r = sel[best]
    use = [k for k, c in (("vel", r["vel_ratio"] < 0.97), ("fut3d", r["fut_ratio"] < 0.97), ("dims", r["dims_ratio"] < 0.97 and r["dims_ped_ratio"] < 1.0)) if c]
    say("obj selected ep", best, "use", use)
    return head.eval(), dict(selected_epoch=best, dev_selection=sel, use=use)


@torch.no_grad()
def eval_obj(head, dv, Kdv, dev, forward_obj):
    o, d = dv["objs"], dv["cols"]
    N = len(o["win"])
    out = {}
    P = []
    for i in range(0, N, 512):
        j = torch.arange(i, min(i + 512, N))
        K = Kdv[o["win"][j]].to(dev)
        P.append(forward_obj(o, d, j, K)[:, 4].float().cpu())            # centre cell
    P = torch.cat(P)
    vel, dims, fut, cls = o["vel"], o["dims"], o["fut"], o["cls"]
    okv, okd, okf = torch.isfinite(vel).all(-1), torch.isfinite(dims).all(-1), torch.isfinite(fut).all(-1)
    ev = lambda pv, tv, ok: float((pv[ok] - tv[ok]).norm(dim=-1).mean())
    out["vel"], out["vel_v7"] = ev(P[:, 0:3], vel, okv), ev(o["v7_vel"], vel, okv)
    out["fut"], out["fut_v7"] = ev(P[:, 6:12], fut, okf), ev(o["v7_fut"], fut, okf)
    dm = lambda pv: (pv.exp() - dims).abs().mean(-1)
    out["dims"], out["dims_v7"] = float(dm(P[:, 3:6])[okd].mean()), float(dm(o["v7_dims"])[okd].mean())
    ped = okd & (cls == 1)
    out["dims_ped"], out["dims_ped_v7"] = float(dm(P[:, 3:6])[ped].mean()) if ped.any() else float("nan"), float(dm(o["v7_dims"])[ped].mean()) if ped.any() else float("nan")
    out["vel_ratio"], out["fut_ratio"], out["dims_ratio"] = out["vel"] / out["vel_v7"], out["fut"] / out["fut_v7"], out["dims"] / out["dims_v7"]
    out["dims_ped_ratio"] = out["dims_ped"] / out["dims_ped_v7"] if ped.any() else 1.0
    return {k: round(v, 4) for k, v in out.items()}


def run_fit(a, dev):
    tr, dv = torch.load(os.path.join(a.cache, "train.pt")), torch.load(os.path.join(a.cache, "dev.pt"))
    model, _ = E.load_ema(a.ckpt, a.code_dir, dev)
    fh = focal_head(model, a.focal_ckpt, dev)
    del model
    Kdv = est_from_z(fh, dv["cols"]["z"], dev)                               # deployed K at dev time
    res = dict(args=vars(a))
    outdir = os.path.join(a.out, "ck")
    heads = {}
    # baselines on the same dev rows
    dvc = dv["cols"]
    dvi = torch.nonzero(torch.isin(dvc["vid"], torch.tensor([0, 1])))[:, 0]
    res["dev_v7_own"] = {}
    for kind, key in (("speed", "v7_speed"), ("path3", "v7_path3"), ("horizon", "v7_horizon"), ("roll", "v7_roll"), ("decel", "v7_decel")):
        y, ok = labels(kind, dvc, dvi)
        res["dev_v7_own"][kind] = round(err_of(kind, dvc[key][dvi], y, ok), 5)
    say("dev v7 own", res["dev_v7_own"])
    for kind in ("speed", "horizon", "roll", "decel", "path3"):
        variants = ["mlp", "deep"] + (["conv"] if kind == "path3" else [])
        cand = {v: fit_pooled(kind, v, tr, dv, Kdv, dev, a, outdir) for v in variants}
        bv = min(cand, key=lambda v: cand[v][1]["dev_score"])
        heads[kind] = (cand[bv][0], bv)
        res[kind] = dict(chosen=bv, variants={v: cand[v][1] for v in cand})
        say(f"{kind}: chosen {bv}  dev {cand[bv][1]['dev_score']:.4f} (v7 own {res['dev_v7_own'][kind]})")
    oh, info = fit_obj(tr, dv, Kdv, dev, a, outdir)
    res["obj"] = info
    final = dict(pooled={k: dict(kind=k, conv=v == "conv", deep=v == "deep") for k, (h, v) in heads.items()}, obj=dict(cin=oh.dm.numel(), use=info["use"]) if info["use"] else None)
    state = {f"pooled.{k}.{n}": t.cpu() for k, (h, v) in heads.items() for n, t in h.state_dict().items()}
    if info["use"]:
        state.update({f"obj.{n}": t.cpu() for n, t in oh.state_dict().items()})
    save_new(dict(cfg=final, state=state, results=res), os.path.join(a.out, f"heads_{time.strftime('%H%M%S')}.pt"))
    json.dump(res, open(os.path.join(a.out, f"results_v75_fit_{time.strftime('%H%M%S')}.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("V75_FIT_END", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["extract", "fit"])
    ap.add_argument("--ckpt", default="data/world_gt/v7/run/ema_ep18.pt")
    ap.add_argument("--focal-ckpt", default="data/world_gt/v7_2/focal_head.pt")
    ap.add_argument("--waymo-val", default="work/v71val"); ap.add_argument("--train", default="work/v71w")
    ap.add_argument("--split", default="data/world_gt/v7/val_split.json")
    ap.add_argument("--cache", default="work/v75cache")
    ap.add_argument("--out", default="data/world_gt/v7_5")
    ap.add_argument("--code-dir", default="work"); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--train-segs", type=int, default=200); ap.add_argument("--train-per", type=int, default=12)
    ap.add_argument("--dev-drives", type=int, default=12); ap.add_argument("--dev-per", type=int, default=12)
    ap.add_argument("--pool-steps", type=int, default=3000); ap.add_argument("--long-steps", type=int, default=8000); ap.add_argument("--conv-steps", type=int, default=3000)
    ap.add_argument("--obj-steps", type=int, default=6000); ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args()
    if os.environ.get("V75_SMOKE") == "1":
        a.train_segs, a.train_per, a.dev_drives, a.dev_per, a.pool_steps, a.long_steps, a.conv_steps, a.obj_steps, a.epochs = 3, 4, 2, 3, 40, 40, 40, 40, 2
        a.cache, a.out = a.cache + "_smoke", a.out + "_smoke"
    dev = "cuda"
    cap = float(os.environ.get("V75_CAP_GB", "0"))
    if cap:
        torch.cuda.set_per_process_memory_fraction(cap * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory)
    os.makedirs(a.out, exist_ok=True)
    run_extract(a, dev) if a.phase == "extract" else run_fit(a, dev)


if __name__ == "__main__":
    main()
