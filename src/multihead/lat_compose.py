"""Stage B: build the final story videos from the raw panels of lat_render.py + descriptions.json.
  python lat_compose.py --root work/ls_out --desc descriptions.json --out work/ls_final [--only tag,tag]
Each video: intro card, then per checkpoint a title card + the 1920x720 panel with a 220 px text band below it, then a summary card. 1920x940, H.264 yuv420p faststart.
Also writes *_small.mp4 (1280 wide, crf 30) and latent_stories_all.mp4 when the total is under 10 minutes."""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W_, H_, BAND = 1920, 940, 220
ORDER = ["v2_ep01", "v2_ep06", "v2_ep14", "v2_ep18", "v3_final", "v5_final"]
LABEL = {"v2_ep01": ("v2 | epoch 1 of 18", "first pass over the data"), "v2_ep06": ("v2 | epoch 6 of 18", "a third of the way through v2 training"),
         "v2_ep14": ("v2 | epoch 14 of 18", "late v2 training"), "v2_ep18": ("v2 | epoch 18 of 18", "end of the v2 run"),
         "v3_final": ("v3 | final", "v2 continued (new training run), now with BDD100K and LiDAR depth on every Waymo drive"),
         "v5_final": ("v5 | final", "brake-label fix + Gaussian-splat render head, trained on top of v3 / v4")}
FN = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]
FB = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]


try:
    import matplotlib
    FN.insert(0, matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans.ttf")
    FB.insert(0, matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans-Bold.ttf")
except Exception:  # noqa: BLE001
    pass


def font(size, bold=False):
    for f in (FB if bold else FN):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


def wrap(d, text, f, width):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + ([cur] if cur else [])


def fit(d, text, width, height, sizes, lead=1.3):
    for s in sizes:
        f = font(s)
        ls = wrap(d, text, f, width)
        if len(ls) * s * lead <= height:
            return f, ls, s
    return f, ls, s


def card(title, sub, body, foot=""):
    im = Image.new("RGB", (W_, H_), (18, 18, 22))
    d = ImageDraw.Draw(im)
    d.text((90, 120), title, font=font(70, True), fill=(255, 255, 255))
    y = 215
    if sub:
        for l in wrap(d, sub, font(34), 1700):
            d.text((90, y), l, font=font(34), fill=(150, 210, 255))
            y += 46
    y += 40
    f, ls, s = fit(d, body, 1700, H_ - y - 120, [44, 40, 36, 32, 28])
    for l in ls:
        d.text((90, y), l, font=f, fill=(235, 235, 235))
        y += int(s * 1.35)
    if foot:
        d.text((90, H_ - 70), foot, font=font(26), fill=(140, 140, 150))
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def fmt(v, p=2, pct=False):
    if v is None:
        return "n/a"
    return f"{100 * v:.0f}%" if pct else f"{v:.{p}f}"


def band(label, nums, text, idx, total):
    im = Image.new("RGB", (W_, BAND), (14, 14, 18))
    d = ImageDraw.Draw(im)
    d.text((24, 8), label, font=font(28, True), fill=(255, 255, 255))
    d.text((W_ - 24 - d.textlength(f"checkpoint {idx}/{total}", font=font(22)), 12), f"checkpoint {idx}/{total}", font=font(22), fill=(150, 150, 160))
    d.text((24, 46), nums, font=font(18), fill=(255, 215, 120))
    f, ls, s = fit(d, text, W_ - 48, BAND - 80, [25, 23, 21, 19])
    y = 76
    for l in ls:
        d.text((24, y), l, font=f, fill=(235, 235, 235))
        y += int(s * 1.3)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def nums_line(m):
    return (f"surprise {fmt(m['surprise_mean'], 3)} mean / {fmt(m['surprise_max'], 3)} peak, {m['spikes']} spikes ({m['spikes_in_event_zone']} near events)  |  "
            f"map-speed R2 {fmt(m['map_speed_r2'])}, jitter {fmt(m['map_step_over_spread'])}  |  brake P {fmt(m['brake_p_at_true_brake'])} true vs {fmt(m['brake_p_elsewhere'])} else  |  "
            f"depth err {fmt(m['depth_rel_err_median'], pct=True)}  |  sky/object/road separable {fmt(m.get('sep3'), pct=True)}")


def patch(fr, note):
    """the renderer draws a colour note over the '2. Surprise' heading: repaint that heading and move the note to the bottom edge of the latent panel"""
    fr[319:339, 1280:1920] = (22, 22, 22)
    t = "2. Surprise = 1 - cos(predicted +1 s latent, actual)"
    cv2.putText(fr, t, (1292, 332), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(fr, t, (1292, 332), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(fr, note, (1292, 717), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 220, 255), 1, cv2.LINE_AA)
    return fr


class Out:
    def __init__(self, path):
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W_}x{H_}", "-r", "10", "-i", "-", "-c:v", "libx264",
                                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(path)], stdin=subprocess.PIPE)
        self.n = 0

    def add(self, fr, k=1):
        b = fr.tobytes()
        for _ in range(k):
            self.p.stdin.write(b)
        self.n += k

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--desc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    picks = json.load(open(root / "picks.json"))["picks"]
    desc = json.load(open(a.desc))
    total_frames, made = 0, []
    for pi, pk in enumerate(picks):
        tag = pk["tag"]
        if tag not in desc or (a.only and tag not in a.only.split(",")):
            continue
        nn = f"{pi + 1:02d}_{tag}"
        info = json.load(open(root / f"{nn}_metrics.json"))
        cks = [c for c in ORDER if (root / "raw" / f"{nn}__{c}.mp4").exists() and c in desc[tag]["ck"]]
        path = out / f"latent_story_{nn}.mp4"
        o = Out(path)
        d = desc[tag]
        o.add(card(f"Drive {pi + 1} of {len(picks)}: {d['title']}", "Waymo validation drive, 20 s, the model's view at each training checkpoint",
                   "Why this drive: " + pk["why"] + ".  Each checkpoint replays the same 20 s. Left: what the model sees and predicts. Right: encoder feature colours, surprise, world-state map.", pk["segment"][:30]), 30)
        for ci, c in enumerate(cks):
            lab, sub = LABEL[c]
            m = info["ckpts"][c]
            o.add(card(lab, sub, d["ck"][c], f"Drive {pi + 1}/{len(picks)}: {d['title']}   |   checkpoint {ci + 1}/{len(cks)}"), 25)
            note = (f"colours: PCA fit once on {info.get('basis_ckpt', 'v3_final')}, same for every checkpoint" if info.get('pca_mode') == 'fixed' else "colours: PCA re-fit per checkpoint (not comparable)")
            bd = band(f"{lab}   ({d['title']})", nums_line(m), d["ck"][c], ci + 1, len(cks))
            cap = cv2.VideoCapture(str(root / "raw" / f"{nn}__{c}.mp4"))
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                o.add(np.vstack([patch(fr, note), bd]))
            cap.release()
        o.add(card(f"Summary: {d['title']}", "", d["summary"], pk["segment"][:30]), 70)
        o.close()
        total_frames += o.n
        small = out / f"latent_story_{nn}_small.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-vf", "scale=1280:-2", "-c:v", "libx264", "-crf", "30", "-preset", "fast", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(small)])
        made.append(path)
        print("wrote", path, o.n / 10, "s", flush=True)
    if made and total_frames / 10 < 600 and len(made) > 1:
        lst = out / "list.txt"
        lst.write_text("".join(f"file '{p}'\n" for p in made))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out / "latent_stories_all.mp4")])
    else:
        print("combined video skipped: total", total_frames / 10, "s")


main()
