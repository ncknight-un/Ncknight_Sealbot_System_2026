#!/usr/bin/env python3
"""
position_video.py - render ROS 2 bags as three-panel videos for Model 12_02 (fin-slab angle):

    left  : the camera frame with every detected AprilTag outlined (green = a tag the model reads)
    middle: the top-down diagram (nose, -60..+60 deg rays, flow): the slab is drawn where the model
            places it - every class's slab faded by its probability, the most likely one solid - with
            the true position outlined in gold, the probability-weighted angle marked on the arc,
            and the four class probabilities below
    right : the model's input, live: a scrolling spectrogram (last 8 s) of the right-side and the
            left-side tag motion, each blended over its 15 channels (the model reads them separately)

Model: the shared-encoder pair CNN of tests_12_03/04 (4-second spectrogram segments, right tag k vs its
mirror left tag k+9). It is a classifier over -30 / 0 / +30 deg and none (no slab); it does not
regress a continuous angle. The marker on the arc is sum(p * angle) over -30/0/+30 renormalised
without 'none' - a summary of the probabilities, not a separate estimate.

Which checkpoint: for a bag from a session the models were trained on (11_19, 11_23, 12_01), the
hold-out model of THAT session is used, i.e. a model that never saw any recording from it, so every
bag of those sessions is a fair test. Of its three seeds the one with the best VALIDATION score is
used (not the test score). Bags from other sessions use the random-split model with the best
validation score. --checkpoint overrides.

How it works
  1. The bag is exported to tag_imu_to_flow_class with the bagsync parser exactly as data_flow/ was
     (tags against live tag 20, recorded timestamps, gap factor 3; checked to reproduce the training
     CSVs exactly).
  2. At every camera frame the model gets the last 4 s (260 frames) as one segment, as it was trained;
     before 4 s have passed nothing is predicted. Segments where a tag was missed in more than 10% of
     the frames were left out of training: those frames are flagged in the video.
  3. The true angle comes from the bag's data_flow/ CSV (label and labelled window), else the bag name
     (n30deg / 0deg / 30deg / nm), else --truth.

Run it with the bagsync venv:

  source ~/bagsync-venv/bin/activate
  python position_video.py                                   # every bag in bags_out/side_by_side_12_02/
  python position_video.py ../../bags_out/12_01             # every bag under a folder
  python position_video.py BAG1 BAG2 --smooth 1 --out-dir ~/videos

Writes <bag>_position.mp4 and <bag>_position_predictions.csv (per-frame probabilities, truth and the
ROS times combine_whisker_video.py uses) into --out-dir (default bags_out/side_by_side_12_02/).
"""
import argparse
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
M11 = REPO / "ML_Models" / "Model_11_01"
DEFAULT_PARSER_DIR = REPO / "parsers_rosbag" / "bagsync_v13"
DEFAULT_DIR = REPO / "bags_out" / "side_by_side_12_02"
RUNS = HERE / "tests_12_03" / "04_cnn_shared_encoder"
SESSIONS = ("11_19_2026", "11_23_2026", "12_01_2026")
FPS = 65.0

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(M11))

# diagram colours (BGR): black like the other panels
D_BG, D_NOSE, WHITE, D_DIM = (24, 24, 24), (55, 55, 55), (255, 255, 255), (165, 165, 165)
FLOW, ORANGE, GOLD = (255, 200, 150), (90, 190, 250), (0, 200, 255)
GOOD, BAD, DIM, TEXT = (80, 210, 80), (70, 70, 240), (140, 140, 140), (235, 235, 235)
CLASS_ANGLE = {"-30": -30.0, "0": 0.0, "30": 30.0}
NAME_CLASS = {"n30deg": "-30", "0deg": "0", "30deg": "30", "nm": "none"}


# --------------------------------------------------------------------------- #
# model + truth
# --------------------------------------------------------------------------- #
def session_of(name):
    m = re.search(r"(\d{1,2})_(\d{1,2})_(20\d\d|\d\d)(?=_|$)", name)
    if not m:
        return None
    y = m.group(3) if len(m.group(3)) == 4 else "20" + m.group(3)
    return f"{int(m.group(1)):02d}_{int(m.group(2)):02d}_{y}"


def val_score(run):
    """Balanced accuracy of the run's final validation line in its log (-1 if not found)."""
    log = RUNS / "logs" / f"cnn_pair_{run}.txt"
    if not log.exists():
        return -1.0
    hits = re.findall(r"^\s*val\s+CE [\d.]+ acc [\d.]+% bal ([\d.]+)%", log.read_text(), re.M)
    return float(hits[-1]) if hits else -1.0


def pick_checkpoint(name):
    sess = session_of(name)
    setting = f"holdout_{sess}" if sess in SESSIONS else "mixed"
    runs = sorted(p.stem for p in (RUNS / "runs").glob(f"{setting}_s*.pt"))
    if not runs:
        raise SystemExit(f"No checkpoints {setting}_s*.pt in {RUNS / 'runs'}")
    best = max(runs, key=val_score)
    why = (f"never saw session {sess}" if setting != "mixed" else
           "random-split model (this session wasn't in any training data)" if sess not in SESSIONS else "")
    return RUNS / "runs" / f"{best}.pt", f"{best} (best validation of {len(runs)} seeds; {why})"


def load_model(path):
    import torch
    import train_cnn_pair as CP
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    pairs = ck["pairs"]
    drop = {int(x) for x in a["drop_tags"].split(",") if x.strip()}
    # channel order of training: every tag present in all recordings (minus dropped), sorted, x/y/z each
    tags = sorted({int(t) for _, _, n in pairs for t in re.findall(r"t(\d+)", n)}
                  | set(range(1, 19)) - drop - {19})
    n_ch = ck["mu"].shape[1]
    if len(tags) * 3 != n_ch:
        raise SystemExit(f"can't rebuild the channel order: {len(tags)} tags x 3 != {n_ch} channels")
    meta = [f"t{t}.{ax}" for t in tags for ax in "xyz"]
    for r, l, n in pairs:                                   # check against the stored pair indices
        rn, rest = n.split("|")
        ln, ax = rest.split(".")
        if meta[r] != f"{rn}.{ax}" or meta[l] != f"{ln}.{ax}":
            raise SystemExit(f"channel order mismatch for pair {n}")
    df_hz = FPS / a["win"]
    n_freq = int(a["fmax"] / df_hz + 1e-9)
    n_freq -= n_freq % 8
    model = CP.PairNet(len(pairs), n_freq, len(ck["classes"]), a["width"], a["emb"], a["proj"], a["dropout"])
    model.load_state_dict(ck["model"])
    model.eval()
    return model, {"classes": ck["classes"], "pairs": pairs, "mu": ck["mu"], "sd": ck["sd"], "tags": tags,
                   "drop": drop, "seg": a["seg_len"], "win": a["win"], "hop": a["hop"], "n_freq": n_freq,
                   "df_hz": df_hz, "max_missed": a["max_missed"]}


def norm_name(name):
    return re.sub(r"_(\d{1,2})_(\d{1,2})_20(\d\d)(?=_|$)", r"_\1_\2_\3", name.lower())


def find_truth(name, bag_t, forced):
    """Per-row true class ('' = unlabelled) and where it came from."""
    import pandas as pd
    T = len(bag_t)
    truth = np.full(T, "", object)
    if forced:
        truth[:] = forced
        return truth, f"truth: {forced} (--truth)"
    pat = re.compile(re.escape(norm_name(name)) + r"_(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)s_tag_imu_to_flow_class\.csv$")
    for f in sorted((HERE / "data_flow").glob("*_tag_imu_to_flow_class.csv")):
        m = pat.match(norm_name(f.name))
        if m:
            lab = str(pd.read_csv(f, usecols=["angle_to_head"], nrows=1, dtype=str)["angle_to_head"].iloc[0]).strip()
            lo, hi = float(m.group(1)), float(m.group(2))
            truth[(bag_t >= lo - 1e-6) & (bag_t <= hi + 1e-6)] = lab
            return truth, f"truth: {fmt_cls(lab)}, from data_flow/{f.name.split('_tag_imu')[0]}  [{lo:.2f}-{hi:.2f} s]"
    for tok in name.lower().split("_"):
        if tok in NAME_CLASS:
            truth[:] = NAME_CLASS[tok]
            return truth, f"truth: {fmt_cls(NAME_CLASS[tok])}, from the bag name (whole bag)"
    return truth, "truth: none (pass --truth -30/0/30/none)"


def fmt_cls(c):
    return "no slab" if c == "none" else f"{float(c):+g} deg" if c not in ("", "0") else ("0 deg" if c == "0" else "-")


# --------------------------------------------------------------------------- #
# spectrogram input (exactly as train_cnn_spec / train_cnn_pair)
# --------------------------------------------------------------------------- #
def load_channels(csv_path, info):
    import train_cnn_spec as S
    tags = info["tags"]
    r = S.load_recording(str(csv_path), [[t] for t in tags], [f"t{t}" for t in tags], info["drop"],
                         True, False, "angle_to_head")
    names = [nm for _, nm in r["meta"]]
    want = [f"t{t}.{ax}" for t in tags for ax in "xyz"]
    if names != want:
        missing = sorted(set(want) - set(names))
        raise SystemExit(f"this bag lacks tag channels the model needs: {', '.join(missing) or names}")
    return r["chans"], r["miss"]


def segment_inputs(chans, ends, info):
    """Normalised model input (N, 2, P, F, T) for the 4 s segments ending at rows `ends`."""
    import torch
    import train_cnn_spec as S
    L = info["seg"]
    X = torch.from_numpy(np.stack([chans[:, e - L + 1:e + 1] for e in ends]))
    logp = S.spectrogram(X, info["win"], info["hop"], info["n_freq"])
    Z = (logp - info["mu"]) / info["sd"]
    ri = [r for r, _, _ in info["pairs"]]
    li = [l for _, l, _ in info["pairs"]]
    return torch.stack([Z[:, ri], Z[:, li]], 1)


def predict_all(model, chans, info, batch=256):
    import torch
    n, L = chans.shape[1], info["seg"]
    P = np.full((n, len(info["classes"])), np.nan)
    ends = np.arange(L - 1, n)
    with torch.no_grad():
        for i in range(0, len(ends), batch):
            e = ends[i:i + batch]
            P[e] = torch.softmax(model(segment_inputs(chans, e, info)), 1).numpy()
    return P


def scrolling_spectrum(chans, info):
    """Per frame, the 2 s spectrum ending there (same window, bins and normalisation as the model input),
    averaged over the right-side and the left-side pair channels: (n, F) each, NaN before 2 s."""
    import torch
    win, F = info["win"], info["n_freq"]
    ri = [r for r, _, _ in info["pairs"]]
    li = [l for _, l, _ in info["pairs"]]
    mu, sd = info["mu"][0, :, :, 0].numpy(), info["sd"][0, :, :, 0].numpy()
    x = torch.from_numpy(chans).unfold(1, win, 1)                       # (C, n-win+1, win)
    x = x - x.mean(-1, keepdim=True)
    spec = torch.fft.rfft(x * torch.hann_window(win), dim=-1)[..., 1:F + 1]
    logp = torch.log10(spec.abs() ** 2 + 1e-8).numpy()                  # (C, n', F)
    z = (logp - mu[:, None, :]) / sd[:, None, :]
    out = []
    for idx in (ri, li):
        full = np.full((chans.shape[1], F), np.nan, np.float32)
        full[win - 1:] = z[idx].mean(0)
        out.append(full)
    return out


# --------------------------------------------------------------------------- #
# drawing
# --------------------------------------------------------------------------- #
def heat(z, lo=-3.0, hi=3.0):
    """z-scores -> BGR colours (inferno)."""
    import cv2
    v = np.clip((np.nan_to_num(z, nan=lo) - lo) / (hi - lo), 0, 1)
    return cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


class Diagram:
    """The slide's top-down diagram, drawn in its own 1600 x 1120 coordinates, scaled into W x H."""

    def __init__(self, W, H, top):
        self.W, self.H, self.top = W, H, top
        self.k = W / 1600.0
        self.apex = np.array([800.0, 800.0])

    def p(self, x, y):
        return int(round(x * self.k)), int(round(y * self.k + self.top))

    def rot(self, pts, deg):
        """Rotate slide points about the nose apex; + = to the right (clockwise on screen)."""
        t = np.radians(deg)
        d = np.asarray(pts, float) - self.apex
        x = d[:, 0] * np.cos(t) - d[:, 1] * np.sin(t)
        y = d[:, 0] * np.sin(t) + d[:, 1] * np.cos(t)
        return np.stack([x, y], 1) + self.apex

    def slab_slide(self, deg):
        """Teardrop in slide coordinates: as on the slide (y 330..540, point upstream), moved round the nose
        to the angle but NOT rotated - the fin always lies along the flow."""
        u = np.linspace(0, 1, 40)
        half = np.where(u < 0.7, 42 * (u / 0.7) ** 0.6, 42 * np.sqrt(np.clip(1 - ((u - 0.7) / 0.3) ** 2, 0, 1)))
        ys = 330 + 210 * u
        pts = np.concatenate([np.stack([800 + half, ys], 1), np.stack([800 - half, ys], 1)[::-1]])
        centre = np.array([800.0, 435.0])
        return pts + (self.rot([centre], deg)[0] - centre)

    def slab_poly(self, deg):
        return np.array([self.p(x, y) for x, y in self.slab_slide(deg)], np.int32)

    def slab_reach(self, deg):
        """Distance from the nose apex, along the ray, to where the ray meets the slab (slide units)."""
        import cv2
        poly = self.slab_slide(deg).astype(np.float32).reshape(-1, 1, 2)
        for r in range(0, 700, 2):
            x, y = self.rot([[800, 800 - r]], deg)[0]
            if cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0:
                return r
        return 260

    def ray_end(self, deg, r):
        q = self.rot([[800, 800 - r]], deg)[0]
        return self.p(*q)

    def base(self):
        import cv2
        from side_by_side_video import put
        img = np.full((self.H, self.W, 3), D_BG, np.uint8)
        s = self.k / 0.45
        th = max(2, int(3 * self.k / 0.45))
        for deg, dashed in ((-60, True), (-30, False), (0, False), (30, False), (60, True)):
            r = 680 if deg == 0 else 680 if abs(deg) == 30 else 680
            a, b = self.p(*self.apex), self.ray_end(deg, r)
            if dashed:
                n = 18
                for k in range(0, n, 2):
                    p0 = (int(a[0] + (b[0] - a[0]) * k / n), int(a[1] + (b[1] - a[1]) * k / n))
                    p1 = (int(a[0] + (b[0] - a[0]) * (k + 1) / n), int(a[1] + (b[1] - a[1]) * (k + 1) / n))
                    cv2.line(img, p0, p1, D_DIM, max(1, th - 1), cv2.LINE_AA)
            else:
                cv2.line(img, a, b, WHITE, th, cv2.LINE_AA)
            lab = "0" if deg == 0 else f"{deg:+d}"
            lx, ly = self.ray_end(deg, 745)
            put(img, lab + " deg", (lx, ly), 0.62 * s, WHITE if not dashed else D_DIM, max(1, int(1.5 * s)),
                "center")
        # nose
        c, r = self.p(800, 940), int(140 * self.k)
        cv2.ellipse(img, c, (r, r), 0, 180, 360, D_NOSE, -1, cv2.LINE_AA)
        cv2.ellipse(img, c, (r, r), 0, 180, 360, WHITE, th, cv2.LINE_AA)
        cv2.line(img, (c[0] - r, c[1]), (c[0] + r, c[1]), WHITE, th, cv2.LINE_AA)
        put(img, "Nose", (c[0], c[1] - int(40 * self.k)), 0.7 * s, WHITE, max(1, int(1.5 * s)), "center")
        # flow
        cv2.arrowedLine(img, self.p(140, 140), self.p(140, 330), FLOW, th, cv2.LINE_AA, tipLength=0.22)
        put(img, "flow", self.p(140, 100), 0.6 * s, FLOW, 1, "center")
        put(img, "Left (-)", self.p(80, 1060), 0.6 * s, WHITE, 1)
        put(img, "Right (+)", self.p(1520, 1060), 0.6 * s, WHITE, 1, "right")
        return img


class Panels:
    def __init__(self, H, info, ctx):
        self.H, self.c, self.info = H, ctx, info
        self.s = H / 720.0
        self.Wd = (int(H * 1.0) // 2) * 2
        self.Ws = (int(H * 0.8) // 2) * 2
        self.dg = Diagram(self.Wd, H, top=int(118 * self.s))
        self.dbase = self.dg.base()

    # ---- middle: diagram -----------------------------------------------------
    def diagram(self, i):
        import cv2
        from side_by_side_video import put
        c, s, dg = self.c, self.s, self.dg
        img = self.dbase.copy()
        classes = self.info["classes"]
        p = c["P"][i]
        ready = np.isfinite(p).all()
        true = c["truth"][i]
        b2 = max(1, int(2 * s))

        put(img, "Model 12_02  slab position", (int(16 * s), int(30 * s)), 0.75 * s, WHITE, b2)
        put(img, f"t = {c['bag_t'][i]:6.2f} s    tags seen: {c['n_tags'][i]}"
                 + (f"    avg {c['smooth']:g} s" if c["smooth"] > 0 else ""),
            (int(16 * s), int(54 * s)), 0.5 * s, D_DIM, 1)
        put(img, c["truth_src"], (int(16 * s), int(75 * s)), 0.42 * s, D_DIM, 1)
        n_sc, n_ok = int(c["cum_scored"][i]), int(c["cum_correct"][i])
        if not ready:
            line, col = (f"Correct so far: -   buffering {(i + 1) / FPS:.1f} / {self.info['seg'] / FPS:.0f} s of data,"
                         " not testing yet", GOLD)
        elif n_sc:
            line, col = f"Correct so far: {100 * n_ok / n_sc:.1f}%  ({n_ok}/{n_sc} frames)", WHITE
            if not c["scored"][i]:
                line += "   (outside labelled window, not scoring)"
        else:
            line, col = "Correct so far: -   outside the labelled window, not testing yet", GOLD
        put(img, line, (int(16 * s), int(100 * s)), (0.55 if ready and n_sc else 0.45) * s, col,
            b2 if ready and n_sc else 1)
        if ready and c["miss_bad"][i]:
            put(img, "tags missed >10% of this window (not like training)", (self.Wd - int(16 * s), int(100 * s)),
                0.42 * s, GOLD, 1, "right")

        # every class's slab, faded by probability; the most likely solid white; truth outlined gold
        if ready:
            for k, cl in enumerate(classes):
                if cl in CLASS_ANGLE:
                    a = 0.12 + 0.6 * p[k]
                    poly = dg.slab_poly(CLASS_ANGLE[cl])
                    mask = cv2.fillPoly(np.zeros(img.shape[:2], np.uint8), [poly], 1) > 0
                    img[mask] = (img[mask] * (1 - a) + np.array((240, 236, 232)) * a).astype(np.uint8)
                    cv2.polylines(img, [poly], True, D_DIM, 1, cv2.LINE_AA)
            k_best = int(np.argmax(p))
            best = classes[k_best]
            if best in CLASS_ANGLE:
                poly = dg.slab_poly(CLASS_ANGLE[best])
                cv2.fillPoly(img, [poly], (240, 236, 232), cv2.LINE_AA)
                cv2.polylines(img, [poly], True, WHITE, max(2, int(2 * s)), cv2.LINE_AA)
                # 6.5 cm from the nose, along the predicted ray (as on the slide)
                ang = CLASS_ANGLE[best]
                a0, a1 = dg.ray_end(ang, 0), dg.ray_end(ang, dg.slab_reach(ang))
                cv2.line(img, a0, a1, ORANGE, max(2, int(2 * s)), cv2.LINE_AA)
                mx, my = dg.ray_end(ang, 140)
                self.side_label(img, "6.5 cm", ang, dg.slab_reach(ang) // 2 + 40, 0.45 * s, ORANGE, 1)
                if best == true:
                    self.side_label(img, "predicted = true", ang, 560, 0.5 * s, GOOD, b2)
                else:
                    self.side_label(img, "predicted", ang, 560, 0.5 * s, WHITE, b2)
            else:
                put(img, "predicted: no slab", (self.Wd // 2, dg.p(800, 1000)[1]), 0.6 * s, WHITE, b2, "center")
            # probability-weighted angle on an arc
            pa = np.array([p[classes.index(cl)] if cl in classes else 0 for cl in CLASS_ANGLE])
            if pa.sum() > 1e-6:
                est = float((pa * np.array(list(CLASS_ANGLE.values()))).sum() / pa.sum())
                cx, cy = dg.p(*dg.apex)
                R = int(640 * dg.k)
                cv2.ellipse(img, (cx, cy), (R, R), -90, -62, 62, D_DIM, 1, cv2.LINE_AA)
                tip = np.array(dg.ray_end(est, 640))
                in_ = np.array(dg.ray_end(est, 600))
                side = np.array(dg.ray_end(est + 3, 655)) - np.array(dg.ray_end(est - 3, 655))
                tri = np.array([in_, tip + side // 2, tip - side // 2], np.int32)
                cv2.fillPoly(img, [tri], ORANGE, cv2.LINE_AA)
                put(img, f"probability-weighted angle {est:+.0f} deg (orange marker)", (self.Wd // 2, int(self.H - 82 * s)),
                    0.45 * s, ORANGE, 1, "center")
        if true in CLASS_ANGLE:
            poly = dg.slab_poly(CLASS_ANGLE[true])
            cv2.polylines(img, [poly], True, GOLD, max(2, int(3 * s)), cv2.LINE_AA)
            if not (ready and classes[int(np.argmax(p))] == true):
                self.side_label(img, "true", CLASS_ANGLE[true], 560, 0.5 * s, GOLD, b2)
        elif true == "none":
            put(img, "true: no slab", (self.Wd // 2, dg.p(800, 1065)[1]), 0.6 * s, GOLD, b2, "center")

        # class probabilities
        y0, y1 = int(self.H - 70 * s), int(self.H - 14 * s)
        n = len(classes)
        pad = int(16 * s)
        w = (self.Wd - 2 * pad - (n - 1) * int(10 * s)) // n
        order = sorted(range(n), key=lambda k: CLASS_ANGLE.get(classes[k], 99))
        for j, k in enumerate(order):
            x0 = pad + j * (w + int(10 * s))
            cv2.rectangle(img, (x0, y0), (x0 + w, y1), (50, 50, 50), -1)
            if ready:
                fill = int(w * p[k])
                cv2.rectangle(img, (x0, y0), (x0 + fill, y1), (200, 190, 180) if k == np.argmax(p) else (115, 115, 115), -1)
            if classes[k] == true:
                cv2.rectangle(img, (x0, y0), (x0 + w, y1), GOLD, max(2, int(3 * s)))
            lab = "no slab" if classes[k] == "none" else (f"{float(classes[k]):+g} deg" if classes[k] != "0" else "0 deg")
            put(img, lab, (x0 + int(8 * s), y0 + int(22 * s)), 0.5 * s, WHITE, 1)
            if ready:
                put(img, f"{100 * p[k]:.0f}%", (x0 + int(8 * s), y1 - int(8 * s)), 0.6 * s, WHITE, b2)
        return img

    def side_label(self, img, text, ang, r, scale, col, th):
        """Text beside a ray, on its outer side (left of a left ray, right of a 0 or right ray)."""
        from side_by_side_video import put
        x, y = self.dg.ray_end(ang, r)
        gap = int(10 * self.s)
        if ang < 0:
            put(img, text, (x - gap, y), scale, col, th, "right")
        else:
            put(img, text, (x + gap, y), scale, col, th)

    # ---- right: model input ---------------------------------------------------
    def spectro(self, i):
        import cv2
        from side_by_side_video import put
        c, s, info = self.c, self.s, self.info
        W, H = self.Ws, self.H
        img = np.full((H, W, 3), (24, 24, 24), np.uint8)
        pad = int(16 * s)
        fmax = info["n_freq"] * info["df_hz"]
        put(img, "Model input: tag-motion spectrograms", (pad, int(30 * s)), 0.62 * s, TEXT, max(1, int(2 * s)))
        y = int(56 * s)
        for ln in ("A spectrogram shows how strongly the tags vibrate at each",
                   "frequency (vertical) over time (horizontal): brighter = more motion."):
            put(img, ln, (pad, y), 0.42 * s, TEXT, 1)
            y += int(18 * s)
        y += int(6 * s)
        for ln in ("Each strip blends one side's tags for display;",
                   "the model reads each tag separately."):
            put(img, ln, (pad, y), 0.38 * s, DIM, 1)
            y += int(16 * s)

        # scrolling: last 8 s, right and left side averages
        hist = int(8 * FPS)
        x0, x1 = pad + int(40 * s), W - pad
        sw = x1 - x0
        top = y + int(26 * s)
        bottom = H - int(78 * s)
        gap = int(40 * s)
        sh = (bottom - top - gap) // 2
        lo = max(0, i - hist + 1)
        bx = x1 - int(sw * info["seg"] / hist)
        for side, (arr, lab) in enumerate(((c["scroll_R"], "right side: tags 2-6 (blended)"),
                                           (c["scroll_L"], "left side: tags 11-15 (blended)"))):
            yy = top + side * (sh + gap)
            seg = arr[lo:i + 1]                                      # (t, F)
            canvas = np.full((info["n_freq"], hist), np.nan, np.float32)
            canvas[:, hist - len(seg):] = seg.T
            img[yy:yy + sh, x0:x1] = cv2.resize(heat(canvas[::-1], -1.5, 1.5), (sw, sh),
                                                interpolation=cv2.INTER_NEAREST)
            put(img, lab, (x0, yy - int(10 * s)), 0.45 * s, TEXT, 1)
            for f in range(0, int(fmax) + 1, 8):
                fy = yy + sh - int(round(sh * f / fmax))
                cv2.line(img, (x0 - int(5 * s), fy), (x0 - 1, fy), DIM, 1)
                put(img, f"{f}", (x0 - int(8 * s), fy + int(4 * s)), 0.35 * s, DIM, 1, "right")
            # the 4 s the model reads now
            yt = yy - int(4 * s)
            cv2.line(img, (bx, yt), (x1 - 1, yt), WHITE, max(1, int(2 * s)))
            for xx in (bx, x1 - 1):
                cv2.line(img, (xx, yt), (xx, yy - 1), WHITE, max(1, int(2 * s)))
        put(img, "Hz", (pad, top + int(12 * s)), 0.35 * s, DIM, 1)
        yb = top + 2 * sh + gap + int(16 * s)
        put(img, "-8 s", (x0, yb), 0.38 * s, DIM, 1)
        put(img, "now", (x1, yb), 0.38 * s, DIM, 1, "right")
        put(img, "bracket = the 4 s the model is reading", (x0 + sw // 2, yb), 0.38 * s, TEXT, 1, "center")

        # colour bar
        yc = H - int(34 * s)
        bar = heat(np.linspace(-1.5, 1.5, 200)[None, :], -1.5, 1.5)
        img[yc:yc + int(10 * s), x0:x1] = cv2.resize(bar, (sw, int(10 * s)))
        put(img, "-1.5", (x0, yc + int(24 * s)), 0.38 * s, DIM, 1)
        put(img, "z = 0 (typical of training)", (x0 + sw // 2, yc + int(24 * s)), 0.38 * s, DIM, 1, "center")
        put(img, "+1.5", (x1, yc + int(24 * s)), 0.38 * s, DIM, 1, "right")
        return img


# --------------------------------------------------------------------------- #
def tag_legend(img, s):
    """Key for the tag outlines, bottom left of the camera view."""
    import cv2
    from side_by_side_video import TAG_OTHER, TAG_USED, put
    lines = [(TAG_USED, "green: tags the model reads"),
             (TAG_OTHER, "orange: tags ignored (dropped frames,"),
             (TAG_OTHER, "   higher noise; tag 20 = reference)")]
    x, lh = int(12 * s), int(20 * s)
    y0 = img.shape[0] - int(14 * s) - lh * len(lines)
    box = img[y0 - int(8 * s):img.shape[0] - int(6 * s), int(4 * s):int(330 * s)]
    box[:] = (box * 0.35).astype(np.uint8)
    for k, (col, text) in enumerate(lines):
        put(img, text, (x, y0 + lh * k + int(12 * s)), 0.48 * s, col, 1)


def find_bags(paths):
    out = []
    for p in map(Path, paths):
        if (p / "metadata.yaml").exists() or p.suffix in (".mcap", ".db3"):
            out.append(p)
        elif p.is_dir():
            out += sorted(m.parent for m in p.rglob("metadata.yaml") if ".bagsync_cache" not in m.parts)
    return out


def make_video(bag, a, progress):
    import cv2
    import pandas as pd
    from side_by_side_video import VideoOut, draw_tags, export_bag, trailing_mean

    bag = Path(bag).resolve()
    name = re.sub(r"_0$", "", bag.stem) if bag.is_file() else bag.name
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}_position.mp4"
    print(f"\n=== {name} ===")
    ck, why = (Path(a.checkpoint), "--checkpoint") if a.checkpoint else pick_checkpoint(name)
    model, info = load_model(ck)
    print(f"Model: {why}")

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / f"{name}_tag_imu_to_flow_class.csv"
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            data, res = export_bag(bag, csv_path, a.start, a.stop, 3.0, False, a.camera, progress,
                                   ref_tag=20, flow=True)
        print(f"Exported {res.n_rows} frames ({res.n_rows / data.fps:.1f} s)")
        chans, miss = load_channels(csv_path, info)

    T = chans.shape[1]
    if T < info["seg"]:
        raise SystemExit(f"{name}: shorter than one 4 s segment")
    P = predict_all(model, chans, info)
    if a.smooth > 0:
        ok = np.isfinite(P).all(1)
        P[ok] = trailing_mean(P[ok], max(1, int(round(a.smooth * FPS))))
    classes = info["classes"]
    shown = np.array([classes[int(np.argmax(p))] if np.isfinite(p).all() else "" for p in P], object)
    bag_t = (np.asarray(res.t, np.int64) - res.t0) / 1e9
    truth, truth_src = find_truth(name, bag_t, a.truth)
    print(truth_src)

    # windows with tags missed in >10% of frames (left out of training)
    L = info["seg"]
    cm = np.vstack([np.zeros((1, miss.shape[1])), np.cumsum(miss, 0)])
    miss_bad = np.zeros(T, bool)
    e = np.arange(L - 1, T)
    miss_bad[e] = ((cm[e + 1] - cm[e + 1 - L]) / L).max(1) > info["max_missed"]

    ready = np.isfinite(P).all(1)
    scored = ready & (truth != "")
    correct = scored & (shown == truth)
    scroll_R, scroll_L = scrolling_spectrum(chans, info)
    n_tags = np.array([len(data.tags_in_frame(int(f))) for f in res.frame_idx])
    ctx = {"P": P, "truth": truth, "truth_src": truth_src, "bag_t": bag_t, "n_tags": n_tags, "smooth": a.smooth,
           "cum_scored": np.cumsum(scored), "cum_correct": np.cumsum(correct), "miss_bad": miss_bad,
           "scroll_R": scroll_R, "scroll_L": scroll_L, "scored": scored}
    H = a.height
    panels = Panels(H, info, ctx)
    model_tags = set(info["tags"])
    row_of = {int(f): r for r, f in enumerate(res.frame_idx)}
    i0, i1 = int(res.frame_idx[0]), int(res.frame_idx[-1])
    rectify = data.has_distortion
    vid, n = None, 0
    video_frame = np.full(T, -1)
    for k, _t, img in data.iter_full_frames(i0, i1):
        r = row_of.get(k)
        if r is None:
            continue
        if rectify:
            maps = data.undistort_maps((img.shape[1], img.shape[0]))
            if maps is not None:
                img = cv2.remap(img, maps[0], maps[1], cv2.INTER_LINEAR)
        if img.ndim == 2 or img.shape[2] == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        draw_tags(img, data.tags_in_frame(k), model_tags, img.shape[0] / 1080.0)
        left = cv2.resize(img, (int(round(img.shape[1] * H / img.shape[0])) // 2 * 2, H), interpolation=cv2.INTER_AREA)
        tag_legend(left, H / 720.0)
        frame = np.hstack([left, panels.diagram(r), panels.spectro(r)])
        if vid is None:
            vid = VideoOut(out, frame.shape[1], H, data.fps)
        vid.write(frame)
        video_frame[r] = n
        n += 1
        if n % 50 == 0:
            progress(n / (i1 - i0 + 1), f"Rendering frame {n}/{i1 - i0 + 1}")
    if vid is None:
        raise SystemExit("No camera frames could be read from the bag.")
    vid.close()
    progress(1.0, f"Rendering frame {n}/{i1 - i0 + 1}")

    df = pd.DataFrame({"bag_time_s": bag_t, "frame_idx": res.frame_idx,
                       "ros_time_s": np.asarray(data.frame_recv, np.int64)[np.asarray(res.frame_idx, int)] / 1e9,
                       "header_time_s": np.asarray(res.t, np.int64) / 1e9, "video_frame": video_frame})
    for k, cl in enumerate(classes):
        df[f"p_{cl}"] = P[:, k]
    df["pred"], df["truth"] = shown, truth
    df["tags_missed_over_10pct"] = miss_bad.astype(int)
    df["scored"], df["correct"] = scored.astype(int), np.where(scored, correct.astype(int), -1)
    pred_csv = out.with_name(out.stem + "_predictions.csv")
    df.to_csv(pred_csv, index=False)
    print(f"Wrote {out}  ({n} frames)\nWrote {pred_csv}")
    if scored.any():
        print(f"Correct in {100 * correct.sum() / scored.sum():.1f}% of {scored.sum()} scored frames "
              f"({100 * miss_bad[scored].mean():.0f}% of them with tags missed >10%)")
        for lab in classes:
            m = scored & (truth == lab)
            if m.any():
                print(f"  true {fmt_cls(lab):8s}: predicted " + ", ".join(
                    f"{fmt_cls(c)} {100 * np.mean(shown[m] == c):.0f}%" for c in classes))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bags", nargs="*", help=f"bag folders, .mcap files, or folders to search (default {DEFAULT_DIR})")
    ap.add_argument("--checkpoint", help="a tests_12_03/04 run (.pt) instead of the automatic choice")
    ap.add_argument("--out-dir", default=str(DEFAULT_DIR), help="where the videos go (%(default)s)")
    ap.add_argument("--start", type=float, help="window start, seconds since the bag's first camera frame")
    ap.add_argument("--stop", type=float, help="window stop, seconds since the bag's first camera frame")
    ap.add_argument("--truth", choices=("-30", "0", "30", "none"), help="true class (default: data_flow CSV, else bag name)")
    ap.add_argument("--smooth", type=float, default=0.0,
                    help="show probabilities averaged over the last this-many seconds (default 0 = raw)")
    ap.add_argument("--height", type=int, default=720, help="video height in pixels (720)")
    ap.add_argument("--camera", help="image topic (default: the first */image_raw)")
    ap.add_argument("--parser-dir", default=str(DEFAULT_PARSER_DIR), help="bagsync folder (%(default)s)")
    a = ap.parse_args()
    a.height = a.height // 2 * 2
    sys.path.insert(0, str(Path(a.parser_dir).resolve()))
    from side_by_side_video import progress

    bags = find_bags(a.bags or [DEFAULT_DIR])
    if not bags:
        raise SystemExit(f"No bags found in {', '.join(a.bags) if a.bags else DEFAULT_DIR}")
    print(f"{len(bags)} bag(s)")
    for b in bags:
        make_video(b, a, progress)


if __name__ == "__main__":
    main()
