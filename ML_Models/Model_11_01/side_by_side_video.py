#!/usr/bin/env python3
"""
side_by_side_video.py - render a ROS 2 bag as a side-by-side video for Model 11_01:

    left  : the camera frame with every detected AprilTag outlined and numbered
    right : the model's action prediction for that frame (LEFT / STRAIGHT / RIGHT) next to the true
            action, whether that frame is CORRECT or WRONG, the running accuracy, a scrolling
            probability trace (true class shaded behind) and a strip of the whole trial

How it works
  1. The bag is exported to tag_to_imu_format with the bagsync parser (parsers_rosbag/bagsync_v13),
     exactly the way Model 11_01's training CSVs were made: autopilot (FCU) timestamps and each tag
     measured against its own zero frame (derived/tf[tag_N_zero->tag_N]).
  2. train_rnn.predict_file runs the model the way it would run live: at every camera frame it sees
     the last seq_len frames and only the newest prediction is kept (same as plot_predictions.py).
  3. The true action comes from, in this order:
       --truth left|right|straight   (optionally --truth-window START STOP, bag seconds)
       --truth measured               per frame from the measured turn rate (derived/turn, 5 s average)
       the training CSV of this bag in data/ or removed/ (its label and its labelled window)
       the bag name: _CL_ / _3CL_ = left, _CR_ / _3CR_ = right, _L_ = straight (whole bag)
     Frames in the first buffer (warm-up) and outside the labelled window are not scored.
  4. Each camera frame is read from the bag, tags are drawn on it, and both panels are written to an
     MP4. The predictions CSV lists two clocks per video frame, so combine_whisker_video.py can line
     up a separate recording (e.g. RViz) by ROS time: ros_time_s, the bag's own clock (what
     `ros2 bag play --clock` publishes), and header_time_s, the camera's stamp (the original
     capture time). They differ when the bag was recorded from a playback, as the _Tagged bags were.

Run it with the bagsync venv (it has rosbags, OpenCV, pandas and torch):

  source ~/bagsync-venv/bin/activate
  python side_by_side_video.py                                   # every bag in bags_out/side_by_side/
  python side_by_side_video.py ../../bags_out/side_by_side/my_bag
  python side_by_side_video.py BAG --truth left --truth-window 3 45 --smooth 0.5
  python side_by_side_video.py BAG --checkpoint models_turn/lstm_32_d3_wd3_id_1_lr3e4_w65.pt

Writes <bag>_side_by_side.mp4 and <bag>_predictions.csv (per-frame ROS time, probabilities, truth, correct)
next to the bag folder, unless --out is given. The bag folder may be read-only.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_PARSER_DIR = REPO / "parsers_rosbag" / "bagsync_v13"
DEFAULT_BAG_DIR = REPO / "bags_out" / "side_by_side"
DEFAULT_CHECKPOINT = HERE / "models_turn" / "lstm_32_d3_wd3_id_1_lr3e4_w130.pt"
LABELLED_DIRS = (HERE / "data", HERE / "removed")
TURN_COL = "derived/turn.turn_rate_avg"

sys.path.insert(0, str(HERE))

# BGR colours, matching plot_predictions.py (matplotlib tab10: straight blue, right orange, left green)
CLASS_COLOURS = {"straight": (180, 119, 31), "right": (14, 127, 255), "left": (44, 160, 44)}
TILE_ORDER = ("left", "straight", "right")
BG, PANEL, GRID, TEXT, DIM = (24, 24, 24), (38, 38, 38), (70, 70, 70), (235, 235, 235), (140, 140, 140)
GOOD, BAD, GOLD, UNSCORED = (60, 180, 60), (60, 60, 220), (0, 200, 255), (75, 75, 75)
TAG_USED, TAG_OTHER = (0, 230, 0), (0, 200, 255)
PRED_COL, TRUE_COL = (255, 170, 60), (40, 150, 255)          # blue, orange (BGR)
DIFF_OK, DIFF_BAD = (80, 210, 80), (70, 70, 240)              # green, red


# --------------------------------------------------------------------------- #
# 1. bag -> tag_to_imu_format CSV (same export as the training data)
# --------------------------------------------------------------------------- #
def export_bag(bag, csv_path, start, stop, gap_factor, fcu_time, camera, progress, ref_tag="zero", flow=False):
    """Load the bag with bagsync and write the tag_to_imu_format CSV (default: tags vs their zero frames,
    as Model 11_01 was trained), or with flow=True the tag_imu_to_flow_class CSV (Model 12_02: ref_tag 20).
    Returns (BagData, SyncResult) so frames can be matched to CSV rows by frame_idx."""
    import sync_export as se
    from fcutime import fcu_text, fcu_time_series

    data = se.load_bag(bag, camera_topic=camera, progress=progress)
    if fcu_time:
        reports = fcu_time_series(data, None, progress)
        sys.stderr.write("\n")
        print("Autopilot timing:\n  " + fcu_text(reports).replace("\n", "\n  "))
    # the derived series the tag_to_imu_format export needs (same steps as sync_export.main)
    tf_ser, _ = se.tf_tree_series(data)
    ref_ser, _ = se.tag_ref_series(data)
    for s in tf_ser + ref_ser:
        data.series[s.name] = s
    hdg = se.heading_series(data)
    if hdg is not None:
        data.series[hdg.name] = hdg
    grav = se.gravity_removed_series(data)
    if grav is None:
        raise SystemExit("No IMU orientation in this bag: tag_to_imu_format needs the gravity-removed IMU.")
    data.series[grav.name] = grav
    turn = se.turn_series(data, grav)
    if turn is not None:
        data.series[turn.name] = turn

    res, notes = se.tag_to_imu_sync(data, start, stop, gap_factor, None,
                                    se.ZERO_REF if ref_tag == "zero" else str(ref_tag))
    if res.n_rows == 0 or res.frame_idx is None:
        raise SystemExit("No camera frames inside that window.")
    if flow:
        se.write_flow_class_csv(data, res, csv_path)
    else:
        se.write_tag_to_imu_csv(data, res, csv_path)
    print(f"Exported {res.n_rows} frames ({res.n_rows / data.fps:.1f} s at {data.fps:.1f} fps)")
    for n in notes:
        print("  " + n)
    return data, res


# --------------------------------------------------------------------------- #
# 2. ground truth
# --------------------------------------------------------------------------- #
def name_label(name):
    """Action and circle size from the bag-name convention: _CL_ left, _CR_ right, _L_ straight;
    a token like 2p5C / 5C / 7p5C is the circle diameter in m."""
    tok = name.split("_")
    has = lambda pat: any(re.fullmatch(pat, t) for t in tok)        # e.g. CL, 3CL (3 circles left)
    action = "left" if has(r"\d*CL") else "right" if has(r"\d*CR") else "straight" if has(r"\d*L") else None
    diam = None
    for t in tok:
        m = re.fullmatch(r"(\d+(?:p\d+)?)C", t)
        if m:
            diam = float(m.group(1).replace("p", "."))
    if action == "straight":
        diam = -1.0
    return action, diam


def norm_name(name):
    """Bag/recording name for matching: lower case, 4-digit year -> 2 digits
    (sub4_L_10_22_2026_Tagged and sub4_L_10_22_26_Tagged are the same recording)."""
    return re.sub(r"_(\d{1,2})_(\d{1,2})_20(\d\d)(?=_|$)", r"_\1_\2_\3", name.lower())


def find_truth(name, a, bag_t, csv_df):
    """Per-row true action and circle size ('' = not labelled), and a line saying where they came from."""
    import pandas as pd
    T = len(bag_t)
    act, diam = np.full(T, "", object), np.full(T, np.nan)
    if a.truth == "measured":
        rate = np.degrees(pd.to_numeric(csv_df.get(TURN_COL), errors="coerce").to_numpy(float))
        th = a.measured_threshold
        act[:] = np.where(rate > th, "left", np.where(rate < -th, "right", "straight"))
        act[~np.isfinite(rate)] = ""
        return act, diam, f"truth: measured turn rate (5 s avg), |rate| > {th:g} deg/s = turning"
    windows, label, d, src = [], None, None, None
    if a.truth:
        label, d = a.truth, (-1.0 if a.truth == "straight" else a.truth_diam)
        windows = [tuple(a.truth_window)] if a.truth_window else [(-np.inf, np.inf)]
        src = f"truth: {label} (--truth)"
    else:
        pat = re.compile(re.escape(norm_name(name)) + r"_(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)s_tag_to_imu_format\.csv$")
        for folder in LABELLED_DIRS:
            for f in sorted(folder.glob("*_tag_to_imu_format.csv")):
                m = pat.match(norm_name(f.name))
                if not m:
                    continue
                lab = pd.read_csv(f, usecols=lambda c: c in ("action", "approx_diam"), nrows=1)
                if "action" in lab and isinstance(lab["action"].iloc[0], str):
                    label = lab["action"].iloc[0].strip().lower()
                    d = float(lab["approx_diam"].iloc[0]) if "approx_diam" in lab else None
                    windows.append((float(m.group(1)), float(m.group(2))))
                    src = f"truth: {label}, from {folder.name}/{f.name.split('_tag_to_imu')[0]}"
        if label is None:
            label, d = name_label(name)
            if label:
                windows = [(-np.inf, np.inf)]
                src = f"truth: {label}, from the bag name (whole bag)"
    if label is None:
        return act, diam, "truth: none (pass --truth left/right/straight or --truth measured)"
    for lo, hi in windows:
        m = (bag_t >= lo - 1e-6) & (bag_t <= hi + 1e-6)
        act[m] = label
        diam[m] = d if d is not None else np.nan
    if all(np.isfinite(w).all() for w in windows):
        src += "  [" + ", ".join(f"{lo:.2f}-{hi:.2f} s" for lo, hi in windows) + "]"
    return act, diam, src


def split_membership(checkpoint, name):
    """Which split of the checkpoint's training run this recording was in (None if unknown/not in any)."""
    sp = Path(os.path.splitext(checkpoint)[0] + "_split.json")
    if not sp.exists():
        return None
    splits = json.loads(sp.read_text()).get("splits", {})
    for k, files in splits.items():
        if any(norm_name(f).startswith(norm_name(name) + "_") for f in files):
            return k
    return None


# --------------------------------------------------------------------------- #
# 3. drawing
# --------------------------------------------------------------------------- #
def put(img, text, org, scale, colour=TEXT, thick=1, align="left"):
    import cv2
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), _ = cv2.getTextSize(text, font, scale, thick)
    x, y = org
    if align == "center":
        x -= w // 2
    elif align == "right":
        x -= w
    cv2.putText(img, text, (int(x), int(y)), font, scale, colour, thick, cv2.LINE_AA)


def draw_tags(img, tags, model_tags, scale):
    """Outline each detected tag; green = a tag the model uses as input, amber = any other tag."""
    import cv2
    th = max(2, int(round(3 * scale)))
    for tag_id, corners in tags:
        col = TAG_USED if tag_id in model_tags else TAG_OTHER
        pts = np.round(corners).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], True, col, th, cv2.LINE_AA)
        cv2.circle(img, tuple(pts[0, 0]), th + 2, (0, 0, 255), -1, cv2.LINE_AA)   # corner 0
        c = corners.mean(0)
        put(img, str(tag_id), (c[0], c[1] + 10 * scale), 1.1 * scale, (0, 0, 0), th + 3, "center")
        put(img, str(tag_id), (c[0], c[1] + 10 * scale), 1.1 * scale, col, th, "center")


def draw_arrow(img, kind, centre, size, colour, thick):
    """A straight-up arrow, or an arrow that goes up and bends right; the left one is its mirror image."""
    import cv2
    m = size + 2 * thick                        # drawn on a small mask, then mirrored for left
    mask = np.zeros((2 * m, 2 * m), np.uint8)
    c, r, tip = m, size // 2, int(size * 0.35)
    if kind == "straight":
        cv2.arrowedLine(mask, (c, c + r), (c, c - r), 255, thick, cv2.LINE_AA, tipLength=tip / size)
    else:
        x0 = c - r // 2                         # stem, then a quarter circle bending right
        cv2.line(mask, (x0, c + r), (x0, c), 255, thick, cv2.LINE_AA)
        cv2.ellipse(mask, (x0 + r, c), (r, r), 0, 180, 270, 255, thick, cv2.LINE_AA)
        cv2.arrowedLine(mask, (x0 + r - 2, c - r), (x0 + r + tip, c - r), 255, thick, cv2.LINE_AA,
                        tipLength=1.0)
        if kind == "left":
            mask = mask[:, ::-1]
    cx, cy = centre
    y0, x0 = cy - m, cx - m
    roi = img[max(y0, 0):y0 + 2 * m, max(x0, 0):x0 + 2 * m]
    a = (mask[max(-y0, 0):max(-y0, 0) + roi.shape[0], max(-x0, 0):max(-x0, 0) + roi.shape[1]]
         .astype(np.float32) / 255.0)[..., None]
    roi[:] = (roi * (1 - a) + np.array(colour, np.float32) * a).astype(np.uint8)


def put_parts(img, parts, org, scale, thick=1):
    """Text in several colours on one line: parts = [(text, colour), ...]."""
    import cv2
    x, y = org
    for text, col in parts:
        put(img, text, (x, y), scale, col, thick)
        x += cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]


def diam_value(name):
    """'2.5 m' -> 2.5; 'straight' or '' -> None."""
    m = re.fullmatch(r"([\d.]+) m", str(name).strip())
    return float(m.group(1)) if m else None


def test_error_std(checkpoint, model, stats):
    """Std of the model's turn-rate error (deg/s) and circle-size error (m, turning frames) over the test
    recordings of its split; cached next to the checkpoint. NaN where it can't be computed."""
    import train_rnn as tr
    base = os.path.splitext(checkpoint)[0]
    cache = Path(base + "_test_error_std.json")
    if cache.exists():
        v = json.loads(cache.read_text())
        return v["turn_rate_deg_s"], v["circle_size_m"]
    sp = Path(base + "_split.json")
    files = [f for f in json.loads(sp.read_text())["splits"].get("test", []) if (HERE / "data" / f).exists()] \
        if sp.exists() else []
    if not files:
        return float("nan"), float("nan")
    print(f"Computing the model's test-split error spread ({len(files)} recordings, once)...")
    turn_col = next((c for c in stats["out_cols"] if "turn_rate" in c), None)
    warm, er, ed = stats["seq_len"] - 1, [], []
    for f in files:
        d = tr.predict_file(model, stats, str(HERE / "data" / f)).iloc[warm:]
        if turn_col:
            er.append(np.degrees(d[turn_col] - d["true:" + turn_col]).dropna().to_numpy())
        if "diam_pred" in d:
            vp = np.array([diam_value(x) for x in d["diam_pred"]], dtype=object)
            vt = np.array([diam_value(x) for x in d["true:diam"]], dtype=object)
            ok = np.array([a is not None and b is not None for a, b in zip(vp, vt)], bool)
            ed.append((vp[ok] - vt[ok]).astype(float))
    turn_sd = float(np.concatenate(er).std()) if er and len(np.concatenate(er)) else float("nan")
    diam_sd = float(np.concatenate(ed).std()) if ed and len(np.concatenate(ed)) else float("nan")
    cache.write_text(json.dumps({"turn_rate_deg_s": turn_sd, "circle_size_m": diam_sd,
                                 "test_recordings": files}, indent=1))
    return turn_sd, diam_sd


def pill(img, text, centre, scale, fg, bg, thick):
    import cv2
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cx, cy = centre
    px, py = int(16 * scale), int(10 * scale)
    cv2.rectangle(img, (cx - w // 2 - px, cy - h // 2 - py), (cx + w // 2 + px, cy + h // 2 + py), bg, -1)
    put(img, text, (cx, cy + h // 2), scale, fg, thick, "center")


class Panel:
    """The prediction panel on the right, height H, width W."""

    def __init__(self, H, W, names, fps, history_s, ctx):
        self.H, self.W, self.names, self.fps = H, W, list(names), fps
        self.hist_n = max(2, int(round(history_s * fps)))
        self.history_s = history_s
        self.c = ctx
        self.s = s = H / 720.0
        self.pad = int(20 * s)
        self.gx0, self.gx1 = self.pad + int(30 * s), W - self.pad
        self.strip = self._strip()

    def _strip(self):
        """Whole-trial strip: green = correct, red = wrong, grey = not scored, per pixel column."""
        c, w = self.c, self.gx1 - self.gx0
        T = len(c["status"])
        img = np.zeros((1, w, 3), np.uint8)
        edges = np.linspace(0, T, w + 1).astype(int)
        for x in range(w):
            st = c["status"][edges[x]:max(edges[x + 1], edges[x] + 1)]
            n_sc = np.sum(st > 0)
            if n_sc == 0:
                img[0, x] = UNSCORED
            else:
                f = np.sum(st == 1) / n_sc
                img[0, x] = np.array(GOOD) * f + np.array(BAD) * (1 - f)
        return img

    def render(self, i):
        import cv2
        H, W, s, c, pad = self.H, self.W, self.s, self.c, self.pad
        img = np.full((H, W, 3), BG, np.uint8)
        b2 = max(1, int(2 * s))
        P = c["P"]
        p = P[i]
        k_pred = int(np.argmax(p))
        pred = self.names[k_pred]
        true = c["truth"][i]
        warming = i < c["warm"]
        scored = c["status"][i] > 0

        put(img, "Model 11_01  action prediction", (pad, int(30 * s)), 0.75 * s, TEXT, b2)
        sub = f"t = {c['bag_t'][i]:6.2f} s    tags seen: {c['n_tags'][i]}"
        if c["smooth"] > 0:
            sub += f"    avg {c['smooth']:g} s"
        put(img, sub, (pad, int(54 * s)), 0.5 * s, DIM, 1)
        put(img, c["truth_src"], (pad, int(75 * s)), 0.42 * s, DIM, 1)

        # three tiles: LEFT | STRAIGHT | RIGHT; the true class gets a gold TRUE badge
        gap = int(12 * s)
        tw = (W - 2 * pad - 2 * gap) // 3
        ty0, ty1 = int(108 * s), int(298 * s)
        for j, kind in enumerate(TILE_ORDER):
            if kind not in self.names:
                continue
            k = self.names.index(kind)
            x0 = pad + j * (tw + gap)
            col = CLASS_COLOURS[kind]
            on = (k == k_pred) and not warming
            fill = tuple(int(PANEL[q] + (col[q] - PANEL[q]) * (0.85 if on else 0.25 * p[k])) for q in range(3))
            cv2.rectangle(img, (x0, ty0), (x0 + tw, ty1), fill, -1)
            if kind == true:
                cv2.rectangle(img, (x0, ty0), (x0 + tw, ty1), GOLD, max(3, int(5 * s)))
                pill(img, "TRUE", (x0 + tw // 2, ty0), 0.45 * s, (0, 0, 0), GOLD, b2)
            elif on:
                cv2.rectangle(img, (x0, ty0), (x0 + tw, ty1), (255, 255, 255), max(2, int(4 * s)))
            else:
                cv2.rectangle(img, (x0, ty0), (x0 + tw, ty1), GRID, 1)
            fg = (255, 255, 255) if on else (DIM if warming else TEXT)
            draw_arrow(img, kind, (x0 + tw // 2, ty0 + int(72 * s)), int(80 * s), fg, max(3, int(8 * s)))
            put(img, kind.upper(), (x0 + tw // 2, ty0 + int(145 * s)), 0.65 * s, fg, b2, "center")
            put(img, f"{100 * p[k]:.0f}%", (x0 + tw // 2, ty0 + int(180 * s)), 0.85 * s, fg, b2, "center")

        # running accuracy (the tiles already show the prediction and the true class)
        n_sc, n_ok = int(c["cum_scored"][i]), int(c["cum_correct"][i])
        if warming:
            acc = "buffer filling...  (not scored)"
        elif n_sc:
            acc = f"Correct so far: {100 * n_ok / n_sc:.1f}%  ({n_ok}/{n_sc} frames)"
        else:
            acc = "Correct so far: -  (no scored frames yet)"
        put(img, acc, (pad, int(338 * s)), 0.58 * s, TEXT if scored or not warming else DIM, b2 if scored else 1)

        # turn rate and circle size: pred blue, true orange, difference green within 1 std of the
        # model's test-split error, red outside
        y = int(378 * s)
        ts = 0.52 * s
        tr_pred, tr_meas = c["turn_pred"][i], c["turn_meas"][i]
        if np.isfinite(tr_pred) or np.isfinite(tr_meas):
            parts = [("Turn rate  ", TEXT)]
            if np.isfinite(tr_pred):
                parts.append((f"pred {tr_pred:+.1f}  ", PRED_COL))
            if np.isfinite(tr_meas):
                parts.append((f"true {tr_meas:+.1f}  ", TRUE_COL))
            if np.isfinite(tr_pred) and np.isfinite(tr_meas):
                d, sd = tr_pred - tr_meas, c["turn_std"]
                parts.append((f"diff {d:+.1f}", DIFF_OK if not np.isfinite(sd) or abs(d) <= sd else DIFF_BAD))
            parts.append(("  deg/s", DIM))
            put_parts(img, parts, (pad, y), ts, max(1, int(1.5 * s)))
            y += int(30 * s)
        if c["diam_pred"] is not None:
            dp, dt = c["diam_pred"][i], c["diam_true"][i]
            short = lambda v: str(v).removesuffix(" m")          # '5 m' -> '5'; unit goes at the end
            parts = [("Circle size  ", TEXT), (f"pred {short(dp)}  ", PRED_COL)]
            if dt:
                parts.append((f"true {short(dt)}  ", TRUE_COL))
                vp, vt = diam_value(dp), diam_value(dt)
                if vp is not None and vt is not None:
                    d, sd = vp - vt, c["diam_std"]
                    parts.append((f"diff {d:+.1f}", DIFF_OK if not np.isfinite(sd) or abs(d) <= sd else DIFF_BAD))
                else:                                           # straight vs a circle: same class or not
                    parts.append(("match" if dp == dt else "mismatch", DIFF_OK if dp == dt else DIFF_BAD))
            if diam_value(dp) is not None or diam_value(dt) is not None:
                parts.append(("  m", DIM))
            put_parts(img, parts, (pad, y), ts, max(1, int(1.5 * s)))
            y += int(30 * s)
        if np.isfinite(c["turn_std"]):
            put(img, f"green = diff within 1 std of the model's test error "
                     f"({c['turn_std']:.1f} deg/s, {c['diam_std']:.1f} m)", (pad, y - int(6 * s)), 0.4 * s, DIM, 1)

        # probability trace over the last history_s seconds, true class shaded behind
        gx0, gx1 = self.gx0, self.gx1
        gy0, gy1 = int(462 * s), int(615 * s)
        cv2.rectangle(img, (gx0, gy0), (gx1, gy1), PANEL, -1)
        lo = max(0, i - self.hist_n + 1)
        xs = gx1 - (i - np.arange(lo, i + 1)) * (gx1 - gx0) / (self.hist_n - 1)
        tseg = c["truth"][lo:i + 1]
        overlay = img.copy()
        start = 0
        for k in range(1, len(tseg) + 1):
            if k == len(tseg) or tseg[k] != tseg[start]:
                if tseg[start]:
                    cv2.rectangle(overlay, (int(xs[start]), gy0), (int(xs[k - 1]) + 1, gy1),
                                  CLASS_COLOURS.get(tseg[start], GRID), -1)
                start = k
        cv2.addWeighted(overlay, 0.22, img, 0.78, 0, img)
        for v in (0.0, 0.5, 1.0):
            yy = int(gy1 - v * (gy1 - gy0))
            cv2.line(img, (gx0, yy), (gx1, yy), GRID, 1)
            put(img, f"{v:g}", (gx0 - int(6 * s), yy + int(5 * s)), 0.4 * s, DIM, 1, "right")
        seg = P[lo:i + 1]
        for k, n in enumerate(self.names):
            pts = np.stack([xs, gy1 - seg[:, k] * (gy1 - gy0)], 1).round().astype(np.int32)
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, CLASS_COLOURS.get(n, TEXT), b2, cv2.LINE_AA)
        put(img, f"-{self.history_s:g} s", (gx0, gy1 + int(18 * s)), 0.42 * s, DIM, 1)
        put(img, "now", (gx1, gy1 + int(18 * s)), 0.42 * s, DIM, 1, "right")
        lx = gx0 + int(70 * s)
        for n in ("left", "straight", "right"):
            if n in self.names:
                cv2.line(img, (lx, gy1 + int(13 * s)), (lx + int(16 * s), gy1 + int(13 * s)),
                         CLASS_COLOURS[n], max(2, int(3 * s)))
                put(img, n, (lx + int(20 * s), gy1 + int(18 * s)), 0.42 * s, TEXT, 1)
                lx += int(78 * s)
        put(img, "shade = true", (gx1 - int(40 * s), gy1 + int(18 * s)), 0.42 * s, DIM, 1, "right")

        # whole-trial strip, revealed up to now
        sy0, sy1 = int(652 * s), int(674 * s)
        w = gx1 - gx0
        strip = np.repeat(self.strip, sy1 - sy0, 0).copy()
        T = len(c["status"])
        cur = int(round((i + 1) / T * w))
        strip[:, cur:] = (strip[:, cur:] * 0.15 + np.array(BG) * 0.85).astype(np.uint8)
        img[sy0:sy1, gx0:gx1] = strip
        cv2.line(img, (gx0 + min(cur, w - 1), sy0 - int(4 * s)), (gx0 + min(cur, w - 1), sy1 + int(4 * s)),
                 (255, 255, 255), b2)
        put(img, "whole trial:", (gx0, sy1 + int(22 * s)), 0.42 * s, DIM, 1)
        lx = gx0 + int(95 * s)
        for lab, colr in (("correct", GOOD), ("wrong", BAD), ("not scored", UNSCORED)):
            cv2.rectangle(img, (lx, sy1 + int(12 * s)), (lx + int(12 * s), sy1 + int(24 * s)), colr, -1)
            put(img, lab, (lx + int(17 * s), sy1 + int(22 * s)), 0.42 * s, TEXT, 1)
            lx += int(95 * s)
        return img


# --------------------------------------------------------------------------- #
# 4. video output
# --------------------------------------------------------------------------- #
class VideoOut:
    """H.264 through ffmpeg when it is installed (plays everywhere), else OpenCV's mp4v."""

    def __init__(self, path, w, h, fps):
        import cv2
        self.proc = self.vw = None
        if shutil.which("ffmpeg"):
            self.proc = subprocess.Popen(
                ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-", "-c:v", "libx264", "-preset", "medium",
                 "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                stdin=subprocess.PIPE)
        else:
            self.vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    def write(self, img):
        if self.proc:
            self.proc.stdin.write(img.tobytes())
        else:
            self.vw.write(img)

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise SystemExit("ffmpeg failed while writing the video")
        else:
            self.vw.release()


# --------------------------------------------------------------------------- #
def trailing_mean(x, n):
    """Average of the last n rows at each row (past only, as it could run live)."""
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), axis=0)
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(idx - n, 0)
    return (c[idx] - c[lo]) / (idx - lo)[:, None]


def find_bags(folder):
    """Bag folders (holding metadata.yaml) directly inside folder, or loose .mcap/.db3 files."""
    folder = Path(folder)
    bags = sorted(p for p in folder.iterdir() if p.is_dir() and (p / "metadata.yaml").exists())
    bags += sorted(p for p in folder.iterdir() if p.suffix in (".mcap", ".db3")
                   and not (p.parent / "metadata.yaml").exists())
    return bags


def progress(frac, text):
    sys.stderr.write(f"\r{text} ({frac * 100:5.1f}%)   ")
    sys.stderr.flush()
    if frac >= 1.0:
        sys.stderr.write("\n")


def make_video(bag, a, model, stats):
    import cv2
    import pandas as pd
    import train_rnn as tr

    bag = Path(bag).resolve()
    name = bag.stem if bag.is_file() else bag.name
    name = re.sub(r"_0$", "", name) if bag.is_file() else name      # <bag>_0.mcap -> <bag>
    out = Path(a.out) if a.out else bag.parent / f"{name}_side_by_side.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {name} ===")

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / f"{name}_tag_to_imu_format.csv"
        data, res = export_bag(bag, csv_path, a.start, a.stop, a.gap_factor, not a.no_fcu_time, a.camera,
                               progress)
        csv_df = pd.read_csv(csv_path)
        missing = sorted({tr.tag_of(c) for c in stats["in_cols"]
                          if c not in csv_df.columns and c.startswith("derived/tf[")})
        if missing:
            print(f"  note: {len(missing)} tag(s) the model uses are not in this bag "
                  f"(treated as never seen): {', '.join(missing)}")
        df = tr.predict_file(model, stats, str(csv_path))

    heads = {h["name"]: h for h in stats["heads"]}
    if "action" not in heads:
        raise SystemExit("This checkpoint has no action head: pick one trained with --target action.")
    names = heads["action"]["names"]
    P = df[[f"p_action_{n.replace(' ', '')}" for n in names]].to_numpy(float)
    if a.smooth > 0:
        P = trailing_mean(P, max(1, int(round(a.smooth * data.fps))))
    shown = np.array([names[k] for k in P.argmax(1)], object)
    T = len(df)
    warm = stats["seq_len"] - 1                 # rows before the first full buffer
    bag_t = (np.asarray(res.t, np.int64) - res.t0) / 1e9    # same clock as --start / the viewer

    # truth and scoring
    truth, truth_diam, truth_src = find_truth(name, a, bag_t, csv_df)
    split = split_membership(a.checkpoint, name)
    scored = (truth != "") & (np.arange(T) >= warm)
    correct = scored & (shown == truth)
    status = np.where(scored, np.where(correct, 1, 2), 0)
    print(truth_src)
    if split:
        print(f"This recording was in the checkpoint's {split} split"
              + (" - the model was trained on it, so its accuracy here is optimistic." if split == "train" else "."))

    diam_pred = diam_true = None
    if "diam" in heads:
        diam_pred = df["diam_pred"].to_numpy(object)
        diam_true = np.array(["" if not np.isfinite(v) else tr.diam_name(tr.diam_key(v)) for v in truth_diam],
                             object)
    turn_col = next((c for c in stats["out_cols"] if "turn_rate" in c), None)
    turn_pred = np.degrees(df[turn_col].to_numpy(float)) if turn_col else np.full(T, np.nan)
    turn_meas = np.degrees(pd.to_numeric(csv_df.get(TURN_COL), errors="coerce").to_numpy(float)) \
        if TURN_COL in csv_df else np.full(T, np.nan)

    ros_t = np.asarray(data.frame_recv, np.int64)[np.asarray(res.frame_idx, int)] / 1e9
    df.insert(0, "bag_time_s", bag_t)
    df.insert(1, "frame_idx", res.frame_idx)
    df.insert(2, "ros_time_s", ros_t)                         # bag clock (recorder receive time)
    df.insert(3, "header_time_s", np.asarray(res.t, np.int64) / 1e9)   # camera stamp
    for k, n in enumerate(names):
        df[f"shown_p_{n}"] = P[:, k]
    df["shown_action"] = shown
    df["truth_action"] = truth
    df["scored"] = scored.astype(int)
    df["correct"] = np.where(scored, correct.astype(int), -1)
    pred_csv = out.with_name(out.stem.replace("_side_by_side", "") + "_predictions.csv")

    row_of = {int(f): r for r, f in enumerate(res.frame_idx)}
    n_tags = np.zeros(T, int)
    for f, r in row_of.items():
        n_tags[r] = len(data.tags_in_frame(f))
    turn_std, diam_std = test_error_std(a.checkpoint, model, stats)
    ctx = {"P": P, "truth": truth, "status": status, "warm": warm, "bag_t": bag_t, "n_tags": n_tags,
           "turn_std": turn_std, "diam_std": diam_std,
           "smooth": a.smooth, "truth_src": truth_src, "split": split,
           "cum_scored": np.cumsum(scored), "cum_correct": np.cumsum(correct),
           "turn_pred": turn_pred, "turn_meas": turn_meas, "diam_pred": diam_pred, "diam_true": diam_true}

    H = a.height

    model_tags = {int(tr.tag_number(c)) for c in stats["in_cols"]
                  if c.startswith("derived/tf[") and tr.tag_number(c) is not None}
    i0, i1 = int(res.frame_idx[0]), int(res.frame_idx[-1])
    rectify = data.has_distortion if a.rectify == "auto" else a.rectify == "on"
    print(f"Rendering frames {i0}..{i1} -> {out}  (rectified image: {'yes' if rectify else 'no'}, "
          f"buffer {stats['seq_len']} frames)")

    panel = Panel(H, (int(H * 0.8) // 2) * 2, names, data.fps, a.history, ctx)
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
        if img.ndim == 2 or img.shape[2] == 1:  # mono camera: colour it so the tag outlines show
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        draw_tags(img, data.tags_in_frame(k), model_tags, img.shape[0] / 1080.0)
        left = cv2.resize(img, (int(round(img.shape[1] * H / img.shape[0])) // 2 * 2, H),
                          interpolation=cv2.INTER_AREA)
        frame = np.hstack([left, panel.render(r)])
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
    df.insert(4, "video_frame", video_frame)          # frame number in the MP4 (-1 = no image in the bag)
    df.to_csv(pred_csv, index=False)
    print(f"Wrote {out}  ({n} frames)\nWrote {pred_csv}")
    if scored.any():
        print(f"Action correct in {100 * correct.sum() / scored.sum():.1f}% of {scored.sum()} scored frames")
        for lab in names:
            m = scored & (truth == lab)
            if m.any():
                share = ", ".join(f"{c} {100 * np.mean(shown[m] == c):.0f}%" for c in names)
                print(f"  true {lab:8s} ({m.sum()} frames): predicted {share}")
    else:
        print("No scored frames (no ground truth): pass --truth to score this bag.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bags", nargs="*", help=f"bag folders or .mcap files (default: every bag in {DEFAULT_BAG_DIR})")
    ap.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT),
                    help="Model 11_01 checkpoint with an action head (default: %(default)s)")
    ap.add_argument("--start", type=float, help="window start, seconds since the bag's first camera frame")
    ap.add_argument("--stop", type=float, help="window stop, seconds since the bag's first camera frame")
    ap.add_argument("--out", help="output MP4 (only with a single bag; default <bag>_side_by_side.mp4)")
    ap.add_argument("--truth", choices=("left", "right", "straight", "measured"),
                    help="true action for the bag (default: its training CSV, else the bag name); "
                         "'measured' = per frame from the measured turn rate")
    ap.add_argument("--truth-window", nargs=2, type=float, metavar=("START", "STOP"),
                    help="with --truth: only frames in this window (bag seconds) are labelled and scored")
    ap.add_argument("--truth-diam", type=float, metavar="M", help="with --truth left/right: circle diameter, m")
    ap.add_argument("--measured-threshold", type=float, default=5.0,
                    help="--truth measured: |turn rate| above this (deg/s) counts as turning (5)")
    ap.add_argument("--smooth", type=float, default=0.0,
                    help="show class probabilities averaged over the last this-many seconds (default 0 = raw)")
    ap.add_argument("--history", type=float, default=5.0, help="seconds shown in the probability trace (5)")
    ap.add_argument("--height", type=int, default=720, help="output video height in pixels (720)")
    ap.add_argument("--rectify", choices=("auto", "on", "off"), default="auto",
                    help="undistort the frame with camera_info so tag outlines line up (auto: if the camera "
                         "has distortion, like bag_viewer)")
    ap.add_argument("--gap-factor", type=float, default=10.0,
                    help="bagsync gap factor for the export (10, the recommended training export)")
    ap.add_argument("--no-fcu-time", action="store_true",
                    help="don't restamp sensors with autopilot time (the training data used it)")
    ap.add_argument("--camera", help="image topic (default: the first */image_raw)")
    ap.add_argument("--parser-dir", default=str(DEFAULT_PARSER_DIR), help="bagsync folder (%(default)s)")
    a = ap.parse_args()
    a.height = a.height // 2 * 2
    if (a.truth_window or a.truth_diam is not None) and a.truth in (None, "measured"):
        ap.error("--truth-window / --truth-diam go with --truth left/right/straight")

    sys.path.insert(0, str(Path(a.parser_dir).resolve()))
    import train_rnn as tr

    bags = a.bags
    if not bags:
        if not DEFAULT_BAG_DIR.is_dir():
            raise SystemExit(f"{DEFAULT_BAG_DIR} does not exist: create it and put a bag in it, or pass a bag")
        bags = find_bags(DEFAULT_BAG_DIR)
        if not bags:
            raise SystemExit(f"No bags in {DEFAULT_BAG_DIR}")
    if a.out and len(bags) > 1:
        raise SystemExit("--out works with one bag only")

    model, stats = tr.load_model(a.checkpoint)
    print(f"Model: {os.path.relpath(a.checkpoint)}  (buffer {stats['seq_len']} frames, "
          f"heads: {', '.join(h['name'] for h in stats['heads'])})")
    for b in bags:
        make_video(b, a, model, stats)


if __name__ == "__main__":
    main()
