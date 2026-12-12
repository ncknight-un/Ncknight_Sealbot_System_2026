#!/usr/bin/env python3
"""
combine_whisker_video.py - put a separately recorded whisker video (e.g. a screen recording of RViz
with the ROS time showing) next to a side_by_side_video.py output, lined up by ROS time.

Every frame of the side-by-side video has two times, listed per video frame in <bag>_predictions.csv:
  ros_time_s     the bag's own clock: what RViz shows as "ROS Time" when that bag is played with
                 `ros2 bag play BAG --clock` and use_sim_time:=true
  header_time_s  the camera's stamp: the original capture time (also what you see playing the raw,
                 untagged bag with --clock, or live)
The _Tagged bags were recorded from a 0.25x playback, so their bag clock runs 4x slower than the
camera stamps and is days apart from them. The script picks the clock your --sync ROS time falls in
(--clock to force one), so read the time off whichever playback you recorded.

The whisker video has no ROS time of its own. Two ways to give it one:
  --sync auto       (default) read RViz's "ROS Time" box off the recording with tesseract: the box is
                    found by its label, read twice a second, and a line is fitted to the stretch where
                    the time is ticking. Frozen times (before playback starts, after it ends) and a
                    restarted playback are left out, and the playback rate (e.g. --rate 4) comes out
                    of the fit. --ocr-box X Y W H if the box isn't found.
  --sync VIDEO_S ROS_S
                    read it yourself: pause the recording at a moment where the time is ticking and
                    pass the video time (s) and the ROS time shown. One pair assumes 1x playback; give a
                    second pair far from the first for any other rate.
If the result looks a frame or two off, nudge it with --nudge.

For each side-by-side frame the whisker frame closest before that ROS time is shown. Outside the
whisker recording the panel says so. A caption under the whisker panel shows the ROS time the
script matched, to compare against the ROS time visible in the recording.

One pair of videos:
  python combine_whisker_video.py SIDE_BY_SIDE.mp4 WHISKER.mp4
  python combine_whisker_video.py SIDE_BY_SIDE.mp4 WHISKER.mp4 --sync 3.20 1761751234.56
  python combine_whisker_video.py SIDE.mp4 WHISKER.mp4 --sync 3.20 1761751234.56 --sync 61.0 1761751292.31

Many pairs, listed in a CSV (paths relative to the CSV; blank lines and # lines ignored):
  python combine_whisker_video.py --list pairs.csv

  side_by_side,whisker,video_s,ros_s,video2_s,ros2_s,out
  sub1_CL_5C_10_29_26_Tagged_side_by_side.mp4,whiskers_CL_5C.mp4,3.20,1761751234.56,,,
  sub1_CR_5C_10_29_26_Tagged_side_by_side.mp4,whiskers_CR_5C.mp4,1.05,1761752010.40,60.2,1761752069.55,

(video_s = auto reads the time off the recording, as --sync auto; video2_s/ros2_s, the optional
second sync pair, and out may be left blank. An optional crop column
takes "auto", "none" or "X Y W H" for that row.)
Writes <bag>_with_whiskers.mp4 next to the side-by-side video unless out / --out is given.

Cropping: by default only the RViz 3D view is kept. The script finds the dark-background region on
the left of the recording (from the median of frames sampled across it, so moving whiskers and grid
lines don't matter), prints the crop and saves <output>_crop.png with the box drawn, to check.
--crop X Y W H sets it by hand (pixels in the recording), --crop none keeps the whole recording.
"""
import argparse
import csv
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def sync_map(points, nudge=0.0):
    """ROS time -> whisker-video time. One (video_s, ros_s) pair: real time (rate 1). Two or more:
    least-squares line, which also absorbs a playback rate other than 1x."""
    pts = np.array(points, float)
    if len(pts) == 1:
        rate, off = 1.0, pts[0, 0] - pts[0, 1]
    else:
        rate, off = np.polyfit(pts[:, 1], pts[:, 0], 1)
    return lambda ros: rate * np.asarray(ros, float) + off + nudge, rate


# --------------------------------------------------------------------------- #
# reading RViz's ROS Time box off the recording
# --------------------------------------------------------------------------- #
def _tesseract(img, args):
    import cv2
    ok, png = cv2.imencode(".png", img)
    r = subprocess.run(["tesseract", "stdin", "stdout", *args], input=png.tobytes(), capture_output=True)
    return r.stdout.decode(errors="ignore")


def find_ros_time_box(frames):
    """(x, y, w, h) of the number after the 'ROS Time:' label in RViz's Time panel, or None."""
    import cv2
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        words = []
        for ln in _tesseract(g, ["--psm", "11", "tsv"]).splitlines()[1:]:
            c = ln.split("\t")
            if len(c) == 12 and c[11].strip():
                words.append((c[11].strip(), *(int(v) for v in c[6:10])))
        for i in range(len(words) - 1):
            t0, t1 = words[i][0].lower(), words[i + 1][0].lower()
            if t0 == "ros" and t1.startswith("time"):
                _, lx, ly, lw, lh = words[i + 1]
                right = [w for w in words[i + 2:i + 4] if abs(w[2] - ly) < lh and w[1] > lx + lw
                         and sum(ch.isdigit() for ch in w[0]) >= 6]
                pad = max(4, lh // 2)
                if right:
                    _, x, y, w, h = right[0]
                    return x - pad, y - pad, w + 3 * pad, h + 2 * pad
                return lx + lw + pad, ly - pad, 12 * lh, lh + 2 * pad   # field blank in this frame
    return None


def read_number(img):
    """The ROS time in a crop of the Time field (None if unreadable)."""
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    m = re.search(r"\d{9,10}\.\d+", _tesseract(g, ["--psm", "7", "-c", "tessedit_char_whitelist=0123456789."]))
    return float(m.group(0)) if m else None


def ticking_fit(pts):
    """From (video_s, ros_s) readings keep the longest run where the time ticks forward steadily (drops
    frozen times and restarts), then the readings on one line. Returns (inliers, ros_per_video_s)."""
    pts = sorted(p for p in pts if p[1] is not None)
    if not pts:
        return None, None
    runs, cur = [], pts[:1]
    for a, b in zip(pts, pts[1:]):
        dv, dr = b[0] - a[0], b[1] - a[1]
        if dv > 0 and dr > 0 and 0.05 < dr / dv < 50:
            cur.append(b)
        else:
            runs.append(cur)
            cur = [b]
    runs.append(cur)
    run = np.array(max(runs, key=len), float)
    if len(run) < 4 or run[-1, 0] - run[0, 0] < 1.5:
        return None, None
    keep = np.ones(len(run), bool)
    for _ in range(3):
        a, b = np.polyfit(run[keep, 0], run[keep, 1], 1)
        res = np.abs(run[:, 1] - (a * run[:, 0] + b))
        tol = max(0.15 * a, 4 * np.median(res[keep]))
        keep = res < tol
    return [tuple(p) for p in run[keep]], a


def auto_sync(path, ocr_box=None, hz=2.0):
    """Sync points (video_s, ros_s) read off RViz's ROS Time box in the recording."""
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    if not shutil.which("tesseract"):
        raise SystemExit("--sync auto needs tesseract (sudo apt install tesseract-ocr), or give --sync VIDEO_S ROS_S")
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / hz)))
    frames, k = [], 0
    while cap.grab():
        if k % step == 0:
            ok, f = cap.retrieve()
            if ok:
                frames.append((k / fps, f))
        k += 1
    cap.release()
    box = tuple(ocr_box) if ocr_box else find_ros_time_box([f for _, f in frames[::max(1, len(frames) // 6)]])
    if box is None:
        raise SystemExit("  Couldn't find RViz's 'ROS Time:' box in the recording: give --ocr-box X Y W H "
                         "(the number's box, in pixels) or --sync VIDEO_S ROS_S")
    x, y, w, h = (int(v) for v in box)
    x, y = max(x, 0), max(y, 0)
    with ThreadPoolExecutor(8) as ex:
        vals = list(ex.map(lambda tf: read_number(tf[1][y:y + h, x:x + w]), frames))
    pts = [(t, v) for (t, _), v in zip(frames, vals)]
    inl, rate = ticking_fit(pts)
    n_read = sum(v is not None for _, v in pts)
    print(f"  sync (auto): ROS Time box {x} {y} {w} {h}; read {n_read}/{len(pts)} samples")
    if inl is None:
        raise SystemExit("  The ROS time isn't ticking long enough in this recording to sync it (is the bag "
                         "playing?). Give --sync VIDEO_S ROS_S instead.")
    print(f"  sync (auto): ticking from video {inl[0][0]:.1f} s (ROS {inl[0][1]:.2f}) to {inl[-1][0]:.1f} s "
          f"(ROS {inl[-1][1]:.2f}), {len(inl)} readings; ROS time runs {rate:.2f}x the video")
    return inl


class WhiskerReader:
    """Reads the whisker video forward and returns the frame shown at a given video time."""

    def __init__(self, path):
        import cv2
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise SystemExit(f"Can't open {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.n / self.fps if self.n > 0 else float("inf")
        self.k = -1                                     # index of self.cur
        self.cur, self.nxt = None, self._read()

    def _read(self):
        ok, f = self.cap.read()
        return f if ok else None

    def at(self, t):
        """Frame on screen at video time t (s), or None before the start / after the end."""
        if t < 0 or t > self.duration:
            return None
        target = int(np.floor(t * self.fps + 1e-6))
        while self.k < target and self.nxt is not None:
            self.cur, self.nxt = self.nxt, self._read()
            self.k += 1
        return self.cur if self.k == target or (self.nxt is None and self.cur is not None) else None


def detect_dark_region(path, samples=15, dark=80):
    """(x, y, w, h) of the largest dark, grey (unsaturated) region in the left part of a recording:
    RViz's 3D view background. Uses the per-pixel median of frames sampled across the video."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for k in np.linspace(0, max(n - 1, 0), samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    if not frames:
        raise SystemExit(f"Can't read frames from {path}")
    med = np.median(np.stack(frames), axis=0).astype(np.uint8)
    H, W = med.shape[:2]
    grey = med.mean(2)
    sat = med.max(2).astype(int) - med.min(2)
    raw = ((grey < dark) & (sat < 30)).astype(np.uint8)
    mask = raw.copy()
    k = max(3, int(0.02 * min(H, W)) | 1)        # bridge grid lines, whiskers and the robot drawn on it
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    best, best_score = None, 0
    for i in range(1, n_lab):
        x, y, w, h, area = stats[i]
        if w < 0.1 * W or h < 0.1 * H:
            continue
        score = area * (1.0 if x + w / 2 < 0.6 * W else 0.3)        # prefer the left side
        if score > best_score:
            best, best_score = (int(x), int(y), int(w), int(h)), score
    if best is None:
        return None, med
    x, y, w, h = best
    # tighten: the smoothing can spread past the panel; drop edge rows/columns that aren't mostly dark
    sub = raw[y:y + h, x:x + w]
    cols, rows = np.nonzero(sub.mean(0) > 0.5)[0], np.nonzero(sub.mean(1) > 0.5)[0]
    if len(cols) and len(rows):
        x, w = x + int(cols[0]), int(cols[-1] - cols[0] + 1)
        y, h = y + int(rows[0]), int(rows[-1] - rows[0] + 1)
    inset = 2                                   # stay inside the panel border
    return (x + inset, y + inset, (w - 2 * inset) // 2 * 2, (h - 2 * inset) // 2 * 2), med


def resolve_crop(crop, whisker_mp4, out):
    """crop: 'auto', 'none' or (x, y, w, h). Returns (x, y, w, h) or None."""
    import cv2
    if crop in (None, "none"):
        return None
    if crop == "auto":
        box, med = detect_dark_region(whisker_mp4)
        if box is None:
            print("  crop: no dark region found - keeping the whole recording (use --crop X Y W H)")
            return None
        prev = med.copy()
        x, y, w, h = box
        cv2.rectangle(prev, (x, y), (x + w, y + h), (0, 0, 255), max(2, prev.shape[0] // 300))
        png = Path(out).with_name(Path(out).stem + "_crop.png")
        cv2.imwrite(str(png), prev)
        print(f"  crop (auto): --crop {x} {y} {w} {h}   preview: {png}")
        return box
    x, y, w, h = (int(v) for v in crop)
    print(f"  crop: {x} {y} {w} {h}")
    return x, y, w, h


def read_side_times(side_mp4, clock, sync_ros):
    """ROS time of each frame of a side-by-side video, from its predictions CSV, on the clock the sync
    times belong to ('auto': whichever of the bag clock / camera stamps they fall closest to)."""
    import pandas as pd
    side_mp4 = Path(side_mp4)
    csv_path = side_mp4.with_name(side_mp4.stem.replace("_side_by_side", "") + "_predictions.csv")
    if not csv_path.exists():
        raise SystemExit(f"{csv_path} not found: it is written by side_by_side_video.py next to the video")
    df = pd.read_csv(csv_path)
    if "ros_time_s" not in df or "video_frame" not in df:
        raise SystemExit(f"{csv_path.name} has no ros_time_s / video_frame columns: re-render the side-by-side "
                         "with the current side_by_side_video.py")
    df = df[df["video_frame"] >= 0].sort_values("video_frame")
    cols = {"bag": "ros_time_s", "header": "header_time_s"}
    if clock == "auto":
        def dist(col):
            t = df[col].to_numpy(float)
            return max(max(t[0] - r, r - t[-1], 0.0) for r in sync_ros)
        clock = min((c for c in cols if cols[c] in df), key=lambda c: dist(cols[c]))
        if dist(cols[clock]) > 3600:
            print(f"  warning: the --sync ROS time is over an hour from both clocks of this bag")
    return df[cols[clock]].to_numpy(float), clock, csv_path


def combine(side_mp4, whisker_mp4, points, out=None, nudge=0.0, position="right", clock="auto",
            crop="auto"):
    import cv2
    from side_by_side_video import VideoOut, put, progress

    side_mp4, whisker_mp4 = Path(side_mp4), Path(whisker_mp4)
    out = Path(out) if out else side_mp4.with_name(side_mp4.stem.replace("_side_by_side", "")
                                                   + "_with_whiskers.mp4")
    ros, clock, csv_path = read_side_times(side_mp4, clock, [r for _, r in points])
    to_video, rate = sync_map(points, nudge)
    cap = cv2.VideoCapture(str(side_mp4))
    fps = cap.get(cv2.CAP_PROP_FPS)
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    W_side = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    n_side = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wr = WhiskerReader(whisker_mp4)
    box = resolve_crop(crop, whisker_mp4, out)
    tv = to_video(ros)
    overlap = (tv >= 0) & (tv <= wr.duration)
    print(f"  side-by-side: {len(ros)} frames, ROS {ros[0]:.2f} -> {ros[-1]:.2f} "
          f"({'bag clock' if clock == 'bag' else 'camera stamps'})")
    print(f"  whisker video: {wr.duration:.1f} s at {wr.fps:.1f} fps; sync rate {rate:.5f}"
          + (f", nudge {nudge:+.3f} s" if nudge else ""))
    print(f"  overlap: {100 * overlap.mean():.0f}% of the side-by-side "
          + (f"(whisker video {tv[overlap][0]:.2f} -> {tv[overlap][-1]:.2f} s)" if overlap.any() else ""))
    ov_s = overlap.sum() / fps if fps else 0.0
    if ov_s < 1.0:
        hint = ""
        r0 = [r for _, r in points][0]
        if abs(r0 - ros[-1]) < 2 or abs(r0 - ros[0]) < 2:
            hint = (" The sync ROS time is right at the end/start of the bag: RViz shows the last time it "
                    "received while playback is stopped, so read it where it is ticking (or use --sync auto).")
        raise SystemExit(f"  Only {ov_s:.2f} s of the two videos overlap in ROS time - not writing a video.{hint}")
    if overlap.mean() < 0.5:
        print(f"  warning: the whisker recording covers only {100 * overlap.mean():.0f}% of the side-by-side")
    if len(ros) != n_side and n_side > 0:
        print(f"  note: {csv_path.name} lists {len(ros)} frames, the video has {n_side}")

    # whisker panel: the recording scaled to the side-by-side height, with a caption strip
    ww = None
    vid = None
    s = H / 720.0
    for i in range(len(ros)):
        ok, side = cap.read()
        if not ok:
            break
        f = wr.at(tv[i])
        if f is not None and box is not None:
            x, y, w, h = box
            f = f[y:y + h, x:x + w]
        if ww is None:
            probe = f if f is not None else np.zeros((box[3], box[2]) if box else (9, 16), np.uint8)
            ww = int(round(probe.shape[1] * H / probe.shape[0])) // 2 * 2
        if f is None:
            panel = np.full((H, ww, 3), 20, np.uint8)
            put(panel, "no whisker video at this time", (ww // 2, H // 2), 0.8 * s, (170, 170, 170), 2, "center")
        else:
            panel = cv2.resize(f, (ww, H), interpolation=cv2.INTER_AREA)
        cap_h = int(26 * s)
        panel[H - cap_h:] = (panel[H - cap_h:] * 0.35).astype(np.uint8)
        put(panel, f"whisker video {tv[i]:7.2f} s   matched ROS {ros[i]:.2f}", (int(10 * s), H - int(8 * s)),
            0.5 * s, (235, 235, 235), 1)
        if position == "middle":
            pw = (int(H * 0.8) // 2) * 2                # prediction panel width in side_by_side_video.py
            frame = np.hstack([side[:, :W_side - pw], panel, side[:, W_side - pw:]])
        else:
            frame = np.hstack([side, panel])
        if vid is None:
            vid = VideoOut(out, frame.shape[1], H, fps)
        vid.write(frame)
        if i % 100 == 0:
            progress(i / len(ros), f"Combining frame {i}/{len(ros)}")
    vid.close()
    progress(1.0, f"Combining frame {len(ros)}/{len(ros)}")
    print(f"  Wrote {out}")


def read_list(path):
    path = Path(path)
    lines = [ln for ln in path.read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    jobs = []
    for row in csv.DictReader(lines):
        row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
        if row.get("video_s", "auto").lower() in ("auto", ""):
            pts = "auto"
        else:
            pts = [(float(row["video_s"]), float(row["ros_s"]))]
            if row.get("video2_s") and row.get("ros2_s"):
                pts.append((float(row["video2_s"]), float(row["ros2_s"])))
        rel = lambda p: p if Path(p).is_absolute() else str(path.parent / p)
        c = row.get("crop", "")
        crop = None if not c else c.lower() if c.lower() in ("auto", "none") else c.split()
        jobs.append((rel(row["side_by_side"]), rel(row["whisker"]), pts,
                     rel(row["out"]) if row.get("out") else None, crop))
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("side_by_side", nargs="?", help="a side_by_side_video.py output (.mp4)")
    ap.add_argument("whisker", nargs="?", help="the whisker recording (.mp4, .mkv, ...)")
    ap.add_argument("--sync", nargs="+", action="append", metavar="auto | VIDEO_S ROS_S",
                    help="auto (default): read RViz's ROS Time box off the recording; or a moment in the "
                         "whisker video (s from its start) and the ROS time shown then, given twice (far "
                         "apart) for a playback rate other than 1x")
    ap.add_argument("--ocr-box", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                    help="--sync auto: where the ROS Time number is in the recording, if it isn't found")
    ap.add_argument("--list", help="CSV of pairs to combine (see above) instead of one pair")
    ap.add_argument("--out", help="output video (one pair only)")
    ap.add_argument("--nudge", type=float, default=0.0,
                    help="shift the whisker video by this many seconds (+ = show later whisker frames)")
    ap.add_argument("--clock", choices=("auto", "bag", "header"), default="auto",
                    help="which ROS time the whisker recording shows: the bag clock, the camera stamps, or "
                         "auto (whichever the --sync time falls in)")
    ap.add_argument("--crop", nargs="+", default=["auto"], metavar="X Y W H",
                    help="part of the whisker recording to keep: auto (the dark RViz view on the left, "
                         "default), none, or X Y W H in pixels")
    ap.add_argument("--position", choices=("right", "middle"), default="right",
                    help="whisker panel on the far right, or between the camera and the prediction panel")
    a = ap.parse_args()

    if a.list:
        if a.side_by_side or a.sync or a.out:
            ap.error("--list replaces the video names, --sync and --out")
        jobs = read_list(a.list)
    else:
        if not (a.side_by_side and a.whisker):
            ap.error("give SIDE_BY_SIDE WHISKER [--sync ...], or --list pairs.csv")
        sync = a.sync or [["auto"]]
        if sync == [["auto"]]:
            pts = "auto"
        else:
            try:
                pts = [(float(v), float(r)) for v, r in sync]
            except ValueError:
                ap.error("--sync takes auto, or VIDEO_S ROS_S (given once or twice)")
        jobs = [(a.side_by_side, a.whisker, pts, a.out, None)]
    if len(a.crop) not in (1, 4):
        ap.error("--crop takes auto, none, or X Y W H")
    default_crop = a.crop[0].lower() if len(a.crop) == 1 else a.crop
    if isinstance(default_crop, str) and default_crop not in ("auto", "none"):
        ap.error("--crop takes auto, none, or X Y W H")
    for side, whisk, pts, out, crop in jobs:
        print(f"{Path(side).name} + {Path(whisk).name}")
        if pts == "auto":
            pts = auto_sync(whisk, a.ocr_box)
        combine(side, whisk, pts, out, a.nudge, a.position, a.clock, crop or default_crop)


if __name__ == "__main__":
    main()
