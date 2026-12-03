#!/usr/bin/env python3
"""
window_sweep.py - how long a window does the LSTM need, and where does the information come from?

Runs train_lstm_flow.py (angle test, target angle_to_head) for every combination of
  window size   1, 2, 4, 8, 16, 32, 64, 128 frames   (65 frames = 1 s)
  input         imu       the six IMU values only
                pose      whisker tag positions (translation x, y, z), NOT centered: the resting position is visible
                pose+diff the same positions plus each tag's frame-to-frame change
                diff      only the frame-to-frame change (no position, so no resting position and no constant offset)
  hidden        LSTM size (--hidden 8 32 128: the number of units in the hidden state; default 32)
  seed          each seed is a different random split of the recordings by whole recording; the same seed gives the
                same split for every input and window, so the inputs are compared on identical recordings
and collects the test balanced accuracy (chance = 25% for four classes).

To feed 'pose + diff' to train_lstm_flow.py unchanged, the first run writes a copy of the recordings (<out_dir>/data_posdiff)
in which every whisker tag N also has a made-up tag N+100 whose columns are its frame-to-frame change (0 on frames where
the tag was not seen now or in the previous frame, as transform_tags.py --mode diff). The inputs are then chosen with
--drop_tags: pose = real tags only, diff = tags 101+ only, pose+diff = both. Only translation columns are kept (no rotation).

Results are appended to <out_dir>/results.csv after every run, so an interrupted sweep continues where it stopped (finished
runs are skipped). Logs are in <out_dir>/logs/. At the end (or with --plot_only) it writes
  <out_dir>/window_sweep_accuracy.png   test balanced accuracy against window length, one line per input
  <out_dir>/window_sweep_table.csv      the mean and spread over seeds
  <out_dir>/size_sweep_accuracy.png     (with several --hidden sizes) accuracy at the best window against LSTM size
With several --hidden sizes the accuracy plot has one row per size.

Usage:
  python window_sweep.py data_11_19_flow --out_dir LSTM_11_30/window_sweep
  python window_sweep.py data_11_19_flow --out_dir LSTM_11_30/window_sweep --seeds 1 2 3 4 5 --jobs 2
  python window_sweep.py data_11_19_flow --out_dir LSTM_11_30/window_sweep --plot_only
  python window_sweep.py data_11_19_flow --out_dir sweep --hidden 8 32 128 --windows 1 4 16 64 128
"""
import argparse
import csv
import glob
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sessions_lib

HERE = os.path.dirname(os.path.abspath(__file__))
FPS = 65.0
BAD = {0, 7, 9, 10, 20}
POSE_RE = re.compile(r"^(derived/tf\[[^\]]*?->tag_(\d+)\])\.translation_mm\.([xyz])$")
LABELS = {"imu": "IMU only", "pose": "pose", "posediff": "pose + diff", "diff": "diff only",
          "diffnoseen": "diff only, no seen flags"}
ORDER = ["imu", "pose", "posediff", "diff", "diffnoseen"]
COLORS = {"pose": "#257de0", "posediff": "#f47230", "diff": "#00b894", "imu": "#f2a600",
          "diffnoseen": "#8e5bd6"}   # categorical slots


# ---------------------------------------------------------------------------
def build_posdiff(src, dst, drop_seen=False):
    """Copy every recording with only translation columns (+ seen flags) and, for each whisker tag N, a made-up tag
    N+100 holding its frame-to-frame change."""
    files = sorted(glob.glob(os.path.join(src, "**", "*.csv"), recursive=True))
    if not files:
        sys.exit(f"No CSV files in {src}")
    for f in files:
        rel = os.path.relpath(f, src)
        out = os.path.join(dst, rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        df = pd.read_csv(f)
        keep = [c for c in df.columns if not c.startswith("derived/tf[")]
        new = {c: df[c] for c in keep}
        tags = {}
        for c in df.columns:
            m = POSE_RE.match(c)
            if m:
                tags.setdefault(int(m.group(2)), {"base": m.group(1)})[m.group(3)] = c
        for n, d in sorted(tags.items()):
            if not all(a in d for a in "xyz"):
                continue
            base = d["base"]
            sc = base + ".seen"
            first = pd.to_numeric(df[d["x"]], errors="coerce")
            seen = (pd.to_numeric(df[sc], errors="coerce").fillna(0) > 0.5) if sc in df.columns else first.notna()
            for a in "xyz":
                new[d[a]] = df[d[a]]
            if sc in df.columns and not drop_seen:
                new[sc] = df[sc]
            if n in BAD or n >= 100:
                continue
            prev = seen.shift(1, fill_value=False)
            nb = f"derived/tf[tag_20->tag_{100 + n}]"
            for a in "xyz":
                v = pd.to_numeric(df[d[a]], errors="coerce").where(seen).ffill().bfill().fillna(0.0)
                dv = v.diff().fillna(0.0).where(seen & prev, 0.0)
                new[f"{nb}.translation_mm.{a}"] = dv
            if not drop_seen:
                new[nb + ".seen"] = seen.astype(float)
        pd.DataFrame(new).to_csv(out, index=False)
    print(f"Wrote {len(files)} recordings with pose and diff columns to {dst}")


def drop_list(kind):
    diff_ids = list(range(101, 119))
    if kind == "pose":
        return sorted(BAD | set(diff_ids))
    if kind in ("diff", "diffnoseen"):
        return sorted(set(range(0, 41)))                      # every real tag, incl. the bad ones
    return sorted(BAD)                                        # posediff (and imu, unused)


def batch_for(w):
    return 256 if w <= 8 else 128 if w <= 16 else 64 if w <= 32 else 32


def run_one(job, a):
    kind, w, seed, direction, hid = job
    tag = f"{kind}_h{hid}_w{w}_s{seed}" + ("" if direction == "mixed" else f"_{direction}")
    log = os.path.join(a.out_dir, "logs", tag + ".txt")
    cmd = [sys.executable, os.path.join(HERE, "train_lstm_flow.py"), "--test", "angle"] + (["--data_dir", a.noseen_dir if kind == "diffnoseen" else a.posdiff_dir] if direction == "mixed" else
           ["--split_file", a.split_paths[direction[len("holdout_"):]][a.noseen_dir if kind == "diffnoseen" else a.posdiff_dir]]) + [
           "--target", "angle_to_head", "--seed", str(seed), "--seg_len", str(w), "--balance_classes",
           "--hidden", str(hid), "--dropout", "0.3", "--in_dropout", "0.2", "--weight_decay", "1e-3",
           "--epochs", str(a.epochs), "--patience", str(a.patience), "--batch_size", str(batch_for(w)),
           "--out", os.path.join(a.out_dir, "runs", tag)]
    if kind == "imu":
        cmd += ["--inputs", "imu"]
    else:
        cmd += ["--inputs", "tags", "--drop_tags", ",".join(map(str, drop_list(kind))), "--tag_dropout", "0" if kind == "diffnoseen" else "0.3"]
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    out = res.stdout + res.stderr
    with open(log, "w") as fh:
        fh.write(" ".join(cmd) + "\n\n" + out)
    final = out.split("Final scores of the saved model")[-1] if "Final scores of the saved model" in out else ""
    row = {"direction": direction, "input": kind, "hidden": hid, "window": w, "seed": seed, "seconds": round(time.time() - t0, 1)}
    for split in ("train", "val", "test"):
        m = re.search(rf"^\s+{split}\s+.*?acc ([\d.]+)% bal ([\d.]+)%", final, re.M)
        row[f"{split}_acc"] = float(m.group(1)) if m else np.nan
        row[f"{split}_bal"] = float(m.group(2)) if m else np.nan
    if not np.isfinite(row["test_bal"]):
        print(f"  !! {tag}: no test score found, see {log}")
    return row


# ---------------------------------------------------------------------------
def dir_title(d):
    if d == "mixed":
        return "Mixed split: all sessions in training and test"
    return f"Train on the other sessions, test on session {d[len('holdout_'):]}"


def summarize_and_plot(a):
    path = os.path.join(a.out_dir, "results.csv")
    df = pd.read_csv(path)
    if "direction" not in df.columns:
        df.insert(0, "direction", "mixed")
    if "hidden" not in df.columns:
        df.insert(2, "hidden", 32)
    df = df.dropna(subset=["test_bal"])
    if df.empty:
        sys.exit("no finished runs in results.csv")
    g = df.groupby(["direction", "input", "hidden", "window"]).test_bal
    tab = pd.DataFrame({"mean": g.mean(), "sd": g.std(ddof=1), "min": g.min(), "max": g.max(), "n": g.count()}).reset_index()
    tab.to_csv(os.path.join(a.out_dir, "window_sweep_table.csv"), index=False)
    dirs = sorted(set(df.direction), key=lambda d: (d != "mixed", d))
    wins = sorted(df.window.unique())
    hids = sorted(df.hidden.unique())
    for d in dirs:
        for h in hids:
            print(f"\n{dir_title(d)}, LSTM hidden size {h}: test balanced accuracy in % (mean over seeds; chance 25%)")
            print(f"  {'window':>7s} {'seconds':>8s}" + "".join(f"{LABELS[k][:12]:>13s}" for k in ORDER if k in set(df.input)))
            for w in wins:
                line = f"  {w:7d} {w / FPS:8.2f}"
                for k in ORDER:
                    if k in set(df.input):
                        r = tab[(tab.direction == d) & (tab.input == k) & (tab.hidden == h) & (tab.window == w)]
                        line += f"{r['mean'].iat[0]:8.1f} ({r['n'].iat[0]})" if len(r) else f"{'-':>13s}"
                print(line)
    print("  (number of seeds in brackets)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
    fig, axes = plt.subplots(len(hids), len(dirs), figsize=(8.6 if len(dirs) == 1 else 5.8 * len(dirs), 4.3 * len(hids) + 0.8), sharey=True, squeeze=False)
    xs = np.log2(wins)
    for ax, (h, d) in zip(axes.flat, [(h, d) for h in hids for d in dirs]):
        for k in ORDER:
            r = tab[(tab.direction == d) & (tab.input == k) & (tab.hidden == h)].sort_values("window")
            if r.empty:
                continue
            x = np.log2(r.window.to_numpy())
            ax.plot(x, r["mean"], color=COLORS[k], lw=2, marker="o", ms=7, mec="white", mew=1.2, label=LABELS[k], zorder=3,
                    ls="--" if k == "diffnoseen" else "-")
            ax.vlines(x, r["min"], r["max"], color=COLORS[k], lw=1.2, alpha=0.55, zorder=2)
        ax.axhline(25, color="#b0b0b0", ls="--", lw=1)
        ax.text(xs[0], 25.8, "chance 25%", color=MUTED, fontsize=8, va="bottom")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{w}\n{w / FPS:.2f} s" for w in wins], fontsize=8, color=MUTED)
        ax.set_xlim(xs[0] - 0.3, xs[-1] + 0.5)
        ax.set_ylim(0, 100) if d != "mixed" else ax.set_ylim(15, 100)
        ax.set_xlabel("window length: frames (65 frames = 1 s)", fontsize=9, color=MUTED)
        ax.tick_params(axis="y", labelsize=8, colors=MUTED)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(dir_title(d) + f"  |  LSTM hidden size {h}", fontsize=9.5, fontweight="bold", color=INK, loc="left")
    for ax in axes[:, 0]:
        ax.set_ylabel("test balanced accuracy [%]", fontsize=9, color=MUTED)
    axes[0][0].legend(loc="upper left", fontsize=8, frameon=False, ncol=2 if len(dirs) > 1 else 3)
    n_seeds = int(tab.n.max())
    note = ("Training restarts from different random seeds; the split of recordings is the same for every run." if "mixed" not in dirs
            else "Each seed is a different random split of the recordings.")
    fig.text(0.01, 0.005, f"Line = mean over {n_seeds} seeds; thin bars = lowest to highest seed. " + note, fontsize=7.2, color=MUTED)
    fig.tight_layout(rect=(0, 0.03 / len(hids), 1, 1))
    fig.savefig(os.path.join(a.out_dir, "window_sweep_accuracy.png"), dpi=170)
    plt.close(fig)
    saved = "window_sweep_accuracy.png and window_sweep_table.csv"
    if len(hids) > 1:       # does a bigger LSTM help? one line per input, x = hidden size, best window of each
        fig, axes = plt.subplots(1, len(dirs), figsize=(5.2 * len(dirs), 4.2), sharey=True, squeeze=False)
        for ax, d in zip(axes[0], dirs):
            for k in ORDER:
                r = tab[(tab.direction == d) & (tab.input == k)]
                if r.empty:
                    continue
                best = r.sort_values("mean", ascending=False).groupby("hidden").head(1).sort_values("hidden")
                ax.plot(np.log2(best.hidden), best["mean"], color=COLORS[k], lw=2, marker="o", ms=6, mec="white", label=LABELS[k],
                        ls="--" if k == "diffnoseen" else "-")
            ax.axhline(25, color="#b0b0b0", ls="--", lw=1)
            ax.set_xticks(np.log2(hids))
            ax.set_xticklabels([str(int(h)) for h in hids])
            ax.set_xlabel("LSTM hidden size", fontsize=9, color=MUTED)
            ax.set_ylim(0, 100)
            ax.grid(axis="y", color=GRID, lw=0.8)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.set_title(dir_title(d), fontsize=9, loc="left", fontweight="bold")
        axes[0][0].set_ylabel("test balanced accuracy [%] at the best window", fontsize=9, color=MUTED)
        axes[0][0].legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out_dir, "size_sweep_accuracy.png"), dpi=150)
        plt.close(fig)
        saved += ", size_sweep_accuracy.png"
    print(f"\nSaved {a.out_dir}/" + saved)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir")
    ap.add_argument("--out_dir", default="window_sweep")
    ap.add_argument("--windows", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    ap.add_argument("--inputs", nargs="+", choices=ORDER, default=ORDER)
    ap.add_argument("--hidden", type=int, nargs="+", default=[32], help="LSTM hidden sizes to try (default 32)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--jobs", type=int, default=1, help="runs in parallel (the GPU can usually take 2-3)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--transfer", action="store_true",
                    help="instead of the mixed split, hold out one whole session at a time (sessions = the date in the file name): train on the others, test on it")
    ap.add_argument("--rebuild", action="store_true", help="rebuild the pose+diff copy of the recordings")
    ap.add_argument("--plot_only", action="store_true")
    ap.add_argument("--drop_tags", default="0,7,9,10,20", help="tags left out of every input (default 0,7,9,10,20)")
    a = ap.parse_args()
    BAD.clear()
    BAD.update(int(x) for x in a.drop_tags.split(",") if x.strip())
    os.makedirs(os.path.join(a.out_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(a.out_dir, "runs"), exist_ok=True)
    a.posdiff_dir = os.path.join(a.out_dir, "data_posdiff")
    a.noseen_dir = os.path.join(a.out_dir, "data_posdiff_noseen")
    res_path = os.path.join(a.out_dir, "results.csv")
    if a.plot_only:
        summarize_and_plot(a)
        return
    if a.rebuild or not os.path.isdir(a.posdiff_dir):
        build_posdiff(a.data_dir, a.posdiff_dir)
    if "diffnoseen" in a.inputs and (a.rebuild or not os.path.isdir(a.noseen_dir)):
        build_posdiff(a.data_dir, a.noseen_dir, drop_seen=True)
    directions = ["mixed"]
    if a.transfer:
        a.split_paths = sessions_lib.make_holdout_splits(a.data_dir, [a.posdiff_dir, a.noseen_dir],
                                                         os.path.join(a.out_dir, "splits"))
        directions = ["holdout_" + s_ for s_ in a.split_paths]
        for s_ in a.split_paths:
            print(f"hold out session {s_}: {len(sessions_lib.list_sessions(a.data_dir)[s_])} test recordings")
    done = set()
    if os.path.isfile(res_path):
        old = pd.read_csv(res_path)
        if "direction" not in old.columns:
            old.insert(0, "direction", "mixed")
            old.to_csv(res_path, index=False)
        if "hidden" not in old.columns:
            old.insert(2, "hidden", 32)
            old.to_csv(res_path, index=False)
        done = {(r.direction, r.input, int(r.hidden), int(r.window), int(r.seed)) for r in old.itertuples() if np.isfinite(r.test_bal)}
    jobs = [(k, w, s, d, h) for d in directions for h in a.hidden for s in a.seeds for w in a.windows for k in a.inputs
            if (d, k, h, w, s) not in done]
    print(f"{len(jobs)} runs to do ({len(done)} already in results.csv), {a.jobs} at a time")
    new = not os.path.isfile(res_path)
    fields = ["direction", "input", "hidden", "window", "seed", "seconds", "train_acc", "train_bal", "val_acc", "val_bal", "test_acc", "test_bal"]
    t0 = time.time()
    n_done = 0
    with open(res_path, "a", newline="") as fh, ThreadPoolExecutor(max_workers=a.jobs) as ex:
        wr = csv.DictWriter(fh, fieldnames=fields)
        if new:
            wr.writeheader()
        for row in ex.map(lambda j: run_one(j, a), jobs):
            wr.writerow(row)
            fh.flush()
            n_done += 1
            el = time.time() - t0
            eta = el / n_done * (len(jobs) - n_done)
            print(f"[{n_done}/{len(jobs)}] {row['direction']} {LABELS[row['input']]:11s} hidden {row['hidden']:3d} window {row['window']:3d} seed {row['seed']}: "
                  f"test bal {row['test_bal']:.1f}%  ({row['seconds']:.0f} s; about {eta / 60:.0f} min left)")
    summarize_and_plot(a)


if __name__ == "__main__":
    main()
