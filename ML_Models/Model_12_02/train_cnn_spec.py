#!/usr/bin/env python3
"""
train_cnn_spec.py - a small CNN that classifies each recording segment from its SPECTROGRAM.

Same data, same split by whole recording and the same labels as train_lstm_flow.py (it imports that file, so keep
both in one folder), but the model does not read the raw frames. Each segment is turned into a spectrogram first:

  1. every channel is a tag-group signal: for each group of tags (default the six panels R1 R2 R3 L1 L2 L3) the mean
     translation of its tags, per axis x / y / z  ->  6 groups x 3 axes = 18 channels. (--inputs imu adds the six IMU
     channels, --inputs both uses both.)
  2. the segment's mean is removed from every channel, so the resting position is gone and only how the whiskers
     move is left (--add_offset gives the network the resting positions as well)
  3. a short-time Fourier transform (--win frames, Hann window, hop --hop frames) gives log10 power in 0.5 Hz bins
     from 0.5 Hz up to --fmax, over a few time steps  ->  an image of shape (channels, frequency, time)
  4. each (channel, frequency) cell is standardised with the training segments' mean and spread
  5. a CNN reads the image: three conv blocks that pool over frequency, the time axis is averaged, and one linear layer
     gives the class. Frequency is kept as an axis, so the network can learn "more power at 2-4 Hz on the left panel".

Only ONE head is trained (--target, default angle_to_head); the distance head is just none-vs-object here.
Segments in which a tag was missed in more than --max_missed of its frames are left out (missed detections hold the
last value, which looks like a flat piece in the spectrum).

Training: class-weighted cross-entropy (--balance_classes), AdamW, the epoch with the best validation balanced accuracy
is kept, augmentation by dropping whole channels (--chan_dropout) and masking a random band of frequencies (--fmask).

At the end it prints, as train_lstm_flow.py does, scores and confusion matrices per split and per recording, and then
  - how much each frequency band, panel and axis matters: balanced accuracy when that part of the input is set to
    the training mean (a big drop = the network relies on it)
and saves <out>.pt, <out>_split.json, <out>_curve.png, <out>_spectra.png (mean power per class against none, like
the fft_panels heat map, from all recordings: a description, not a score) and <out>_confusion.png.

Usage:
  python train_cnn_spec.py --test angle --data_dir data_11_19_flow --out LSTM_11_30/cnn_s1
  python train_cnn_spec.py --test angle --split_file LSTM_11_30/angle_seed1_split.json --out LSTM_11_30/cnn_a
  python train_cnn_spec.py ... --inputs imu                 # IMU-only control
  python train_cnn_spec.py ... --add_offset                 # also feed the resting positions
  python train_cnn_spec.py ... --groups per_tag             # one channel set per tag instead of per panel
Same seed and --data_dir give the same split as train_lstm_flow.py (so the models can be compared).
"""
import argparse
import glob
import json
import os
import random
import re
import sys
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_lstm_flow as T  # noqa: E402

TAG_RE = re.compile(r"^(derived/tf\[tag_\d+(?:_zero)?->tag_(\d+)\])\.translation_mm\.([xyz])$")
T_FPS = T.FPS
BANDS = [(0.5, 2), (2, 5), (5, 10), (10, 20), (20, 32.01)]
DEFAULT_GROUPS = "1-3:4-6:7-9:10-12:13-15:16-18"
DEFAULT_NAMES = "R1:R2:R3:L1:L2:L3"


# ---------------------------------------------------------------------------
# Reading recordings
# ---------------------------------------------------------------------------
def parse_groups(text):
    out = []
    for part in text.split(":"):
        g = []
        for item in part.split(","):
            item = item.strip()
            if "-" in item:
                lo, hi = item.split("-")
                g += list(range(int(lo), int(hi) + 1))
            elif item:
                g.append(int(item))
        out.append(g)
    return out


def load_recording(path, groups, gnames, drop, use_tags, use_imu, label_col):
    """One recording -> {chans (C, n), meta [(group, name)], miss (n, n_tags) bool, keys (n,), n}."""
    df = pd.read_csv(path)
    n = len(df)
    cols = {}
    for c in df.columns:
        m = TAG_RE.match(c)
        if m and int(m.group(2)) not in drop:
            cols.setdefault(int(m.group(2)), {"base": m.group(1)})[m.group(3)] = c
    chans, meta, miss_rows = [], [], []
    if use_tags:
        filled, seen_ok = {}, {}
        for tg, d in cols.items():
            if not all(a in d for a in "xyz"):
                continue
            sc = d["base"] + ".seen"
            first = pd.to_numeric(df[d["x"]], errors="coerce").to_numpy(float)
            seen = (pd.to_numeric(df[sc], errors="coerce").fillna(0).to_numpy() > 0.5) if sc in df.columns \
                else ~np.isnan(first)
            seen_ok[tg] = seen
            for a in "xyz":
                v = pd.to_numeric(df[d[a]], errors="coerce").to_numpy(float).copy()
                v[~seen] = np.nan
                filled[(tg, a)] = pd.Series(v).ffill().bfill().fillna(0.0).to_numpy()
        for g, gn in zip(groups, gnames):
            members = [t for t in g if t in seen_ok]
            if not members:
                continue
            for a in "xyz":
                chans.append(np.mean([filled[(t, a)] for t in members], axis=0))
                meta.append((gn, f"{gn}.{a}"))
            miss_rows += [~seen_ok[t] for t in members]
        if not chans:
            raise ValueError(f"{os.path.basename(path)}: none of the tags in --groups are in this file")
    if use_imu:
        for c in T.IMU_COLS:
            if c not in df.columns:
                raise ValueError(f"{os.path.basename(path)}: IMU column missing ({c})")
            chans.append(pd.to_numeric(df[c], errors="coerce").ffill().bfill().fillna(0.0).to_numpy(float))
            meta.append(("imu", T.short_name(c).replace("imu.", "")))
    miss = np.stack(miss_rows, 1) if miss_rows else np.zeros((n, 0), bool)
    keys = T.file_labels(path, [label_col]).get(label_col, np.array([""] * n, dtype=object))
    return {"chans": np.array(chans, np.float32), "meta": meta, "miss": miss, "keys": keys, "n": n,
            "name": os.path.basename(path)}


def load_split(files, label, args, groups, gnames, drop, classes, meta_ref):
    """Cut every recording of a split into segments. Returns dict of arrays and the channel meta."""
    X, y, rec, names, skipped, unlabelled = [], [], [], [], 0, 0
    lookup = {k: i for i, k in enumerate(classes)}
    use_tags, use_imu = args.inputs in ("tags", "both"), args.inputs in ("imu", "both")
    for f in files:
        try:
            r = load_recording(f, groups, gnames, drop, use_tags, use_imu, args.target)
        except ValueError as e:
            print(f"  skipping {e}")
            continue
        if meta_ref[0] is None:
            meta_ref[0] = r["meta"]
        elif r["meta"] != meta_ref[0]:
            print(f"  skipping {r['name']}: its channels differ from the other recordings (a tag group is missing)")
            continue
        if r["n"] < args.seg_len:
            print(f"  skipping {r['name']}: shorter than one segment")
            continue
        idx = len(names)
        names.append(r["name"])
        for s, e in T.segment_bounds(r["n"], args.seg_len):
            if r["miss"].shape[1] and r["miss"][s:e].mean(0).max() > args.max_missed:
                skipped += 1
                continue
            k = T.main_key(r["keys"][s:e])
            if k == "" or k not in lookup:
                unlabelled += 1
                continue
            X.append(r["chans"][:, s:e])
            y.append(lookup[k])
            rec.append(idx)
    if not X:
        raise SystemExit(f"No usable segments in the {label} set")
    print(f"  {label:5s} {len(names):3d} recordings -> {len(X):5d} segments"
          f"  (left out: {skipped} with missed tags, {unlabelled} unlabelled)")
    return {"X": torch.from_numpy(np.stack(X)), "y": torch.tensor(y), "rec": np.array(rec), "names": names}


# ---------------------------------------------------------------------------
# Spectrogram
# ---------------------------------------------------------------------------
def spectrogram(x, win, hop, n_freq):
    """x (N, C, L) -> log10 power (N, C, n_freq, n_time); bin i is (i + 1) * fps / win Hz (DC left out). The segment
    mean is removed first."""
    x = x - x.mean(-1, keepdim=True)
    N, C, L = x.shape
    S = torch.stft(x.reshape(N * C, L), n_fft=win, hop_length=hop, win_length=win,
                   window=torch.hann_window(win), center=False, return_complex=True)
    P = (S.abs() ** 2)[:, 1:n_freq + 1]
    return torch.log10(P + 1e-8).reshape(N, C, n_freq, -1)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class SpecCNN(nn.Module):
    def __init__(self, c_in, n_freq, n_cls, width=16, dropout=0.3, n_offset=0):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, (5, 3), padding=(2, 1)), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d((2, 1)))
        self.features = nn.Sequential(block(c_in, width), block(width, 2 * width), block(2 * width, 2 * width))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * width * (n_freq // 8) + n_offset, n_cls)

    def forward(self, x, off=None):                     # x (B, C, F, T)
        h = self.features(x).mean(-1).flatten(1)         # average over time, keep frequency
        if off is not None:
            h = torch.cat([h, off], 1)
        return self.head(self.drop(h))


def augment(x, chan_p, fmask, noise=0.05):
    B, C, F, _ = x.shape
    if chan_p > 0:
        x = x * (torch.rand(B, C, 1, 1, device=x.device) >= chan_p).float()
    if fmask > 0:
        w = torch.randint(0, fmask + 1, (B,), device=x.device)
        s = (torch.rand(B, device=x.device) * (F - w)).long()
        idx = torch.arange(F, device=x.device)[None, :]
        m = (idx >= s[:, None]) & (idx < (s + w)[:, None])
        x = x.masked_fill(m[:, None, :, None], 0.0)
    return x + noise * torch.randn_like(x)


@torch.no_grad()
def predict(model, S, off, device, bs=256):
    model.eval()
    out = [model(S[i:i + bs].to(device), None if off is None else off[i:i + bs].to(device)).cpu()
           for i in range(0, len(S), bs)]
    return torch.cat(out)


def scores(logits, y, n_cls):
    ce = float(nn.functional.cross_entropy(logits, y))
    g = logits.argmax(1).numpy()
    cm = np.zeros((n_cls, n_cls), np.int64)
    np.add.at(cm, (y.numpy(), g), 1)
    return {"ce": ce, "acc": float((g == y.numpy()).mean()), "bacc": T.balanced_acc(cm), "cm": cm}


def recording_report(logits, y, rec, names, classes, label, only_below=None):
    p = torch.softmax(logits, 1).numpy()
    rows = []
    for i, name in enumerate(names):
        m = rec == i
        if not m.any():
            continue
        guess, true = p[m].argmax(1), y.numpy()[m]
        k = int(np.bincount(true).argmax())
        acc = float((guess == true).mean())
        wrong = np.bincount(guess[guess != true], minlength=len(classes))
        txt = f"{classes[k]} {acc:6.1%} of {int(m.sum())} segments"
        if wrong.sum():
            txt += f" (else mostly {classes[int(wrong.argmax())]})"
        txt += f", vote -> {classes[int(p[m].mean(0).argmax())]}"
        rows.append((acc, name, txt))
    shown = [r for r in rows if only_below is None or r[0] < only_below]
    head = f"\nPer recording ({label}" + (f", only those below {only_below:.0%}" if only_below else "") + "; worst first):"
    print(head if shown else head + "  none")
    for _, name, txt in sorted(shown, key=lambda r: r[0]):
        print(f"  {name}\n      {txt}")


# ---------------------------------------------------------------------------
# Which part of the input matters
# ---------------------------------------------------------------------------
def occlude(S, off, bins=None, chans=None):
    S2 = S.clone()
    o2 = None if off is None else off.clone()
    if bins is not None:
        S2[:, :, bins, :] = 0.0
    if chans is not None:
        S2[:, chans] = 0.0
        if o2 is not None:
            o2[:, chans] = 0.0
    return S2, o2


def importance(model, data, device, classes, meta, df_hz, n_freq):
    """Balanced accuracy when a band / group / axis is set to the training mean, for val and test."""
    gnames = list(dict.fromkeys(g for g, _ in meta))
    parts = [(f"{lo:g}-{min(hi, 32):g} Hz", dict(bins=[i for i in range(n_freq) if lo <= (i + 1) * df_hz < hi]))
             for lo, hi in BANDS]
    parts += [(f"group {g}", dict(chans=[i for i, (gg, _) in enumerate(meta) if gg == g])) for g in gnames]
    for a in "xyz":
        idx = [i for i, (gg, nm) in enumerate(meta) if gg != "imu" and nm.endswith("." + a)]
        if idx:
            parts.append((f"axis {a} (tags)", dict(chans=idx)))
    shown = [s for s in ("val", "test") if data.get(s)]
    print("\nWhat the network relies on: balanced accuracy when that part of the input is set to the training mean")
    print("  (drop = baseline minus this value, in points; a large drop means the network uses it)")
    print(f"  {'part':20s}" + "".join(f"{s + ' bal':>12s}{'drop':>8s}" for s in shown))
    base = {}
    for s in shown:
        d = data[s]
        base[s] = scores(predict(model, d["S"], d["off"], device), d["y"], len(classes))["bacc"]
    print(f"  {'(nothing set)':20s}" + "".join(f"{100 * base[s]:11.1f}%{'':>8s}" for s in shown))
    for name, kw in parts:
        line = f"  {name:20s}"
        for s in shown:
            d = data[s]
            S2, o2 = occlude(d["S"], d["off"], **kw)
            b = scores(predict(model, S2, o2, device), d["y"], len(classes))["bacc"]
            line += f"{100 * b:11.1f}%{100 * (base[s] - b):+8.1f}"
        print(line)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_curve(hist, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = range(1, len(hist["train"]) + 1)
    plt.figure(figsize=(7, 4))
    plt.plot(ep, hist["train"], label="train")
    if hist["val"]:
        plt.plot(ep, hist["val"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("balanced accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_spectra(all_logp, all_y, classes, meta, df_hz, path):
    """Mean power of each class relative to 'none' per group (summed over its axes), like the fft_panels heat map."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P = (10.0 ** all_logp).mean(-1)                               # (N, C, F) linear power
    gnames = list(dict.fromkeys(g for g, _ in meta))
    ref_name = "none" if "none" in classes else None
    ref = (all_y == classes.index(ref_name)) if ref_name else np.ones(len(all_y), bool)
    rows = [c for c in classes if c != ref_name]
    F = P.shape[-1]
    fig, axes = plt.subplots(len(gnames), 1, figsize=(10, 1.9 * len(gnames) + 1), sharex=True, squeeze=False)
    im = None
    for ax, g in zip(axes[:, 0], gnames):
        idx = [i for i, (gg, _) in enumerate(meta) if gg == g]
        base = P[ref][:, idx].sum(1).mean(0)
        img = np.array([np.log2(P[all_y == classes.index(c)][:, idx].sum(1).mean(0) / base) for c in rows])
        im = ax.imshow(img, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, origin="upper",
                       extent=[0.5 * df_hz * 2 - df_hz / 2 + 0 * F, (F + 0.5) * df_hz, len(rows), 0])
        ax.set_yticks(np.arange(len(rows)) + 0.5)
        ax.set_yticklabels([f"{c}°" if c != "none" else c for c in rows])
        ax.set_title(f"{g}: log2(power / {ref_name or 'all classes'})", fontsize=9, loc="left")
    axes[-1, 0].set_xlabel("frequency [Hz]")
    fig.colorbar(im, ax=axes[:, 0].tolist(), label="log2 ratio (+1 = twice the baseline)")
    fig.suptitle("mean spectrogram power per class (all recordings; a description, not a score)", fontsize=10)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_examples(data, classes, meta, df_hz, win, hop, group, n, seed, path):
    """Example spectrograms (frequency x time) of one group: one row per class, one column per example
    recording (one random segment each, taken from different recordings). Power is summed over the group's
    x/y/z channels. All panels share one colour scale."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    idx = [i for i, (g, _) in enumerate(meta) if g == group]
    if not idx:
        print(f"--example_groups: no group called {group} (have: {', '.join(dict.fromkeys(g for g, _ in meta))})")
        return
    rng = np.random.default_rng(seed)
    picks = {c: [] for c in range(len(classes))}
    for split, d in data.items():
        if not d:
            continue
        for r in range(len(d["names"])):
            m = np.where(d["rec"] == r)[0]
            if len(m):
                s = int(rng.choice(m))
                picks[int(d["y"][s])].append((split, d["names"][r], d["logp"][s, idx].numpy()))
    rows = []
    for c in range(len(classes)):
        chosen = [picks[c][i] for i in rng.permutation(len(picks[c]))[:n]]
        rows.append([(s, nm, np.log10((10.0 ** lp).sum(0) + 1e-8)) for s, nm, lp in chosen])
    allv = np.concatenate([e[2].ravel() for r in rows for e in r])
    vmin, vmax = np.percentile(allv, [2, 98])
    ncol = max(len(r) for r in rows)
    fig, axes = plt.subplots(len(classes), ncol, figsize=(2.6 * ncol + 1.5, 2.1 * len(classes) + 0.8),
                             sharex=True, sharey=True, squeeze=False)
    im = None
    F = rows[0][0][2].shape[0] if rows[0] else 1
    for ci, row in enumerate(rows):
        for j in range(ncol):
            ax = axes[ci, j]
            if j >= len(row):
                ax.axis("off")
                continue
            split, name, img = row[j]
            T = img.shape[1]
            im = ax.imshow(img, aspect="auto", origin="lower", cmap="viridis", vmin=vmin, vmax=vmax,
                           extent=[(win / 2) / T_FPS, (win / 2 + (T - 1) * hop) / T_FPS, df_hz, (F) * df_hz])
            short = re.sub(r"_6p6slab|_tag_imu_to_flow_class|\.csv", "", name)[:26]
            ax.set_title(f"{split}: {short}", fontsize=6)
            if j == 0:
                ax.set_ylabel(f"{classes[ci]}°\nHz" if classes[ci] != "none" else "none\nHz", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("time in segment [s]", fontsize=8)
    fig.colorbar(im, ax=axes.ravel().tolist(), label="log10 power (x+y+z summed)")
    fig.suptitle(f"Example spectrograms, panel {group} (one random segment per recording; same colour scale)",
                 fontsize=10)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_input(model, data, classes, meta, df_hz, win, hop, seed, device, base):
    """What the network actually receives: for one segment of each class, ALL channels as separate spectrograms
    (one row per panel, one column per axis), in the standardised form the CNN is given (per channel and frequency,
    relative to the training average: red = more power than usual, blue = less). Shows the model's guess too."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    split = "test" if data.get("test") else ("val" if data.get("val") else "train")
    d = data[split]
    gnames = list(dict.fromkeys(g for g, _ in meta))
    ncol = max(sum(1 for g, _ in meta if g == gn) for gn in gnames)
    for ci, cname in enumerate(classes):
        cand = np.where(d["y"].numpy() == ci)[0]
        if not len(cand):
            continue
        s = int(rng.choice(cand))
        logits = predict(model, d["S"][s:s + 1], None if d["off"] is None else d["off"][s:s + 1], device)
        pred = classes[int(logits.argmax())]
        img = d["S"][s].numpy()                                   # (C, F, T) what goes into the first conv layer
        T_ = img.shape[2]
        F_ = img.shape[1]
        fig, axes = plt.subplots(len(gnames), ncol, figsize=(2.3 * ncol + 1.6, 1.7 * len(gnames) + 1.0),
                                 sharex=True, sharey=True, squeeze=False)
        im = None
        for r, gn in enumerate(gnames):
            members = [i for i, (g, _) in enumerate(meta) if g == gn]
            for cidx in range(ncol):
                ax = axes[r, cidx]
                if cidx >= len(members):
                    ax.axis("off")
                    continue
                k = members[cidx]
                im = ax.imshow(img[k], aspect="auto", origin="lower", cmap="RdBu_r", vmin=-3, vmax=3,
                               extent=[(win / 2) / T_FPS, (win / 2 + (T_ - 1) * hop) / T_FPS, df_hz, F_ * df_hz])
                ax.set_title(meta[k][1], fontsize=7, pad=2)
                if cidx == 0:
                    ax.set_ylabel("Hz", fontsize=7)
                if r == len(gnames) - 1:
                    ax.set_xlabel("s", fontsize=7)
        fig.colorbar(im, ax=axes.ravel().tolist(), label="power vs training average (standard deviations)")
        short = re.sub(r"_6p6slab|_tag_imu_to_flow_class|\.csv", "", d["names"][int(d["rec"][s])])
        fig.suptitle(f"Network input, one {split} segment: true {cname}, predicted {pred}   ({short})", fontsize=9)
        tag = {"-30": "n30", "30": "p30"}.get(cname, cname)
        fig.savefig(f"{base}_input_{tag}.png", dpi=130)
        plt.close(fig)
        print(f"Saved {base}_input_{tag}.png")


def plot_confusion(cm, classes, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pct = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center", color="white" if pct[i, j] > 55 else "black")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir")
    p.add_argument("--split_file")
    p.add_argument("--test", choices=list(T.TESTS), default="angle")
    p.add_argument("--target", choices=T.TARGETS, help="the head to train (default: the first head of the test)")
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--test_frac", type=float, default=0.15)
    p.add_argument("--inputs", choices=["tags", "imu", "both"], default="tags")
    p.add_argument("--groups", default=DEFAULT_GROUPS, help='tag groups, e.g. "1-3:4-6:7-9:10-12:13-15:16-18" '
                   '(default: the six panels) or per_tag')
    p.add_argument("--names", default=None, help="group names, e.g. R1:R2:R3:L1:L2:L3")
    p.add_argument("--drop_tags", default="0,7,9,10,20", help="tags left out (default 0,7,9,10,20)")
    p.add_argument("--seg_len", type=int, default=260, help="frames per segment (260 = 4 s)")
    p.add_argument("--win", type=int, default=130, help="STFT window in frames (130 = 2 s = 0.5 Hz bins)")
    p.add_argument("--hop", type=int, default=26, help="STFT hop in frames")
    p.add_argument("--fmax", type=float, default=32.0)
    p.add_argument("--max_missed", type=float, default=0.1,
                   help="leave out a segment if any tag was missed in more than this share of its frames (0.1)")
    p.add_argument("--add_offset", action="store_true", help="also give the network each channel's resting position")
    p.add_argument("--balance_classes", action="store_true")
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--chan_dropout", type=float, default=0.15)
    p.add_argument("--fmask", type=int, default=8, help="widest band of frequency bins masked in training")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--save_examples", action="store_true",
                   help="also save example spectrograms (frequency x time) per class: <out>_examples_<group>.png")
    p.add_argument("--save_input", action="store_true",
                   help="also save what the network receives: all channels of one segment per class, <out>_input_<class>.png")
    p.add_argument("--example_groups", default="R2,L1", help="groups to draw with --save_examples (default R2,L1)")
    p.add_argument("--example_n", type=int, default=4, help="example recordings per class (default 4)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="cnn_spec")
    args = p.parse_args()
    if bool(args.data_dir) == bool(args.split_file):
        p.error("give exactly one of --data_dir or --split_file")
    if args.win > args.seg_len:
        p.error("--win can't be longer than --seg_len")
    args.target = args.target or T.TESTS[args.test][0]
    if args.target not in T.TESTS[args.test]:
        p.error(f"--target {args.target} doesn't belong to the {args.test} test")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    drop = {int(x) for x in args.drop_tags.split(",") if x.strip()}

    # split by whole recording, exactly as train_lstm_flow.py does
    if args.split_file:
        sets, info = T.load_split_file(args.split_file)
        args.test = info.get("test") or args.test
    else:
        root = os.path.expanduser(args.data_dir)
        every = sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True))
        if not every:
            raise SystemExit(f"No CSV files in {args.data_dir}")
        args.test, files = T.files_of_test(every, args.test)
        sets, info = T.split_recordings(root, files, args.val_frac, args.test_frac, args.seed, list(T.TESTS[args.test]))
        info["test"] = args.test
    T.print_split(sets, info)
    base = os.path.splitext(args.out)[0]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(f"{base}_split.json", "w") as fh:
        json.dump(info, fh, indent=1)

    head = T.configure_heads([args.target], sets["train"])[0]
    classes = head["names"]
    print(f"Head: {args.target}, classes: {', '.join(classes)}")

    if args.groups == "per_tag":
        tags = sorted({int(m.group(2)) for f in sets["train"][:3] for c in pd.read_csv(f, nrows=0).columns
                       for m in [TAG_RE.match(c)] if m} - drop)
        groups, gnames = [[t] for t in tags], [f"t{t}" for t in tags]
    else:
        groups = parse_groups(args.groups)
        gnames = args.names.split(":") if args.names else (DEFAULT_NAMES.split(":") if args.groups == DEFAULT_GROUPS
                                                           else [f"g{i + 1}" for i in range(len(groups))])
        if len(gnames) != len(groups):
            p.error("--names must have one name per group")

    print(f"Reading recordings (segments of {args.seg_len} frames = {args.seg_len / T.FPS:.1f} s):")
    meta_ref = [None]
    raw = {k: (load_split(f, k, args, groups, gnames, drop, classes, meta_ref) if f else None) for k, f in sets.items()}
    meta = meta_ref[0]
    print(f"Channels ({len(meta)}): " + " ".join(n for _, n in meta))

    df_hz = T.FPS / args.win
    n_freq = int(args.fmax / df_hz + 1e-9)
    n_freq -= n_freq % 8                                       # three poolings by 2 along frequency
    n_time = 1 + (args.seg_len - args.win) // args.hop
    print(f"Spectrogram: {n_freq} frequency bins of {df_hz:g} Hz ({df_hz:g}-{n_freq * df_hz:g} Hz) x {n_time} time steps")

    data = {}
    for k, d in raw.items():
        if d is None:
            data[k] = None
            continue
        off = d["X"].mean(-1) if args.add_offset else None
        data[k] = {"logp": spectrogram(d["X"], args.win, args.hop, n_freq), "y": d["y"], "rec": d["rec"],
                   "names": d["names"], "off": off}
    tr = data["train"]
    mu = tr["logp"].mean((0, 3), keepdim=True)
    sd = tr["logp"].std((0, 3), keepdim=True).clamp_min(1e-6)
    if args.add_offset:
        omu, osd = tr["off"].mean(0, keepdim=True), tr["off"].std(0, keepdim=True).clamp_min(1e-6)
    for k, d in data.items():
        if d:
            d["S"] = (d["logp"] - mu) / sd
            if args.add_offset:
                d["off"] = (d["off"] - omu) / osd

    counts = np.bincount(tr["y"].numpy(), minlength=len(classes)).astype(float)
    print("Training segments: " + ", ".join(f"{c} {int(n)}" for c, n in zip(classes, counts)))
    w = torch.tensor(np.where(counts > 0, counts.sum() / (len(counts) * np.maximum(counts, 1)), 0.0),
                     dtype=torch.float32, device=device) if args.balance_classes else None

    model = SpecCNN(len(meta), n_freq, len(classes), args.width, args.dropout,
                    len(meta) if args.add_offset else 0).to(device)
    n_par = sum(q.numel() for q in model.parameters())
    print(f"CNN: {n_par:,} parameters, device={device}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    hist, best, best_ep, best_state = {"train": [], "val": []}, -1.0, 0, None
    Str, ytr, otr = tr["S"], tr["y"], tr["off"]
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Str))
        for i in range(0, len(perm), args.batch_size):
            b = perm[i:i + args.batch_size]
            if len(b) < 2:
                continue
            x = augment(Str[b].to(device), args.chan_dropout, args.fmask)
            o = None if otr is None else otr[b].to(device)
            loss = nn.functional.cross_entropy(model(x, o), ytr[b].to(device), weight=w)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        s_tr = scores(predict(model, Str, otr, device), ytr, len(classes))
        msg = f"epoch {ep:3d}/{args.epochs}  train CE {s_tr['ce']:.4f} acc {s_tr['acc']:.1%} bal {s_tr['bacc']:.1%}"
        score = s_tr["bacc"]
        hist["train"].append(s_tr["bacc"])
        if data["val"]:
            v = data["val"]
            s_va = scores(predict(model, v["S"], v["off"], device), v["y"], len(classes))
            msg += f"  val CE {s_va['ce']:.4f} acc {s_va['acc']:.1%} bal {s_va['bacc']:.1%}"
            hist["val"].append(s_va["bacc"])
            score = s_va["bacc"] - 1e-3 * s_va["ce"]
        if score > best:
            best, best_ep = score, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            msg += "  *saved"
        print(msg)
        if data["val"] and ep - best_ep >= args.patience:
            print(f"Stopping early: val hasn't improved for {args.patience} epochs (best: epoch {best_ep})")
            break
    model.load_state_dict(best_state)
    model.to(device)
    stats = dict(mu=mu, sd=sd, classes=classes, meta=meta, groups=groups, gnames=gnames, win=args.win, hop=args.hop,
                 n_freq=n_freq, seg_len=args.seg_len, fps=T.FPS, target=args.target, inputs=args.inputs,
                 offset=(omu, osd) if args.add_offset else None)
    torch.save({"model": best_state, "stats": stats, "args": vars(args)}, f"{base}.pt")

    print(f"\nFinal scores of the saved model (epoch {best_ep}):")
    logits, final = {}, {}
    for k, d in data.items():
        if not d:
            continue
        logits[k] = predict(model, d["S"], d["off"], device)
        final[k] = scores(logits[k], d["y"], len(classes))
        r = final[k]
        print(f"  {k:5s} CE {r['ce']:.4f} acc {r['acc']:.1%} bal {r['bacc']:.1%}")
        maj = int(np.argmax(counts))
        print(f"        baseline (always '{classes[maj]}'): {r['cm'][maj].sum() / r['cm'].sum():.1%}")
        if k != "train":
            T.print_confusion(r["cm"], classes, f"{args.target} confusion matrix ({k})")
    for k in logits:
        recording_report(logits[k], data[k]["y"], data[k]["rec"], data[k]["names"], classes, k,
                         only_below=0.9 if k == "train" else None)

    importance(model, data, device, classes, meta, df_hz, n_freq)

    try:
        plot_curve(hist, f"{base}_curve.png")
        allp = torch.cat([d["logp"] for d in data.values() if d]).numpy()
        ally = torch.cat([d["y"] for d in data.values() if d]).numpy()
        plot_spectra(allp, ally, classes, meta, df_hz, f"{base}_spectra.png")
        shown = "test" if "test" in final else "val"
        if shown in final:
            plot_confusion(final[shown]["cm"], classes, f"{shown}: balanced {100 * final[shown]['bacc']:.1f}%",
                           f"{base}_confusion.png")
        if args.save_input:
            plot_input(model, data, classes, meta, df_hz, args.win, args.hop, args.seed, device, base)
        if args.save_examples:
            for g in args.example_groups.split(","):
                plot_examples(data, classes, meta, df_hz, args.win, args.hop, g.strip(), args.example_n, args.seed,
                              f"{base}_examples_{g.strip()}.png")
                print(f"Saved {base}_examples_{g.strip()}.png")
        print(f"\nSaved {base}.pt, {base}_split.json, {base}_curve.png, {base}_spectra.png, {base}_confusion.png")
    except ImportError:
        print("matplotlib not installed: skipped the plots")


if __name__ == "__main__":
    main()
