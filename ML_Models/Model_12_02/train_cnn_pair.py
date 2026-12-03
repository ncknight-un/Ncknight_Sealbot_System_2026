#!/usr/bin/env python3
"""
train_cnn_pair.py - spectrogram CNN with ONE SHARED ENCODER and a left/right pair head.

Difference to train_cnn_spec.py (which stacks all 18 channels as image channels of one CNN):
  1. Every channel's spectrogram (one tag pair side, one axis) goes through the SAME small CNN encoder (weights shared
     across tags, axes and sides), so a low-frequency detector learned on one channel is used on all of them.
  2. Right tag k and its mirror partner, left tag k+9, are encoded separately (hR, hL) and then compared:
        D = hR - hL      S = hR + hL
     the same difference / sum structure as the feature models (signal_ds_model.py). A disturbance that hits both sides
     alike cancels in D; an occluder on one side shows up in D with opposite sign for -A and +A.
  3. A tiny layer reads D and S of every pair-axis (a per-position embedding is added so the encoder knows which channel
     it is looking at) and one linear layer gives the class.
  --mirror_aug  trains on mirrored copies too: left and right swapped, labels -30 <-> 30 (the setup is assumed symmetric).
  --session_baseline  subtracts, from every segment's log-power spectrogram, the mean of the 'none' recordings of the SAME
                 session (the recording itself left out), i.e. a no-object reference run per session.
  --freq_only   averages each spectrogram over its (short) time axis, leaving one power spectrum per channel.

Same data, split by whole recording and labels as train_lstm_flow.py / train_cnn_spec.py (it imports both, keep them in
one folder); the same --seed and --data_dir give the same split. Use --split_file with the files from
make_session_split.py to train on one session and test on the other.

Usage:
  python train_cnn_pair.py --test angle --data_dir data_11_19_flow --target angle_to_head --seed 1 --balance_classes --out CNN_11_30/pair_s1
  python train_cnn_pair.py ... --mirror_aug --session_baseline --freq_only
  python train_cnn_pair.py --test angle --split_file CNN_11_30/train_dated_test_undated.json --balance_classes --session_baseline --out CNN_11_30/pair_d2u
Writes <out>.pt, <out>_split.json, <out>_curve.png, <out>_confusion.png.
"""
import argparse
import glob
import json
import os
import random
import re
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_cnn_spec as S  # noqa: E402
import train_lstm_flow as T  # noqa: E402

BANDS = S.BANDS


def mirror_label(c):
    try:
        v = float(c)
    except ValueError:
        return c
    return c if v == 0 else f"{-v:g}"


# ---------------------------------------------------------------------------
def build_pairs(meta, pairing):
    """[(index of the right channel, index of the left channel, name)] over the channels in meta."""
    idx = {nm: i for i, (_, nm) in enumerate(meta)}
    pairs = []
    for i, (g, nm) in enumerate(meta):
        grp, ax = nm.split(".")
        if pairing == "tags":
            m = re.fullmatch(r"t(\d+)", grp)
            if not m or int(m.group(1)) > 9:
                continue
            partner = f"t{int(m.group(1)) + 9}.{ax}"
        else:
            m = re.fullmatch(r"R(\d+)", grp)
            if not m:
                continue
            partner = f"L{m.group(1)}.{ax}"
        if partner in idx:
            pairs.append((i, idx[partner], f"{grp}|{partner.split('.')[0]}.{ax}"))
    return pairs


def session_of(name):
    return "dated" if "11_23_2026" in name else "undated"


def session_baseline(data, classes):
    """Subtract each session's mean 'none' log-power (other recordings only) from every segment's spectrogram."""
    none_i = classes.index("none") if "none" in classes else None
    if none_i is None:
        raise SystemExit("--session_baseline needs a 'none' class")
    recs = []
    for sp, d in data.items():
        if not d:
            continue
        for r, nm in enumerate(d["names"]):
            m = d["rec"] == r
            if m.any():
                recs.append((sp, r, session_of(nm), int(d["y"][m][0]) == none_i,
                             d["logp"][torch.from_numpy(m)].mean(0)))
    for sp, d in data.items():
        if not d:
            continue
        base = torch.zeros_like(d["logp"])
        for r, nm in enumerate(d["names"]):
            m = torch.from_numpy(d["rec"] == r)
            if not m.any():
                continue
            ref = [x[4] for x in recs if x[2] == session_of(nm) and x[3] and not (x[0] == sp and x[1] == r)]
            if not ref:
                raise SystemExit(f"--session_baseline: no other 'none' recording in session {session_of(nm)}")
            base[m] = torch.stack(ref).mean(0)
        d["logp"] = d["logp"] - base


# ---------------------------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, n_freq, width, emb):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, (5, 3), padding=(2, 1)), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d((2, 1)))
        self.conv = nn.Sequential(block(1, width), block(width, 2 * width), block(2 * width, 2 * width))
        self.fc = nn.Linear(2 * width * (n_freq // 8), emb)

    def forward(self, x):                                # (B, 1, F, T)
        return self.fc(self.conv(x).mean(-1).flatten(1))


class PairNet(nn.Module):
    def __init__(self, n_pairs, n_freq, n_cls, width=8, emb=16, proj=8, dropout=0.3):
        super().__init__()
        self.enc = Encoder(n_freq, width, emb)
        self.pos = nn.Parameter(torch.zeros(n_pairs, emb))
        self.proj = nn.Sequential(nn.Linear(2 * emb, proj), nn.ReLU())
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(n_pairs * proj, n_cls)
        self.n_pairs = n_pairs

    def forward(self, x):                                # (B, 2, P, F, T): side 0 = right, side 1 = left
        B, _, P, F, Tn = x.shape
        h = self.enc(x.reshape(B * 2 * P, 1, F, Tn)).reshape(B, 2, P, -1) + self.pos
        D, Ssum = h[:, 0] - h[:, 1], h[:, 0] + h[:, 1]
        z = self.proj(torch.cat([D, Ssum], -1))          # (B, P, proj)
        return self.head(self.drop(z.flatten(1)))


def augment(x, pair_p, fmask, noise=0.05):
    B, _, P, F, _ = x.shape
    if pair_p > 0:
        x = x * (torch.rand(B, 1, P, 1, 1, device=x.device) >= pair_p).float()
    if fmask > 0:
        w = torch.randint(0, fmask + 1, (B,), device=x.device)
        s = (torch.rand(B, device=x.device) * (F - w)).long()
        i = torch.arange(F, device=x.device)[None, :]
        m = (i >= s[:, None]) & (i < (s + w)[:, None])
        x = x.masked_fill(m[:, None, None, :, None], 0.0)
    return x + noise * torch.randn_like(x)


@torch.no_grad()
def predict(model, X, device, bs=128):
    model.eval()
    return torch.cat([model(X[i:i + bs].to(device)).cpu() for i in range(0, len(X), bs)])


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir")
    p.add_argument("--split_file")
    p.add_argument("--test", choices=list(T.TESTS), default="angle")
    p.add_argument("--target", choices=T.TARGETS)
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--test_frac", type=float, default=0.15)
    p.add_argument("--pairing", choices=["tags", "panels"], default="tags",
                   help="tags: right tag k with left tag k+9 (default); panels: R1-L1, R2-L2, R3-L3")
    p.add_argument("--drop_tags", default="0,7,9,10,20")
    p.add_argument("--seg_len", type=int, default=260)
    p.add_argument("--win", type=int, default=130)
    p.add_argument("--hop", type=int, default=26)
    p.add_argument("--fmax", type=float, default=32.0)
    p.add_argument("--max_missed", type=float, default=0.1)
    p.add_argument("--freq_only", action="store_true")
    p.add_argument("--session_baseline", action="store_true")
    p.add_argument("--mirror_aug", action="store_true")
    p.add_argument("--balance_classes", action="store_true")
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--emb", type=int, default=16)
    p.add_argument("--proj", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--pair_dropout", type=float, default=0.15)
    p.add_argument("--fmask", type=int, default=8)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="CNN_11_30/pair")
    args = p.parse_args()
    if bool(args.data_dir) == bool(args.split_file):
        p.error("give exactly one of --data_dir or --split_file")
    args.target = args.target or T.TESTS[args.test][0]
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    drop = {int(x) for x in args.drop_tags.split(",") if x.strip()}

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
    classes = T.configure_heads([args.target], sets["train"])[0]["names"]
    print(f"Head: {args.target}, classes: {', '.join(classes)}")

    # one channel group per tag (pairs are formed from the single tags) or per panel
    if args.pairing == "tags":
        import pandas as _pd
        per_file = []
        for f in [f for fs in sets.values() if fs for f in fs]:
            cols = _pd.read_csv(f, nrows=0).columns
            have = {}
            for c in cols:
                m = S.TAG_RE.match(c)
                if m:
                    have.setdefault(int(m.group(2)), set()).add(m.group(3))
            per_file.append({t for t, ax in have.items() if ax >= set("xyz")})
        every = set().union(*per_file) - drop
        tags = sorted(set.intersection(*per_file) - drop)       # only tags that exist in EVERY recording
        lost = sorted(every - set(tags))
        if lost:
            print(f"Tags left out because some recordings have no columns for them: {lost} "
                  f"(a pair needs both its right and left tag, so their partners drop out of the pairs)")
        groups, gnames = [[t] for t in tags], [f"t{t}" for t in tags]
    else:
        groups, gnames = S.parse_groups(S.DEFAULT_GROUPS), S.DEFAULT_NAMES.split(":")
    larg = SimpleNamespace(inputs="tags", target=args.target, seg_len=args.seg_len, max_missed=args.max_missed)
    print(f"Reading recordings (segments of {args.seg_len} frames = {args.seg_len / T.FPS:.1f} s):")
    meta_ref = [None]
    raw = {k: (S.load_split(f, k, larg, groups, gnames, drop, classes, meta_ref) if f else None) for k, f in sets.items()}
    meta = meta_ref[0]
    pairs = build_pairs(meta, args.pairing)
    if not pairs:
        raise SystemExit("no left/right pairs found among the channels")
    print(f"{len(pairs)} pair-channels (right|left.axis): " + " ".join(n for _, _, n in pairs))

    df_hz = T.FPS / args.win
    n_freq = int(args.fmax / df_hz + 1e-9)
    n_freq -= n_freq % 8
    data = {}
    for k, d in raw.items():
        data[k] = None if d is None else {"logp": S.spectrogram(d["X"], args.win, args.hop, n_freq), "y": d["y"],
                                          "rec": d["rec"], "names": d["names"]}
    if args.session_baseline:
        session_baseline(data, classes)
        print("Session baseline: each segment has the mean 'none' log-power of its own session (other recordings) subtracted")
    if args.freq_only:
        for d in data.values():
            if d:
                d["logp"] = d["logp"].mean(-1, keepdim=True)
    tr = data["train"]
    mu = tr["logp"].mean((0, 3), keepdim=True)
    sd = tr["logp"].std((0, 3), keepdim=True).clamp_min(1e-6)
    ri = [r for r, _, _ in pairs]
    li = [l for _, l, _ in pairs]
    for d in data.values():
        if d:
            Z = (d["logp"] - mu) / sd
            d["X"] = torch.stack([Z[:, ri], Z[:, li]], 1)            # (N, 2, P, F, T)
    Tn = tr["X"].shape[-1]
    print(f"Input per segment: 2 sides x {len(pairs)} pair-channels x {n_freq} frequency bins ({df_hz:g}-{n_freq * df_hz:g} Hz) x {Tn} time step(s)")

    counts = np.bincount(tr["y"].numpy(), minlength=len(classes)).astype(float)
    print("Training segments: " + ", ".join(f"{c} {int(n)}" for c, n in zip(classes, counts)))
    w = torch.tensor(np.where(counts > 0, counts.sum() / (len(counts) * np.maximum(counts, 1)), 0.0),
                     dtype=torch.float32, device=device) if args.balance_classes else None
    mirror = torch.tensor([classes.index(mirror_label(c)) if mirror_label(c) in classes else i
                           for i, c in enumerate(classes)])

    model = PairNet(len(pairs), n_freq, len(classes), args.width, args.emb, args.proj, args.dropout).to(device)
    print(f"PairNet: {sum(q.numel() for q in model.parameters()):,} parameters, device={device}"
          + (", mirror augmentation" if args.mirror_aug else ""))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    Xtr, ytr = tr["X"], tr["y"]
    hist, best, best_ep, best_state = {"train": [], "val": []}, -1.0, 0, None
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), args.batch_size):
            b = perm[i:i + args.batch_size]
            if len(b) < 2:
                continue
            x, yb = Xtr[b].clone(), ytr[b].clone()
            if args.mirror_aug:
                sw = torch.rand(len(b)) < 0.5
                x[sw] = x[sw].flip(1)
                yb[sw] = mirror[yb[sw]]
            x = augment(x.to(device), args.pair_dropout, args.fmask)
            loss = nn.functional.cross_entropy(model(x), yb.to(device), weight=w)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        s_tr = S.scores(predict(model, Xtr, device), ytr, len(classes))
        msg = f"epoch {ep:3d}/{args.epochs}  train CE {s_tr['ce']:.4f} acc {s_tr['acc']:.1%} bal {s_tr['bacc']:.1%}"
        score = s_tr["bacc"]
        hist["train"].append(s_tr["bacc"])
        if data["val"]:
            v = data["val"]
            s_va = S.scores(predict(model, v["X"], device), v["y"], len(classes))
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
    torch.save({"model": best_state, "classes": classes, "pairs": pairs, "mu": mu, "sd": sd, "args": vars(args)},
               f"{base}.pt")

    print(f"\nFinal scores of the saved model (epoch {best_ep}):")
    logits, final = {}, {}
    for k, d in data.items():
        if not d:
            continue
        logits[k] = predict(model, d["X"], device)
        final[k] = S.scores(logits[k], d["y"], len(classes))
        r = final[k]
        print(f"  {k:5s} CE {r['ce']:.4f} acc {r['acc']:.1%} bal {r['bacc']:.1%}")
        if k != "train":
            T.print_confusion(r["cm"], classes, f"{args.target} confusion matrix ({k})")
    for k in logits:
        S.recording_report(logits[k], data[k]["y"], data[k]["rec"], data[k]["names"], classes, k,
                           only_below=0.9 if k == "train" else None)

    # what it relies on: set a part of the input to the training average (0 after standardising)
    shown = [s for s in ("val", "test") if data.get(s)]
    base_b = {s: S.scores(predict(model, data[s]["X"], device), data[s]["y"], len(classes))["bacc"] for s in shown}
    print("\nWhat the network relies on: balanced accuracy when that part of the input is set to the training average")
    print(f"  {'part':22s}" + "".join(f"{s + ' bal':>12s}{'drop':>8s}" for s in shown))
    print(f"  {'(nothing set)':22s}" + "".join(f"{100 * base_b[s]:11.1f}%{'':>8s}" for s in shown))
    parts = [(f"{lo:g}-{min(hi, 32):g} Hz", ("f", [i for i in range(n_freq) if lo <= (i + 1) * df_hz < hi]))
             for lo, hi in BANDS]
    for ax in "xyz":
        parts.append((f"axis {ax}", ("p", [j for j, (_, _, n) in enumerate(pairs) if n.endswith("." + ax)])))
    for pn in dict.fromkeys(n.rsplit(".", 1)[0] for _, _, n in pairs):
        parts.append((f"pair {pn}", ("p", [j for j, (_, _, n) in enumerate(pairs) if n.startswith(pn + ".")])))
    parts.append(("right side only zeroed", ("s", [0])))
    parts.append(("left side only zeroed", ("s", [1])))
    for name, (kind, ids) in parts:
        line = f"  {name:22s}"
        for s in shown:
            X2 = data[s]["X"].clone()
            if kind == "f":
                X2[:, :, :, ids, :] = 0.0
            elif kind == "p":
                X2[:, :, ids] = 0.0
            else:
                X2[:, ids] = 0.0
            b = S.scores(predict(model, X2, device), data[s]["y"], len(classes))["bacc"]
            line += f"{100 * b:11.1f}%{100 * (base_b[s] - b):+8.1f}"
        print(line)

    try:
        S.plot_curve(hist, f"{base}_curve.png")
        shown_split = "test" if "test" in final else "val"
        S.plot_confusion(final[shown_split]["cm"], classes, f"{shown_split}: balanced {100 * final[shown_split]['bacc']:.1f}%",
                         f"{base}_confusion.png")
        print(f"\nSaved {base}.pt, {base}_split.json, {base}_curve.png, {base}_confusion.png")
    except ImportError:
        print("matplotlib not installed: skipped the plots")


if __name__ == "__main__":
    main()
