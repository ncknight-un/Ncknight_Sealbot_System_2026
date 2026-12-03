#!/usr/bin/env python3
"""
fft_panels.py - do the two whisker panels vibrate at different frequencies at different angles?

Reads every angle_to_head recording (tag_imu_to_flow_class CSV) in a folder, exported against live tag 20
(columns derived/tf[tag_20->tag_N]...; the older derived/tf[tag_N_zero->tag_N] columns work too), and for
each tag computes the power spectrum of its motion (Welch: --seg-s second Hann segments, 50 % overlap, each
segment linearly detrended, so the resting offset and slow drift are not counted). Segments that contain a
missed detection (more than 2 frames from a detected one) are skipped, never filled in.

  --signal translation   translation_mm x + y + z, mm²/Hz (default)
  --signal rotation      rotation as a rotation vector, x + y + z, deg²/Hz

Optional clean-up of flickering tags (both off by default, so old runs stay comparable):
  --spike-k K   also skip every segment that contains a frame-to-frame jump larger than K times the tag's
                typical (robust) jump, in any of x/y/z. Catches pose spikes that pass the seen flag; a
                single spike otherwise adds power at every frequency. K = 8 is a sensible start.
  --agg median  a panel's spectrum is the MEDIAN over its tags instead of the mean, so one glitchy tag
                cannot set the whole panel (with 1-2 tags there is no difference).
With --spike-k the report lists the tags whose segments were rejected most.

Each panel's spectrum is the mean over its tags (--groups, default "1-9:10-18" = right:left). Then:
  1. spectra by angle, per panel (and "none" = attachment not connected, dashed grey: the baseline)
  2. a heatmap per panel: log2 of each angle's spectrum over the baseline (none if recorded, else the
     median over all angles), so frequencies that rise or fall with the angle stand out
  3. peaks: frequencies where an angle's panel spectrum stands --peak-ratio x above the baseline
  4. per recording and panel: power in each band (--bands), the share of power in each band, the
     spectral centroid and the peak frequency; then, across recordings, a one-way F test per panel
     and metric: does it differ between angles more than between recordings of the same angle?
     "Different frequencies" shows up as band SHARES / centroid / peak frequency differing; "more
     vibration at the same frequencies" shows up as band POWER differing with the shares unchanged.
  5. asymmetry per band and angle, first half of the groups against the second half in order:
     right vs left; with --groups "1-3:4-6:7-9:10-12:13-15:16-18" --names "R1:R2:R3:L1:L2:L3", R1 vs L1 ...
  6. with 3+ groups (regions), _regions.png: band power of every group against the baseline, per angle,
     so you can see WHERE on the panels an angle changes the vibration

All from one day: a difference between angles can also come from anything else that changed between those
recordings. Flow-off recordings at each angle are the real control.

Usage:
    python fft_panels.py data_11_19_flow
    python fft_panels.py data_11_19_flow --signal rotation --seg-s 4 --out fft_11_19_rot
"""
from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

POSE_RE = re.compile(r"^(derived/tf\[[^\]]*?->tag_(\d+)\])\.(translation_mm\.[xyz]|rotation\.[xyzw])$")
# reference palette (validated colour-blind safe in plot_windows.py), fixed order; "none" is grey + dashed
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def parse_groups(text):
    out = []
    for part in text.split(":"):
        g = set()
        for item in part.split(","):
            item = item.strip()
            if "-" in item:
                lo, hi = item.split("-")
                g |= set(range(int(lo), int(hi) + 1))
            elif item:
                g.add(int(item))
        out.append(g)
    return out


def angle_key(a):
    try:
        return (0, float(a))
    except ValueError:
        return (1, 0.0)


def label_mode(df, col):
    v = df[col].astype(str).str.strip().str.lower()
    v = v[(v != "") & (v != "nan")]
    return v.mode().iat[0] if len(v) else ""


def rotvec_deg(q):
    """(n,4) xyzw near identity -> (n,3) rotation vector, degrees (NaN rows stay NaN)."""
    q = q * np.where(q[:, 3:4] < 0, -1.0, 1.0)
    v = q[:, :3]
    s = np.linalg.norm(v, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ang = 2 * np.arctan2(s, q[:, 3])
        out = np.where(s[:, None] > 1e-12, v / s[:, None] * ang[:, None], 2 * v)
    return np.degrees(out)


def welch(x, valid, fs, nper):
    """Mean periodogram over 50 %-overlapping segments that are fully valid. (psd (nf,), n_segments)."""
    step = nper // 2
    win = np.hanning(nper)
    scale = 1.0 / (fs * np.sum(win ** 2))
    t = np.arange(nper)
    acc, n = None, 0
    for s in range(0, len(x) - nper + 1, step):
        if not valid[s:s + nper].all():
            continue
        seg = x[s:s + nper]
        seg = seg - np.polyval(np.polyfit(t, seg, 1), t)
        p = np.abs(np.fft.rfft(seg * win)) ** 2 * scale
        p[1:-1] *= 2
        acc = p if acc is None else acc + p
        n += 1
    return (acc / n if n else None), n


def count_segments(valid, nper):
    """How many 50 %-overlapping segments are fully valid."""
    step = nper // 2
    return sum(bool(valid[s:s + nper].all()) for s in range(0, len(valid) - nper + 1, step))


def spike_mask(xs, valid, k):
    """Samples next to a jump larger than k x the robust typical jump (any axis). xs: list of (n,) arrays."""
    bad = np.zeros(len(valid), bool)
    vd = valid[1:] & valid[:-1]
    for x in xs:
        d = np.abs(np.diff(x))
        if vd.sum() < 10:
            continue
        sig = 1.4826 * np.median(d[vd])
        if sig <= 0:
            continue
        jump = vd & (d > k * sig)
        bad[:-1] |= jump
        bad[1:] |= jump
    return bad


def recording_spectra(path, signal, nper, min_seen, spike_k=0.0):
    """{tag: psd}, fs, freqs, info for one CSV."""
    df = pd.read_csv(path)
    t = pd.to_numeric(df["t_s"], errors="coerce").to_numpy()
    dt = np.nanmedian(np.diff(t))
    fs = 1.0 / dt
    tags = {}
    for c in df.columns:
        m = POSE_RE.match(c)
        if m:
            tags.setdefault(int(m.group(2)), m.group(1))
    grid = np.arange(t[0], t[-1] + 1e-9, dt)
    out, seen_frac, spiky = {}, {}, {}
    for n, base in tags.items():
        if signal == "translation":
            v = np.stack([pd.to_numeric(df[f"{base}.translation_mm.{a}"], errors="coerce") for a in "xyz"], 1)
        else:
            q = np.stack([pd.to_numeric(df[f"{base}.rotation.{a}"], errors="coerce") for a in "xyzw"], 1)
            v = rotvec_deg(q)
        ok = np.isfinite(v).all(1)
        if f"{base}.seen" in df.columns:
            ok &= pd.to_numeric(df[f"{base}.seen"], errors="coerce").fillna(0).to_numpy() > 0.5
        seen_frac[n] = float(ok.mean())
        if ok.mean() < min_seen or ok.sum() < nper:
            continue
        # onto a uniform time grid (dropped camera frames), valid only near a detected frame
        j =np.clip(np.searchsorted(t[ok], grid), 1, ok.sum() - 1)
        near = np.minimum(np.abs(grid - t[ok][j]), np.abs(grid - t[ok][j - 1]))
        valid = near <= 2.5 * dt
        xgs = [np.interp(grid, t[ok], v[ok, k]) for k in range(3)]
        if spike_k > 0:
            n0 = count_segments(valid, nper)
            valid = valid & ~spike_mask(xgs, valid, spike_k)
            spiky[n] = (1.0 - count_segments(valid, nper) / n0) if n0 else np.nan
        psd, nseg = None, 0
        for k in range(3):
            xg = xgs[k]
            p, nseg = welch(xg, valid, fs, nper)
            if p is None:
                break
            psd = p if psd is None else psd + p
        if psd is not None:
            out[n] = (psd, nseg)
    freqs = np.fft.rfftfreq(nper, 1.0 / fs)
    info = {"angle": label_mode(df, "angle_to_head"), "fs": fs, "seen": seen_frac, "spiky": spiky,
            "test": label_mode(df, "test") if "test" in df.columns else ""}
    return out, freqs, info


def peaks_above(f, psd, base, ratio, fmin):
    r = psd / base
    idx = [i for i in range(1, len(f) - 1) if f[i] >= fmin and r[i] >= ratio
           and psd[i] >= psd[i - 1] and psd[i] >= psd[i + 1]]
    return sorted(idx, key=lambda i: -r[i])


def f_test(groups):
    """One-way F over angle groups (lists of per-recording values). (F, p, eta²) or Nones."""
    groups = [np.asarray([x for x in g if np.isfinite(x)]) for g in groups]
    groups = [g for g in groups if len(g)]
    if len(groups) < 2 or sum(len(g) for g in groups) - len(groups) < 1:
        return None, None, None
    allv = np.concatenate(groups)
    if np.ptp(allv) <= 1e-9 * max(1.0, float(np.abs(allv).max())):   # all equal (e.g. every peak in one bin)
        return None, None, None
    gm = allv.mean()
    ssb = sum(len(g) * (g.mean() - gm) ** 2 for g in groups)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
    dfb, dfw = len(groups) - 1, len(allv) - len(groups)
    if ssw <= 1e-12 * (ssb + ssw):     # no spread inside the groups
        return (np.inf, 0.0, 1.0) if ssb > 0 else (None, None, None)
    F = (ssb / dfb) / (ssw / dfw)
    try:
        from scipy.stats import f as fdist
        p = float(fdist.sf(F, dfb, dfw))
    except ImportError:
        p = None
    return float(F), p, float(ssb / (ssb + ssw))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir")
    ap.add_argument("--signal", choices=("translation", "rotation"), default="translation")
    ap.add_argument("--groups", default="1-9:10-18", help='tag groups, e.g. "1-9:10-18" (default)')
    ap.add_argument("--names", default="right:left", help="names of the groups (default right:left)")
    ap.add_argument("--exclude", default="0,20", help="tags left out (default 0,20)")
    ap.add_argument("--seg-s", type=float, default=2.0, help="Welch segment length, s (default 2: 0.5 Hz bins)")
    ap.add_argument("--fmin", type=float, default=0.5, help="lowest frequency analysed, Hz (default 0.5)")
    ap.add_argument("--bands", default="0.5-2,2-5,5-10,10-20,20-32", help="bands, Hz")
    ap.add_argument("--peak-ratio", type=float, default=3.0, help="peak must be this x the baseline (default 3)")
    ap.add_argument("--min-seen", type=float, default=0.5, help="skip a tag seen in less of a recording (0.5)")
    ap.add_argument("--spike-k", type=float, default=0.0,
                    help="skip segments with a frame-to-frame jump > K x the tag's robust typical jump (0 = off; try 8)")
    ap.add_argument("--agg", choices=("mean", "median"), default="mean",
                    help="how a panel's tags are combined (default mean; median resists one glitchy tag)")
    ap.add_argument("--out", help="output prefix (default fft_<folder>_<signal>)")
    a = ap.parse_args()

    groups = parse_groups(a.groups)
    names = a.names.split(":")
    names += [f"group{i + 1}" for i in range(len(names), len(groups))]
    excl = {int(x) for x in a.exclude.split(",") if x.strip()}
    bands = [tuple(float(v) for v in b.split("-")) for b in a.bands.split(",")]
    folder = os.path.basename(os.path.normpath(a.data_dir))
    prefix = a.out or (f"fft_{folder}_{a.signal}" + ("" if len(groups) == 2 else f"_{len(groups)}groups"))
    unit = "mm²/Hz" if a.signal == "translation" else "deg²/Hz"

    files = sorted(glob.glob(os.path.join(a.data_dir, "**", "*.csv"), recursive=True))
    recs, freqs, fs0, ref_kind = [], None, None, set()
    for f in files:
        head = pd.read_csv(f, nrows=0).columns
        if "angle_to_head" not in head or "t_s" not in head:
            continue
        ref_kind |= {("tag_20" if "[tag_20->" in c else "zero" if "_zero->" in c else "other")
                     for c in head if POSE_RE.match(c)}
        # segment length from this file's frame rate
        fs = 1.0 / np.nanmedian(np.diff(pd.read_csv(f, usecols=["t_s"])["t_s"].to_numpy()))
        nper = int(round(a.seg_s * fs))
        spec, fr, info = recording_spectra(f, a.signal, nper, a.min_seen, a.spike_k)
        if info["test"] and info["test"] != "angle_to_head" or not info["angle"]:
            continue
        if freqs is None:
            freqs, fs0 = fr, fs
        elif len(fr) != len(freqs):
            print(f"  skipping {os.path.basename(f)}: different frame rate ({fs:.1f} Hz)")
            continue
        recs.append({"file": os.path.basename(f), **info, "spec": spec})
    if not recs:
        raise SystemExit(f"no angle_to_head recordings in {a.data_dir}")
    angles = sorted({r["angle"] for r in recs}, key=angle_key)
    baseline_from = "none" if "none" in angles else "median of all angles"
    fmask = (freqs >= a.fmin) & (freqs < freqs[-1])          # the Nyquist bin is left out

    try:
        import scipy  # noqa: F401
    except ImportError:
        print("note: scipy is not installed, so no p-values (pip install scipy)")
    lines = [f"FFT by panel - {folder}, {len(recs)} recordings, {a.signal} ({unit}), {fs0:.1f} fps, "
             f"{a.seg_s:g} s segments ({freqs[1]:.2f} Hz bins), tags excluded: {sorted(excl)}",
             f"tag columns: {', '.join(sorted(ref_kind))}  (tag_20 = measured against live tag 20)",
             "recordings per angle: " + ", ".join(f"{g}: {sum(r['angle'] == g for r in recs)}" for g in angles)]
    one = [g for g in angles if sum(r["angle"] == g for r in recs) == 1]
    if one:
        lines.append(f"angle(s) with ONE recording: {', '.join(one)} - their tests compare one recording against the "
                     "rest, so a difference may be that recording, not the angle")
    seen = pd.DataFrame([r["seen"] for r in recs]).mean().sort_index()
    low = [f"{n} ({100 * v:.0f}%)" for n, v in seen.items() if v < 0.8 and n not in excl]
    if low:
        lines.append("tags seen in under 80% of frames on average: " + ", ".join(low))

    if a.spike_k > 0:
        sp = pd.DataFrame([r["spiky"] for r in recs]).mean().sort_index()
        hi_ = [f"{n} ({100 * v:.0f}%)" for n, v in sp.items() if v >= 0.05 and n not in excl]
        lines.append(f"spike rejection (K = {a.spike_k:g}): share of otherwise usable segments skipped, on average"
                     + (", tags at 5% or more: " + ", ".join(hi_) if hi_ else ": no tag at 5% or more"))
    if a.agg == "median":
        lines.append("panels: median over their tags (not the mean)")

    # per recording, per panel: mean spectrum over the panel's tags
    for r in recs:
        r["panel"] = {}
        for gname, g in zip(names, groups):
            ps = [r["spec"][n][0] for n in g if n in r["spec"] and n not in excl]
            agg = np.median if a.agg == "median" else np.mean
            r["panel"][gname] = (agg(ps, 0), len(ps)) if ps else (None, 0)
    mean_spec = {}                                     # (panel, angle) -> mean over recordings (log-mean)
    for gname in names:
        for ang in angles:
            ps = [r["panel"][gname][0] for r in recs if r["angle"] == ang and r["panel"][gname][0] is not None]
            if ps:
                mean_spec[(gname, ang)] = np.exp(np.mean(np.log(np.maximum(ps, 1e-30)), 0))
    base = {}
    for gname in names:
        if "none" in angles and (gname, "none") in mean_spec:
            base[gname] = mean_spec[(gname, "none")]
        else:
            stack = [mean_spec[(gname, g)] for g in angles if (gname, g) in mean_spec]
            base[gname] = np.median(stack, 0) if stack else None

    # peaks
    lines.append(f"\n1. Peaks: frequencies where a panel's spectrum is >= {a.peak_ratio:g}x the baseline "
                 f"({baseline_from}); strongest first")
    for gname in names:
        for ang in angles:
            if (gname, ang) not in mean_spec or base[gname] is None or (ang == "none" and baseline_from == "none"):
                continue
            pk = peaks_above(freqs, mean_spec[(gname, ang)], base[gname], a.peak_ratio, a.fmin)
            txt = ", ".join(f"{freqs[i]:.1f} Hz ({mean_spec[(gname, ang)][i] / base[gname][i]:.1f}x)"
                            for i in pk[:4]) or "none above the threshold"
            lines.append(f"  {gname:6s} {ang:>6s}: {txt}")

    # per-recording metrics
    rows = []
    for r in recs:
        for gname in names:
            p, ntag = r["panel"][gname]
            if p is None:
                continue
            row = {"file": r["file"], "angle": r["angle"], "panel": gname, "tags": ntag}
            tot = np.trapezoid(p[fmask], freqs[fmask]) if hasattr(np, "trapezoid") else np.trapz(p[fmask], freqs[fmask])
            for lo, hi in bands:
                m = (freqs >= lo) & (freqs < hi)
                bp = float(np.sum(p[m]) * freqs[1])
                row[f"power_{lo:g}-{hi:g}"] = bp
                row[f"share_{lo:g}-{hi:g}"] = bp / tot if tot > 0 else np.nan
            row["centroid_hz"] = float(np.sum(freqs[fmask] * p[fmask]) / np.sum(p[fmask]))
            row["peak_hz"] = float(freqs[fmask][np.argmax(p[fmask])])
            row["total_power"] = float(tot)
            rows.append(row)
    met = pd.DataFrame(rows)
    met.to_csv(f"{prefix}_per_recording.csv", index=False)
    metrics = ([f"share_{lo:g}-{hi:g}" for lo, hi in bands] + ["centroid_hz", "peak_hz"]
               + [f"power_{lo:g}-{hi:g}" for lo, hi in bands])
    lines.append("\n2. Do angles differ more than recordings of the same angle? One-way F per panel "
                 "(recordings = samples; needs 2+ recordings for some angles).\n"
                 "   shares / centroid / peak = WHICH frequencies; power = HOW MUCH. eta² = share of the "
                 "spread explained by the angle. Means per angle in brackets.")
    for gname in names:
        lines.append(f"  {gname}:")
        sub = met[met.panel == gname]
        for mcol in metrics:
            vals = [sub[sub.angle == g][mcol].to_numpy() if mcol.startswith(("share", "centroid", "peak"))
                    else np.log10(np.maximum(sub[sub.angle == g][mcol].to_numpy(), 1e-30)) for g in angles]
            F, p, eta = f_test(vals)
            means = " ".join(f"{g}:{(np.mean(sub[sub.angle == g][mcol]) if len(sub[sub.angle == g]) else np.nan):.3g}"
                             for g in angles)
            if F is None:
                lines.append(f"    {mcol:18s} not testable (too few recordings, or no spread)   [{means}]")
            else:
                ps = f"p = {p:.3g}" if p is not None else ""
                flag = "  <-- differs" if p is not None and p < 0.01 else ""
                lines.append(f"    {mcol:18s} F = {F:7.2f}  {ps:12s} eta² = {eta:.2f}{flag}   [{means}]")

    # asymmetry: first half of the groups against the second half, in order (right:left -> right vs left;
    # R1:R2:R3:L1:L2:L3 -> R1 vs L1, R2 vs L2, R3 vs L3)
    k2 = len(names) // 2
    pairs = list(zip(names[:k2], names[k2:])) if len(names) % 2 == 0 else []
    asym = {}
    if pairs:
        lines.append("\n3. Asymmetry, (A - B) / (A + B) band power, mean over recordings (+1 = all on A)")
    for pa, pb in pairs:
        lines.append(f"  {pa} vs {pb}:")
        for ang in angles:
            vals = []
            for lo, hi in bands:
                c = f"power_{lo:g}-{hi:g}"
                a_ = met[(met.angle == ang) & (met.panel == pa)].set_index("file")[c]
                b_ = met[(met.angle == ang) & (met.panel == pb)].set_index("file")[c]
                j = a_.index.intersection(b_.index)
                vals.append(float(np.mean((a_[j] - b_[j]) / (a_[j] + b_[j]))) if len(j) else np.nan)
            asym[(pa, pb, ang)] = vals
            lines.append(f"    {ang:>6s}: " + "  ".join(f"{lo:g}-{hi:g} Hz {v:+.2f}" for (lo, hi), v in zip(bands, vals)))
    show = [g for g in angles if not (g == "none" and baseline_from == "none")]
    if not show:
        lines.append("\nOnly baseline (none) recordings so far: the spectra show the noise floor / natural vibration of "
                     "each group with no attachment. Peaks, tests and the comparison plots need angle recordings.")

    # ---- plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK})
    col = {}
    k = 0
    for g in angles:
        if g == "none":
            col[g] = "#8a8f98"
        else:
            col[g] = COLORS[k % len(COLORS)]
            k += 1
    angle_lbl = lambda g: g if g == "none" else f"{float(g):+g}°"     # noqa: E731
    saved = []

    def tags_of(gname):
        g = sorted(groups[names.index(gname)])
        return f"tag {g[0]}" if len(g) == 1 else f"tags {g[0]}-{g[-1]}"

    def clean(ax):
        ax.set_facecolor(SURFACE)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)

    # 1. spectra, one plot per group (rows of up to 3; with pairs: A groups on the top row, B below)
    ncol = k2 if pairs and k2 <= 4 else min(3, len(names))
    nrow = int(np.ceil(len(names) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(5.4 * ncol, 3.9 * nrow + 0.8), sharey=True, sharex=True,
                            facecolor=SURFACE, squeeze=False)
    for ax in axs.flat[len(names):]:
        ax.set_visible(False)
    for ax, gname in zip(axs.flat, names):
        clean(ax)
        for g in angles:
            if (gname, g) in mean_spec:
                ax.semilogy(freqs[fmask], mean_spec[(gname, g)][fmask], color=col[g], lw=2 if g != "none" else 1.6,
                            ls="--" if g == "none" else "-", label=angle_lbl(g))
        ax.set_title(f"{gname} ({tags_of(gname)})", loc="left")
        ax.grid(color=GRID, lw=0.8, which="both")
    for ax in axs[-1]:
        ax.set_xlabel("frequency [Hz]")
    for ax in axs[:, 0]:
        ax.set_ylabel(f"power [{unit}]")
    h, l = axs.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=max(len(l), 1), frameon=False)
    fig.suptitle(f"{folder}: whisker {a.signal} spectrum by angle (mean of each group's tags)", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(f"{prefix}_spectra.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    saved.append(f"{prefix}_spectra.png")

    # 2. each angle against the baseline, frequency by frequency, one heatmap per group
    if show:
        mats, lim = {}, 1.0
        for gname in names:
            if base[gname] is None:
                continue
            mats[gname] = np.array([np.log2(mean_spec[(gname, g)][fmask] / base[gname][fmask])
                                    if (gname, g) in mean_spec else np.full(fmask.sum(), np.nan) for g in show])
            if np.isfinite(mats[gname]).any():
                lim = max(lim, float(np.nanpercentile(np.abs(mats[gname]), 98)))
        fig, axs = plt.subplots(len(names), 1, figsize=(10, 0.9 + (0.32 * len(show) + 0.55) * len(names)),
                                facecolor=SURFACE, sharex=True, squeeze=False)
        axs = axs[:, 0]
        im = None
        df_ = freqs[1]
        for ax, gname in zip(axs, names):
            if gname not in mats:
                continue
            im = ax.imshow(mats[gname], aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest",
                           extent=(freqs[fmask][0] - df_ / 2, freqs[fmask][-1] + df_ / 2, len(show) - 0.5, -0.5))
            ax.set_yticks(range(len(show)), [angle_lbl(g) for g in show])
            ax.set_title(f"{gname} ({tags_of(gname)}): log2(power / {baseline_from})", loc="left", fontsize=10)
        axs[-1].set_xlabel("frequency [Hz]")
        if im is not None:
            cb = fig.colorbar(im, ax=list(axs), shrink=0.9, pad=0.02)
            cb.set_label("log2 ratio (+1 = twice the baseline)")
        fig.savefig(f"{prefix}_vs_baseline.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
        plt.close(fig)
        saved.append(f"{prefix}_vs_baseline.png")

    # 3. where: band power of every group against the baseline, one map per band (only with 3+ groups)
    if show and len(names) > 2:
        fig, axs = plt.subplots(1, len(bands), figsize=(2.3 * len(bands) + 1.5, 0.6 + 0.42 * len(show) + 1.2),
                                facecolor=SURFACE, sharey=True, squeeze=False)
        axs = axs[0]
        maps = []
        for lo, hi in bands:
            m = (freqs >= lo) & (freqs < hi)
            maps.append(np.array([[np.log2(mean_spec[(gn, g)][m].sum() / base[gn][m].sum())
                                   if (gn, g) in mean_spec and base[gn] is not None else np.nan
                                   for gn in names] for g in show]))
        lim2 = max(1.0, max(float(np.nanmax(np.abs(mp))) if np.isfinite(mp).any() else 0 for mp in maps))
        for ax, mp, (lo, hi) in zip(axs, maps, bands):
            im = ax.imshow(mp, cmap="RdBu_r", vmin=-lim2, vmax=lim2, aspect="auto")
            ax.set_xticks(range(len(names)), names, rotation=0)
            ax.set_yticks(range(len(show)), [angle_lbl(g) for g in show])
            ax.set_title(f"{lo:g}-{hi:g} Hz", fontsize=10)
            for (i, j), v in np.ndenumerate(mp):
                if np.isfinite(v) and abs(v) >= 0.5:
                    ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7,
                            color="white" if abs(v) > 0.6 * lim2 else INK)
        cb = fig.colorbar(im, ax=list(axs), shrink=0.9, pad=0.02)
        cb.set_label(f"log2(band power / {baseline_from})")
        fig.suptitle(f"Where each angle changes the vibration: band power of each group vs {baseline_from}",
                     x=0.01, y=1.04, ha="left")
        fig.savefig(f"{prefix}_regions.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
        plt.close(fig)
        saved.append(f"{prefix}_regions.png")

    # 4. asymmetry by band and angle, one plot per pair
    if pairs:
        fig, axs = plt.subplots(1, len(pairs), figsize=(6.4 * len(pairs) + 1.6, 4.4), facecolor=SURFACE,
                                sharey=True, squeeze=False)
        axs = axs[0]
        xs = np.arange(len(angles))
        for ax, (pa, pb) in zip(axs, pairs):
            clean(ax)
            for k, (lo, hi) in enumerate(bands):
                ax.plot(xs, [asym[(pa, pb, g)][k] for g in angles], marker="osD^v"[k % 5], ms=7, lw=2,
                        color=COLORS[k % len(COLORS)], label=f"{lo:g}-{hi:g} Hz")
            ax.axhline(0, color=INK2, lw=1, ls=":")
            ax.set_xticks(xs, [angle_lbl(g) for g in angles])
            ax.set_ylim(-1, 1)
            ax.set_xlabel("angle_to_head")
            ax.set_title(f"{pa} vs {pb}: ({pa} - {pb}) / ({pa} + {pb})", loc="left", fontsize=10)
            ax.grid(color=GRID, lw=0.8)
        axs[0].set_ylabel(f"asymmetry of {a.signal} power (+1 = all on the first)")
        axs[-1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.tight_layout()
        fig.savefig(f"{prefix}_asymmetry.png", dpi=150, facecolor=SURFACE)
        plt.close(fig)
        saved.append(f"{prefix}_asymmetry.png")

    lines.append(f"\nSaved {', '.join(saved)}, {prefix}_per_recording.csv, {prefix}_report.txt")
    text = "\n".join(lines)
    open(f"{prefix}_report.txt", "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
