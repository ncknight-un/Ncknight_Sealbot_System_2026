#!/usr/bin/env python3
"""
tag_audit.py - which tags are missing or poorly detected in a way that lines up with session or class?

A tag is a PROBLEM in a recording if its columns are absent, or it was seen in fewer than --min_seen of the frames.
For every tag (all of them, including ones you already excluded) it counts the problem recordings per session x class,
and runs a permutation test: if the problem recordings were scattered at random over the recordings, how often would
they line up with the session x class cells as strongly as they do? A small p means the pattern of missing / poorly
seen frames would act as a session or class label for a model that can see it (the seen flags, or a tag that is absent).

  python tag_audit.py data_flow
  python tag_audit.py data_flow --min_seen 0.9 --perm 2000 --already_excluded 0,7,9,10,20

Writes tag_audit.csv (one row per tag) and tag_audit_by_recording.csv (one row per recording and tag) in --out_dir.
Prints a table and a suggested --drop_tags line.

Rules used for the suggestion (stated, so you can disagree):
  KEEP    no problem recordings at all
  KEEP    a few problem recordings (up to --tolerate, default 2) spread over cells (p >= 0.01)
  DROP    p < 0.01: the problem recordings line up with session x class cells
  DROP    problem in more than --max_share (default 20%) of the recordings, whatever the pattern
Dropping is conservative: a dropped tag only costs you its signal; a kept tag with a pattern can give a false result.
"""
import argparse
import csv
import glob
import os
import re

import numpy as np
import pandas as pd

DATE_RE = r"(?<!\d)(?:0?[1-9]|1[0-2])_(?:0?[1-9]|[12]\d|3[01])_(?:\d{4}|\d{2})(?!\d)"
CLS_RE = r"_(n30deg|0deg|30deg|nm)_"
COL_RE = re.compile(r"^(derived/tf\[[^\]]*->tag_(\d+)\])\.translation_mm\.([xyz])$")


def scan(path):
    """{tag: seen fraction or None if absent} for one recording."""
    df = pd.read_csv(path)
    tags = {}
    for c in df.columns:
        m = COL_RE.match(c)
        if m:
            tags.setdefault(int(m.group(2)), {"base": m.group(1), "ax": set()})["ax"].add(m.group(3))
    out = {}
    for t, d in tags.items():
        if d["ax"] < set("xyz"):
            continue
        sc = d["base"] + ".seen"
        if sc in df.columns:
            out[t] = float(pd.to_numeric(df[sc], errors="coerce").fillna(0).gt(0.5).mean())
        else:
            out[t] = float(pd.to_numeric(df[d["base"] + ".translation_mm.x"], errors="coerce").notna().mean())
    return out


def chi2(flag, cell):
    s = 0.0
    p = flag.mean()
    if p in (0.0, 1.0):
        return 0.0
    for c in np.unique(cell):
        m = cell == c
        n, k = m.sum(), flag[m].sum()
        s += (k - n * p) ** 2 / (n * p * (1 - p))
    return s


def perm_p(flag, cell, n_perm, rng):
    obs = chi2(flag, cell)
    if obs == 0.0:
        return 1.0
    hits = sum(chi2(rng.permutation(flag), cell) >= obs - 1e-12 for _ in range(n_perm))
    return (1 + hits) / (n_perm + 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir")
    ap.add_argument("--min_seen", type=float, default=0.8, help="seen in fewer of the frames than this = problem (0.8)")
    ap.add_argument("--perm", type=int, default=2000)
    ap.add_argument("--tolerate", type=int, default=2)
    ap.add_argument("--max_share", type=float, default=0.2)
    ap.add_argument("--already_excluded", default="0,7,9,10,20")
    ap.add_argument("--out_dir", default=".")
    a = ap.parse_args()
    ex = {int(x) for x in a.already_excluded.split(",") if x.strip()}
    rng = np.random.default_rng(0)
    files = sorted(glob.glob(os.path.join(a.data_dir, "*.csv")))
    recs = []
    for f in files:
        cm = re.search(CLS_RE, os.path.basename(f))
        if not cm:
            continue
        dm = re.search(DATE_RE, os.path.basename(f))
        recs.append((os.path.basename(f), dm.group(0) if dm else "undated", cm.group(1), scan(f)))
    if not recs:
        raise SystemExit("no recordings with a class (n30deg / 0deg / 30deg / nm) in the name")
    alltags = sorted({t for r in recs for t in r[3]})
    sess = np.array([r[1] for r in recs])
    cls = np.array([r[2] for r in recs])
    cell = np.array([f"{s}|{c}" for s, c in zip(sess, cls)])
    print(f"{len(recs)} recordings, {len(set(sess))} sessions: {', '.join(sorted(set(sess)))}; classes: {', '.join(sorted(set(cls)))}")
    print(f"Problem = tag absent, or seen in under {a.min_seen:.0%} of frames.\n")
    rows, per_rec = [], []
    for t in alltags:
        frac = np.array([r[3].get(t, np.nan) for r in recs])
        absent = np.isnan(frac)
        flag = absent | (np.nan_to_num(frac, nan=0.0) < a.min_seen)
        for r, fr, fl in zip(recs, frac, flag):
            per_rec.append({"file": r[0], "session": r[1], "class": r[2], "tag": t, "absent": bool(np.isnan(fr)),
                            "seen_fraction": None if np.isnan(fr) else round(float(fr), 3), "problem": bool(fl)})
        n_prob = int(flag.sum())
        p_cell = perm_p(flag, cell, a.perm, rng) if n_prob else 1.0
        p_sess = perm_p(flag, sess, a.perm, rng) if n_prob else 1.0
        p_cls = perm_p(flag, cls, a.perm, rng) if n_prob else 1.0
        share = n_prob / len(recs)
        if n_prob == 0:
            verdict, why = "KEEP", "no problems"
        elif p_cell < 0.01 or p_sess < 0.01 or p_cls < 0.01:
            verdict, why = "DROP", "problems line up with session / class"
        elif share > a.max_share:
            verdict, why = "DROP", f"problem in {share:.0%} of recordings"
        elif n_prob <= a.tolerate:
            verdict, why = "KEEP", "a few scattered problems"
        else:
            verdict, why = "CHECK", f"{n_prob} problem recordings, no clear pattern: look at the cells"
        cells = ", ".join(f"{c} {int(flag[cell == c].sum())}/{int((cell == c).sum())}" for c in sorted(set(cell)) if flag[cell == c].any())
        rows.append(dict(tag=t, absent=int(absent.sum()), problem=n_prob, share=round(share, 3), p_session=round(p_sess, 4),
                         p_class=round(p_cls, 4), p_cell=round(p_cell, 4), verdict=verdict, why=why,
                         already_excluded=t in ex, cells=cells))
    print(f"{'tag':>3s} {'absent':>6s} {'problem':>7s} {'p sess':>7s} {'p class':>7s} {'p cell':>7s}  {'verdict':7s} note")
    for r in rows:
        note = r["why"] + ("  [already excluded]" if r["already_excluded"] else "")
        print(f"{r['tag']:3d} {r['absent']:6d} {r['problem']:7d} {r['p_session']:7.3f} {r['p_class']:7.3f} {r['p_cell']:7.3f}  {r['verdict']:7s} {note}")
        if r["cells"]:
            print(f"      problem recordings (session|class n/total): {r['cells']}")
    drop = sorted(ex | {r["tag"] for r in rows if r["verdict"] == "DROP"})
    check = [r["tag"] for r in rows if r["verdict"] == "CHECK" and r["tag"] not in drop]
    keep = [r["tag"] for r in rows if r["tag"] not in drop]
    print(f"\nSuggested: --drop_tags {','.join(map(str, drop))}")
    print(f"Tags kept: {keep}" + (f"   (look at these by hand: {check})" if check else ""))
    pairs = [(k, k + 9) for k in keep if k <= 9 and k + 9 in keep]
    print(f"Left/right pairs kept (right k | left k+9): {', '.join(f'{r}|{l}' for r, l in pairs) or 'none'}")
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "tag_audit.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    pd.DataFrame(per_rec).to_csv(os.path.join(a.out_dir, "tag_audit_by_recording.csv"), index=False)
    print(f"\nSaved {a.out_dir}/tag_audit.csv and tag_audit_by_recording.csv")


if __name__ == "__main__":
    main()
