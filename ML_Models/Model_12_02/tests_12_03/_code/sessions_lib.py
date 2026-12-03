"""
sessions_lib.py - how recordings are grouped into sessions, and hold-out-one-session split files.

A recording's SESSION is the date in its file name (MM_DD_YYYY, e.g. 11_23_2026). Recordings without a date in the
name all count as one session called 'undated'. Give every new session its own date in the file names.
"""
import json
import os
import random
import re

DATE_RE = r"(?<!\d)(?:0?[1-9]|1[0-2])_(?:0?[1-9]|[12]\d|3[01])_(?:\d{4}|\d{2})(?!\d)"
CLS_RE = r"_(n30deg|0deg|30deg|nm)_"


def session_of(name):
    m = re.search(DATE_RE, os.path.basename(name))
    return m.group(0) if m else "undated"


def class_of(name):
    m = re.search(CLS_RE, os.path.basename(name))
    return m.group(1) if m else None


def list_sessions(data_dir):
    """{session: [file names]} for the angle recordings (names that carry a class) in data_dir."""
    out = {}
    for f in sorted(os.listdir(data_dir)):
        if f.endswith(".csv") and class_of(f):
            out.setdefault(session_of(f), []).append(f)
    return out


def make_holdout_splits(data_dir, folders, out_dir, val_per_class=2, seed=1):
    """For every session S write a split file that trains on all other sessions and tests on S.
    Validation (val_per_class recordings per class) comes from the training sessions, so the test session is never
    used to pick an epoch. `folders` are the data folders the split files should point at (same file names in each).
    Returns {session: {folder: path}}."""
    sess = list_sessions(data_dir)
    if len(sess) < 2:
        raise SystemExit(f"need at least 2 sessions for hold-out tests, found {list(sess)}")
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for s in sess:
        train_pool = [f for t, fs in sess.items() if t != s for f in fs]
        rng = random.Random(seed)
        val = []
        for c in sorted({class_of(f) for f in train_pool}):
            fs = [f for f in train_pool if class_of(f) == c]
            rng.shuffle(fs)
            val += fs[:val_per_class]
        train = [f for f in train_pool if f not in val]
        paths[s] = {}
        for folder in folders:
            js = {"data_dir": os.path.abspath(folder), "seed": seed, "val_frac": 0.15, "test_frac": 0.15, "test": "angle",
                  "splits": {"train": sorted(train), "val": sorted(val), "test": sorted(sess[s])}}
            tag = "" if len(folders) == 1 else "_" + os.path.basename(os.path.abspath(folder))
            p = os.path.join(out_dir, f"holdout_{s}{tag}.json")
            json.dump(js, open(p, "w"), indent=1)
            paths[s][folder] = p
    return paths
