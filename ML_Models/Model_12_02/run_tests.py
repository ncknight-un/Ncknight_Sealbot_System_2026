#!/usr/bin/env python3
"""
run_tests.py - run the whole test plan in a fixed order, one folder per test, each with a README saying how it was run.

    python run_tests.py DATA_DIR --out tests_12_03

writes
    tests_12_03/README.md              what the tests are, in which order, and how to read them (index of all tests)
    tests_12_03/_code/                 a copy of every script as it was when the tests ran (the tests run from this copy)
    tests_12_03/NN_name/README.md      question, data, exact commands, settings, code versions, outputs, results at a glance
    tests_12_03/NN_name/commands.sh    every command of that test, one per line (rerun any of them from inside the folder)
    tests_12_03/NN_name/logs/          the full output of every command
    tests_12_03/NN_name/status.json    ok / failed, start, duration

DATA_DIR holds the recordings of ALL sessions in one folder. A session is the date in the file name (MM_DD_YYYY);
names without a date count as the session 'undated'. Give each new recording day its own date in the file names.

Tests: 00 data check (setup) | 01 LSTM, random split | 02 LSTM, one session held out | 03 stacked CNN | 04 shared-encoder pair CNN

    --only 01 02      run only these tests (numbers)          --skip 00     leave these out
    --force           rerun tests that already finished       --quick       tiny settings, to check that everything runs
    --seeds 1 2 3     random seeds for the neural nets        --jobs 2      parallel LSTM runs in the sweeps
    --hidden 8 32 128 LSTM sizes                              --windows 1 2 4 8 16 32 64 128   LSTM windows (test 01)
    --windows_holdout 1 16 64   LSTM windows for test 02      --pair_extra "--session_baseline --mirror_aug"   options for test 04
    --dry_run         write the READMEs and commands, run nothing

Tests that already finished (status ok) are skipped, so an interrupted run continues where it stopped.
The scripts named in SCRIPTS must be in the same folder as this one.
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sessions_lib  # noqa: E402

SCRIPTS = ["train_lstm_flow.py", "train_cnn_spec.py", "train_cnn_pair.py", "window_sweep.py", "sessions_lib.py", "data_check.py"]
DROP = "0,7,9,10,20,8,16"   # default; changed with --drop_tags (set in main)
FILE_NOTES = {
    "results.csv": "one row per training run (input, window, seed, scores)",
    "window_sweep_accuracy.png": "the plot: test balanced accuracy against window length",
    "window_sweep_table.csv": "mean, spread and count over seeds for every input and window",
    "summary.csv": "one row per run: setting, seed, test loss, accuracy, balanced accuracy",
    "summary.txt": "the same as a table, mean over seeds",
    "summary.png": "balanced accuracy per setting, one dot per seed",
    "cv_results.csv": "every model combination: leave-one-recording-out, leave-one-group-out and hold-out-session scores",
    "report.txt": "the full text report",
    "features.csv": "the feature table (one row per recording)",
    "cv_summary.png": "all model combinations compared", "confusion_loro.png": "confusion matrix, leave one recording out",
    "top_features.png": "the strongest single features", "permutation_null.png": "scores with shuffled labels vs real",
    "headline_coefficients.png": "what the fixed-in-advance headline model weights",
    "models": "the fitted models (joblib files)", "runs": "one set of files per training run (model, split, curve, confusion)",
    "splits": "the split files used (which recordings were train, validation, test)",
    "commands.sh": "every command of this test", "status.json": "ok / failed and timing", "logs": "full output of every command",
    "data_posdiff": "copy of the recordings with pose and frame-to-frame change columns (made by window_sweep.py)",
    "data_posdiff_noseen": "the same without the detection flags",
    "fft_spectra.png": "power spectra by angle, per panel", "fft_vs_baseline.png": "heatmap: each angle's spectrum relative to the baseline",
    "fft_asymmetry.png": "right vs left panel band power by angle", "fft_per_recording.csv": "band power and peak frequency per recording",
    "size_sweep_accuracy.png": "accuracy at the best window against LSTM size, one line per input",
    "fft_report.txt": "the full text report (peaks, F tests, asymmetry)",
}

Q = {}  # filled below: per test metadata


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()[:10]


def sh(cmd):
    return " ".join(shlex.quote(str(c)) for c in cmd)


# ----------------------------------------------------------------------------- the plan
def plan(ctx):
    """List of tests. Each: id, folder, title, question, steps [(label, args, parse)], scripts, settings, read, caveats, glance."""
    D, seeds, quick = ctx["data"], ctx["seeds"], ctx["quick"]
    py = lambda script, *args: ["../_code/" + script, *map(str, args)]
    ep_l = ["--epochs", "2", "--patience", "2"] if quick else []
    ep_c = ["--epochs", "2", "--patience", "2"] if quick else []
    sess = sorted(ctx["sessions"])
    hid = ctx["hidden"] if not quick else ctx["hidden"][:2]
    win_mixed = ctx["windows"] if not quick else [1, 16]
    win_hold = ctx["windows_holdout"] if not quick else [1, 16]
    sd_l = seeds if not quick else [1]
    tests = []

    tests.append(dict(
        id="00", folder="00_data_check", title="Data check (setup, no model)",
        question="What is in the data: how many recordings per class and session, how the ROV moved in each class, and whether any day, "
                 "class or tag stands out before any model is trained?",
        steps=[("data_check", py("data_check.py", D, "--test", "angle", "--seg_len", 130), None)],
        scripts=["data_check.py"],
        settings=["Only recordings of the angle test are read.", "Segments of 130 frames (2 s) are counted."],
        read=["Section 1: segments per class. Section 2: ROV motion per class (should look alike). Section 3: tag offsets per day. Section 4: tags that are missed or glitch."],
        caveats=["Nothing is trained here."], glance=("logs/data_check.txt", 70)))

    lstm_common = [f"Windows (frames, 65 = 1 s): {' '.join(map(str, win_mixed))}.",
                   f"LSTM hidden sizes: {' '.join(map(str, hid))}. Dropout 0.3, input dropout 0.2, weight decay 1e-3, 40 epochs, patience 15, balanced classes, target angle_to_head, one layer.",
                   f"Seeds: {' '.join(map(str, sd_l))}.", f"Tags left out: {DROP}. Whisker input = translation x, y, z only.",
                   "Inputs compared: IMU only (baseline), pose (positions, resting position kept), pose + frame-to-frame change, change only, "
                   "change only without detection flags (dashed).",
                   "Frame-to-frame change is zero where a tag was not seen now or on the previous frame."]
    tests.append(dict(
        id="01", folder="01_lstm_mixed", title="LSTM: input x size x window, random split of the recordings",
        question="For the LSTM, which input carries the angle (IMU baseline, pose, pose + change, change only), how big does the network need "
                 "to be, and how long a window does it need, when training and test recordings come from the same sessions?",
        steps=[("lstm_sweep", py("window_sweep.py", D, "--out_dir", ".", "--hidden", *hid, "--windows", *win_mixed, "--seeds", *sd_l,
                                 "--jobs", ctx["jobs"], "--drop_tags", DROP, *ep_l), None)],
        scripts=["window_sweep.py", "train_lstm_flow.py", "sessions_lib.py"],
        settings=lstm_common + ["Each seed is a different random split of the recordings by whole recording; the same seed gives the same split for every input, size and window."],
        read=["window_sweep_accuracy.png: one row per LSTM size, one line per input; thin bars span the lowest to highest seed; dashed grey = chance (25%).",
              "size_sweep_accuracy.png: accuracy at each input's best window against LSTM size (flat = a bigger network does not help).",
              "The IMU-only line is the control: it should stay near chance. If pose is high from window 1 on, the information is in where the whiskers sit, not in how they move."],
        caveats=["Recordings of the same session are in training and test, so a high score here does not show that a new session will work (test 02)."],
        glance=("logs/lstm_sweep.txt", 60)))

    tests.append(dict(
        id="02", folder="02_lstm_holdout_session", title="LSTM: input x size x window, one whole session held out",
        question="Do the LSTM results of test 01 survive on a recording session the model never saw?",
        steps=[("lstm_sweep_holdout", py("window_sweep.py", D, "--out_dir", ".", "--transfer", "--hidden", *hid, "--windows", *win_hold, "--seeds", *sd_l,
                                         "--jobs", ctx["jobs"], "--drop_tags", DROP, *ep_l), None)],
        scripts=["window_sweep.py", "train_lstm_flow.py", "sessions_lib.py"],
        settings=["For each session in turn: train on all the others, test on it. Validation recordings (2 per class) come from the training sessions only.",
                  f"Windows (frames): {' '.join(map(str, win_hold))}; sizes {' '.join(map(str, hid))}; seeds {' '.join(map(str, sd_l))} (they change only the training start, the split is fixed).",
                  "Other settings as test 01."],
        read=["One column per held-out session. Near 25% = the model does not work on a new session; exactly 25.0% in every run = it gives one answer for every input.",
              "Compare each cell with the same cell in test 01: the gap is how much of test 01 was session-specific."],
        caveats=["Each held-out session has only a few recordings per class, so scores are noisy; look at the pattern across sizes and windows, not single cells.",
                 "Hold-out needs at least two sessions."], glance=("logs/lstm_sweep_holdout.txt", 60)))

    def cnn_steps(script, extra, name):
        steps = []
        base = ["--test", "angle", "--target", "angle_to_head", "--balance_classes", "--drop_tags", DROP, *extra, *ep_c]
        for sd in sd_l:
            steps.append((f"{name}_mixed_s{sd}", py(script, "--data_dir", D, *base, "--seed", sd, "--out", f"runs/mixed_s{sd}"), ("mixed", sd)))
        for s_ in sess:
            for sd in sd_l:
                steps.append((f"{name}_holdout_{s_}_s{sd}", py(script, "--split_file", f"splits/holdout_{s_}.json", *base, "--seed", sd,
                                                                "--out", f"runs/holdout_{s_}_s{sd}"), (f"holdout_{s_}", sd)))
        return steps

    spec_common = ["Spectrograms of 2 s windows (0.5 Hz bins, 0.5-32 Hz, hop 26 frames) of 4 s segments, log power, each channel and frequency "
                   "standardised with the training data. The segment mean (resting position) is removed before the transform, so the model sees motion only.",
                   f"Tags left out: {DROP}. Segments with any tag missed in more than 10% of its frames are left out (the run output says how many).",
                   f"Seeds: {' '.join(map(str, sd_l))}. For the mixed split each seed is a different random split; the hold-out runs use a fixed split.",
                   "Balanced classes, class-weighted loss, AdamW, best validation epoch kept."]
    tests.append(dict(
        id="03", folder="03_cnn_stacked", title="Stacked spectrogram CNN (motion only)",
        question="Reading the six panels' motion as spectrograms stacked as image channels of one CNN, can the angle be recognised from motion "
                 "alone, within the data and on a held-out session?",
        steps=cnn_steps("train_cnn_spec.py", [], "cnn_stacked"), scripts=["train_cnn_spec.py", "train_lstm_flow.py", "sessions_lib.py"],
        settings=["Channels: mean translation of each panel group (R1 R2 R3 L1 L2 L3) x axes x, y, z = 18 channels, stacked.", *spec_common,
                  "No resting-position input."],
        read=["summary.png: one dot per seed for the random split and for each held-out session; dashed line = chance (25%).",
              "A big gap between the random split and a held-out session means the model used session-specific information."],
        caveats=["Check how many test segments each class has (run logs): a class with one test segment cannot be judged."],
        glance=("summary.txt", 30), cnn=True))

    pair_extra = ctx["pair_extra"]
    tests.append(dict(
        id="04", folder="04_cnn_shared_encoder", title="Shared-encoder pair CNN (right vs mirrored left)",
        question="Does a CNN that encodes every tag with the same small encoder and compares each right tag with its left mirror partner "
                 "read the angle better than the stacked CNN, within the data and on a held-out session?",
        steps=cnn_steps("train_cnn_pair.py", pair_extra, "cnn_pair"), scripts=["train_cnn_pair.py", "train_cnn_spec.py", "train_lstm_flow.py", "sessions_lib.py"],
        settings=["One small CNN with weights shared across tags, axes and sides encodes each tag's spectrogram; right tag k and left tag k+9 are compared as a difference and a sum.",
                  *spec_common, f"Extra options: {' '.join(pair_extra) if pair_extra else 'none (no session reference, no mirror augmentation)'}."],
        read=["Compare with test 03 setting by setting (summary.txt). The per-run logs list which bands, axes, pairs and sides the model relied on."],
        caveats=["As test 03."], glance=("summary.txt", 30), cnn=True))
    return tests


# ----------------------------------------------------------------------------- running and writing
def parse_test(text):
    m = re.findall(r"^\s+test\s+CE\s+([\d.]+)\s+acc\s+([\d.]+)%\s+bal\s+([\d.]+)%", text, re.M)
    return tuple(map(float, m[-1])) if m else None


def summarize_cnn(folder, rows):
    import csv
    import numpy as np
    with open(os.path.join(folder, "summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["setting", "seed", "test_ce", "test_acc_pct", "test_bal_pct"])
        w.writerows(rows)
    settings = list(dict.fromkeys(r[0] for r in rows))
    lines = [f"{'setting':32s} {'mean bal %':>10s} {'min':>6s} {'max':>6s}  runs", ""]
    for st in settings:
        v = [r[4] for r in rows if r[0] == st and r[4] == r[4]]
        lines.append(f"{st:32s} {np.mean(v) if v else float('nan'):10.1f} {min(v) if v else float('nan'):6.1f} "
                     f"{max(v) if v else float('nan'):6.1f}  {len(v)}/{sum(r[0] == st for r in rows)}")
    lines += ["", "Test balanced accuracy in %; chance is 25% for four classes. 'mixed' = random split of the recordings; "
              "'holdout_<session>' = trained on the other sessions."]
    open(os.path.join(folder, "summary.txt"), "w").write("\n".join(lines) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(1.6 * len(settings) + 2, 4.2))
        for i, st in enumerate(settings):
            v = [r[4] for r in rows if r[0] == st and r[4] == r[4]]
            ax.scatter([i] * len(v), v, color="#257de0", s=28, zorder=3)
            if v:
                ax.hlines(np.mean(v), i - 0.25, i + 0.25, color="#191919", lw=2, zorder=4)
        ax.axhline(25, color="#b0b0b0", ls="--", lw=1)
        ax.text(-0.4, 26, "chance 25%", fontsize=8, color="#666666")
        ax.set_xticks(range(len(settings)))
        ax.set_xticklabels([s.replace("holdout_", "hold out\n") for s in settings], fontsize=8)
        ax.set_ylim(0, 100)
        ax.set_ylabel("test balanced accuracy [%]")
        ax.set_title("One dot per seed, bar = mean", fontsize=10, loc="left")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(folder, "summary.png"), dpi=150)
        plt.close(fig)
    except Exception as e:  # plot is a convenience only
        print("  (summary plot skipped:", e, ")")


def run_test(t, root, ctx, args):
    folder = os.path.join(root, t["folder"])
    os.makedirs(os.path.join(folder, "logs"), exist_ok=True)
    stp = os.path.join(folder, "status.json")
    if os.path.isfile(stp) and json.load(open(stp)).get("status") == "ok" and not args.force:
        print(f"[{t['id']}] {t['title']}: already done (use --force to rerun)")
        return json.load(open(stp))
    lines = ["#!/bin/sh", "# run from inside this folder: every command of this test, as it was run", f"cd \"$(dirname \"$0\")\""]
    for label, a, _ in t["steps"]:
        lines.append(sh([sys.executable, *a]))
    open(os.path.join(folder, "commands.sh"), "w").write("\n".join(lines) + "\n")
    st = {"status": "not run", "started": None, "seconds": 0, "steps": []}
    if t.get("manual"):
        st["status"] = "manual (not run by this script)"
    elif args.dry_run:
        st["status"] = "dry run"
    else:
        # hold-out split files and any other per-test inputs
        if t.get("cnn"):
            sessions_lib.make_holdout_splits(ctx["data"], [ctx["data"]], os.path.join(folder, "splits"))
        st["started"] = datetime.datetime.now().isoformat(timespec="seconds")
        t0 = time.time()
        rows, failed = [], None
        print(f"[{t['id']}] {t['title']}: {len(t['steps'])} command(s)")
        for k, (label, a, tag) in enumerate(t["steps"], 1):
            ts = time.time()
            with open(os.path.join(folder, "logs", label + ".txt"), "w") as fh:
                fh.write("$ " + sh([sys.executable, *a]) + "\n\n")
                fh.flush()
                rc = subprocess.run([sys.executable, *a], cwd=folder, stdout=fh, stderr=subprocess.STDOUT).returncode
            st["steps"].append({"step": label, "returncode": rc, "seconds": round(time.time() - ts, 1)})
            msg = f"  [{k}/{len(t['steps'])}] {label}: "
            if tag is not None:
                r = parse_test(open(os.path.join(folder, "logs", label + ".txt")).read())
                rows.append((tag[0], tag[1], *(r if r else (float("nan"),) * 3)))
                msg += f"test bal {r[2]:.1f}%" if r else "no test score found"
            else:
                msg += "ok" if rc == 0 else f"FAILED (exit {rc}), see {t['folder']}/logs/{label}.txt"
            if tag is not None and rc != 0:
                msg += f" (exit {rc})"
            print(msg + f"  [{time.time() - ts:.0f} s]")
            if rc != 0 and failed is None:
                failed = label
        if t.get("cnn") and rows:
            summarize_cnn(folder, rows)
        st["seconds"] = round(time.time() - t0, 1)
        st["status"] = "ok" if failed is None else f"failed at {failed}"
    json.dump(st, open(stp, "w"), indent=1)
    return st


def listing(folder):
    out = []
    for n in sorted(os.listdir(folder)):
        if n in ("README.md",):
            continue
        out.append(f"- `{n}{'/' if os.path.isdir(os.path.join(folder, n)) else ''}`" + (f": {FILE_NOTES[n]}" if n in FILE_NOTES else ""))
    return out


def write_readme(t, root, ctx, st):
    folder = os.path.join(root, t["folder"])
    L = [f"# {t['id']} - {t['title']}", "", "## Question", "", t["question"], "", "## Status", "",
         f"- Result: **{st['status']}**" + (f", started {st['started']}, {st['seconds']:.0f} s" if st.get("started") else ""), ""]
    L += ["## Data", "", f"- Folder: `{ctx['data']}`  ({ctx['n_files']} angle recordings)",
          "- Sessions (the date in the file name; no date = 'undated'), recordings per class:", "",
          "| session | " + " | ".join(ctx["classes"]) + " | total |", "|---|" + "---|" * (len(ctx["classes"]) + 1)]
    for s_, fs in sorted(ctx["sessions"].items()):
        cnt = [sum(sessions_lib.class_of(f) == c for f in fs) for c in ctx["classes"]]
        L.append(f"| {s_} | " + " | ".join(map(str, cnt)) + f" | {len(fs)} |")
    L += ["", "- Splits are always by whole recording. Balanced accuracy is the average per-class recall, so chance is 25% with four classes.", ""]
    if t["steps"]:
        L += ["## How it was run", "", f"Run from inside this folder (`{t['folder']}/`), using the scripts copied into `../_code/`:", "", "```"]
        shown = t["steps"] if len(t["steps"]) <= 4 else t["steps"][:2]
        for _, a, _ in shown:
            L.append("python " + sh(a))
        if len(t["steps"]) > 4:
            L.append(f"# ... {len(t['steps']) - 2} more commands of the same form (other seeds / held-out sessions): see commands.sh")
        L += ["```", ""]
    elif t.get("manual"):
        L += ["## How it is run", "", "Manually; see the settings below.", ""]
    L += ["## Settings that matter", ""] + [f"- {s}" for s in t["settings"]] + [""]
    if t["scripts"]:
        L += ["## Code version", "", f"Python {platform.python_version()}. Scripts as copied into `../_code/` (first 10 characters of the md5):", ""]
        L += [f"- `{s}`: {md5(os.path.join(root, '_code', s))}" for s in t["scripts"] if os.path.isfile(os.path.join(root, "_code", s))]
        L += [""]
    outs = listing(folder)
    if outs:
        L += ["## Files in this folder", ""] + outs + [""]
    if t.get("glance") and st["status"] == "ok":
        fn, n = t["glance"][:2]
        marker = t["glance"][2] if len(t["glance"]) > 2 else None
        p = os.path.join(folder, fn)
        if os.path.isfile(p):
            txt = open(p, errors="replace").read().splitlines()
            if fn.startswith(("logs/window", "logs/lstm")):
                part, where = txt[-n:], "Last part"
            else:
                i0 = next((i for i, l in enumerate(txt) if marker and marker in l), 0)
                part, where = txt[i0:i0 + n], "Part"
            L += ["## Results at a glance", "", f"{where} of `{fn}`:", "", "```"] + part + ["```", ""]
    L += ["## How to read it", ""] + [f"- {s}" for s in t["read"]] + [""]
    L += ["## Caveats", ""] + [f"- {s}" for s in t["caveats"]] + [""]
    open(os.path.join(folder, "README.md"), "w").write("\n".join(L))


def write_index(root, tests, ctx, sts):
    L = ["# Test plan and results", "",
         f"Written {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} by `run_tests.py`. Data: `{ctx['data']}`.", "",
         "## Rules", "",
         "- One folder per test, numbered in the order the tests are meant to be discussed. Each folder's README says what was run, with which settings and code.",
         "- Settings are fixed in advance. If a test is changed after seeing its result, the change goes into a new numbered test, so the order of discovery stays visible.",
         "- A session is the date in the file name (no date = 'undated'). Every test that claims something about new data holds out a whole session.",
         "- Splits are by whole recording. Balanced accuracy (average per-class recall) has a chance level of 25% with four classes.",
         f"- Tags left out of every model: {DROP} (0 unreliable, 20 the fixed reference, 7, 9, 10 excluded earlier; 8 and 16 are missing from some recordings, and a missing tag would act as a session label).",
         "- The scripts used are in `_code/`, copied at the start of the run.", "",
         "## Order of the tests", "", "| # | Test | Question | Status |", "|---|---|---|---|"]
    for t in tests:
        L.append(f"| {t['id']} | [{t['title']}]({t['folder']}/README.md) | {t['question'].split('?')[0].strip()}? | {sts.get(t['id'], {}).get('status', '-')} |")
    L += ["", "## Why this order", "",
          "0. 00 only describes the data (counts, ROV motion, missing tags); nothing is trained.",
          "1. 01 asks what an LSTM can read from the data, and how big and how long-windowed it needs to be, with the IMU-only input as the control.",
          "2. 02 repeats 01 with a whole session held out, which is the test of whether it holds on new data.",
          "3. 03 and 04 test the two spectrogram CNNs (all channels stacked, and the shared-encoder left/right pair model), each on a random split and on every held-out session.",
          "", "## Rerunning", "", "```", f"python run_tests.py {ctx['data']} --out {os.path.basename(root)} --only 04 --force", "```", ""]
    open(os.path.join(root, "README.md"), "w").write("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir")
    ap.add_argument("--out", default="tests")
    ap.add_argument("--only", nargs="+", default=[])
    ap.add_argument("--skip", nargs="+", default=[])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--drop_tags", default=DROP, help="tags left out of every model (default 0,7,9,10,20,8,16)")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--hidden", type=int, nargs="+", default=[8, 32, 128], help="LSTM hidden sizes (default 8 32 128)")
    ap.add_argument("--windows", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128], help="LSTM windows, test 01")
    ap.add_argument("--windows_holdout", type=int, nargs="+", default=[1, 16, 64], help="LSTM windows, test 02")
    ap.add_argument("--pair_extra", default="", help='extra options for the pair CNN, e.g. "--session_baseline --mirror_aug"')
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    globals()["DROP"] = args.drop_tags
    data = os.path.abspath(args.data_dir)
    miss = [s for s in SCRIPTS if not os.path.isfile(os.path.join(HERE, s))]
    if miss:
        sys.exit("missing scripts next to run_tests.py: " + ", ".join(miss))
    sess = sessions_lib.list_sessions(data)
    if not sess:
        sys.exit(f"no angle recordings (names with n30deg / 0deg / 30deg / nm) in {data}")
    root = os.path.abspath(args.out)
    os.makedirs(os.path.join(root, "_code"), exist_ok=True)
    for s in SCRIPTS:
        shutil.copy2(os.path.join(HERE, s), os.path.join(root, "_code", s))
    classes = [c for c in ("n30deg", "0deg", "30deg", "nm")]
    ctx = dict(hidden=args.hidden, windows=args.windows, windows_holdout=args.windows_holdout, pair_extra=args.pair_extra.split(), data=data, seeds=args.seeds, quick=args.quick, jobs=args.jobs, sessions=sess, classes=classes,
               n_files=sum(map(len, sess.values())))
    if len(sess) < 2:
        print("note: only one session found; the hold-out-session parts (tests 02-04) need at least two sessions.")
    tests = plan(ctx)
    sts = {}
    for t in tests:
        if (args.only and t["id"] not in args.only) or t["id"] in args.skip:
            p = os.path.join(root, t["folder"], "status.json")
            if os.path.isfile(p):
                sts[t["id"]] = json.load(open(p))
            continue
        st = run_test(t, root, ctx, args)
        sts[t["id"]] = st
        write_readme(t, root, ctx, st)
    write_index(root, tests, ctx, sts)
    print(f"\nDone. Start with {os.path.join(root, 'README.md')}")


if __name__ == "__main__":
    main()
