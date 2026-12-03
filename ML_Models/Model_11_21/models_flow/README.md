# Whisker flow-angle experiment: rebuilding `models_flow`

This covers the 11/19 data set: the `angle_to_head` test, `6p6slab` recordings, with tags measured against live tag 20. These steps regenerate the `models_flow` folder: the motion-only data copies, trained models, evaluation logs, FFT reports and plots.

## What you need first

- **bagsync v13**, the version with the live-reference export.
- **The scripts from `flow_11_19.zip`** in `~/Sealbot2.0/ML_Models/Model_11_21`:
  - `run_all.sh`
  - `fft_panels.py`
  - `transform_tags.py`
  - `train_lstm_flow.py`
  - `evaluate.py`
  - `plot_windows.py`
- **Python packages** in the `bagsync-venv`: numpy, pandas, matplotlib, torch and scipy. Scipy is what gives the p-values in the FFT reports:
  ```
  pip install scipy
  ```

## 1. Export every recording from bagsync

In the viewer:

1. Choose the export format **tag_imu_to_flow_class**.
2. In the label dialog, pick test **angle_to_head**.
3. Enter the angle and distance, or tick **Attachment not connected** for `none`.
4. Leave **tags measured against** on **live tag 20**, the default.

Save every CSV into `Model_11_21/data_11_19_flow/`.

The same export from the command line, for one recording (use your real distance):

```
python sync_export.py BAG --start 3.4 --stop 31.3 --format tag_imu_to_flow_class \
    --angle-to-head 30 --dist-to-head 0.066 --ref-tag 20 \
    -o ~/Sealbot2.0/ML_Models/Model_11_21/data_11_19_flow/sub5_30deg_6p6slab.csv
# attachment not connected:  --angle-to-head none   (dist_to_head is written as -1)
```

The 11/19 set has 30 recordings:

| Angle | Recordings |
|---|---|
| -30° | 6 |
| 0° | 8 |
| +30° | 8 |
| none | 8 |

## 2. Build `models_flow` (data copies, models, evaluations, plots)

Everything is written inside `models_flow/`, and the original data folder is never changed.

- **Tags left out:** 0, 7, 9 and 16. Tag 0 is unreliable, and tags 7, 9 and 16 dropped out often on 11/19.
- **Tag 20** is the reference, so it isn't in the files.

```
cd ~/Sealbot2.0/ML_Models/Model_11_21
mkdir -p models_flow
cp *.py run_all.sh models_flow/
cp -r data_11_19_flow models_flow/
cd models_flow
sed -i 's/^DROP_TAGS=.*/DROP_TAGS="0,7,9,16"/' run_all.sh
OUT=. ./run_all.sh data_11_19_flow 1 4 16 32 64 128
```

- **Copy the data, don't link it.** `run_all.sh` uses `find`, which doesn't look inside a linked folder, so a link gives "no CSV files".
- **If the run stops,** run the last line again. Finished models are skipped.
- **For a quicker pass,** put `EPOCHS=40` in front of the last line.

For every window length given, `run_all.sh` trains these models. All inputs are frame-to-frame changes, with rotation as rotation vectors and no seen flags.

| Model | Input |
|---|---|
| `diff_whiskers` | every whisker's own motion against tag 20 |
| `cmdiff_panel` | each whisker's motion minus its own panel's average (right = tags 1-9, left = tags 10-18) |
| `cmonly_panel` | only each panel's average motion (made-up tags 91 = right, 92 = left) |
| `imu` | IMU only: a control that should stay near chance (25 %) |

Model settings:

- 2-layer LSTM with 128 units
- dropout 0.2, input dropout 0.1
- up to 80 epochs, stopping early after 15 without improvement
- the split is by whole recording
- one prediction per non-overlapping window

## 3. FFT by region (rows of each panel)

Run these still inside `models_flow`. `run_all.sh` already made the two-panel FFT (right vs left); these add the six-region version, for translation and rotation:

```
python fft_panels.py data_11_19_flow --groups "1-3:4-6:7-9:10-12:13-15:16-18" \
    --names "R1:R2:R3:L1:L2:L3" --exclude 0,7,9,16,20
python fft_panels.py data_11_19_flow --groups "1-3:4-6:7-9:10-12:13-15:16-18" \
    --names "R1:R2:R3:L1:L2:L3" --exclude 0,7,9,16,20 --signal rotation
```

## 4. Per-recording check of the side signal

This prints the slow-motion (0.5-2 Hz) power of rows R2 and L1 for every recording, sorted by angle. The ratio L1 / R2 separates the side angles from the rest:

| Angle | L1 / R2 |
|---|---|
| -30° | 1.70-1.89 |
| +30° | 0.52-0.78 |
| 0° and none | 0.86-1.43 |

```
python - <<'EOF'
import pandas as pd
d = pd.read_csv('fft_data_11_19_flow_translation_6groups_per_recording.csv')
p = d.pivot_table(index='file', columns='panel', values='power_0.5-2')[['R2', 'L1']]
p['L1/R2'] = p.L1 / p.R2
p['angle'] = d.groupby('file').angle.first()
print(p.sort_values('angle').round(5).to_string())
EOF
```

## 5. Optional: rigid-tag control (recording conditions only)

Tag 0 is fixed to the rig, so a model on tag 0 alone can only read how noisy each recording was. Whisker results count as flow only to the extent that they beat this:

```
for W in 16 32; do
  R=results_data_11_19_flow_$W
  python train_lstm_flow.py --test angle --target angle_to_head --inputs tags \
    --drop_tags 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18 \
    --hidden 64 --layers 1 --dropout 0.2 --epochs 60 --patience 15 --seg_len $W \
    --data_dir data_11_19_flow_diff --out $R/tag0_control.pt > $R/tag0_control_train.txt 2>&1
  python evaluate.py --checkpoint $R/tag0_control.pt --split val test \
    > $R/tag0_control_eval.txt 2>&1
  grep -A2 "=== test" $R/tag0_control_eval.txt | tail -1
done
```

## What ends up in `models_flow/`

| File or folder | Contents |
|---|---|
| `data_11_19_flow/` | copy of the exported recordings (input) |
| `data_11_19_flow_diff/`, `_cmdiff_panel/`, `_cmonly_panel/` | motion-only copies the models train on |
| `results_data_11_19_flow_<W>/` | for each window W: `<model>.pt`, `_split.json`, `_train.txt` and `_eval.txt` (accuracy, confusion matrix, results per recording) |
| `windows_data_11_19_flow_test*.png` / `.csv` | per-class recall and balanced accuracy vs window length (test) |
| `windows_data_11_19_flow_val+test*.png` / `.csv` | the same, with val and test pooled |
| `confusion_data_11_19_flow_*_16.png` | confusion matrices at 16 frames |
| `fft_data_11_19_flow_translation_*`, `_rotation_*` | two-panel FFT: report, spectra, vs-baseline heatmap, asymmetry, per-recording CSV |
| `fft_data_11_19_flow_*_6groups_*` | six-region FFT (step 3), plus the regions map |
| `*.py`, `run_all.sh` | the scripts used |

## Results to expect

These are test balanced accuracies on the 11/19 data (chance is 25 %):

| Model, window | Result |
|---|---|
| `cmdiff_panel`, 16-32 frames | about 62 %: -30° about 90 %, +30° 66-75 %, none 50-70 %, 0° near chance |
| `diff_whiskers`, 16 frames | about 58 % |
| any model, 1 frame | about 30 %, near chance, so there's no single-frame leak |
| `imu`, any window | 16-29 % (chance) |
| 64-128 frames | collapses toward chance; there are too few non-overlapping training windows, which isn't the same as no signal |

The FFT shows:

- **No oscillation peaks** at any angle.
- **Extra slow motion** (0.5-5 Hz, about 40-50 µm RMS) on the side the slab is on: row R2 at +30°, row L1 at -30°.
- **Recording noise:** the 10-32 Hz floor differs between recording blocks. That's measurement noise; rigid tag 0 shows it too.
