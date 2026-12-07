# flow_11_19: angle classification and panel FFT, tags measured against live tag 20

## 1. Export (bagsync v13)

In the viewer, choose **tag_imu_to_flow_class**. In the label dialog, pick:

- **test**: `angle_to_head`
- the angle and distance (or **Attachment not connected** for `none`)
- **tags measured against: live tag 20**, which is the default

Put every recording of the day in one folder, e.g. `data_11_19_flow/`. Every file must use the same reference. The tag columns are named `derived/tf[tag_20->tag_N]...`.

From the command line:

```bash
python sync_export.py BAG --start 3.4 --stop 31.3 --format tag_imu_to_flow_class \
    --angle-to-head 30 --dist-to-head 0.055 --ref-tag 20 -o data_11_19_flow/sub5_30deg.csv
```

## 2. Run everything

```bash
cd flow_11_19
./run_all.sh ../data_11_19_flow 1 4 16 32        # or copy the data folder in here
```

| Step | Output |
|---|---|
| FFT by panel (translation and rotation) | `fft_<data>_<signal>_report.txt`, `_spectra.png`, `_vs_baseline.png`, `_asymmetry.png`, `_per_recording.csv` |
| Motion-only copies | `<data>_diff`, `<data>_cmdiff_panel`, `<data>_cmonly_panel` |
| One model per copy and window, plus an IMU-only control | `results_<data>_<W>/<model>_eval.txt` |
| Plots | `windows_<data>_test*.png`, `windows_<data>_val+test*.png`, `confusion_<data>_*_16.png` |

Models already trained are skipped, so if a run stops, just run it again. Set `EPOCHS=40 ./run_all.sh ...` for a quicker pass.

Tag 0 is dropped (`DROP_TAGS` at the top of `run_all.sh`). If another tag keeps dropping out, add it there. The FFT report lists tags seen in under 80 % of frames.

## 3. The models

| Model | Input | Tells you |
|---|---|---|
| `diff_whiskers` | every whisker's frame-to-frame motion vs tag 20 | the main result |
| `cmdiff_panel` | each whisker's motion minus its own panel's average | does it hold without whole-panel motion? |
| `cmonly_panel` | only each panel's average motion (tag 91 = right, 92 = left) | how much the panels moving as a whole carry |
| `imu` | IMU only | control: should stay near chance (17 %) |

## 4. Reading the FFT report

The right panel is tags 1–9 and the left panel is tags 10–18. Each panel's spectrum is the average over its tags. The 0 Hz term, the resting offset and slow drift are removed in every 2 s segment. Segments with missed detections are skipped, not filled in. The baseline is the `none` recordings (attachment not connected) if there are any, otherwise the median over all angles.

1. **Peaks.** Frequencies where an angle's panel spectrum is at least 3× the baseline.
2. **F tests per panel.** These ask whether a measure differs between angles more than between recordings of the same angle. They need two or more recordings per angle.
   - `share_*`, `centroid_hz` and `peak_hz` show **which** frequencies.
   - `power_*` shows **how much** the panel vibrates.
   - A different frequency shows up in the shares. More vibration at the same frequencies shows up only in the power.
   - `eta²` is the share of the spread explained by the angle.
3. **Asymmetry.** This is (right − left) / (right + left) band power per angle. +1 means all the power is on the right panel.

Every recording comes from one day, so an angle effect can also come from anything else that changed between recordings. Flow-off recordings at each angle are the real control: the flow-related peaks should disappear in them.

## Files

| File | |
|---|---|
| `run_all.sh` | the whole pipeline |
| `fft_panels.py` | panel spectra by angle (`--signal rotation`, `--seg-s 4` for 0.25 Hz bins, `--groups`, `--bands`) |
| `transform_tags.py` | motion-only copies (reads tag-20 and zero-frame columns) |
| `train_lstm_flow.py`, `evaluate.py` | your trainer and evaluator, unchanged |
| `plot_windows.py` | per-class recall vs window length, confusion matrices |
