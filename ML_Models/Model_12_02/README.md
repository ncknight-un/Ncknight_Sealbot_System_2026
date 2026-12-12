# Model_12_02: Angle Classification

This folder contains the processed data and experiments for classifying the
Sealbot's angle-to-head condition from tag/flow recordings.

## Data

- `data_flow/` contains processed `tag_imu_to_flow_class` CSV recordings for
  the `n30deg`, `0deg`, `30deg`, and `nm` classes. The filenames include the
  collection session date and selected interval.
- The current experiment dataset includes sessions from November 19,
  November 23, and December 1, 2026. December 3 recordings are not part of
  this dataset.

## Scripts

- `data_check.py` audits recording labels and data quality.
- `train_lstm_flow.py` trains LSTM classifiers on the processed recordings.
- `train_cnn_spec.py` and `train_cnn_pair.py` train spectrogram CNN models.
- `window_sweep.py` runs comparative LSTM window/input experiments.
- `compare_tests.py` creates comparison figures for the CNN and LSTM tests
  from their saved results.
- `sessions_lib.py` groups recordings by date and creates session holdout
  splits.
- `tag_audit.py` and `FFT_Folder/` contain tag-audit and frequency-analysis
  utilities.
- `position_video.py` renders bags as videos with three panels: the camera with
  tags, the slab position the pair CNN predicts on the nose diagram, and the
  live spectrogram input. Each bag uses the hold-out model for its session.
  Writes `<bag>_position.mp4` and `<bag>_position_predictions.csv`. The video
  can be passed to `../Model_11_01/combine_whisker_video.py`.

## Experiments

The recorded experiment plan and results are in
[`tests_12_03/README.md`](tests_12_03/README.md). Each numbered test folder
contains its question, settings, commands, logs, and outputs. The suite
covers a data check, LSTM input/window comparisons, held-out-session
validation, a stacked spectrogram CNN, and a shared-encoder pair CNN.

To rerun the suite from this directory:

```bash
python run_tests.py data_flow --out tests_12_03
```

Completed tests are skipped by default. Use `--force` to rerun them; use
`--only` to select test numbers. See `python run_tests.py --help` for all
options.

To create the comparison figures after the test results are available:

```bash
python compare_tests.py               # CNN and LSTM comparisons
python compare_tests.py --model cnn   # CNN comparison only
python compare_tests.py --model lstm  # LSTM comparisons only
```

The CNN comparison writes `tests_12_03/cnn_test_comparison.png`, a grouped bar
chart of balanced accuracy for the random split and each held-out session. Bars
show the mean over seeds, whiskers show one standard deviation, and circles
show individual runs. Use `--cnn_out` to choose a different image path.

The LSTM comparison writes three figures to `tests_12_03/`:
`lstm_input_by_split.png` (input comparison for each split),
`lstm_input_heatmap.png` (compact summary), and `lstm_window_trends.png`
(performance across the window lengths shared by both tests). These use test
balanced accuracy and average across hidden sizes and seeds.

Use `--results_dir` to select another test-results folder.
