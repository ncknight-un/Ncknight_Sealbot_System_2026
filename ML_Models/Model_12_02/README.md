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
- `sessions_lib.py` groups recordings by date and creates session holdout
  splits.
- `tag_audit.py` and `FFT_Folder/` contain tag-audit and frequency-analysis
  utilities.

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
