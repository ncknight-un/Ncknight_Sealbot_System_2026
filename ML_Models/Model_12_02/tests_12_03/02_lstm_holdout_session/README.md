# 02 - LSTM: input x size x window, one whole session held out

## Question

Do the LSTM results of test 01 survive on a recording session the model never saw?

## Status

- Result: **ok**, started 2026-12-03T00:51:30, 9381 s

## Data

- Folder: `/home/nolan-knight/Sealbot2.0/ML_Models/Model_12_02/data_flow`  (103 angle recordings)
- Sessions (the date in the file name; no date = 'undated'), recordings per class:

| session | n30deg | 0deg | 30deg | nm | total |
|---|---|---|---|---|---|
| 11_19_2026 | 6 | 8 | 8 | 8 | 30 |
| 11_23_2026 | 9 | 8 | 8 | 8 | 33 |
| 12_01_2026 | 10 | 10 | 10 | 10 | 40 |

- Splits are always by whole recording. Balanced accuracy is the average per-class recall, so chance is 25% with four classes.

## How it was run

Run from inside this folder (`02_lstm_holdout_session/`), using the scripts copied into `../_code/`:

```
python ../_code/window_sweep.py /home/nolan-knight/Sealbot2.0/ML_Models/Model_12_02/data_flow --out_dir . --transfer --hidden 8 32 128 --windows 1 16 64 --seeds 1 2 3 --jobs 2 --drop_tags 0,7,9,10,20,8,16
```

## Settings that matter

- For each session in turn: train on all the others, test on it. Validation recordings (2 per class) come from the training sessions only.
- Windows (frames): 1 16 64; sizes 8 32 128; seeds 1 2 3 (they change only the training start, the split is fixed).
- Other settings as test 01.

## Code version

Python 3.12.3. Scripts as copied into `../_code/` (first 10 characters of the md5):

- `window_sweep.py`: 52c9920f4d
- `train_lstm_flow.py`: f7398df54a
- `sessions_lib.py`: c293a3c979

## Files in this folder

- `commands.sh`: every command of this test
- `data_posdiff/`: copy of the recordings with pose and frame-to-frame change columns (made by window_sweep.py)
- `data_posdiff_noseen/`: the same without the detection flags
- `logs/`: full output of every command
- `results.csv`: one row per training run (input, window, seed, scores)
- `runs/`: one set of files per training run (model, split, curve, confusion)
- `size_sweep_accuracy.png`: accuracy at the best window against LSTM size, one line per input
- `splits/`: the split files used (which recordings were train, validation, test)
- `status.json`: ok / failed and timing
- `window_sweep_accuracy.png`: the plot: test balanced accuracy against window length
- `window_sweep_table.csv`: mean, spread and count over seeds for every input and window

## Results at a glance

Last part of `logs/lstm_sweep_holdout.txt`:

```
[403/405] holdout_11_19_2026 pose + diff hidden 128 window  64 seed 3: test bal 41.0%  (13 s; about 1 min left)
[404/405] holdout_11_19_2026 diff only   hidden 128 window  64 seed 3: test bal 24.3%  (13 s; about 0 min left)
[405/405] holdout_11_19_2026 diff only, no seen flags hidden 128 window  64 seed 3: test bal 25.2%  (16 s; about 0 min left)

Train on the other sessions, test on session 11_19_2026, LSTM hidden size 8: test balanced accuracy in % (mean over seeds; chance 25%)
   window  seconds     IMU only         pose  pose + diff    diff only diff only, n
        1     0.02    21.4 (3)    44.3 (3)    49.4 (3)    25.2 (3)    24.7 (3)
       16     0.25    22.6 (3)    45.9 (3)    36.6 (3)    25.2 (3)    24.8 (3)
       64     0.98    22.4 (3)    47.8 (3)    34.5 (3)    25.8 (3)    25.7 (3)

Train on the other sessions, test on session 11_19_2026, LSTM hidden size 32: test balanced accuracy in % (mean over seeds; chance 25%)
   window  seconds     IMU only         pose  pose + diff    diff only diff only, n
        1     0.02    22.4 (3)    36.7 (3)    50.7 (3)    25.0 (3)    25.2 (3)
       16     0.25    21.2 (3)    46.7 (3)    40.7 (3)    25.1 (3)    24.3 (3)
       64     0.98    21.6 (3)    43.6 (3)    40.5 (3)    24.8 (3)    25.9 (3)

Train on the other sessions, test on session 11_19_2026, LSTM hidden size 128: test balanced accuracy in % (mean over seeds; chance 25%)
   window  seconds     IMU only         pose  pose + diff    diff only diff only, n
        1     0.02    23.6 (3)    42.1 (3)    43.1 (3)    24.9 (3)    26.1 (3)
       16     0.25    22.2 (3)    47.4 (3)    40.8 (3)    25.3 (3)    24.5 (3)
       64     0.98    22.9 (3)    45.3 (3)    42.1 (3)    25.5 (3)    24.4 (3)

Train on the other sessions, test on session 11_23_2026, LSTM hidden size 8: test balanced accuracy in % (mean over seeds; chance 25%)
   window  seconds     IMU only         pose  pose + diff    diff only diff only, n
        1     0.02    24.6 (3)    28.6 (3)    24.9 (3)    24.9 (3)    25.8 (3)
       16     0.25    25.3 (3)    37.6 (3)    28.6 (3)    25.1 (3)    25.2 (3)
       64     0.98    23.8 (3)    27.8 (3)    36.2 (3)    27.1 (3)    23.9 (3)

Train on the other sessions, test on session 11_23_2026, LSTM hidden size 32: test balanced accuracy in % (mean over seeds; chance 25%)
   window  seconds     IMU only         pose  pose + diff    diff only diff only, n
        1     0.02    22.5 (3)    48.2 (3)    42.7 (3)    25.4 (3)    27.9 (3)
       16     0.25    25.3 (3)    42.0 (3)    24.7 (3)    24.7 (3)    26.6 (3)
       64     0.98    24.2 (3)    34.7 (3)    32.5 (3)    25.4 (3)    22.7 (3)

Train on the other sessions, test on session 11_23_2026, LSTM hidden size 128: test balanced accuracy in % (mean over seeds; chance 25%)
   window  seconds     IMU only         pose  pose + diff    diff only diff only, n
        1     0.02    23.5 (3)    43.7 (3)    43.0 (3)    24.8 (3)    27.8 (3)
       16     0.25    25.7 (3)    58.2 (3)    41.6 (3)    24.5 (3)    26.6 (3)
       64     0.98    24.1 (3)    38.8 (3)    41.6 (3)    23.9 (3)    23.6 (3)

Train on the other sessions, test on session 12_01_2026, LSTM hidden size 8: test balanced accuracy in % (mean over seeds; chance 25%)
   window  seconds     IMU only         pose  pose + diff    diff only diff only, n
        1     0.02    23.7 (3)    58.1 (3)    45.4 (3)    24.8 (3)    24.7 (3)
       16     0.25    26.1 (3)    27.8 (3)    32.3 (3)    25.3 (3)    23.5 (3)
       64     0.98    27.2 (3)    34.6 (3)    37.0 (3)    24.9 (3)    25.2 (3)

Train on the other sessions, test on session 12_01_2026, LSTM hidden size 32: test balanced accuracy in % (mean over seeds; chance 25%)
   window  seconds     IMU only         pose  pose + diff    diff only diff only, n
        1     0.02    24.1 (3)    64.5 (3)    45.9 (3)    24.7 (3)    24.6 (3)
       16     0.25    23.9 (3)    35.9 (3)    40.1 (3)    23.8 (3)    23.1 (3)
       64     0.98    25.4 (3)    38.2 (3)    40.1 (3)    24.1 (3)    23.0 (3)

Train on the other sessions, test on session 12_01_2026, LSTM hidden size 128: test balanced accuracy in % (mean over seeds; chance 25%)
   window  seconds     IMU only         pose  pose + diff    diff only diff only, n
        1     0.02    23.6 (3)    60.4 (3)    57.6 (3)    24.7 (3)    25.1 (3)
       16     0.25    23.7 (3)    36.8 (3)    30.5 (3)    23.9 (3)    22.9 (3)
       64     0.98    23.2 (3)    31.4 (3)    32.0 (3)    22.9 (3)    23.8 (3)
  (number of seeds in brackets)

Saved ./window_sweep_accuracy.png and window_sweep_table.csv, size_sweep_accuracy.png
```

## How to read it

- One column per held-out session. Near 25% = the model does not work on a new session; exactly 25.0% in every run = it gives one answer for every input.
- Compare each cell with the same cell in test 01: the gap is how much of test 01 was session-specific.

## Caveats

- Each held-out session has only a few recordings per class, so scores are noisy; look at the pattern across sizes and windows, not single cells.
- Hold-out needs at least two sessions.
