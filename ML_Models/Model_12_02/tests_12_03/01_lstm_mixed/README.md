# 01 - LSTM: input x size x window, random split of the recordings

## Question

For the LSTM, which input carries the angle (IMU baseline, pose, pose + change, change only), how big does the network need to be, and how long a window does it need, when training and test recordings come from the same sessions?

## Status

- Result: **ok**, started 2026-12-02T22:24:26, 8824 s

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

Run from inside this folder (`01_lstm_mixed/`), using the scripts copied into `../_code/`:

```
python ../_code/window_sweep.py /home/nolan-knight/Sealbot2.0/ML_Models/Model_12_02/data_flow --out_dir . --hidden 8 32 128 --windows 1 2 4 8 16 32 64 128 --seeds 1 2 3 --jobs 2 --drop_tags 0,7,9,10,20,8,16
```

## Settings that matter

- Windows (frames, 65 = 1 s): 1 2 4 8 16 32 64 128.
- LSTM hidden sizes: 8 32 128. Dropout 0.3, input dropout 0.2, weight decay 1e-3, 40 epochs, patience 15, balanced classes, target angle_to_head, one layer.
- Seeds: 1 2 3.
- Tags left out: 0,7,9,10,20,8,16. Whisker input = translation x, y, z only.
- Inputs compared: IMU only (baseline), pose (positions, resting position kept), pose + frame-to-frame change, change only, change only without detection flags (dashed).
- Frame-to-frame change is zero where a tag was not seen now or on the previous frame.
- Each seed is a different random split of the recordings by whole recording; the same seed gives the same split for every input, size and window.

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
- `status.json`: ok / failed and timing
- `window_sweep_accuracy.png`: the plot: test balanced accuracy against window length
- `window_sweep_table.csv`: mean, spread and count over seeds for every input and window

## Results at a glance

Last part of `logs/lstm_sweep.txt`:

```
[337/360] mixed pose        hidden 128 window   8 seed 3: test bal 91.4%  (41 s; about 10 min left)
[338/360] mixed pose + diff hidden 128 window   8 seed 3: test bal 76.8%  (38 s; about 9 min left)
[339/360] mixed diff only   hidden 128 window   8 seed 3: test bal 26.0%  (49 s; about 9 min left)
[340/360] mixed diff only, no seen flags hidden 128 window   8 seed 3: test bal 28.7%  (37 s; about 8 min left)
[341/360] mixed IMU only    hidden 128 window  16 seed 3: test bal 28.4%  (18 s; about 8 min left)
[342/360] mixed pose        hidden 128 window  16 seed 3: test bal 89.7%  (36 s; about 7 min left)
[343/360] mixed pose + diff hidden 128 window  16 seed 3: test bal 74.8%  (24 s; about 7 min left)
[344/360] mixed diff only   hidden 128 window  16 seed 3: test bal 24.0%  (20 s; about 7 min left)
[345/360] mixed diff only, no seen flags hidden 128 window  16 seed 3: test bal 28.2%  (25 s; about 6 min left)
[346/360] mixed IMU only    hidden 128 window  32 seed 3: test bal 28.9%  (21 s; about 6 min left)
[347/360] mixed pose        hidden 128 window  32 seed 3: test bal 90.4%  (30 s; about 5 min left)
[348/360] mixed pose + diff hidden 128 window  32 seed 3: test bal 75.9%  (31 s; about 5 min left)
[349/360] mixed diff only   hidden 128 window  32 seed 3: test bal 26.8%  (24 s; about 5 min left)
[350/360] mixed diff only, no seen flags hidden 128 window  32 seed 3: test bal 32.1%  (37 s; about 4 min left)
[351/360] mixed IMU only    hidden 128 window  64 seed 3: test bal 29.2%  (28 s; about 4 min left)
[352/360] mixed pose        hidden 128 window  64 seed 3: test bal 88.8%  (37 s; about 3 min left)
[353/360] mixed pose + diff hidden 128 window  64 seed 3: test bal 74.2%  (31 s; about 3 min left)
[354/360] mixed diff only   hidden 128 window  64 seed 3: test bal 24.4%  (30 s; about 2 min left)
[355/360] mixed diff only, no seen flags hidden 128 window  64 seed 3: test bal 29.5%  (38 s; about 2 min left)
[356/360] mixed IMU only    hidden 128 window 128 seed 3: test bal 24.7%  (19 s; about 2 min left)
[357/360] mixed pose        hidden 128 window 128 seed 3: test bal 86.5%  (35 s; about 1 min left)
[358/360] mixed pose + diff hidden 128 window 128 seed 3: test bal 74.4%  (29 s; about 1 min left)
[359/360] mixed diff only   hidden 128 window 128 seed 3: test bal 25.9%  (25 s; about 0 min left)
[360/360] mixed diff only, no seen flags hidden 128 window 128 seed 3: test bal 21.5%  (19 s; about 0 min left)

Mixed split: all sessions in training and test, LSTM hidden size 8: test balanced accuracy in % (mean over seeds; chance 25%)
   window  seconds     IMU only         pose  pose + diff    diff only diff only, n
        1     0.02    31.8 (3)    80.1 (3)    66.2 (3)    25.2 (3)    27.1 (3)
        2     0.03    32.0 (3)    83.1 (3)    54.5 (3)    26.0 (3)    26.3 (3)
        4     0.06    32.3 (3)    82.7 (3)    54.5 (3)    25.5 (3)    27.8 (3)
        8     0.12    32.4 (3)    75.1 (3)    52.6 (3)    25.3 (3)    29.5 (3)
       16     0.25    31.5 (3)    75.6 (3)    52.3 (3)    25.3 (3)    28.4 (3)
       32     0.49    33.8 (3)    76.4 (3)    43.0 (3)    25.2 (3)    26.5 (3)
       64     0.98    33.9 (3)    75.0 (3)    42.9 (3)    26.7 (3)    25.1 (3)
      128     1.97    35.0 (3)    68.0 (3)    36.4 (3)    26.3 (3)    24.1 (3)

Mixed split: all sessions in training and test, LSTM hidden size 32: test balanced accuracy in % (mean over seeds; chance 25%)
   window  seconds     IMU only         pose  pose + diff    diff only diff only, n
        1     0.02    31.9 (3)    92.2 (3)    86.5 (3)    25.2 (3)    29.2 (3)
        2     0.03    33.5 (3)    94.0 (3)    76.1 (3)    25.6 (3)    30.9 (3)
        4     0.06    34.3 (3)    92.2 (3)    64.0 (3)    25.6 (3)    28.4 (3)
        8     0.12    30.7 (3)    90.4 (3)    63.2 (3)    25.4 (3)    27.9 (3)
       16     0.25    32.0 (3)    90.4 (3)    64.9 (3)    25.7 (3)    29.8 (3)
       32     0.49    27.4 (3)    84.1 (3)    66.6 (3)    24.9 (3)    29.5 (3)
       64     0.98    33.1 (3)    87.3 (3)    60.8 (3)    24.8 (3)    29.5 (3)
      128     1.97    32.5 (3)    76.1 (3)    63.7 (3)    25.3 (3)    25.7 (3)

Mixed split: all sessions in training and test, LSTM hidden size 128: test balanced accuracy in % (mean over seeds; chance 25%)
   window  seconds     IMU only         pose  pose + diff    diff only diff only, n
        1     0.02    30.7 (3)    94.2 (3)    89.9 (3)    26.3 (3)    30.8 (3)
        2     0.03    32.2 (3)    95.2 (3)    91.5 (3)    25.9 (3)    29.3 (3)
        4     0.06    30.7 (3)    96.1 (3)    89.4 (3)    25.7 (3)    29.7 (3)
        8     0.12    32.3 (3)    95.2 (3)    68.8 (3)    26.2 (3)    28.8 (3)
       16     0.25    32.8 (3)    94.0 (3)    69.8 (3)    25.3 (3)    29.8 (3)
       32     0.49    29.6 (3)    91.8 (3)    69.0 (3)    26.5 (3)    31.0 (3)
       64     0.98    32.0 (3)    87.9 (3)    70.3 (3)    24.8 (3)    32.7 (3)
      128     1.97    28.4 (3)    86.7 (3)    69.5 (3)    27.8 (3)    27.3 (3)
  (number of seeds in brackets)

Saved ./window_sweep_accuracy.png and window_sweep_table.csv, size_sweep_accuracy.png
```

## How to read it

- window_sweep_accuracy.png: one row per LSTM size, one line per input; thin bars span the lowest to highest seed; dashed grey = chance (25%).
- size_sweep_accuracy.png: accuracy at each input's best window against LSTM size (flat = a bigger network does not help).
- The IMU-only line is the control: it should stay near chance. If pose is high from window 1 on, the information is in where the whiskers sit, not in how they move.

## Caveats

- Recordings of the same session are in training and test, so a high score here does not show that a new session will work (test 02).
