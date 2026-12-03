# 03 - Stacked spectrogram CNN (motion only)

## Question

Reading the six panels' motion as spectrograms stacked as image channels of one CNN, can the angle be recognised from motion alone, within the data and on a held-out session?

## Status

- Result: **ok**, started 2026-12-03T03:27:51, 153 s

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

Run from inside this folder (`03_cnn_stacked/`), using the scripts copied into `../_code/`:

```
python ../_code/train_cnn_spec.py --data_dir /home/nolan-knight/Sealbot2.0/ML_Models/Model_12_02/data_flow --test angle --target angle_to_head --balance_classes --drop_tags 0,7,9,10,20,8,16 --seed 1 --out runs/mixed_s1
python ../_code/train_cnn_spec.py --data_dir /home/nolan-knight/Sealbot2.0/ML_Models/Model_12_02/data_flow --test angle --target angle_to_head --balance_classes --drop_tags 0,7,9,10,20,8,16 --seed 2 --out runs/mixed_s2
# ... 10 more commands of the same form (other seeds / held-out sessions): see commands.sh
```

## Settings that matter

- Channels: mean translation of each panel group (R1 R2 R3 L1 L2 L3) x axes x, y, z = 18 channels, stacked.
- Spectrograms of 2 s windows (0.5 Hz bins, 0.5-32 Hz, hop 26 frames) of 4 s segments, log power, each channel and frequency standardised with the training data. The segment mean (resting position) is removed before the transform, so the model sees motion only.
- Tags left out: 0,7,9,10,20,8,16. Segments with any tag missed in more than 10% of its frames are left out (the run output says how many).
- Seeds: 1 2 3. For the mixed split each seed is a different random split; the hold-out runs use a fixed split.
- Balanced classes, class-weighted loss, AdamW, best validation epoch kept.
- No resting-position input.

## Code version

Python 3.12.3. Scripts as copied into `../_code/` (first 10 characters of the md5):

- `train_cnn_spec.py`: 6376ee6a73
- `train_lstm_flow.py`: f7398df54a
- `sessions_lib.py`: c293a3c979

## Files in this folder

- `commands.sh`: every command of this test
- `logs/`: full output of every command
- `runs/`: one set of files per training run (model, split, curve, confusion)
- `splits/`: the split files used (which recordings were train, validation, test)
- `status.json`: ok / failed and timing
- `summary.csv`: one row per run: setting, seed, test loss, accuracy, balanced accuracy
- `summary.png`: balanced accuracy per setting, one dot per seed
- `summary.txt`: the same as a table, mean over seeds

## Results at a glance

Part of `summary.txt`:

```
setting                          mean bal %    min    max  runs

mixed                                  43.3   40.7   45.2  3/3
holdout_11_19_2026                     35.4   32.3   40.3  3/3
holdout_11_23_2026                     42.9   37.5   48.5  3/3
holdout_12_01_2026                     29.6   25.4   32.9  3/3

Test balanced accuracy in %; chance is 25% for four classes. 'mixed' = random split of the recordings; 'holdout_<session>' = trained on the other sessions.
```

## How to read it

- summary.png: one dot per seed for the random split and for each held-out session; dashed line = chance (25%).
- A big gap between the random split and a held-out session means the model used session-specific information.

## Caveats

- Check how many test segments each class has (run logs): a class with one test segment cannot be judged.
