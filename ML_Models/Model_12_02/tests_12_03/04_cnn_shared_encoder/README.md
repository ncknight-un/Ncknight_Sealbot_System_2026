# 04 - Shared-encoder pair CNN (right vs mirrored left)

## Question

Does a CNN that encodes every tag with the same small encoder and compares each right tag with its left mirror partner read the angle better than the stacked CNN, within the data and on a held-out session?

## Status

- Result: **ok**, started 2026-12-03T03:30:24, 1616 s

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

Run from inside this folder (`04_cnn_shared_encoder/`), using the scripts copied into `../_code/`:

```
python ../_code/train_cnn_pair.py --data_dir /home/nolan-knight/Sealbot2.0/ML_Models/Model_12_02/data_flow --test angle --target angle_to_head --balance_classes --drop_tags 0,7,9,10,20,8,16 --seed 1 --out runs/mixed_s1
python ../_code/train_cnn_pair.py --data_dir /home/nolan-knight/Sealbot2.0/ML_Models/Model_12_02/data_flow --test angle --target angle_to_head --balance_classes --drop_tags 0,7,9,10,20,8,16 --seed 2 --out runs/mixed_s2
# ... 10 more commands of the same form (other seeds / held-out sessions): see commands.sh
```

## Settings that matter

- One small CNN with weights shared across tags, axes and sides encodes each tag's spectrogram; right tag k and left tag k+9 are compared as a difference and a sum.
- Spectrograms of 2 s windows (0.5 Hz bins, 0.5-32 Hz, hop 26 frames) of 4 s segments, log power, each channel and frequency standardised with the training data. The segment mean (resting position) is removed before the transform, so the model sees motion only.
- Tags left out: 0,7,9,10,20,8,16. Segments with any tag missed in more than 10% of its frames are left out (the run output says how many).
- Seeds: 1 2 3. For the mixed split each seed is a different random split; the hold-out runs use a fixed split.
- Balanced classes, class-weighted loss, AdamW, best validation epoch kept.
- Extra options: none (no session reference, no mirror augmentation).

## Code version

Python 3.12.3. Scripts as copied into `../_code/` (first 10 characters of the md5):

- `train_cnn_pair.py`: 3a961a3b7f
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

mixed                                  68.3   59.8   74.8  3/3
holdout_11_19_2026                     40.1   36.5   42.9  3/3
holdout_11_23_2026                     58.8   51.3   68.5  3/3
holdout_12_01_2026                     48.2   43.6   50.7  3/3

Test balanced accuracy in %; chance is 25% for four classes. 'mixed' = random split of the recordings; 'holdout_<session>' = trained on the other sessions.
```

## How to read it

- Compare with test 03 setting by setting (summary.txt). The per-run logs list which bands, axes, pairs and sides the model relied on.

## Caveats

- As test 03.
