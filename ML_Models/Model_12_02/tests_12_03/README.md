# Test plan and results

Written 2026-12-03 03:57 by `run_tests.py`. Data: `/home/nolan-knight/Sealbot2.0/ML_Models/Model_12_02/data_flow`.

## Rules

- One folder per test, numbered in the order the tests are meant to be discussed. Each folder's README says what was run, with which settings and code.
- Settings are fixed in advance. If a test is changed after seeing its result, the change goes into a new numbered test, so the order of discovery stays visible.
- A session is the date in the file name (no date = 'undated'). Every test that claims something about new data holds out a whole session.
- Splits are by whole recording. Balanced accuracy (average per-class recall) has a chance level of 25% with four classes.
- Tags left out of every model: 0,7,9,10,20,8,16 (0 unreliable, 20 the fixed reference, 7, 9, 10 excluded earlier; 8 and 16 are missing from some recordings, and a missing tag would act as a session label).
- The scripts used are in `_code/`, copied at the start of the run.

## Order of the tests

| # | Test | Question | Status |
|---|---|---|---|
| 00 | [Data check (setup, no model)](00_data_check/README.md) | What is in the data: how many recordings per class and session, how the ROV moved in each class, and whether any day, class or tag stands out before any model is trained? | ok |
| 01 | [LSTM: input x size x window, random split of the recordings](01_lstm_mixed/README.md) | For the LSTM, which input carries the angle (IMU baseline, pose, pose + change, change only), how big does the network need to be, and how long a window does it need, when training and test recordings come from the same sessions? | ok |
| 02 | [LSTM: input x size x window, one whole session held out](02_lstm_holdout_session/README.md) | Do the LSTM results of test 01 survive on a recording session the model never saw? | ok |
| 03 | [Stacked spectrogram CNN (motion only)](03_cnn_stacked/README.md) | Reading the six panels' motion as spectrograms stacked as image channels of one CNN, can the angle be recognised from motion alone, within the data and on a held-out session? | ok |
| 04 | [Shared-encoder pair CNN (right vs mirrored left)](04_cnn_shared_encoder/README.md) | Does a CNN that encodes every tag with the same small encoder and compares each right tag with its left mirror partner read the angle better than the stacked CNN, within the data and on a held-out session? | ok |

## Why this order

0. 00 only describes the data (counts, ROV motion, missing tags); nothing is trained.
1. 01 asks what an LSTM can read from the data, and how big and how long-windowed it needs to be, with the IMU-only input as the control.
2. 02 repeats 01 with a whole session held out, which is the test of whether it holds on new data.
3. 03 and 04 test the two spectrogram CNNs (all channels stacked, and the shared-encoder left/right pair model), each on a random split and on every held-out session.

## Rerunning

```
python run_tests.py /home/nolan-knight/Sealbot2.0/ML_Models/Model_12_02/data_flow --out tests_12_03 --only 04 --force
```
