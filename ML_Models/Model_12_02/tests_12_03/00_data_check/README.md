# 00 - Data check (setup, no model)

## Question

What is in the data: how many recordings per class and session, how the ROV moved in each class, and whether any day, class or tag stands out before any model is trained?

## Status

- Result: **ok**, started 2026-12-02T22:24:21, 6 s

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

Run from inside this folder (`00_data_check/`), using the scripts copied into `../_code/`:

```
python ../_code/data_check.py /home/nolan-knight/Sealbot2.0/ML_Models/Model_12_02/data_flow --test angle --seg_len 130
```

## Settings that matter

- Only recordings of the angle test are read.
- Segments of 130 frames (2 s) are counted.

## Code version

Python 3.12.3. Scripts as copied into `../_code/` (first 10 characters of the md5):

- `data_check.py`: a1187e352d

## Files in this folder

- `commands.sh`: every command of this test
- `logs/`: full output of every command
- `status.json`: ok / failed and timing

## Results at a glance

Part of `logs/data_check.txt`:

```
$ /home/nolan-knight/bagsync-venv/bin/python ../_code/data_check.py /home/nolan-knight/Sealbot2.0/ML_Models/Model_12_02/data_flow --test angle --seg_len 130

Test: angle (103 recordings). Labels: angle_to_head, dist_to_head

103 recordings. Segments = whole 130-frame segments (2.00 s each); yaw = mean gyro z, deg/s, + = left;
acc y drift = lateral acceleration, last third minus first third of the recording (m/s^2; a level, steady run stays near 0).

file                                                 day        angle_to_head  dist_to_head  len s  segs     yaw acc y drift  tags never seen
sub1_n30deg_6p6slab_11_19_2026_tagged_11.32-39.72s_t 11_19_2026            -30         0.066   28.4    14   -0.26       -0.50  
sub2_n30deg_6p6slab_11_19_2026_tagged_6.50-45.05s_ta 11_19_2026            -30         0.066   38.5    19   -0.05        0.01  
sub3_n30deg_6p6slab_11_19_2026_tagged_8.65-35.84s_ta 11_19_2026            -30         0.066   27.2    13    0.23       -0.49  
sub4_n30deg_6p6slab_11_19_2026_tagged_9.38-37.09s_ta 11_19_2026            -30         0.066   27.7    13   -0.68       -1.08  
sub5_n30deg_6p6slab_11_19_2026_tagged_6.27-36.70s_ta 11_19_2026            -30         0.066   30.4    15   -1.04       -0.27  
sub6_n30deg_6p6slab_11_19_2026_tagged_6.59-39.84s_ta 11_19_2026            -30         0.066   33.2    16   -1.32       -0.29  
sub10_n30deg_6p6slab_11_23_2026_tagged_9.17-37.10s_t 11_23_2026            -30         0.066   27.9    13   -0.28       -0.52  
sub1_n30deg_6p6slab_11_23_2026_tagged_14.29-35.72s_t 11_23_2026            -30         0.066   21.4    10    0.29       -0.08  
sub2_n30deg_6p6slab_11_23_2026_tagged_4.51-34.07s_ta 11_23_2026            -30         0.066   29.6    14   -0.54       -0.28  
sub3_n30deg_6p6slab_11_23_2026_tagged_3.84-35.96s_ta 11_23_2026            -30         0.066   32.1    16    0.30       -0.52  
sub4_n30deg_6p6slab_11_23_2026_tagged_3.86-31.89s_ta 11_23_2026            -30         0.066   28.0    14    0.38       -0.34  
sub5_n30deg_6p6slab_11_23_2026_tagged_2.38-18.47s_ta 11_23_2026            -30         0.066   16.1     8    0.23       -0.29  
sub6_n30deg_6p6slab_11_23_2026_tagged_1.70-34.15s_ta 11_23_2026            -30         0.066   32.4    16    0.04       -0.46  
sub7_n30deg_6p6slab_11_23_2026_tagged_4.81-34.90s_ta 11_23_2026            -30         0.066   30.1    15    0.21       -0.65  
sub9_n30deg_6p6slab_11_23_2026_tagged_7.57-36.45s_ta 11_23_2026            -30         0.066   28.9    14    0.09       -0.48  
sub10_n30deg_6p6slab_12_01_2026_tagged_4.72-36.86s_t 12_01_2026            -30         0.066   32.1    16   -0.56       -0.11  
sub1_n30deg_6p6slab_12_01_2026_tagged_3.12-32.14s_ta 12_01_2026            -30         0.066   29.0    14   -0.73       -0.05  
sub2_n30deg_6p6slab_12_01_2026_tagged_5.06-35.70s_ta 12_01_2026            -30         0.066   30.6    15   -1.57       -0.06  
sub3_n30deg_6p6slab_12_01_2026_tagged_8.59-31.33s_ta 12_01_2026            -30         0.066   22.7    11   -0.95       -0.32  
sub4_n30deg_6p6slab_12_01_2026_tagged_9.48-33.10s_ta 12_01_2026            -30         0.066   23.6    11   -0.82       -0.10  
sub5_n30deg_6p6slab_12_01_2026_tagged_3.95-32.68s_ta 12_01_2026            -30         0.066   28.7    14   -0.98       -0.94  
sub6_n30deg_6p6slab_12_01_2026_tagged_5.57-35.70s_ta 12_01_2026            -30         0.066   30.1    15   -0.57       -0.10  
sub7_n30deg_6p6slab_12_01_2026_tagged_10.34-31.45s_t 12_01_2026            -30         0.066   21.1    10   -0.32       -0.20  
sub8_n30deg_6p6slab_12_01_2026_tagged_8.36-38.43s_ta 12_01_2026            -30         0.066   30.0    15   -0.12       -0.18  
sub9_n30deg_6p6slab_12_01_2026_tagged_5.37-35.06s_ta 12_01_2026            -30         0.066   29.7    14   -0.39       -0.21  
sub1_0deg_6p6slab_11_19_2026_tagged_11.48-36.02s_tag 11_19_2026              0         0.066   24.5    12   -0.37        0.10  
sub2_0deg_6p6slab_11_19_2026_tagged_1.47-31.52s_tag_ 11_19_2026              0         0.066   30.0    15   -0.36       -0.27  
sub3_0deg_6p6slab_11_19_2026_tagged_0.00-42.49s_tag_ 11_19_2026              0         0.066   42.5    21    0.35       -0.09  
sub4_0deg_6p6slab_11_19_2026_tagged_7.70-42.25s_tag_ 11_19_2026              0         0.066   34.5    17   -0.53       -0.03  
sub5_0deg_6p6slab_11_19_2026_tagged_9.77-39.34s_tag_ 11_19_2026              0         0.066   29.5    14   -0.00        0.32  
sub6_0deg_6p6slab_11_19_2026_tagged_2.42-44.08s_tag_ 11_19_2026              0         0.066   41.6    20   -0.15       -0.48  
sub7_0deg_6p6slab_11_19_2026_tagged_8.35-38.16s_tag_ 11_19_2026              0         0.066   29.8    14   -0.20       -0.00  
sub8_0deg_6p6slab_11_19_2026_tagged_4.00-34.20s_tag_ 11_19_2026              0         0.066   30.2    15    0.64       -0.55  
sub1_0deg_6p6slab_11_23_2026_tagged_3.15-37.40s_tag_ 11_23_2026              0         0.066   34.3    17   -0.75       -0.54  
sub2_0deg_6p6slab_11_23_2026_tagged_2.55-32.54s_tag_ 11_23_2026              0         0.066   30.0    14   -1.11       -0.27  
sub3_0deg_6p6slab_11_23_2026_tagged_1.55-36.41s_tag_ 11_23_2026              0         0.066   34.9    17   -1.42       -0.39  
sub4_0deg_6p6slab_11_23_2026_tagged_2.03-33.87s_tag_ 11_23_2026              0         0.066   31.8    15   -1.71       -0.19  
sub5_0deg_6p6slab_11_23_2026_tagged_2.62-29.41s_tag_ 11_23_2026              0         0.066   26.8    13   -2.85       -0.91  
sub6_0deg_6p6slab_11_23_2026_tagged_2.05-30.82s_tag_ 11_23_2026              0         0.066   28.8    14   -2.24       -0.33  
sub7_0deg_6p6slab_11_23_2026_tagged_10.84-34.99s_tag 11_23_2026              0         0.066   24.1    12   -1.52       -1.04  
sub8_0deg_6p6slab_11_23_2026_tagged_3.51-33.28s_tag_ 11_23_2026              0         0.066   29.8    14   -1.58       -0.02  
sub10_0deg_6p6slab_12_01_2026_tagged_9.56-37.16s_tag 12_01_2026              0         0.066   27.6    13    0.22        0.18  
sub1_0deg_6p6slab_12_01_2026_tagged_7.03-35.06s_tag_ 12_01_2026              0         0.066   28.0    14    0.13       -0.46  
sub2_0deg_6p6slab_12_01_2026_tagged_6.15-34.56s_tag_ 12_01_2026              0         0.066   28.4    14    0.04       -0.42  
sub3_0deg_6p6slab_12_01_2026_tagged_7.67-36.53s_tag_ 12_01_2026              0         0.066   28.8    14    0.01       -0.16  
sub4_0deg_6p6slab_12_01_2026_tagged_2.91-32.36s_tag_ 12_01_2026              0         0.066   29.4    14   -0.46       -0.56  
sub5_0deg_6p6slab_12_01_2026_tagged_9.23-35.38s_tag_ 12_01_2026              0         0.066   26.1    13    0.11       -0.30  
sub6_0deg_6p6slab_12_01_2026_tagged_6.24-33.95s_tag_ 12_01_2026              0         0.066   27.7    13   -0.46       -0.38  
sub7_0deg_6p6slab_12_01_2026_tagged_8.00-38.27s_tag_ 12_01_2026              0         0.066   30.3    15    0.62       -0.69  
sub8_0deg_6p6slab_12_01_2026_tagged_16.50-34.93s_tag 12_01_2026              0         0.066   18.4     9    0.61       -0.18  
sub9_0deg_6p6slab_12_01_2026_tagged_6.24-36.70s_tag_ 12_01_2026              0         0.066   30.4    15    0.27       -0.39  
sub1_30deg_6p6slab_11_19_2026_tagged_3.39-37.98s_tag 11_19_2026             30         0.066   34.6    17   -0.59       -0.08  
sub2_30deg_6p6slab_11_19_2026_tagged_10.34-41.56s_ta 11_19_2026             30         0.066   31.2    15   -0.60       -0.50  
sub3_30deg_6p6slab_11_19_2026_tagged_4.39-35.48s_tag 11_19_2026             30         0.066   31.1    15   -0.63       -0.08  
sub4_30deg_6p6slab_11_19_2026_tagged_11.89-47.84s_ta 11_19_2026             30         0.066   35.9    17   -0.97        0.03  
sub5_30deg_6p6slab_11_19_2026_tagged_5.82-40.17s_tag 11_19_2026             30         0.066   34.3    17   -0.77       -0.14  
sub6_30deg_6p6slab_11_19_2026_tagged_6.84-44.23s_tag 11_19_2026             30         0.066   37.4    18   -0.34       -0.45  
sub7_30deg_6p6slab_11_19_2026_tagged_4.86-35.31s_tag 11_19_2026             30         0.066   30.4    15    0.06       -0.25  
sub8_30deg_6p6slab_11_19_2026_tagged_22.80-37.45s_ta 11_19_2026             30         0.066   14.6     7    0.17        0.33  
sub1_30deg_6p6slab_11_23_2026_tagged_8.04-35.07s_tag 11_23_2026             30         0.066   27.0    13   -0.49        0.39  
sub2_30deg_6p6slab_11_23_2026_tagged_11.11-32.76s_ta 11_23_2026             30         0.066   21.6    10   -0.05       -0.16  
sub3_30deg_6p6slab_11_23_2026_tagged_8.84-33.60s_tag 11_23_2026             30         0.066   24.7    12   -0.13       -0.25  
```

## How to read it

- Section 1: segments per class. Section 2: ROV motion per class (should look alike). Section 3: tag offsets per day. Section 4: tags that are missed or glitch.

## Caveats

- Nothing is trained here.
