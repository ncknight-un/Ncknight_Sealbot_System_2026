# ML Models

This folder contains the current Sealbot modeling workflows and archived
experiments.

## Current Model Folders

| Folder | Focus | Data and experiments |
|---|---|---|
| [`Model_11_01`](Model_11_01/README.md) | IMU prediction and turning/manoeuvre modeling. | Full `tag_to_imu_format` recordings; LSTM workflows for gravity-removed IMU regression, turn-rate, action, and turn-diameter targets. |
| [`Model_11_11`](Model_11_11/README.md) | Wall-side classification and related tag-to-sensor analysis. | November 10 wall-distance recordings; wall-side labels are kept separate from turn-test labels.|
| [`Model_12_02`](Model_12_02/README.md) | Angle-to-head classification. | `tag_imu_to_flow_class` data and data checks, LSTM comparisons, stacked spectrogram CNN, and shared-encoder pair CNN experiments. The test plan and reports are in [`tests_12_03`](Model_12_02/tests_12_03/README.md). |

## Archived Experiments

[`Unused_Models`](Unused_Models/) contains earlier experiment folders:

- `Model_10_26`
- `Model_10_28`
- `Model_11_16`
- `Model_11_18`
- `Model_11_21`
- `LSTM_11_01`

These are retained for historical reference and are not the current model workflows that I used to present findings during the semester. Their scripts, data formats, and results may differ from the
active model folders; check each folder extensively before reusing its contents.
