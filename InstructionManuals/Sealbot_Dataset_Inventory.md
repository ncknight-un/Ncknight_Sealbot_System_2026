# Sealbot Dataset and Test-Day Inventory

This inventory summarizes collection conditions, file locations, and
documented model use. Raw bag storage is on SharePoint unless a tracked
workspace path is listed.

**To Pull a Folder from the Sharepoint**
rclone copy "Sealbot Sharepoint:SayantaniBhattacharya_AllWork/Nolan_temp/<Folder>" ~/PC_Location -P

Filename field definitions are in the
[data collection naming convention](./Sealbot_Data_Collection_Naming.md).


**Quick Test-Day Setup Reference**

- **10_13, 10_15, 10_20:** Early-learning days using the original setup; not part of the formal trials, but may contain useful IMU data.
- **10_22–10_27:** Used for IMU/Gyro prediction.
- **10_29:** Used for turning and turning-rate classification.
- **11_10:** Wall-distance trials only.
- **11_12:** Fishtail/two-link blue-tail trials only.
- **11_17:** Slab angled against the flow.
- **11_19–12_03:** Solid slab with a tapered end.

<hr style="border: none; height: 12px; background: #9e544e; border-radius: 6px; margin: 2rem 0;">

## Collection Dates

| Date | What was collected | Files and documented model use | Location |
|---|---|---|---|
| 2026-10-13 | 12 straight-line trials: 6 surface and 6 submerged; each group has 3 forward and 3 backward runs. | Bags have not been post-processed and are not used in current IMU prediction models. | [10_13_Data](https://nuwildcat.sharepoint.com/sites/McC-mha515/CurrentStudents/Forms/AllItems.aspx?id=%2Fsites%2FMcC%2Dmha515%2FCurrentStudents%2FSayantaniBhattacharya%5FAllWork%2FNolan%5Ftemp%2FTestData%5F10%5F13&viewid=c610f0e1%2D59db%2D4fbd%2Dba9c%2D39055c9a52d4&FolderCTID=0x012000261B0DBEDBFA8C4E88517EAC6FA764A0) |
| 2026-10-15 | 20 straight-line forward trials: 10 surface (`surfaceLine#`) and 10 sub-surface (`subLine#`). | Bags have not been post-processed and are not used in current IMU prediction models. | [10_15_Data](https://nuwildcat.sharepoint.com/sites/McC-mha515/CurrentStudents/Forms/AllItems.aspx?id=%2Fsites%2FMcC%2Dmha515%2FCurrentStudents%2FSayantaniBhattacharya%5FAllWork%2FNolan%5Ftemp%2FTestData%5F10%5F15&viewid=c610f0e1%2D59db%2D4fbd%2Dba9c%2D39055c9a52d4&FolderCTID=0x012000261B0DBEDBFA8C4E88517EAC6FA764A0)|
| 2026-10-20 | Eight sub-surface straight-line trials. Bags include calibrated static transforms for the whiskers, AprilTag `Tag36h11` at 8.5 mm, and stationary reference tags `0` and `20`. | Bags are not currently used in network training; planned analysis was CSV/RNN evaluation of whisker motion as an input for IMU prediction. | [10_20_Data](https://nuwildcat.sharepoint.com/sites/McC-mha515/CurrentStudents/Forms/AllItems.aspx?id=%2Fsites%2FMcC%2Dmha515%2FCurrentStudents%2FSayantaniBhattacharya%5FAllWork%2FNolan%5Ftemp%2FTestData%5F10%5F20&viewid=c610f0e1%2D59db%2D4fbd%2Dba9c%2D39055c9a52d4&FolderCTID=0x012000261B0DBEDBFA8C4E88517EAC6FA764A0) |
| 2026-10-22 | 25 underwater straight-line trials, each a full pull of about 20 yards. Bags include calibrated whisker transforms and `Tag36h11` detections (8.5 mm; reference tags `0` and `20`). | Data is being used for IMU replication model training; matching `tag_to_imu_format` CSVs are in `Model_11_01/data/`. | [10_22_Data](https://nuwildcat.sharepoint.com/sites/McC-mha515/CurrentStudents/Forms/AllItems.aspx?id=%2Fsites%2FMcC%2Dmha515%2FCurrentStudents%2FSayantaniBhattacharya%5FAllWork%2FNolan%5Ftemp%2FTestData%5F10%5F22&viewid=c610f0e1%2D59db%2D4fbd%2Dba9c%2D39055c9a52d4&FolderCTID=0x012000261B0DBEDBFA8C4E88517EAC6FA764A0) |
| 2026-10-27 | 20 underwater trials: 10 straight (`L`), 5 right turns (`CR`), and 5 left turns (`CL`). Turns have approximate radii and are excluded from controlled turning-radius tests. | Data is being used for IMU replication model training; matching `tag_to_imu_format` CSVs are in `Model_11_01/data/`; these trials are used for IMU/gyro training. | [10_27_Data](https://nuwildcat.sharepoint.com/sites/McC-mha515/CurrentStudents/Forms/AllItems.aspx?id=%2Fsites%2FMcC%2Dmha515%2FCurrentStudents%2FSayantaniBhattacharya%5FAllWork%2FNolan%5Ftemp%2FTestData%5F10%5F27&viewid=c610f0e1%2D59db%2D4fbd%2Dba9c%2D39055c9a52d4&FolderCTID=0x012000261B0DBEDBFA8C4E88517EAC6FA764A0) |
| 2026-10-29 | 32 underwater turning trials: 30 standard circles (5 right/`CR` and 5 left/`CL` at each of 2.5, 5.0, and 7.5 m diameter) plus one 5.0 m `3C` trial per direction. | The 30 standard trials have matching `tag_to_imu_format` CSVs in `Model_11_01/data/`; Neither `3C` bags were used in the models. Data is used in IMU/turning workflows. | [10_29_Data](https://nuwildcat.sharepoint.com/sites/McC-mha515/CurrentStudents/Forms/AllItems.aspx?id=%2Fsites%2FMcC%2Dmha515%2FCurrentStudents%2FSayantaniBhattacharya%5FAllWork%2FNolan%5Ftemp%2FTestData%5F10%5F29&viewid=c610f0e1%2D59db%2D4fbd%2Dba9c%2D39055c9a52d4&FolderCTID=0x012000261B0DBEDBFA8C4E88517EAC6FA764A0) |
| 2026-11-10 | 20 underwater wall-distance trials at 0.3 m: 10 with the wall left (`p3LWall`) and 10 with it right (`p3RWall`). | 20 `tag_to_imu_format` CSVs are in `Model_11_11/data_11_10/`; model outputs and splits are in `Model_11_11/models_wall_dist/`. MAVROS timesync was enabled; current models have not reliably detected wall side from whisker signals. | [11_10_Data](https://nuwildcat.sharepoint.com/sites/McC-mha515/CurrentStudents/Forms/AllItems.aspx?id=%2Fsites%2FMcC%2Dmha515%2FCurrentStudents%2FSayantaniBhattacharya%5FAllWork%2FNolan%5Ftemp%2FTestData%5F11%5F10&viewid=c610f0e1%2D59db%2D4fbd%2Dba9c%2D39055c9a52d4&FolderCTID=0x012000261B0DBEDBFA8C4E88517EAC6FA764A0) |
| 2026-11-12 | 30 pool-length straight-line trials using the two-link fishtail at `0deg`, `60deg`, and `-60deg` (10 per angle). The tail disrupts flow; the method was discontinued due to inconsistent/uncontrolled flow patterns. | Not in the current angle-classification model dataset because we changed the method of flow. Data may be useful for IMU prediction.| [11_12_Data](https://nuwildcat.sharepoint.com/sites/McC-mha515/CurrentStudents/Forms/AllItems.aspx?id=%2Fsites%2FMcC%2Dmha515%2FCurrentStudents%2FSayantaniBhattacharya%5FAllWork%2FNolan%5Ftemp%2FTestData%5F11%5F12&viewid=c610f0e1%2D59db%2D4fbd%2Dba9c%2D39055c9a52d4&FolderCTID=0x012000261B0DBEDBFA8C4E88517EAC6FA764A0) |
| 2026-11-17 | 48 trials: 8 each for `n60deg`, `n30deg`, `0deg`, `30deg`, `60deg`, and `nm`. Wall slab was angled against the flow. | Not used in the current angle-classification model because the setup differs from its flow alignment; may support directed-flow analysis.| [11_17_Data](https://nuwildcat.sharepoint.com/sites/McC-mha515/CurrentStudents/Forms/AllItems.aspx?id=%2Fsites%2FMcC%2Dmha515%2FCurrentStudents%2FSayantaniBhattacharya%5FAllWork%2FNolan%5Ftemp%2FTestData%5F11%5F17&viewid=c610f0e1%2D59db%2D4fbd%2Dba9c%2D39055c9a52d4&FolderCTID=0x012000261B0DBEDBFA8C4E88517EAC6FA764A0) |
| 2026-11-19 | 30 trials of a Solid slab with tapered end; angle classes `n30deg` (6 trials), `0deg` (8), `30deg` (8), and `nm` (8). This slab setup is consistent with the angle trials through December 3rd. |Processed angle-class CSVs are in `Model_12_02/data_flow/`. Used in the Model_12_02 data check and LSTM/CNN tests (00-04). | [11_19_Data](https://nuwildcat.sharepoint.com/sites/McC-mha515/CurrentStudents/Forms/AllItems.aspx?id=%2Fsites%2FMcC%2Dmha515%2FCurrentStudents%2FSayantaniBhattacharya%5FAllWork%2FNolan%5Ftemp%2FTestData%5F11%5F19&viewid=c610f0e1%2D59db%2D4fbd%2Dba9c%2D39055c9a52d4&FolderCTID=0x012000261B0DBEDBFA8C4E88517EAC6FA764A0) |
| 2026-11-23 | 34 solid-slab angle trials: `n30deg` (10), `0deg` (8), `30deg` (8), and `nm` (8). Slab has a tapered end, consistent with the November 19–December 3 angle series. | Processed angle-class CSVs are in `Model_12_02/data_flow/`. Used in the Model_12_02 data check and LSTM/CNN tests (00-04), including session holdouts. | [11_23_Data](https://nuwildcat.sharepoint.com/sites/McC-mha515/CurrentStudents/Forms/AllItems.aspx?id=%2Fsites%2FMcC%2Dmha515%2FCurrentStudents%2FSayantaniBhattacharya%5FAllWork%2FNolan%5Ftemp%2FTestData%5F11%5F23&viewid=c610f0e1%2D59db%2D4fbd%2Dba9c%2D39055c9a52d4&FolderCTID=0x012000261B0DBEDBFA8C4E88517EAC6FA764A0)|
| 2026-12-01 | Forty angle trials using the solid slab with tapered end: 10 each of `n30deg`, `0deg`, `30deg`, and `nm`. | Raw folders are in `bags_out/12_01/`; processed angle-class CSVs are in `Model_12_02/data_flow/`. Used in the Model_12_02 data check and LSTM/CNN tests (00-04), including session holdouts. | [12_01_Data](https://nuwildcat.sharepoint.com/sites/McC-mha515/CurrentStudents/Forms/AllItems.aspx?id=%2Fsites%2FMcC%2Dmha515%2FCurrentStudents%2FSayantaniBhattacharya%5FAllWork%2FNolan%5Ftemp%2FTestData%5F12%5F01&viewid=c610f0e1%2D59db%2D4fbd%2Dba9c%2D39055c9a52d4&FolderCTID=0x012000261B0DBEDBFA8C4E88517EAC6FA764A0) |
| 2026-12-03 | Additional angle/orientation data was collected at `12p5slab` (12.5 cm from slab to nose tip). |  No December 3 CSVs are in `Model_12_02/data_flow/`, the raw data is saved in the Sharepoint folder and are untagged.| [12_03_Data](https://nuwildcat.sharepoint.com/sites/McC-mha515/CurrentStudents/Forms/AllItems.aspx?id=%2Fsites%2FMcC%2Dmha515%2FCurrentStudents%2FSayantaniBhattacharya%5FAllWork%2FNolan%5Ftemp%2FTestData%5F12%5F03&viewid=c610f0e1%2D59db%2D4fbd%2Dba9c%2D39055c9a52d4&FolderCTID=0x012000261B0DBEDBFA8C4E88517EAC6FA764A0)|

<hr style="border: none; height: 12px; background: #9e544e; border-radius: 6px; margin: 2rem 0;">

## Storage Locations

| Data stage | Current location | Contents / notes |
|---|---|---|
| Raw ROS bags | SharePoint: `bags_out/<MM_DD>/<condition>/` | Tagged ROS bags are organized by collection date and condition. These raw bags are not tracked in Git. |
| IMU/turning CSV exports | `ML_Models/Model_11_01/data/` | `tag_to_imu_format` CSV files, including October 2026 sessions. Described by [Model_11_01 README](../ML_Models/Model_11_01/README.md). |
| Wall-distance data and model outputs | `ML_Models/Model_11_11/` | `data_11_10/` contains November 10 left/right wall CSVs in `tag_to_imu_format`; `models_wall_dist/` contains trained checkpoints, split manifests, and evaluation outputs. See [Model_11_11 README](../ML_Models/Model_11_11/README.md). |
| Angle-classification CSV exports | `ML_Models/Model_12_02/data_flow/` | `tag_imu_to_flow_class` CSV files, dated November 19, November 23, and December 1, 2026. See [Model_12_02 README](../ML_Models/Model_12_02/README.md) for dataset and experiment details. |