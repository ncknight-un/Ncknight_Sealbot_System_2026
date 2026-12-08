# Sealbot Data Collection Naming Convention

This guide describes the rosbag naming convention used for four data-collection
test types over the semester. The sections are in collection-date order. CSV
exports retain the rosbag name and add export-specific details, described below.

### 2026-10-20 Calibration and Tag-Family Change

Starting October 20, calibration includes a reference frame for each tag, and follows this documents naming convention. Data prior to this date, have a naming convention and different AprilTag family. Their Readme.md for that test day describe their naming convention seperately. The `Tag25h9` family is used on October 13 and 15. Recordings from 10-20-2026 onward use the `Tag36h11` family of size 8.5mm.

### IMU / Turning Experiment Labeling Pattern (Model_11_01):

> NOTE: Files from all experiment types can be used in the IMU prediction models. This is because they are independent of labeling and take the tag poses as inputs and the IMU as output. Model 11_11 used both straight line and turning model datasets to provide additional data for accel/gyro prediction.

**Filename pattern:**

```text
<run-id>_<condition>[_<turn-setup>]_<MM_DD_YY>_<bag-marker>
```

**Example:** `sub10_L_10_22_26_Tagged`

| Label | Example | Meaning in the IMU test |
|---|---|---|
| Run identifier | `sub1` | Sub-surface run identifier used to distinguish recordings. |
| Class/condition | `L`, `CR`, `CL` | Action class: straight-line run, right turn, or left turn, respectively. Used as a multi-class label in the turning model. |
| Turn setup | `2p5C`, `5C`, `7p5C` | Optional setup token for `CR` and `CL` recordings, describing the turn diameter in meters. |
| Collection date | `10_22_26` | Date the IMU/Turning test was collected. Dates used in Model_11_01: `10_22_26`, `10_27_26`, and `10_29_26`. |
| Bag marker | `Tagged` | Indicates a bag post-processed to include AprilTag detections. |

> Parsing Info: `tag_to_imu_format` method is used for the csv export shape to run the IMU and Turning models.

<hr style="border: none; height: 12px; background: #9e544e; border-radius: 6px; margin: 2rem 0;">


### Wall_Dist (Model_11_11):

The available classifier data is an distance/side classification dataset derived from
tagged Sealbot recordings. Its classifier target is the distance-to-wall condition (All the same in collection: 0.3m) and which side with 2 labels: `p3LWall`, and `p3RWall`.

**Filename pattern:**

```text
<run-id>_<wall-distance-condition>_<MM_DD_YYYY>_<processing-details>
```

**Example:** `sub1_p3LWall_11_10_2026_Tagged`

| Label | Example | Meaning in the Wall_Dist test |
|---|---|---|
| Run identifier | `sub1` | Sub-surface run identifier used to distinguish recordings. |
| Wall-distance condition | `p3LWall`, `p3RWall` | Side of the wall and the 0.3 m distance used for the tests. |
| Collection date | `11_10_2026` | Date the Wall_Dist test was collected `11_10_2026`. |
| Processing Details | `Tagged` | rosbags with the Tagged identifier indicate that the bags have been post processed to include the aprilTag detections.|

> Parsing Info: `tag_imu_to_flow_class` method is used for the csv export shape to run the distance to wall classifier models.

<hr style="border: none; height: 12px; background: #9e544e; border-radius: 6px; margin: 2rem 0;">

### Fishtail Trials (2026-11-12)

These pool-length straight-line trials use the two-link blue tail and the
following observed filename pattern:

```text
sub<run-id>_12cm_<angle>_11_12_2026
```

Example: `sub1_12cm_0deg_11_12_2026`

The recorded angle conditions are `0deg`, `60deg`, and `-60deg`, with 10
runs per condition. The fishtail produces backward flow and was discontinued
because the flow was inconsistent. The meaning of the `12cm` setup token is
to be confirmed. Filenames indicate November 12, but the accompanying record
also says November 17; confirm the correct collection date.

### Object_Detection (Model_12_02):

The available classifier data is an angle-classification dataset derived from
tagged Sealbot recordings. Its classifier target is the angle-to-head
condition, with four labels: `n30deg`, `0deg`, `30deg`, and `nm`. The data
check reports the numeric angle-to-head values as -30, 0, and +30 degrees;
`nm` is the no-mount class rather than a numeric angle.

Additional data was collected on `12_03_2026` for 12.5cm distance mount. This data was not used in the 12_02 model.

**Filename pattern:**

```text
<run-id>_<condition>_<setup>_<MM_DD_YYYY>_tagged
```

Example: `sub1_n30deg_6p6slab_11_19_2026_tagged`


| Label | Example | Meaning in the available classifier data |
|---|---|---|
| Run identifier | `sub1` | Sub-surface run identifier used to distinguish recordings. |
| Class/condition | `n30deg`, `0deg`, `30deg`, `nm` | Target class. The angle classes correspond to -30°, 0°, and +30° relative angle-to-head; `nm` is the no-mount class. |
| Test setup | `6p6slab`,  `12p5slab` | Setup code used for classifying distance of the slab to the sealbot nosetip. It is measured in cm. ie.  `6p6slab` is 6.6cm, and  `12p5slab` is 12.5cm |
| Collection date | `11_19_2026` | Recording session date in month_day_year format. Current classifier data uses sessions `11_19_2026`, `11_23_2026`, and `12_01_2026`. |
| Bag marker | `Tagged` | Indicates a bag post-processed to include AprilTag detections. |

> **Dataset CSV Note**: For the datasets found in the model folders, they are in csv format with the extracted topics and derivations extracted. CSV exports retain the rosbag name and append the selected interval and export type. For example, `tag_imu_to_flow_class` identifies a CSV export for the dist to wall and object orientation classification formats; and are not part of the rosbag name. The `start-end` interval is in seconds.
