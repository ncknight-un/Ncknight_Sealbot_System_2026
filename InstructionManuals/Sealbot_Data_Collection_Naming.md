# Sealbot Data Collection Naming Convention

This guide describes the filename labels used for four data-collection test
types. The files currently available for this guide cover the
Object_Detection classifiers only; the IMU, Turning, and Wall_Dist sections
are left open until their naming examples are available.

### IMU

<!-- FILL IN: Add the IMU filename pattern, a real example, and definitions
     for its labels when IMU naming data is available. -->

### Turning

<!-- FILL IN: Add the Turning filename pattern, a real example, and
     definitions for its labels when Turning naming data is available. -->

### Wall_Dist

<!-- FILL IN: Add the Wall_Dist filename pattern, a real example, and
     definitions for its labels when Wall_Dist naming data is available. -->

### Object_Detection

The available classifier data is an angle-classification dataset derived from
tagged Sealbot recordings. Its classifier target is the angle-to-head
condition, with four labels: `n30deg`, `0deg`, `30deg`, and `nm`. The data
check reports the numeric angle-to-head values as -30, 0, and +30 degrees;
`nm` is the no-mount class rather than a numeric angle.

**Observed processed-file pattern:**

```text
<run-id>_<condition>_<setup>_<MM_DD_YYYY>_tagged_<start>-<end>s_tag_imu_to_flow_class.csv
```

Example:

```text
sub1_n30deg_6p6slab_11_19_2026_tagged_11.32-39.72s_tag_imu_to_flow_class.csv
```

| Label | Example | Meaning in the available classifier data |
|---|---|---|
| Run identifier | `sub1` | Sub-surface run identifier used to distinguish recordings. |
| Class/condition | `n30deg`, `0deg`, `30deg`, `nm` | Target class. The angle classes correspond to -30°, 0°, and +30° relative angle-to-head; `nm` is the no-mount class. |
| Test setup | `6p6slab` | Setup code used for this classifier dataset. Its physical meaning and units are not defined in the available classifier files. |
| Collection date | `11_19_2026` | Recording session date in month_day_year format. Current classifier data uses sessions `11_19_2026`, `11_23_2026`, and `12_01_2026`. |
| Tagged interval | `11.32-39.72s` | Start and end times, in seconds, for the selected tagged interval from the source recording. |
| Processing suffix | `tag_imu_to_flow_class` | Derived classifier-data suffix present in these filenames. It indicates a tagged/IMU-to-flow-class data product; confirm the exact processing stages if needed. |
| File extension | `.csv` | Processed classifier input/data file, rather than the original MCAP bag. |

The classifier data currently summarized in the project uses four classes
(`n30deg`, `0deg`, `30deg`, and `nm`) across the three dates listed above.
Other tagged MCAP files exist in `bags_out/`, but they are not included in
this classifier dataset summary.

