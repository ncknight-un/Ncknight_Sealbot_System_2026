# ROS 2 Bag Recording: Procedure and Topic Reference

This manual documents the bag-recording command used during data collection
and describes what was present in the supplied MCAP bag summary. Counts and
topic presence below refer to:

```text
sub1_nm_6p6slab_12_01_2026_tagged_0.mcap
```

The bag summary reports **68,834 messages** over **152.646697422 seconds**
(about 2 min 33 s), with an MCAP size of **3.4 GiB**. A topic that appears
with a count of zero was included in the bag's topic metadata but had no
messages stored. That differs from a topic absent from the topic summary
entirely.

## 1. Record a bag

Run the recorder in the ROS 2 environment where the topics are available,
typically in a second SSH session to the Jetson. The command uses MCAP
storage, writes to a bag directory named `run1` in the current directory,
allows up to 2,000,000,000 bytes for the recording cache, and loads QoS
overrides from `~/bags/qos.yaml`.

For the example below, first change to `~/bags`. Change `run1` to a new name
for each run; do not reuse an existing output directory.

```bash
cd ~/bags
ros2 bag record -s mcap -o run1 --max-cache-size 2000000000 \
  --qos-profile-overrides-path ~/bags/qos.yaml \
  /camera/image_raw /camera/camera_info /detections /tf /tf_static \
  /mavros/mavros/imu/data /mavros/mavros/imu/data_raw /mavros/mavros/imu/mag \
  /mavros/mavros/imu/static_pressure /mavros/mavros/imu/temperature_baro \
  /mavros/mavros/global_position/local /mavros/mavros/global_position/compass_hdg \
  /mavros/mavros/global_position/rel_alt \
  /mavros/mavros/local_position/pose /mavros/mavros/local_position/odom \
  /mavros/mavros/local_position/velocity_body \
  /mavros/mavros/altitude /mavros/mavros/vfr_hud \
  /mavros/mavros/rc/out /mavros/mavros/rc/in /mavros/mavros/rc/override \
  /mavros/mavros/manual_control/send \
  /mavros/mavros/state /mavros/mavros/battery /mavros/mavros/sys_status \
  /mavros/mavros/statustext/recv /mavros/mavros/timesync_status \
  /mavros/mavros/rangefinder/rangefinder /mavros/mavros/time_reference \
  /sonar_cloud /scan_echo /tag_cylinders /arena /joint_states /robot_description \
  /uas1/mavlink_source /rosout /diagnostics
```

Stop the recording with **Ctrl+C** and allow rosbag to finish writing before
disconnecting or powering down. The produced bag can be checked with:

```bash
ros2 bag info run1
```

<!-- CONFIRM: Confirm that `~/bags` is the intended output location on the
     Jetson and that this bag command is always run from that directory.
     The command's relative `-o run1` output path depends on the current
     directory. -->
<!-- CONFIRM: Confirm whether the cache value is intended to be 2,000,000,000
     bytes and whether the Jetson has sufficient memory for the chosen
     recording workload. -->

## 2. Topics in the supplied bag

Counts are copied from the supplied `ros2 bag info` output. Names and types
identify the messages; descriptions summarize their usual role based on the
topic/type names. Where the intended project-specific meaning is unclear, a
comment asks for confirmation.

### Camera, detections, and transforms

| Topic | Message type | Messages | Description |
| --- | --- | ---: | --- |
| `/camera/image_raw` | `sensor_msgs/msg/Image` | 2,434 | Raw camera frames. |
| `/camera/camera_info` | `sensor_msgs/msg/CameraInfo` | 2,434 | Camera calibration and image geometry associated with camera frames. |
| `/detections` | `apriltag_msgs/msg/AprilTagDetectionArray` | 2,434 | AprilTag detections published as an array for each processed image/frame. |
| `/tf` | `tf2_msgs/msg/TFMessage` | 2,434 | Dynamic coordinate-frame transforms. |
| `/tf_static` | `tf2_msgs/msg/TFMessage` | 4 | Static coordinate-frame transforms. |
| `/arena` | `visualization_msgs/msg/MarkerArray` | 38 | Visualization markers representing an arena or arena-related geometry. |
| `/tag_cylinders` | `visualization_msgs/msg/MarkerArray` | 0 | Marker array for tag-cylinder visualization; present in metadata, but no messages were recorded. |
| `/joint_states` | Not listed in supplied bag summary | Not listed | Requested by the command, but absent from the supplied topic information. |
| `/robot_description` | `std_msgs/msg/String` | 1 | Robot model description, commonly a URDF string. |

<!-- CONFIRM: Explain precisely what `/arena` and `/tag_cylinders` visualize
     in this project, and whether these topics are expected to be populated
     during ordinary data collection. `/tag_cylinders` has zero recorded
     messages in the supplied bag. -->

### MAVROS IMU and environmental measurements

| Topic | Message type | Messages | Description |
| --- | --- | ---: | --- |
| `/mavros/mavros/imu/data` | `sensor_msgs/msg/Imu` | 3,709 | IMU estimate, typically containing orientation, angular velocity, and linear acceleration. |
| `/mavros/mavros/imu/data_raw` | `sensor_msgs/msg/Imu` | 3,658 | Raw IMU angular-velocity and linear-acceleration measurements. |
| `/mavros/mavros/imu/mag` | `sensor_msgs/msg/MagneticField` | 3,660 | Magnetometer measurement. |
| `/mavros/mavros/imu/static_pressure` | `sensor_msgs/msg/FluidPressure` | 3,696 | Static fluid/air pressure measurement. |
| `/mavros/mavros/imu/temperature_baro` | `sensor_msgs/msg/Temperature` | 3,659 | Barometer temperature measurement. |
| `/mavros/mavros/rangefinder/rangefinder` | `sensor_msgs/msg/Range` | 357 | Rangefinder measurement. |
| `/mavros/mavros/time_reference` | `sensor_msgs/msg/TimeReference` | 379 | Reference between a device/sensor time source and ROS time. |
| `/mavros/mavros/timesync_status` | `mavros_msgs/msg/TimesyncStatus` | 344 | MAVROS time-synchronization status and timing error information. |

### MAVROS navigation and vehicle state

| Topic | Message type | Messages | Description |
| --- | --- | ---: | --- |
| `/mavros/mavros/global_position/local` | `nav_msgs/msg/Odometry` | 3,695 | Local-position odometry from MAVROS. |
| `/mavros/mavros/global_position/compass_hdg` | `std_msgs/msg/Float64` | 3,694 | Compass heading in degrees. |
| `/mavros/mavros/global_position/rel_alt` | `std_msgs/msg/Float64` | 3,708 | Relative altitude. |
| `/mavros/mavros/local_position/pose` | `geometry_msgs/msg/PoseStamped` | 0 | Local pose; present in metadata, but no messages were recorded. |
| `/mavros/mavros/local_position/odom` | `nav_msgs/msg/Odometry` | 0 | Local odometry; present in metadata, but no messages were recorded. |
| `/mavros/mavros/local_position/velocity_body` | `geometry_msgs/msg/TwistStamped` | 0 | Body-frame velocity; present in metadata, but no messages were recorded. |
| `/mavros/mavros/altitude` | Not listed in supplied bag summary | Not listed | Requested by the command, but absent from the supplied topic information. |
| `/mavros/mavros/vfr_hud` | `mavros_msgs/msg/VfrHud` | 345 | MAVLink VFR HUD data such as air/ground speed, heading, throttle, and altitude-related values. |
| `/mavros/mavros/state` | `mavros_msgs/msg/State` | 45 | MAVROS connection, arming, and vehicle-mode state. |
| `/mavros/mavros/battery` | `sensor_msgs/msg/BatteryState` | 356 | Vehicle battery voltage and status measurements. |
| `/mavros/mavros/sys_status` | `mavros_msgs/msg/SysStatus` | 363 | MAVLink system status, sensor health, and battery/load-related fields. |
| `/mavros/mavros/statustext/recv` | `mavros_msgs/msg/StatusText` | 2 | Status text received from the vehicle. |

<!-- CONFIRM: `/mavros/mavros/local_position/pose`, `/odom`, and
     `/velocity_body` have zero messages while other position-related topics
     have messages. Confirm whether these zero counts are expected or whether
     their publishers/configuration should be checked. -->

### MAVROS control, radio, and raw link data

| Topic | Message type | Messages | Description |
| --- | --- | ---: | --- |
| `/mavros/mavros/rc/out` | `mavros_msgs/msg/RCOut` | 356 | RC output channels sent toward the vehicle actuators. |
| `/mavros/mavros/rc/in` | `mavros_msgs/msg/RCIn` | 354 | RC input channels received from the vehicle/control system. |
| `/mavros/mavros/rc/override` | Not listed in supplied bag summary | Not listed | Requested by the command, but absent from the supplied topic information. |
| `/mavros/mavros/manual_control/send` | Not listed in supplied bag summary | Not listed | Requested by the command, but absent from the supplied topic information. |
| `/uas1/mavlink_source` | `mavros_msgs/msg/Mavlink` | 26,527 | Raw MAVLink messages received from the `uas1` source. |

<!-- CONFIRM: Clarify whether `/mavros/mavros/rc/override` and
     `/mavros/mavros/manual_control/send` are expected to publish during these
     trials. They were requested by the command but do not appear in the
     supplied bag topic information. -->

### Sonar, logging, and diagnostics

| Topic | Message type | Messages | Description |
| --- | --- | ---: | --- |
| `/sonar_cloud` | `sensor_msgs/msg/PointCloud2` | 0 | Sonar point cloud; present in metadata, but no messages were recorded. |
| `/scan_echo` | Not listed in supplied bag summary | Not listed | Requested by the command, but absent from the supplied topic information. |
| `/rosout` | `rcl_interfaces/msg/Log` | 103 | ROS 2 node log messages. |
| `/diagnostics` | `diagnostic_msgs/msg/DiagnosticArray` | 45 | Aggregated diagnostic status from nodes and hardware. |

<!-- CONFIRM: Identify the sonar driver/source expected to publish
     `/sonar_cloud` and `/scan_echo`, and whether sonar was enabled for this
     run. `/sonar_cloud` is listed with zero messages; `/scan_echo` is absent
     from the supplied bag information. -->

## 3. Requested topics absent from the supplied bag summary

These topics appear in the recording command but do **not** appear in the
provided `ros2 bag info` topic list:

- `/mavros/mavros/altitude`
- `/mavros/mavros/rc/override`
- `/mavros/mavros/manual_control/send`
- `/scan_echo`
- `/joint_states`

Their absence means the supplied summary does not show them as recorded
topics. It does not by itself establish whether the publishers were missing,
the topics were unavailable when recording started, QoS prevented
subscription, or the summary came from a different run. Check the live topic
list and `ros2 bag info` for the specific run before concluding why.

The following topics **are** listed in the bag information but have zero
messages:

- `/mavros/mavros/local_position/pose`
- `/mavros/mavros/local_position/odom`
- `/mavros/mavros/local_position/velocity_body`
- `/sonar_cloud`
- `/tag_cylinders`
