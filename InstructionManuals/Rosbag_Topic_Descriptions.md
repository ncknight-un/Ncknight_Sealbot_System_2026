# ROS 2 Bag Topic Reference

This reference describes topics requested by the Sealbot rosbag command and
their nominal publish rates. Rates are based on the current ROS launch and
sensor configuration; actual rates can vary with autopilot response, enabled
nodes, QoS compatibility, and sensor conditions. A requested topic is not
necessarily published or saved in every bag.

BlueROV message rates may be slightly below their requested values and can
vary between trials. Occasional dropped messages can also lower the observed
rate; use each bag's message timestamps and counts to assess its actual rate.

| Topic | What it contains | Nominal rate |
|---|---|---|
| `/camera/image_raw` | Raw camera frames. | 65 Hz. |
| `/camera/camera_info` | Camera calibration and image geometry associated with frames. | 65 Hz, alongside camera frames. |
| `/detections` | AprilTag detections from the active detector. | Up to 65 Hz when detection is enabled; detector is off by default in the collection launch. |
| `/tf` | Dynamic transforms, including detected-tag frames when detection is active. | Publisher-dependent; tag transforms can follow the detector rate, up to about 65 Hz. |
| `/tf_static` | Static coordinate-frame transforms. | Latched/static; published on startup or when static transforms are updated. |
| `/mavros/mavros/imu/data` | IMU orientation, angular velocity, and linear acceleration estimate. | 100 Hz requested for the fast MAVLink messages. |
| `/mavros/mavros/imu/data_raw` | Raw angular velocity and linear acceleration. | 100 Hz requested for `RAW_IMU`. |
| `/mavros/mavros/imu/mag` | Magnetometer measurements. | 100 Hz nominal with the `RAW_IMU` stream; may be sensor-limited. |
| `/mavros/mavros/imu/static_pressure` | Static pressure measurement. | 100 Hz requested for `SCALED_PRESSURE`; actual sensor rate may be lower. |
| `/mavros/mavros/imu/temperature_baro` | Barometer temperature. | Up to the `SCALED_PRESSURE` rate; actual sensor rate may be lower. |
| `/mavros/mavros/global_position/local` | Local-position odometry derived from autopilot position messages. | 100 Hz requested for `GLOBAL_POSITION_INT`; actual rate depends on the FCU. |
| `/mavros/mavros/global_position/compass_hdg` | Compass heading. | 100 Hz requested for `GLOBAL_POSITION_INT`; actual rate depends on the FCU. |
| `/mavros/mavros/global_position/rel_alt` | Relative altitude/depth reference. | 100 Hz requested for `GLOBAL_POSITION_INT`; actual rate depends on the FCU. |
| `/mavros/mavros/local_position/pose` | Local pose estimate. | Nominal 10 Hz MAVLink stream request; FCU-dependent. |
| `/mavros/mavros/local_position/odom` | Local odometry estimate. | Nominal 10 Hz MAVLink stream request; FCU-dependent. |
| `/mavros/mavros/local_position/velocity_body` | Body-frame linear velocity. | Nominal 10 Hz MAVLink stream request; FCU-dependent. |
| `/mavros/mavros/altitude` | Autopilot altitude estimates. | Nominal 10 Hz MAVLink stream request; FCU-dependent. |
| `/mavros/mavros/vfr_hud` | Vehicle speed, heading, throttle, and altitude-related status. | Nominal 10 Hz MAVLink stream request; FCU-dependent. |
| `/mavros/mavros/rc/out` | Output control channels sent to vehicle actuators. | Nominal 10 Hz MAVLink stream request; FCU-dependent. |
| `/mavros/mavros/rc/in` | Input control channels received by the vehicle/control system. | Nominal 10 Hz MAVLink stream request; FCU-dependent. |
| `/mavros/mavros/rc/override` | RC channel override commands. | Control/publisher-dependent; only while override messages are sent. |
| `/mavros/mavros/manual_control/send` | Manual-control commands sent to the autopilot. | Control/publisher-dependent; follows the active input source. |
| `/mavros/mavros/state` | FCU connection, arming, and mode state. | Nominal 10 Hz MAVLink stream request; FCU-dependent. |
| `/mavros/mavros/battery` | Vehicle battery voltage and status. | Nominal 10 Hz MAVLink stream request; FCU-dependent. |
| `/mavros/mavros/sys_status` | Autopilot system, sensor, and battery/load status. | Nominal 10 Hz MAVLink stream request; FCU-dependent. |
| `/mavros/mavros/statustext/recv` | Text status messages received from the autopilot. | Event-driven; only when the autopilot emits status text. |
| `/mavros/mavros/timesync_status` | MAVROS clock synchronization status and timing error. | 10 Hz when MAVROS timesync is active. |
| `/mavros/mavros/rangefinder/rangefinder` | Rangefinder distance measurement. | Nominal 10 Hz MAVLink stream request; actual sensor/FCU rate may vary. |
| `/mavros/mavros/time_reference` | Relationship between sensor/autopilot time and ROS time. | Nominal 10 Hz MAVLink stream request; FCU-dependent. |
| `/sonar_cloud` | Point cloud assembled from the latest Ping360 sonar beams. | Follows `/scan_echo`; optional, approximately up to 29 Hz at 25 m range, and range-dependent. |
| `/scan_echo` | One raw Ping360 sonar echo/beam. | Optional; approximately up to 29 Hz at 25 m range, and range/scan-dependent. |
| `/tag_cylinders` | RViz marker cylinders for detected AprilTags. | Follows non-empty detections; detector-dependent, up to about 65 Hz. |
| `/arena` | Marker array for the four arena boundary walls. | 1 Hz when the ground-station visualization node is running. |
| `/joint_states` | Joint position/velocity/effort values for robot joints. | No publisher is configured in the standard collection launch; depends on an added joint-state source. |
| `/robot_description` | Robot URDF description. | Published on startup or description update; typically latched, not periodic. |
| `/uas1/mavlink_source` | Raw MAVLink packets received from the vehicle link. | Variable; aggregates messages from active MAVLink streams. |
| `/rosout` | ROS 2 node log messages. | Event-driven; varies with logging activity. |
| `/diagnostics` | Aggregated diagnostic status from nodes and hardware. | Publisher-dependent; no single rate is configured for all diagnostic sources. |

The fast MAVLink rates are requested by `bluerov_sensors` at 100 Hz for
`RAW_IMU`, `ATTITUDE`, `SCALED_PRESSURE`, and `GLOBAL_POSITION_INT`. Other
MAVLink streams are requested at 10 Hz. These are requests, not guarantees:
the FCU may reject or limit a message rate. The camera is configured for
65 frames per second. AprilTag detection and sonar are optional in the
collection launch.

## Topics to Review for Future Recording Commands

Across the sample bag summaries reviewed, these requested topics repeatedly
do not appear in the bag metadata and are candidates for removal from the
standard recording command:

- `/mavros/mavros/altitude`
- `/mavros/mavros/rc/override`
- `/mavros/mavros/manual_control/send`

These topics have also repeatedly appeared with zero messages or without a
publisher in the sampled recordings. Review whether they are still needed
before removing them:

- `/mavros/mavros/local_position/pose`
- `/mavros/mavros/local_position/odom`
- `/mavros/mavros/local_position/velocity_body`

The sonar and visualization topics may be not be in the bags, but will appear when doing visualization or playbacks.Before changing the shared recording command, check current
launch configurations and downstream parsers/models for subscribers or
consumers of each topic.
