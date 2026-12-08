# AprilTag Post-Processing of ROS 2 Bags

This procedure replays a recorded bag through the AprilTag detector on the
Sealbot 2.0 ground station and writes a new bag containing the detections.

## 1. Purpose

This procedure takes a field-recorded bag containing camera and MAVROS data,
replays it through the AprilTag detection pipeline inside the `ground_station`
Docker container, and records a new bag containing the original topics plus
`/detections` and tag poses on `/tf`. The new bag retains the original
timestamps so detections remain aligned with IMU, pressure, and other MAVROS
data.

## 2. Processing Overview

Three processes run at the same time inside the container:

| Process | Command | Role |
|---|---|---|
| Detector | `ros2 launch apriltag_bringup apriltag.launch.xml` | Rectifies `/camera/image_raw` and runs AprilTag detection, publishing `/detections` and `/tf`. |
| Recorder | `ros2 bag record -s mcap -o /bags_out/<bag_name>_tagged --use-sim-time ...` | Writes the original topics plus the new detection topics to `/bags_out/<bag_name>_tagged`. |
| Player | `ros2 bag play <source_bag> --clock -r 0.25` | Replays the original bag from the thumb drive at quarter speed and publishes `/clock` so processes use bag time. |

**Order matters:** start the detector, then the recorder, and the player
last. Any messages published before the recorder is listening, including the
single `/tf_static` message, will be missed.


## 3. Processing Procedure

### Step 1: Mount the Drive and Start the Container

- Plug the thumb drive into the host and confirm it is mounted. It appears
  under its filesystem ID, for example:

  ```bash
  ls /media/$USER/####-####
  ```

- From `docker/ground_station/`, start the container if it is not already
  running:

  ```bash
  docker compose up -d
  ```

- Open three terminals in the container and source the workspace in each:

  ```bash
  docker compose exec ground_station bash
  source /ros_ws/install/setup.bash
  ```

- Find the bag to process:

  ```bash
  ls /media/host/<drive_id>/<MM_DD>
  ros2 bag info /media/host/<drive_id>/<MM_DD>/<source_bag>
  ```

### Step 2: Terminal 1, Start the Detector

```bash
ros2 launch apriltag_bringup apriltag.launch.xml
```

Confirm both components load: `Loaded node '/rectify'` and
`Loaded node '/apriltag'`. Do not start the live VimbaX camera node during
bag processing; it would publish on the same topic as the bag.

### Step 3: Terminal 2, Start the Recorder

Record the processed bag with `_tagged` appended to the source bag name.
The `--use-sim-time` option is required so recorded messages use the bag
clock published by the player.

```bash
ros2 bag record -s mcap -o /bags_out/<bag_name>_tagged --use-sim-time \
  --max-cache-size 2000000000 \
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

### Step 4: Terminal 3, Play the Original Bag

```bash
ros2 bag play /media/host/<drive_id>/<MM_DD>/<source_bag> --clock -r 0.25
```

At `-r 0.25`, the 65 fps camera stream arrives at about 16 Hz, which the
detector can keep up with. A 28-second bag takes about two minutes. The
player prints nothing while playing; that is normal. Within a few seconds of
starting, the recorder should print `Subscribed to topic ...` lines.

### Step 5: Stop the Recorder

When the player returns to the prompt, wait two seconds, then press
**Ctrl+C** in the recorder terminal. The recorder writes `metadata.yaml` only
when it closes, so `ros2 bag info` will report missing metadata if run before
then.

### Step 6: Verify the Output

```bash
ros2 bag info /bags_out/<bag_name>_tagged
```

| Check | Expected |
|---|---|
| `/detections` count | Equal to `/camera/image_raw` count. One detection array is published per image, even if no tag is visible. |
| `/tf` count | Equal to `/detections` count. |
| `/tf_static` count | 1. |
| Start time and duration | Match the original bag. |
| MAVROS topic counts | Match the original bag. |

### Step 7: Fix File Ownership

The container runs as root, so new bags are root-owned on the host. Change
the processed bag's ownership to your user (UID 1000) before leaving the container:

```bash
chown -R 1000:1000 /bags_out/<bag_name>_tagged
```

Repeat Steps 3–7 for each bag. The detector can stay running between bags.


### Pushing Files to the Sharepoint: 

rclone copy ~/Sealbot2.0/bags_out/MM_DD/ "Sealbot Sharepoint:SayantaniBhattacharya_AllWork/Nolan_temp/TestData_MM_DD/Sub_Surface_Runs_Tagged/" -P