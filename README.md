# Ncknight_Sealbot_System_2026

ROS 2 system and data tools for Sealbot 2.0, a whisker-based flow sensor on a BlueROV, running across a station PC, a Jetson Orin Nano, and the BlueROV.

A camera inside the nose films AprilTags on the whiskers. The tag motion is recorded together with the vehicle's IMU, depth and sonar, and models are trained to estimate the vehicle's motion and to detect flow disturbances from it.

Write-ups:
- [Mechanical setup and BlueROV modification](https://ncknight-un.github.io/2026/09/01/Sealbot-BlueROV-Mod-Mechanical/)
- [Flow detection and state estimation results](https://ncknight-un.github.io/2026/12/02/Sealbot-BlueROV-Mod/)

## Workflow

1. **Collect:** record ROS 2 bags on the Jetson ([setup and run procedure](InstructionManuals/Sealbot_Data_Collection_Setup.md)).
2. **Transfer:** copy the bags off the Jetson by USB ([guide](InstructionManuals/Jetson_USB_Bag_Transfer.md)).
3. **Tag:** replay each bag through the AprilTag detector to record a `_tagged` bag ([guide](InstructionManuals/AprilTag_Bag_PostProcessing.md)).
4. **Export:** sync the tagged bag to the camera frames and export a CSV with bagsync ([README](parsers_rosbag/bagsync_v13/README.md)).
5. **Train and evaluate:** run the scripts in the matching `ML_Models/` folder.

All guides are listed in [InstructionManuals/README.md](InstructionManuals/README.md), including networking, naming conventions, the bag topic reference and the dataset inventory.

## Project structure

- `ros_ws/src/` - ROS 2 Humble workspace.
  - `onboard/` - runs on the Jetson: camera (`camera_bringup`, `vimbax_ros2_driver`), AprilTag detection (`apriltag_bringup`), BlueROV sensors through MAVROS (`bluerov_sensors`), sonar (`ping360_sonar`), and the top-level recording and calibration launches (`data_collection`).
  - `ground_station/sealbot_viz/` - RViz view of the whiskers, arena and sonar.
- `docker/ground_station/` - Docker setup for the ground station.
- `parsers_rosbag/bagsync_v13/` - Bag viewer and CSV exporter. It resamples every topic onto the camera frames and needs no ROS install.
- `ML_Models/` - Experiments, each with its own README:
  - `Model_11_01/` - IMU replication and turn prediction (Tests 1 and 2), plus the side-by-side and whisker-combine video scripts.
  - `Model_11_11/` - Wall-distance experiment.
  - `Model_12_02/` - Flow obstruction angle classification (Test 3): a spectrogram CNN that tells whether the fin slab is at -30, 0 or +30 deg, or absent, plus the position video script.
  - `Unused_Models/` - Earlier experiments.
- `InstructionManuals/` - Setup, data collection, networking and post-processing guides, tutorial videos and component datasheets.
- `CalibrationExample/` - Camera calibration with mrcal, and how to convert the result to `camera_info`.
- `bags_out/` - Output for tagged bag data.

## Quick start

Build the ROS workspace:

```bash
cd ros_ws
source /opt/ros/humble/setup.bash
colcon build
source install/setup.bash
```

Start data collection on the Jetson (full procedure in the [collection guide](InstructionManuals/Sealbot_Data_Collection_Setup.md)):

```bash
ros2 launch data_collection data_collection.launch.xml
```

Start the ground-station container (from the repo root), then open the RViz view inside it:

```bash
docker compose -f docker/ground_station/docker-compose.yml up -d --build
docker compose -f docker/ground_station/docker-compose.yml exec ground_station bash
source install/setup.bash
ros2 launch sealbot_viz sealbot_viz.launch.xml
```

Export a bag to CSV (install steps in the [bagsync README](parsers_rosbag/bagsync_v13/README.md)):

```bash
source ~/bagsync-venv/bin/activate
cd parsers_rosbag/bagsync_v13
python bag_viewer.py /path/to/bag
```

To train or evaluate a model, or to render its videos, see the README in its `ML_Models/` folder.
