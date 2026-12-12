# Ncknight_Sealbot_System_2026

ROS 2 system and data tools for Sealbot 2.0, a whisker-based flow sensor on a BlueROV, running across a station PC, a Jetson Orin Nano, and the BlueROV.

Write-ups:
- [Mechanical setup and BlueROV modification](https://ncknight-un.github.io/2026/09/01/Sealbot-BlueROV-Mod-Mechanical/)
- [Flow detection and state estimation results](https://ncknight-un.github.io/2026/12/02/Sealbot-BlueROV-Mod/)

## Project structure

- `ros_ws/src/` - ROS 2 Humble workspace. `onboard/` holds the robot drivers and launch packages; `ground_station/` holds visualization.
- `docker/ground_station/` - Docker setup for the ground station.
- `parsers_rosbag/bagsync_v13/` - Syncs ROS 2 bag topics to camera frames and exports CSVs.
- `ML_Models/` - Experiments, each with its own README:
  - `Model_11_01/` - IMU replication and turn prediction (Tests 1 and 2).
  - `Model_11_11/` - Wall-distance experiment.
  - `Model_12_02/` - Flow obstruction angle classification (Test 3).
  - `Unused_Models/` - Earlier experiments.
- `InstructionManuals/` - Setup, data collection, networking, and post-processing guides.
- `CalibrationExample/` - Camera calibration example.
- `bags_out/` - Output for tagged bag data.

## Quick start

Build the ROS workspace:

```bash
cd ros_ws
source /opt/ros/humble/setup.bash
colcon build
source install/setup.bash
```

Start the ground-station container (from the repo root):

```bash
docker compose -f docker/ground_station/docker-compose.yml up --build
```

Export a bag to CSV (see the [bagsync README](parsers_rosbag/bagsync_v13/README.md)):

```bash
cd parsers_rosbag/bagsync_v13
python3 bag_viewer.py /path/to/bag
```

To train or evaluate a model, see the README in its `ML_Models/` folder.
