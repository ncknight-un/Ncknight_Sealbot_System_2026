# Sealbot Data Collection: Setup and Run Procedure

*Additional Reference: Please review video walkthrough by Nolan Knight, recorded December 4, 2026 (22 min).*

---

## Before you start: what you need

- BlueROV with its main battery (fitted with a low-voltage battery checker/beeper)
- Jetson battery: 2200 mAh, 14.8 V lithium (the kit has 3)
- Sealbot toolbox
- Yellow tether + Fathom-X tether box (USB to the PC)
- Xbox controller
- Hand pump for pressure testing
- PC with QGroundControl, Docker, and the Sealbot GitHub repository

## Battery Maintenance:

- A BlueROV and a Lithium Ion Battery Charger are stored in the Blue ROV Wagon. Make sure the batteries are charged to 16.8V before test day.  
- The batteries for the Embedded Jetson System are 4S 2200 mAh 14.8V Lithium Ion Batteries. 
   - They were explicetely designed to for the system for their smaller size than other brands. 

> **Battery life:** The Jetson runs about **1.5 hours max** while collecting data. For long test days, plan to swap the Jetson battery partway through and redo the setup steps.


---

## 1. Power up the BlueROV (main battery - Middle Tube)

1. Make sure the battery checker is attached to the battery. It beeps when the voltage gets too low. **Never run the batteries below this point**.
2. Slide the battery into the middle housing and connect it to the terminal. You'll hear a beep as the BlueROV powers on.
3. Push the cap in **completely**.
4. Secure the end cap with the short locking cord. They slide in underneath the unit; this goes smoothly as long as everything is lined up.

## 2. Power up the Jetson system (Small battery - Bottom Tube)

The Jetson battery powers the camera, the Jetson, and the lights in the bottom tube.

1. Set the battery in its spot beneath the Jetson. Check that the beeper stays on; it sometimes pops off when being inserted.
2. Plug the battery into the one cable below that has nothing connected to it. (You will see that the fan begins to run when the system has been powered up properly).
3. Strap the battery down so it can't move during testing.
4. Tuck the cables in.
5. **Remove the camera lens cover.** (Keep it on whenever you aren't testing, so the lens doesn't get scratched.)
6. Slide the assembly into the tube. It's aluminum and takes more force. Line it up with the notches, same as the BlueROV battery terminal.
7. Secure it with the long locking cord. It helps to have the ROV on a table for this to easily see underneath the unit. 

## 3. Pressure (leak) test: **do this every time, before the water**

This is the most important safety step. A leak will fry the electronics, so ensuring there is no air leak is crucial to the integrety of the ROV and Jetson sensor system.

1. Remove the blue air valves on the back of the sensor tube and one of the ROV chambers. (I prefer the **battery chamber** and the **Jetson chamber**).
2. Plug in both pump tubes.
3. Pump to **10 PSI**, wait about 1 minute, then pump back up to 10 PSI. (The pressure drops at first as air equalizes between the three cylinders through the rear cables.)
   - Pump Setup: https://bluerobotics.com/learn/using-the-vacuum-test-plug/
4. Hold for **10 minutes**.
   - **Pass:** drops about **1 PSI or less**.
   - **Fail:** a significant drop means a leak. Find it before going in the water.
5. **After major changes** (for example swapping the Ethernet penetrator or adding a component), test at **15 PSI for 15 minutes** instead.
6. Remove the pump and reinstall the valves.

> Real example: during the semester, the secondary battery terminal on the ROV worked loose. This test caught it before it leaked.

## 4. Connect the tether

1. Connect the yellow tether to the Fathom-X tether box. The box connects to the PC by USB.
2. Line up the unlock button and twist right to lock.

The Jetson connects by a custom Ethernet cable to a switch on the BlueROV, so once the tether is connected, the PC, BlueROV, and Jetson are all on the BlueROV network. No network setup is needed on the Jetson, as it should automatically connect to the BlueRov Network when powered up. **Please see the documentation for Network Setup if there is an issue**

## 5. QGroundControl and calibration

1. Launch QGroundControl from a terminal. It should show **Disarmed** and **Manual** mode.(`./QGroundControl.AppImage`).
2. **Recalibrate the gyroscope before every test.** Open the BlueROV localhost web page → **Vehicle Setup** → **Configure** → **Gyroscope**(`http://192.168.2.2/vehicle/setup/configure/`).
3. Recalibrating the **compass** and **accelerometer** is likely needed only when setting up for the first time or after major modifications. 
4. In QGroundControl, change the flight mode to **Stabilize**. This help to keep the tether drag and front-mounted test equipment from making the ROV turn or list, allowing it to drive straighter. 

### Xbox controller

It should connect on its own. If it doesn't in QGroundControl:

1. Click the **Q** button → **Vehicle Setup** → **Joystick**.
2. Choose the controller (for example *Xbox Controller 1*). It may default to "Input Remapper gamepad" or something similar. Change it.
3. Check **Enable joystick input**. Without it, the ROV gets no commands.

### Controls reference

| Action | Control |
|---|---|
| Arm | Right "triple-line" (menu) button |
| Disarm | "Double-page" (view) button |
| Forward / back | Right joystick,  up / down |
| Strafe sideways | Right stick, side to side *(usually avoid; we care about forward motion)* |
| Turn (yaw) | Left stick, side to side |
| Up / down | Left stick, up / down |

> Use the controller buttons to arm and disarm instead of the on-screen slider. This is easier with wet hands.

## 6. Start the ground station (Docker + RViz) on the PC

Used for visualization and for post-processing bags.

```bash
cd <path-to>/sealbot/docker/groundstation     # repo root
docker compose up -d        # first run downloads/builds packages; takes a while to build (~15min)
docker compose exec ground_station bash
source install/setup.bash
ros2 launch sealbot_viz sealbot_viz.launch.xml
```

RViz opens. The robot (URDF) and whiskers (MarkerArray) show up in the center once data collection is flowing or a ROSbag is being played. The URDF can be extended later for localization in an arena.

## 7. SSH into the Jetson

```bash
ssh sealbot@192.168.2.3
# password: Robotics!
cd ~/sealbot_ros     # mirror of the ROS packages on the PC / GitHub
```
## 8. Turn on the lights (PWM)

Lights must be on before panel calibration or data collection. Steady lighting = better AprilTag detection.

```bash
echo 0     | sudo tee /sys/class/pwm/pwmchip2/export
echo 50000 | sudo tee /sys/class/pwm/pwmchip2/pwm0/period       # 200 kHz
echo 50000 | sudo tee /sys/class/pwm/pwmchip2/pwm0/duty_cycle   # 100% duty
echo 1     | sudo tee /sys/class/pwm/pwmchip2/pwm0/enable
```

>  **Note:**
> Lighting inside the tube is an area for improvement, and could be explored as an early mechanical fix in the next iteration of this project.

## 9. Calibrate the static panels

Records how the whisker tags sit at rest (out of the water, on the surface) for use as a reference. The panels deform slightly in water and act somewhat like a depth sensor.

```bash
source install/setup.bash
ros2 launch data_collection panel_calibration.launch.xml
```

- It runs for about 20 seconds, records the tags, and averages their positions.
- It prints rotation and translation error per tag as well if you would like to save them for you test notes.
- A successful calibration also confirms the lights are on and the camera can see the tags.

Then **rebuild** so the calibration is baked into the package, and re-source:

```bash
colcon build --packages-selet data_collection
source install/setup.bash
```

## 10. Start data collection

```bash
ros2 launch data_collection data_collection.launch.xml
```

This starts the camera and MAVLink and publishes the raw topics to be bagged.

**Check before recording:**
- [ ] IMU is reported at **100 Hz**
- [ ] Average latency is about **15–20 ms** (it settles toward 15 ms)

> Note: AprilTag detection does **not** run on the ROV during collection. It's done in post-processing. Next steps are to figure out how to do parallel CPU processing of the AprilTag detections in cropped ROI regions in order to run at 65FPS. The Jetson GPU version is less accurate and not ideal for realtime accurate detection.

## 11. Record a ROS bag

Open a **second SSH session** into the Jetson.

```bash
cd ~/bags
ros2 bag record -s mcap -o run1 --max-cache-size 2000000000 \
  --qos-profile-overrides-path ~/bags/qos.yaml \
  /camera/image_raw \
  /camera/camera_info \
  /detections \
  /tf \
  /tf_static \
  /mavros/mavros/imu/data \
  /mavros/mavros/imu/data_raw \
  /mavros/mavros/imu/mag \
  /mavros/mavros/imu/static_pressure \
  /mavros/mavros/imu/temperature_baro \
  /mavros/mavros/global_position/local \
  /mavros/mavros/global_position/compass_hdg \
  /mavros/mavros/global_position/rel_alt \
  /mavros/mavros/local_position/pose \
  /mavros/mavros/local_position/odom \
  /mavros/mavros/local_position/velocity_body \
  /mavros/mavros/altitude \
  /mavros/mavros/vfr_hud \
  /mavros/mavros/rc/out \
  /mavros/mavros/rc/in \
  /mavros/mavros/rc/override \
  /mavros/mavros/manual_control/send \
  /mavros/mavros/state \
  /mavros/mavros/battery \
  /mavros/mavros/sys_status \
  /mavros/mavros/statustext/recv \
  /mavros/mavros/timesync_status \
  /mavros/mavros/rangefinder/rangefinder \
  /mavros/mavros/time_reference \
  /sonar_cloud \
  /scan_echo \
  /tag_cylinders \
  /arena \
  /joint_states \
  /robot_description \
  /uas1/mavlink_source \
  /rosout \
  /diagnostics
```

- The current collection methods follow the naming convention in [Sealbot Data Collection Naming](./Sealbot_Data_Collection_Naming.md).
   - For consistant recording, follow that procedure and test day documentation.
- Use the same topic list and QoS override file for every trial so the data stays consistent.
- The command records the listed camera, AprilTag, TF, MAVROS, and diagnostic topics. A topic must also be publishing and compatible with the QoS overrides to produce messages in the bag.
- Stop recording with **Ctrl+C**. The bag saves to the run folder.

For topic descriptions and which requested topics were absent from the sample
bag, see [ROSbag Topic Descriptions](./Rosbag_Topic_Descriptions.md).

## 12. (Optional) Live whisker visualization

In a third terminal on the Jetson:

```bash
cd ~/ros_ws/
source install/setup.bash
ros2 launch apriltag_bringup apriltag.launch.xml
```

Then watch RViz on the PC. Touching the whiskers should show them moving in real time..

## 13. Shut down / battery swap

> 1. Ctrl+C the bag recording, then the data collection launch.
> 2. Turn the lights off (`echo 0 | sudo tee sys/class/pwm/pwmchip2/pwm0/enable`).
> 3. `sudo shutdown now` on the Jetson before pulling its battery.
> 4. Disarm in QGroundControl, disconnect the tether, remove the batteries, and put the lens cover back on.
> 5. To extract the rosbags from the Jetson, re-establish the system in the lab and see the documentation for Jetson rosbag Transfers. 

---

## Notes for future work

- **Onboard AprilTag detection** is the goal. NVIDIA's GPU AprilTag was tried, but it was **less accurate than CPU** and isn't recommended.
- Suggested path: **crop the image** to only where tags can appear, so CPU detection can reach real-time speed.
- Lighting inside the tube can be improved in the next model.
- The URDF/RViz setup can be extended for localization (sonar packages are already present).

---

## Quick checklist

1. [ ] Battery checkers attached
2. [ ] BlueROV battery in, beep heard, cap sealed
3. [ ] Jetson battery in and strapped, lens cover off, tube sealed
4. [ ] Pressure test passed (10 PSI / 10 min, ≤1 PSI drop; 15/15 after major changes)
5. [ ] Tether connected and locked
6. [ ] QGroundControl open, gyro calibrated, Stabilize mode, joystick enabled
7. [ ] Docker ground station + RViz running
8. [ ] SSH to Jetson, lights on
9. [ ] Panel calibration done, rebuilt, sourced
10. [ ] Data collection running: IMU 100 Hz, latency about 15–20 ms
11. [ ] Bag recording in a new folder
12. [ ] Watch time: Jetson battery lasts about 1.5 h
