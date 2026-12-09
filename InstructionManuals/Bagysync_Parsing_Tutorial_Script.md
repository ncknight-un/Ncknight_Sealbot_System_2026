# BagSync Tutorial

> **Video walkthrough:** This tutorial is made from the transcript of the recorded walkthrough (*Bagsync_Parsing_Tutorial, December 9, 2026, about 8 minutes*). The video shows each step below on screen. Use this document as a written reference so you don't have to rewatch the video.

BagSync is a tool for viewing and parsing the data in the ROS bags recorded on the **SealBot**. With it you can:

- browse topics by time
- crop trials down to their clean middle section
- export labeled CSV datasets that work with the existing models

---

## 1. Setup

The GitHub repository has a `requirements.txt` file next to the `BagSync` folder. It also has a short instruction manual that explains how to recreate the Python environment. Please see **bagsync_vm_manual.md** for reference.

## 2. Launching the Viewer

Launch the bag viewer and point it at one of your tagged bags.

- The walkthrough keeps bags in a `bags_out` folder. You can rename the folder or store your bags anywhere in your environment after you pull them in.
- If you need to open a different bag after launch, use the **Open bag** option in the viewer (see Other Useful Features).

## 3. Viewer Layout

### Right side: camera image and tag overlay

- Shows the camera image with an overlay of the AprilTags detected in each frame.
- You can turn the **tag overlay** off. It's useful for seeing exactly which tags are visible in a given frame.
- Scrub through the timeline to watch how the view changes over the trial.

> In some bags, certain tags may be missing for parts of a trial. In the demo bag, tags 7 and 16 aren't visible at the start. This was caused by leaks during the project (see Known Issues).

### Left side: topics

The left panel lists every topic in the ROS bag plus **derived topics**. Derived topics start with `derived` so you can tell which data was computed after recording.

**Derived topics include:**
- Tag-reference data (pose relative to the reference tags)
- Derived IMU data with **gravity removed**
- Derived heading

**Raw topics include:**
- MAVROS detection information
- Pressure / depth
- Raw IMU data and filtered IMU data
- RC inputs
- TF from camera to tag

## 4. Cropping the Time Window

The **start/stop window** controls are in the bottom left.

- Crop out the noisy beginning and end of each trial, when the robot is starting or stopping. You usually want the consistent data from the middle of the run.
- Click the bag again to reset to the full bag duration.

## 5. Important Note: Autopilot Timing (Before vs. After November 10)

> **Check the README in each data folder before you use it.** This is also noted in all of the data folders.

| Data collected | Autopilot (MAVLink) timing |
|---|---|
| **Before November 10** | MAVLink messages arrived in bunches and were stamped with **arrival time**, not sensor time. BagSync **interpolates** these timestamps in post-processing. |
| **After November 10** | A time-sync system is in place. Messages are stamped with **sensor time** during the trial, so no interpolation step is needed. Messages may still arrive in bunches because of how MAVLink is set up. |

## 6. Exporting Data

### General exports

You can build your own dataset by:
- **Exporting ticked fields only:** check the boxes next to the fields you want.
- **Exporting all fields.**

You can also modify the package to add the specific messages you need.

### Custom format: Tagged IMU Format

Used for the **turning tests** and **IMU replication** data.

1. Choose **Tagged IMU Format → Export CSV**.
2. Pick a save location (for example, Desktop) and click **Save**.
3. Fill in the labeling dialog if appropraite:
   - **Measured against tag:** the default is **live tag 20**. The default static tag is **tag 0**, but tag 0 data can be unreliable on some trial days because of leaks.
   - **Action:** leave blank if you only need IMU data, or set **Straight**, **Right**, or **Left**.
   - **Approximate diameter:** for turning tests, enter the approximate circle diameter. Choosing **Straight** sets the diameter to `-1` automatically.

### Custom format: Tagged IMU Flow

Used for the **wall test** and for measuring **how far an object is in front of the robot and at what angle**.

1. Choose **Tagged IMU Flow → Export CSV** and save (for example, to Desktop).
2. Fill in the labeling dialog:
   - **Reference tag:** live tag 20 is the default.
   - **Test type:** choose **Distance to wall** or **Angle to head**.
   - If the **angle-to-head attachment** was not attached, check that option and the field fills automatically.

> These custom exports add labels that work directly with the models built for this system. They're optional. You can write your own parsing, but these give you a quick, consistent path.

## 7. Other Useful Features

- **Open bag:** open a new bag and browse to wherever your bags are saved.
- **Topic rates / message counts:** list the frequency (Hz) and number of messages for each topic in the bag. Use this to confirm nothing went wrong with a bag and that data collection was consistent across a trial day.
- **Plotting topics:**
  - Uncheck everything, then select the topics you want, such as **derived heading** or **derived IMU (gravity removed)**.
  - Overlapping signals can be hard to read. Use **expand** and **separate** to give each signal its own window.
  - Drag and rearrange the plot windows however you like.

## 8. Known Issues & Improvement Points

- **Leaks during trials:** these caused some tags (for example 7 and 16) to be missing for parts of some trials, and made **tag 0** less reliable as a static reference on some days. Fix this in the next iteration.
- **Pre–November 10 timing:** autopilot data from before November 10 relies on interpolated arrival-time stamps (see Section 5).
