# Camera calibration with mrcal

This example shows how to calibrate the Sealbot camera from a folder of
checkerboard (gingham) images with mrcal, then put the result in the ROS 2
`camera_info` format used by the Sealbot camera launch.

The sample images, resulting mrcal model, and parameter-extraction script are
in [`Cal_Ex_Folder/`](./Cal_Ex_Folder/). The sample model was generated from
full-frame 1944 x 1472 images using the `LENSMODEL_OPENCV8` lens model.

## 1. Prepare the gingham target and images

Use a flat, high-contrast gingham/checkerboard target. Make an **11 x 11
checker-square** board: the intersections inside the outside border form a
10 x 10 grid of internal corners. In the mrcal command below, those corner
counts are passed as `--object-width-n 10` and `--object-height-n 10`.

Measure the distance from the center of one square/corner intersection to the
next, in meters. This is the object spacing passed to mrcal. The sample
command uses `0.004` (4 mm); replace that with the measured spacing of the
target you actually photographed. An incorrect spacing affects the estimated
target geometry and absolute scale.

Capture a set of sharp images with the whole target visible. Move and tilt the
board between shots so it appears at different positions, distances, and
orientations in the image; include views near the image edges. Avoid blurry
images and reflections. Keep all calibration images at the same camera
resolution and sensor configuration. Use the full 1944 x 1472 frame for the
workflow below; the Sealbot camera later crops that frame to an ROI.

Put the images in a calibration folder and give them a consistent name, for
example `img1.png`, `img2.png`, etc. The sample folder uses that naming
pattern.

## 2. Run mrcal

Install mrcal so `mrcal-calibrate-cameras` and its Python module are available.
From the calibration-image folder, run:

```bash
mrcal-calibrate-cameras \
  --lensmodel LENSMODEL_OPENCV8 \
  --focal 1778 \
  --object-width-n 10 \
  --object-height-n 10 \
  --object-spacing 0.004 \
  'img*.png'
```

Change `--object-spacing` to the measured spacing in meters. `--focal 1778`
is the starting focal-length estimate used for this camera; it is not the
final calibrated focal length. Check `mrcal-calibrate-cameras --help` if your
mrcal version uses different options.

mrcal detects the checkerboard corners and writes a camera model, normally
named `camera-0.cameramodel`. The sample model records the exact command and
fit diagnostics in its header. Review the reprojection-error/outlier
diagnostics and the calibration visualization; if the fit is poor, remove
blurry or incorrectly detected images and capture additional varied views.

## 3. Read the calibrated parameters

With mrcal's Python package available, run the supplied script from the
calibration folder (or update the model path in the script):

```bash
python3 extract_parameters.py
```

The script loads `camera-0.cameramodel` and prints `fx`, `fy`, `cx`, `cy`, and
the distortion coefficients. For `LENSMODEL_OPENCV8`, the intrinsics are
ordered as:

```text
fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6
```

The first four values are for the full-frame image coordinates. The
distortion values are in the order expected by ROS's
`rational_polynomial` model after writing them as
`k1, k2, p1, p2, k3, k4, k5, k6`.

## 4. Convert full-frame intrinsics to the Sealbot ROI

The active Sealbot camera configuration in
[`cleanparams11_23_ROI.xml`](../ros_ws/src/onboard/camera_bringup/config/cleanparams11_23_ROI.xml)
uses a crop with:

| Setting | Value |
| --- | ---: |
| Full-frame size | 1944 x 1472 |
| ROI offset X, Y | 256, 240 |
| ROI width, height | 1336 x 1108 |

When calibrating full-frame images and using that ROI, subtract the ROI
offsets from the calibrated principal point:

```text
cx_roi = cx_full - 256
cy_roi = cy_full - 240
```

Keep `fx`, `fy`, and the distortion coefficients unchanged. Cropping shifts
the principal point but does not scale the focal lengths. If the calibration
images were already cropped, use their principal point as-is instead of
subtracting the offset again.

## 5. Write the ROS camera-info YAML

Update
[`camera_info11_23_ROI.yaml`](../ros_ws/src/onboard/camera_bringup/config/camera_info11_23_ROI.yaml)
with the parameters from the **new** calibration. Use the cropped dimensions
for `image_width` and `image_height`; put the ROI-adjusted principal point in
both `camera_matrix` and `projection_matrix`. The structure is:

```yaml
image_width: 1336
image_height: 1108
camera_name: DEV_1AB22C0B5BB3
camera_matrix:
  rows: 3
  cols: 3
  data: [fx, 0.0, cx_roi, 0.0, fy, cy_roi, 0.0, 0.0, 1.0]
distortion_model: rational_polynomial
distortion_coefficients:
  rows: 1
  cols: 8
  data: [k1, k2, p1, p2, k3, k4, k5, k6]
rectification_matrix:
  rows: 3
  cols: 3
  data: [1, 0, 0, 0, 1, 0, 0, 0, 1]
projection_matrix:
  rows: 3
  cols: 4
  data: [fx, 0.0, cx_roi, 0.0, 0.0, fy, cy_roi, 0.0, 0.0, 0.0, 1.0, 0.0]
```

Replace the symbolic entries with numeric values; do not copy the existing
calibration numbers unless they came from the calibration you intend to use.
Keep the distortion-model name and coefficient order consistent with
`LENSMODEL_OPENCV8`. The node loads this file through
`camera_info_url` in
[`sealbot_camera.launch.xml`](../ros_ws/src/onboard/camera_bringup/launch/sealbot_camera.launch.xml).
If the camera ROI changes, update the YAML dimensions and principal-point
offsets to match `cleanparams11_23_ROI.xml`.
