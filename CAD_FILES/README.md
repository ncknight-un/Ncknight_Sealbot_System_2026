# CAD Files

STEP models of the Sealbot 2.0 hardware: the BlueROV Assembly, the whisker sensor nose,
the electronics and camera mounts, and the test-arena fixtures. 

**NOTE: If there is an issue with the CAD models, please reach out to me (Nolan Knight) and I will work with you to get the model filetype that you need.**

## Contents

**Vehicle assemblies**
- `BlueROV_Assembly.step`, `BlueROV_CapsuleAssembly.step`: the full vehicle
  and its electronics capsule.
- `BR-*.step`: Blue Robotics stock parts, named by part number and revision.

**Whisker sensor nose (custom)**
- `Custom_SealHead_Mount_V3.step`, `Custom_SealHead_Mount_V4.step`: seal-head mount. V4 is the latest model for improved mounting, but V3 is on the actual robot. I would recommend addressing this model to allow for greater overlap in compression for the whisker array panels to reduce the leak. I think the compression area could be improved.
- `Custom_WhiskerPlateSeal.step`: whisker plate seal for over the whiskers. 
- `Custom_Pressure_Cylandar_V3.step`: pressure cylinder mount to isolate electronics from the whisker head. 
- `Puck_LED_Assembly.step`, `Puck_LED_Shell_Model.step`,
  `Puck_LED_Acrylic_Model.step`: LED puck that lights the tags.

**Electronics and camera**
- `A603_Jetson_Module.step`: Jetson carrier board and module for modeling.
- `Alvium_Camera_Assembly.step`, `Alvium_Camera_Mount_NonUSB_ShortCable (~recovered).step`:
  Alvium camera and its mount.
- `6mm_C_series_Edmond_Camera.step`: 6 mm C-series lens.
- `DC_Converter_Spacer_12V_Model.step`: 12 V DC converter spacer.
- `Square_Tray_Custom.step`, `Circle_Tray_4in.step`: electronics trays.

**Test arena fixtures**
- `0.25m_Flow_Post.step`: flow post.
- `Angle_Mount_SlabFin.step`: angled mount for the fin slab (-30, 0, +30 deg).
- `WallFinV2.step`: wall fin.
- `Fish_Tail_Assembly.step`: fish-tail assembly.

## Drawings

`CAD_Drawings_Custom/` holds PDF drawings for the custom machined parts:
the whisker plate seal and the pressure cylinder (V3).
