# Instruction Manuals and Tutorials

Use this page to find the right guide for each Sealbot workflow.

## Setup

- [Network Setup Manual](Network_Setup_Manual.md): configures and verifies the topside computer's tether network connection and explains the network used by the vehicle, Jetson, and ROS 2.

## Collection
- [Data Collection Setup and Run Procedure](Sealbot_Data_Collection_Setup.md): prepares the BlueROV and Jetson, performs the leak test and calibration, starts collection, and records ROS 2 bags.
- [Data Collection Walkthrough Video](Videos/Data_Collection_Walkthrough.mp4): video demonstration of the data collection setup and procedure.

## Bag Handling

- [Jetson USB Bag Transfer](Jetson_USB_Bag_Transfer.md): mounts an exFAT USB drive on the Jetson, copies ROS bags, verifies the copy, and safely unmounts the drive.
- [AprilTag Bag Post-Processing](AprilTag_Bag_PostProcessing.md): replays a recorded bag through the AprilTag detector and records a tagged output bag with `/detections` and tag transforms.

## Data References

- [ROS Bag Topic Reference](Rosbag_Topic_Descriptions.md): summarizes recorded topics, their purpose, and nominal rates; also notes topics to review in future recording-command cleanup.
- [Data Collection Naming Convention](Sealbot_Data_Collection_Naming.md): explains the ROS bag name patterns used across collection dates and how processed CSV names extend them.
- [Dataset and Test-Day Inventory](Sealbot_Dataset_Inventory.md): provides a chronological index of test conditions, data locations, and documented model use.

Per-day setup details and sample bag summaries are kept in the corresponding
`bags_out/<MM_DD>/README.md` when available.

## Component Datasheets

These are manufacturer or hardware reference documents, not procedure guides:

- [Alvium Camera 1800 U-291m](Product_Manuals/Material_Data_Sheets/Camera/Alvium_Camera_1800_U291m.pdf)
- [8 mm Megapixel FFL Lens](Product_Manuals/Material_Data_Sheets/Camera/8mm_MegaPixel_FFL_Lens_56786.pdf)
- [A603 Carrier Board](Product_Manuals/Material_Data_Sheets/Jetson_Orin_Nano/A603_CarrierBoard_Datasheet.pdf)
- [IRLZ34N MOSFET](Product_Manuals/Material_Data_Sheets/Circuits_Lights/IRLZ34NPbF.pmd%20-%20infineon-irlz34n-datasheet-en.pdf)
- [2N3903 General Purpose Transistor](Product_Manuals/Material_Data_Sheets/Circuits_Lights/2N3903%20-%20General%20Purpose%20Transistors%20-%202N3903-D.pdf)
- [WG-12S0503 DC Converter](Product_Manuals/Material_Data_Sheets/Power_Converters/WG-12S0503-DC-Converter-5V_3A.pdf)
