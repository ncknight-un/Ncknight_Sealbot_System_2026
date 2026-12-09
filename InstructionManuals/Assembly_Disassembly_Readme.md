# SealBot Disassembly from the BlueROV

How to remove the SealBot payload (Jetson + payload skid) and put the BlueROV back in its standalone setup.

## What you need
- Screwdriver
- WetLink wrench
- Replacement WetLink blanking plug
- Ziploc bag for screws
- SealBot Toolbox Kit

## Steps

### 1. Remove the frame screws
Take out the **6 screws** that hold the frame around the electronics canister. Then lift the frame up to reach the canister. You don't need to take the canister itself apart.

### 2. Open the canister and unplug the Jetson
1. Pull out the locking cord.
2. If the tube is hard to move, open the **pressure release valve** on the back of the canister.
3. Carefully slide the acrylic tube off the front of the BlueROV.
4. Find the Ethernet switch. **Unplug the single red JST connector** that runs from the green line. This disconnects the Jetson from the BlueROV.

### 3. Remove the Ethernet cable and plug the port
1. On the back end cap, find the Jetson's Ethernet penetrator (in the **7.5mm plug** leading to Jetson).
2. Loosen the WetLink plug slightly with the **WetLink wrench**. Then finish unscrewing it by hand.
3. Lift the camera unit and let the cable spin freely as you unscrew it, so the cable doesn't twist up.
4. Slowly pull the Ethernet cable out the back. Don't pull any other wires out with it.
5. Screw the **replacement WetLink plug** into the empty port.
6. Close up the canister: slide the tube back on, close the pressure valve, put the locking cord back, and refit the frame with its 6 screws.

> Be careful with the camera and connections inside the canister so nothing gets dropped or knocked loose.

### 4. Remove the payload skid
1. Take out the **4 screws** on the upper side panels of the BlueROV, 2 on each side.
2. Put the screws in a Ziploc bag and store it in the **SealBot Toolbox Kit**.
3. Lift the BlueROV off the payload skid and set it aside.

The BlueROV is now standalone and back to its original setup. Put the SealBot payload in storage, keeping its Ethernet cable tucked away so it doesn't get damaged.

---

# Assembly 

> To reassembly the BlueROV reverse the disassembly steps and reattach the ethernet port to the BlueROV switch. 

**NOTE: Please do a pressure check before and after both assembly and disassembly**
