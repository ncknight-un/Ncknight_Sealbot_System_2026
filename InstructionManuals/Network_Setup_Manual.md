# Sealbot Network Setup Manual

This manual describes the network used during Sealbot data collection and how
to configure the topside user's computer. It complements
[`Sealbot_Data_Collection_Setup.md`](./Sealbot_Data_Collection_Setup.md),
especially its tether-connection, QGroundControl, ground-station, and Jetson
steps.

## 1. Network layout

The BlueROV tether carries the topside Ethernet connection through the
Fathom-X tether boxes. The Jetson is connected by Ethernet to the switch in
the vehicle. The topside computer, BlueOS/Pi, and Jetson use the same private
IPv4 subnet:

| Device | IPv4 address | Subnet mask / prefix | Purpose |
| --- | --- | --- | --- |
| Topside user's computer | `192.168.2.1` | `255.255.255.0` (`/24`) | QGroundControl, Docker ground station, SSH client |
| BlueOS / Raspberry Pi | `192.168.2.2` | `255.255.255.0` (`/24`) | Vehicle management and MAVLink source |
| Jetson | `192.168.2.3` | `255.255.255.0` (`/24`) | ROS 2 data collection and camera |

These addresses match the network notes in the
[`bluerov_sensors` launch file](../ros_ws/src/onboard/bluerov_sensors/launch/bluerov_sensors.launch.py),
the Jetson SSH command in the data-collection manual, and the DDS peer
configuration. Do not assign an address already used by another device.

## 2. Topside computer configuration

The Ubuntu topside PC will need to have a Network Saved config with the following properties. It helps to allow this network to have high priority so it autoconnects when the Tether/FathomX box is connected to the PC:

- IP address: `192.168.2.1`
- Subnet mask: `255.255.255.0` (prefix length `/24`)
- Default gateway: leave blank
- DNS servers: leave blank
- IPv4 method: manual/static
- Adapter: `enx00e08a366906`
- Connect automatically: yes (priority `100`)
- Use as default route: no (`ipv4.never-default` is enabled)

This profile is intended for the tether-facing Ethernet adapter. Leave Wi-Fi and other network adapters unchanged. The static tether address does not provide a gateway or DNS; normal Internet access should continue through the computer's other network connection.

### Check the saved profile:

To inspect the saved configuration:

```bash
nmcli -f connection.id,connection.interface-name,connection.autoconnect,connection.autoconnect-priority,ipv4.method,ipv4.addresses,ipv4.gateway,ipv4.dns,ipv4.never-default \
  connection show "**Network Name**"
```

The interface name is machine-specific. If using another topside PC, identify
its tether-facing adapter with:

```bash
nmcli device status
```

If the profile must be set up again, use **Settings → Network**, select the
wired Fathom-X/tether adapter, then set IPv4 to **Manual** with address
`192.168.2.1`, netmask `255.255.255.0`, no gateway, and no DNS. Enable
automatic connection and ensure it is not configured as the default route.
Use the adapter's own interface name in the profile.

### Verify the active address

After connecting the tether, check which profile is active and the address
applied to the adapter:

```bash
nmcli connection show --active
nmcli -f GENERAL.DEVICE,GENERAL.CONNECTION,GENERAL.STATE,IP4.ADDRESS,IP4.GATEWAY,IP4.DNS \
  device show enx00e08a366906
```

Confirm the active profile is `BlueRov Setup` and the address is
`192.168.2.1/24`. No gateway or DNS should be listed for this adapter.

<!-- CONFIRM: The auto-connect profile details above were verified on
     interface `enx00e08a366906`. If other topside computers are used, record
     their adapter names separately; interface names can differ by computer. -->

## 3. Network protocols used by data collection

### Ethernet and IPv4

The tether acts as an Ethernet link between the topside PC and the vehicle
network. The devices communicate using IPv4 addresses on `192.168.2.0/24`.
The subnet mask means the devices can reach one another directly; the
tether-facing PC connection does not need a router, default gateway, or DNS server for these fixed-address links.

### ROS 2 discovery and data

ROS 2 nodes use DDS for discovery and message transport. The
[`ground-station Docker Compose configuration`](../docker/ground_station/docker-compose.yml)
uses host networking so ROS 2 traffic can reach the PC's network interfaces.
The [`Fast DDS peer profile`](../docker/ground_station/fastdds_peers.xml)
lists localhost and the Jetson at `192.168.2.3`; the container configuration
also sets `ROS_DOMAIN_ID` from the environment, and its
[`entrypoint`](../docker/ground_station/entrypoint.sh) defaults that variable
to `0`. ROS 2 nodes that need to communicate must use the same domain ID.

The ground station is configured to use Fast DDS (`rmw_fastrtps_cpp`) so that
the Fast DDS peer profile is used for discovery. CycloneDDS was previously
tried but caused message dropping during collection; it is not the selected
middleware for this setup.

**The message interface will not work if the Network interface, DDS middleware, or ROS_Domains are not set correctly. Verify each is set up on your computer to comminicate with how the Jetson is set up.**


### MAVLink

The BlueOS/Pi and Jetson also exchange MAVLink traffic separately from ROS 2
DDS. The BlueOS UDP Client endpoint for the Jetson has already been configured
on the ROV to target `192.168.2.3:14551`. New users should not need to create
or change this endpoint during normal setup.

If MAVROS does not receive vehicle data, check that the ROV's saved endpoint
is still present under **BlueOS → MAVLink Endpoints** and still targets the
Jetson at `192.168.2.3:14551`. Reconfiguration should only be needed if the
ROV settings have been reset or the Jetson's address has changed.

## 4. Verify connectivity

If you would like to perform a quikc network check on your PC for communication with the BlueROV and Jetson Sensor System, connect the tether and power the vehicle network, then verify the following from the topside computer.

1. Confirm the active Nework Setup profile has applied `192.168.2.1/24`
   to the tether adapter, as described above.
2. Check that the BlueOS/Pi responds:

   ```bash
   ping 192.168.2.2
   ```

3. Check that the Jetson responds:

   ```bash
   ping 192.168.2.3
   ```

4. Open the BlueOS page at `http://192.168.2.2` in a browser.
5. Connect to the Jetson using the SSH account:

   ```bash
   ssh sealbot@192.168.2.3
   ```

6. With the ground station and data-collection nodes running, confirm that
   ROS 2 topics are visible across the tether, for example:

   ```bash
   ros2 topic list
   ```

   Run this in the ROS 2 environment where the ground station is configured.
   The command is only a discovery check; seeing topics does not by itself
   confirm that camera or sensor data is healthy.

## 5. Troubleshooting

- **No address on the tether adapter:** Check the USB connection to the
  Fathom-X box, reconnect the tether, and confirm you selected the correct
  wired adapter.
- **Duplicate-IP warning or intermittent access:** Make sure only the topside
  computer uses `.1`, BlueOS/Pi uses `.2`, and Jetson uses `.3`.
- **PC can reach BlueOS but not Jetson:** Check that the Jetson is powered,
  connected to the vehicle switch, and configured for `192.168.2.3/24`.
- **SSH fails but ping works:** Check the Jetson SSH service, username, and
  credentials; do not change the network address based on an authentication
  failure.
- **ROS 2 topics are not discovered:** Confirm that the PC and Jetson are on
  the tether network, use the same `ROS_DOMAIN_ID`, and run compatible DDS
  middleware/discovery settings. The ground station should use Fast DDS and
  load the configured peer profile.
- **MAVROS has no vehicle messages:** This endpoint is preconfigured on the
  ROV. Check that the saved BlueOS UDP Client endpoint still targets the
  Jetson at `192.168.2.3:14551`; new users should not need to set it up.
