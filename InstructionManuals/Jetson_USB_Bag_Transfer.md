# Copying ROS Bags from the Jetson to a USB Drive

**Device:** Sealbot Jetson  
**Drive format:** exFAT thumb drive  

## 1. Find the Drive

Plug in the drive, then list disks:

```bash
lsblk -f
```

Look for `sda` or `sdb` with a partition underneath (for example, `sdb1`)
and `exfat` as the filesystem type. Ignore `loop`, `zram`, and `nvme0n1`
entries; those are the Jetson's own devices. Use the partition name in place
of `sdb1` in the commands below.

## 2. Mount the Drive

```bash
sudo mkdir -p /mnt/usb
sudo mount.exfat-fuse /dev/sdb1 /mnt/usb -o uid=$(id -u),gid=$(id -g)
```

Do not use `udisksctl mount`: the Jetson kernel does not have a built-in
exFAT driver, so that command fails with `unknown filesystem type 'exfat'`.
A warning that the volume was not unmounted cleanly is usually harmless.

## 3. Check Available Space

Check the size of the data and the free space on the drive:

```bash
du -sh ~/bags/MM_DD
df -h /mnt/usb
```

The `Avail` value from `df` must be larger than the `du` size. Recording uses about 5 GB per minute.

## 4. Copy the Folder

```bash
rsync -ah --info=progress2 ~/bags/MM_DD /mnt/usb/
```

Replace `MM_DD` with the folder you are copying. Leave off the trailing slash
on the source folder so it lands at `/mnt/usb/MM_DD/`. If that folder already
exists on the drive, files merge into it. If the copy is interrupted, rerun
the same command; `rsync` resumes.

## 5. Verify the Copy

```bash
ls /mnt/usb/MM_DD
du -sh ~/bags/MM_DD /mnt/usb/MM_DD
```

Both sizes should match.

## 6. Unmount Before Unplugging

```bash
sync && sudo umount /mnt/usb
```

Wait for the command to return without an error, then unplug the drive.
Removing it without unmounting can corrupt the copy.

## Notes

Only delete data from the Jetson after confirming the copy on another
computer:

```bash
rm -r ~/bags/MM_DD
```