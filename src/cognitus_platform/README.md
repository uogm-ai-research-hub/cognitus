# cognitus_platform

Hardware discovery for COGNITUS (package version 1.0.0): at start-up the robot learns what body it runs on and
chooses the sensor profile of `cognitus_spatial.profiles` from it.

Discovery is passive. It reads what the operating system already knows (`/proc`, `/sys`, `/dev` links, ALSA, V4L2
query ioctls without streaming, `xrandr`, `nvpmodel -q`, package versions) and the topics other ROS nodes already
publish (camera intrinsics from one `camera_info` message per camera). It never starts a driver: what sits behind a
driver it may not start (the lidar, the drive base, its IMU and its battery) is the body the installation declares,
its robot profile (`cognitus_motion/config/robots/<robot>`), each part checked on the host: its device present, its
driver's topics published.

## What it finds
| Part | Source |
|---|---|
| Compute module, CPU, memory, GPU, DLA, L4T / JetPack, CUDA, TensorRT, power mode | device tree, `/etc/nv_tegra_release`, `/proc`, the integrated GPU in `/sys` (JetPack 5 and 6 paths), `nvpmodel -q`, dpkg |
| Colour and depth cameras, formats, intrinsics | USB in `/sys`, V4L2 query ioctls, `camera_info` topics |
| Microphone and speaker | `/proc/asound` (USB devices first; HDMI audio only with a monitor attached) |
| Screen and touch | `xrandr` (current and native mode) or the framebuffer, `/proc/bus/input/devices` |
| Lidar | the robot profile's lidar and its driver's parameters (port, range, rate); without a profile, udev links (`/dev/ydlidar`, ...) |
| Drive base, IMU, battery | the robot profile; each device checked on the host, "running" only while its topics are published |

## Sensor profile
`profile_for(report, override)` maps the depth camera found to a profile (`2bc5:0657` ORBBEC Dabai DC1 →
`limo_dabai`, `045e:02ae` Kinect v1 → `nyu_kinect`); with no known depth camera there is no live profile and only
recorded scenes play. A stored override always wins: `data/platform_override.yaml` in the repository (kept out of git,
one file per robot):

```yaml
profile: limo_dabai
```

## Interfaces
- **`platform`** (`platform_node`): publishes the report latched (transient local) on `/cognitus/platform`
  (`std_msgs/String`, JSON). It listens to the graph for `wait_s` (3 s) first, looks again every `rescan_s` (30 s) and
  republishes only when something changed. Parameters: `root` (repository, default the working directory),
  `override_path` (default `<root>/data/platform_override.yaml`), `robot_profile` (the installation's
  `profile.yaml`; the robot launch passes the one of its `robot`), `wait_s`, `rescan_s`.
- **CLI**: `python -m cognitus_platform.discovery [--json] [--ros SECONDS] [--override FILE] [--robot-profile FILE]`;
  `--record FILE` saves every answer of the host as a fixture, `--fixture FILE` replays one.

The report (schema `cognitus.platform/1`) carries `robot`, `compute`, `cameras`, `audio`, `displays`, `lidar`,
`drive_base`, `imu`, `battery`, `ros`, `usb`, `profile`, `capabilities` (one `label` per part found, for the
Console's System page) and `notes` (findings that need attention).

Tests replay a recording of the LIMO Pro on JetPack 6.2.1 (`test/fixtures/limo_pro.json`) with its robot profile.
