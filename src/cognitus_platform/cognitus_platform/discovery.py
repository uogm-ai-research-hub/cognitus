"""Hardware discovery: what body COGNITUS runs on, found passively at start-up.

The robot reads what the operating system already knows (``/proc``, ``/sys``, ``/dev`` links, ALSA, V4L2 query
ioctls, ``xrandr``, ``nvpmodel -q``, package versions and the topics other ROS nodes already publish) and never
starts a driver.  What sits behind a driver discovery may not start (the lidar, the drive base, its IMU and its
battery) is the body the installation declares, its robot profile (``cognitus_motion/config/robots/<robot>``): each
declared part is checked on the host (its device present, its driver's topics live), so the report says what the
robot is meant to have and whether it is there.

Every probe is a pure function over a ``Host`` (file, directory, link, command and V4L2 readers), so a host can be
recorded once (``--record``) and replayed in tests (``FixtureHost``).  ``build_report`` turns the probes into one JSON
report (schema ``cognitus.platform/1``) for the Console's System page, the session log and the brain (does the robot
have a microphone, a touchscreen); ``profile_for`` chooses the sensor profile of ``cognitus_spatial.profiles`` from the depth camera
found, and a stored override (``data/platform_override.yaml``, ``profile: <name>``) always wins.

    python -m cognitus_platform.discovery --json           # this host
    python -m cognitus_platform.discovery --ros 3 --json   # plus intrinsics from live camera_info topics
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence

SCHEMA = "cognitus.platform/1"
COMMAND_TIMEOUT_S = 4.0

# --------------------------------------------------------------------------------------------------- host readers


class Host:
    """The live system, read-only."""

    def read(self, path: str) -> Optional[str]:
        try:
            with open(path, "rb") as handle:
                return handle.read(1 << 20).decode("utf-8", "replace")
        except OSError:
            return None

    def listdir(self, path: str) -> List[str]:
        try:
            return sorted(os.listdir(path))
        except OSError:
            return []

    def readlink(self, path: str) -> Optional[str]:
        try:
            return os.readlink(path)
        except OSError:
            return None

    def run(self, argv: Sequence[str]) -> Optional[str]:
        env = dict(os.environ)
        env.setdefault("DISPLAY", ":0")  # the robot's screen session (xrandr)
        try:
            done = subprocess.run(list(argv), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                                  timeout=COMMAND_TIMEOUT_S, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.decode("utf-8", "replace")

    def v4l2(self, device: str) -> Optional[dict]:
        from . import v4l2
        return v4l2.describe(device)

    def home(self) -> str:
        return os.path.expanduser("~")


class RecordingHost(Host):
    """The live system, remembering every answer so the host can be replayed (``FixtureHost``)."""

    def __init__(self) -> None:
        self.record: Dict[str, dict] = {"read": {}, "listdir": {}, "readlink": {}, "run": {}, "v4l2": {}}

    def read(self, path):
        self.record["read"][path] = value = super().read(path)
        return value

    def listdir(self, path):
        self.record["listdir"][path] = value = super().listdir(path)
        return value

    def readlink(self, path):
        self.record["readlink"][path] = value = super().readlink(path)
        return value

    def run(self, argv):
        self.record["run"][" ".join(argv)] = value = super().run(argv)
        return value

    def v4l2(self, device):
        self.record["v4l2"][device] = value = super().v4l2(device)
        return value

    def home(self):
        self.record["home"] = value = super().home()
        return value


class FixtureHost(Host):
    """A recorded host: answers from a ``RecordingHost`` record; anything not recorded is absent."""

    def __init__(self, record: dict) -> None:
        self.data = record

    def read(self, path):
        return self.data.get("read", {}).get(path)

    def listdir(self, path):
        return list(self.data.get("listdir", {}).get(path) or [])

    def readlink(self, path):
        return self.data.get("readlink", {}).get(path)

    def run(self, argv):
        return self.data.get("run", {}).get(" ".join(argv))

    def v4l2(self, device):
        return self.data.get("v4l2", {}).get(device)

    def home(self):
        return self.data.get("home", "/home/robot")


def _first_line(text: Optional[str]) -> str:
    return (text or "").strip().splitlines()[0].strip() if (text or "").strip() else ""


def _int(text: Optional[str], base: int = 10) -> Optional[int]:
    try:
        return int((text or "").strip(), base)
    except ValueError:
        return None


# --------------------------------------------------------------------------------------------------- compute

# L4T release -> JetPack (NVIDIA's release table)
JETPACK = {"32.7.1": "4.6.1", "32.7.2": "4.6.2", "32.7.3": "4.6.3", "32.7.4": "4.6.4", "32.7.5": "4.6.5",
           "35.1.0": "5.0.2", "35.2.1": "5.1", "35.3.1": "5.1.1", "35.4.1": "5.1.2", "35.5.0": "5.1.3",
           "35.6.0": "5.1.4", "36.3.0": "6.0", "36.4.0": "6.1", "36.4.3": "6.2", "36.4.4": "6.2.1"}

# device-tree compatible -> module name, CUDA cores, deep-learning accelerators (NVIDIA module data sheets)
JETSON_MODULES = {
    "nvidia,p3767-0000": ("NVIDIA Jetson Orin NX 16GB", 1024, 2),
    "nvidia,p3767-0001": ("NVIDIA Jetson Orin NX 8GB", 1024, 1),
    "nvidia,p3767-0003": ("NVIDIA Jetson Orin Nano 8GB", 1024, 0),
    "nvidia,p3767-0004": ("NVIDIA Jetson Orin Nano 4GB", 512, 0),
    "nvidia,p3767-0005": ("NVIDIA Jetson Orin Nano 8GB", 1024, 0),
    "nvidia,p3448-0000": ("NVIDIA Jetson Nano 4GB", 128, 0),
    "nvidia,p3448-0002": ("NVIDIA Jetson Nano 4GB", 128, 0),
}
GPU_ARCHITECTURE = {"nvidia,tegra234": "Ampere", "nvidia,tegra194": "Volta", "nvidia,tegra210": "Maxwell"}
ARM_CORES = {"0xd03": "Cortex-A53", "0xd05": "Cortex-A55", "0xd07": "Cortex-A57", "0xd08": "Cortex-A72",
             "0xd0b": "Cortex-A76", "0xd42": "Cortex-A78AE"}


def l4t_release(text: Optional[str]) -> Optional[str]:
    """``# R35 (release), REVISION: 4.1, ...`` -> ``35.4.1``."""
    match = re.search(r"#\s*R(\d+)\s*\(release\),\s*REVISION:\s*(\d+)\.(\d+)", text or "")
    return "{}.{}.{}".format(*match.groups()) if match else None


def probe_compute(host: Host) -> dict:
    model = (host.read("/proc/device-tree/model") or "").replace("\0", "").strip() or None
    compatible = [c for c in (host.read("/proc/device-tree/compatible") or "").split("\0") if c]
    cpuinfo = host.read("/proc/cpuinfo") or ""
    cores = len(re.findall(r"^processor\s*:", cpuinfo, re.M)) or None
    cpu = None
    names = re.findall(r"^model name\s*:\s*(.+)$", cpuinfo, re.M)
    parts = re.findall(r"^CPU part\s*:\s*(0x[0-9a-f]+)$", cpuinfo, re.M)
    if parts and parts[0] in ARM_CORES:
        cpu = "Arm " + ARM_CORES[parts[0]]
    elif names:
        cpu = names[0].strip()
    mem = re.search(r"^MemTotal:\s*(\d+)", host.read("/proc/meminfo") or "", re.M)
    mem_kib = int(mem.group(1)) if mem else None
    out = {"model": model, "cpu": cpu, "cpu_cores": cores,
           "memory_gib": round(mem_kib / 1048576.0, 1) if mem_kib else None, "accelerators": []}

    module = next((JETSON_MODULES[c] for c in compatible if c in JETSON_MODULES), None)
    arch = next((GPU_ARCHITECTURE[c] for c in compatible if c in GPU_ARCHITECTURE), None)
    l4t = l4t_release(host.read("/etc/nv_tegra_release"))
    if module or l4t:
        out["jetson"] = {"module": module[0] if module else None, "l4t": l4t,
                         "jetpack": JETPACK.get(l4t or ""), "power_mode": None}
        query = host.run(["nvpmodel", "-q"]) or ""
        mode = re.search(r"NV Power Mode:\s*(\S+)", query)
        if mode:
            out["jetson"]["power_mode"] = mode.group(1)
    integrated = bool(host.listdir("/sys/devices/gpu.0") or host.listdir("/sys/devices/platform/gpu.0"))
    if integrated:  # the integrated GPU of a Jetson (/sys/devices/gpu.0 up to JetPack 5, under platform/ since 6)
        gpu = {"kind": "gpu", "name": "NVIDIA {} GPU".format(arch) if arch else "NVIDIA integrated GPU",
               "integrated": True, "cuda_cores": module[1] if module else None, "max_clock_mhz": None}
        clocks = ["/sys/devices/gpu.0/devfreq/" + n for n in host.listdir("/sys/devices/gpu.0/devfreq")] + \
            ["/sys/class/devfreq/" + n for n in host.listdir("/sys/class/devfreq") if n.endswith(".gpu")]
        for node in clocks:
            hz = _int(host.read(node + "/max_freq"))
            if hz:
                gpu["max_clock_mhz"] = round(hz / 1e6)
        out["accelerators"].append(gpu)
    query = [] if integrated else (host.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
                                   or "").splitlines()      # a Jetson's nvidia-smi names the integrated GPU again
    for line in query:
        if "," in line:
            name, memory = (s.strip() for s in line.split(",", 1))
            out["accelerators"].append({"kind": "gpu", "name": name, "integrated": False, "memory": memory})
    if module and module[2]:
        out["accelerators"].append({"kind": "dla", "name": "NVIDIA Deep Learning Accelerator", "count": module[2]})

    cuda = None
    try:
        cuda = json.loads(host.read("/usr/local/cuda/version.json") or "{}").get("cuda", {}).get("version")
    except ValueError:
        pass
    if not cuda:
        match = re.search(r"Version\s+([\d.]+)", host.read("/usr/local/cuda/version.txt") or "")
        cuda = match.group(1) if match else None
    tensorrt = None
    for package in ("tensorrt", "libnvinfer8", "libnvinfer10"):
        version = _first_line(host.run(["dpkg-query", "-W", "-f=${Version}", package]))
        if version:
            tensorrt = version.split("-")[0]
            break
    out["software"] = {"os": _os_name(host), "kernel": _first_line(host.read("/proc/sys/kernel/osrelease")) or None,
                       "cuda": cuda, "tensorrt": tensorrt}
    return out


def _os_name(host: Host) -> Optional[str]:
    match = re.search(r'^PRETTY_NAME="?([^"\n]+)"?', host.read("/etc/os-release") or "", re.M)
    return match.group(1) if match else None


# --------------------------------------------------------------------------------------------------- USB and cameras

# depth sensors whose model and measuring principle are known (USB vendor:product)
DEPTH_SENSORS = {
    "2bc5:0657": {"model": "ORBBEC Dabai DC1", "principle": "structured light"},
    "045e:02ae": {"model": "Microsoft Kinect v1", "principle": "structured light"},
}
# the sensor profile (cognitus_spatial.profiles) each known depth sensor is measured with
SENSOR_PROFILES = {"2bc5:0657": "limo_dabai", "045e:02ae": "nyu_kinect"}
USB_CLASS_VIDEO = "0e"


def usb_devices(host: Host) -> List[dict]:
    root = "/sys/bus/usb/devices"
    entries = host.listdir(root)
    devices = []
    for name in entries:
        if ":" in name or name.startswith("usb"):
            continue
        vendor = _first_line(host.read("{}/{}/idVendor".format(root, name)))
        product = _first_line(host.read("{}/{}/idProduct".format(root, name)))
        if not vendor:
            continue
        interfaces = []
        for iface in entries:
            if iface.startswith(name + ":"):
                driver = host.readlink("{}/{}/driver".format(root, iface))
                interfaces.append({"class": _first_line(host.read("{}/{}/bInterfaceClass".format(root, iface))),
                                   "driver": os.path.basename(driver) if driver else None})
        devices.append({"path": name, "usb_id": "{}:{}".format(vendor, product),
                        "maker": _first_line(host.read("{}/{}/manufacturer".format(root, name))) or None,
                        "product": _first_line(host.read("{}/{}/product".format(root, name))) or None,
                        "serial": _first_line(host.read("{}/{}/serial".format(root, name))) or None,
                        "speed_mbps": _int(host.read("{}/{}/speed".format(root, name))),
                        "interfaces": interfaces})
    return devices


def video_nodes(host: Host) -> Dict[str, List[dict]]:
    """V4L2 capture nodes by the USB device path they belong to."""
    nodes: Dict[str, List[dict]] = {}
    for name in host.listdir("/sys/class/video4linux"):
        if not name.startswith("video"):
            continue
        target = host.readlink("/sys/class/video4linux/{}/device".format(name)) or ""
        usb_path = os.path.basename(target).split(":")[0]
        info = host.v4l2("/dev/" + name)
        if info and info.get("capture"):
            nodes.setdefault(usb_path, []).append(dict(info, device="/dev/" + name))
    return nodes


def probe_cameras(host: Host, devices: List[dict]) -> List[dict]:
    nodes = video_nodes(host)
    cameras = []
    for dev in devices:
        known = DEPTH_SENSORS.get(dev["usb_id"])
        product = dev["product"] or ""
        is_video = any(i["class"] == USB_CLASS_VIDEO for i in dev["interfaces"])
        if known or "depth" in product.lower():
            role = "depth"
        elif is_video:
            role = "colour"
        else:
            continue
        held = [i["driver"] for i in dev["interfaces"] if i["driver"] and i["driver"] not in ("uvcvideo",)]
        camera = {"role": role, "name": product or None, "maker": dev["maker"], "usb_id": dev["usb_id"],
                  "usb_path": dev["path"], "serial": dev["serial"], "model": known["model"] if known else None,
                  "principle": known["principle"] if known else None,
                  "devices": [n["device"] for n in nodes.get(dev["path"], [])],
                  "formats": [f for n in nodes.get(dev["path"], []) for f in n["formats"]],
                  "held_by_user_space_driver": "usbfs" in held, "intrinsics": None}
        cameras.append(camera)
    # one maker's colour and depth devices form one camera unit (the ORBBEC Dabai: a UVC colour camera beside the depth
    # sensor, so depth is registered to colour in software)
    for depth in (c for c in cameras if c["role"] == "depth"):
        vendor = depth["usb_id"].split(":")[0]
        mates = [c for c in cameras if c["role"] == "colour" and c["usb_id"].split(":")[0] == vendor]
        if mates:
            depth["colour_from"] = "separate UVC device {} ({})".format(mates[0]["usb_id"], mates[0]["name"])
            depth["registration"] = "software (depth registered to colour from the factory calibration)"
            mates[0]["unit"] = depth["unit"] = depth["model"] or mates[0]["name"]
    return cameras


def attach_camera_info(cameras: List[dict], camera_info: Dict[str, dict]) -> None:
    """Intrinsics from the camera driver's ``camera_info`` topics (recorded scenes under /cognitus/ are not hardware)."""
    for topic, info in sorted(camera_info.items()):
        if topic.startswith("/cognitus/"):
            continue
        role = "depth" if "depth" in topic else "colour" if re.search(r"colou?r|rgb|image", topic) else None
        target = next((c for c in cameras if c["role"] == role and c["intrinsics"] is None), None)
        if target is None:
            continue
        k = list(info.get("k") or [0.0] * 9)
        target["intrinsics"] = {"topic": topic, "width": info.get("width"), "height": info.get("height"),
                                "fx": round(k[0], 3), "fy": round(k[4], 3), "cx": round(k[2], 3), "cy": round(k[5], 3),
                                "distortion_model": info.get("distortion_model") or None,
                                "distortion": [round(v, 6) for v in info.get("d") or []],
                                "frame_id": info.get("frame_id") or None}


# --------------------------------------------------------------------------------------------------- audio


def probe_audio(host: Host, speaker: str = "") -> dict:
    """Microphones and speakers, USB ones first; ``speaker``, the sound output the robot profile declares people hear
    (``screen``: HDMI audio, ``usb``), goes first among the speakers (the voice plays there, scripts/run_stack.sh)."""
    cards = {}
    lines = (host.read("/proc/asound/cards") or "").splitlines()
    for i, line in enumerate(lines):
        match = re.match(r"\s*(\d+)\s+\[(\S+)\s*\]:\s*(\S+)\s+-\s+(.+)$", line)
        if match:
            index, card_id, driver, name = match.groups()
            cards[int(index)] = {"card": int(index), "id": card_id, "driver": driver, "name": name.strip(),
                                 "detail": lines[i + 1].strip() if i + 1 < len(lines) else ""}
    microphones, speakers = [], []
    for line in (host.read("/proc/asound/pcm") or "").splitlines():
        match = re.match(r"(\d+)-(\d+):\s*([^:]*):", line)
        if not match:
            continue
        card = cards.get(int(match.group(1)))
        if card is None or card["driver"] == "tegra-ape":  # the Jetson's audio-processing engine, not a device
            continue
        device = int(match.group(2))
        entry = {"name": card["name"], "card": card["card"], "device": device,
                 "alsa": "plughw:CARD={},DEV={}".format(card["id"], device),
                 "usb": card["driver"] == "USB-Audio"}
        stream = host.read("/proc/asound/card{}/stream{}".format(card["card"], device)) if entry["usb"] else None
        if "capture" in line:
            microphones.append(dict(entry, **_stream(stream, "Capture")))
        if "playback" in line:
            if "HDMI" in line:
                monitor = _hdmi_monitor(host, card["card"])
                if monitor is None:
                    continue
                entry["name"] = "HDMI audio ({})".format(monitor) if monitor else "HDMI audio"
            speakers.append(dict(entry, hdmi="HDMI" in line, **_stream(stream, "Playback")))
    # HDMI lists one PCM per port; keep one per card (the connected monitor)
    seen, unique = set(), []
    for s in speakers:
        key = (s["card"], s["name"])
        if key not in seen:
            seen.add(key)
            unique.append(s)
    microphones.sort(key=lambda m: not m["usb"])
    heard = "hdmi" if speaker == "screen" else "usb"     # the kind of output that goes first
    unique.sort(key=lambda s: not s[heard])
    for s in unique:
        del s["hdmi"]
    return {"microphones": microphones, "speakers": unique}


def _stream(text: Optional[str], direction: str) -> dict:
    """Channels and sample rates of a USB audio stream (``/proc/asound/cardN/streamM``)."""
    if not text or direction + ":" not in text:
        return {}
    block = text.split(direction + ":", 1)[1].split("\n\n", 1)[0]
    channels = re.search(r"Channels:\s*(\d+)", block)
    rates = re.search(r"Rates:\s*([\d, ]+)", block)
    out = {}
    if channels:
        out["channels"] = int(channels.group(1))
    if rates:
        out["rates_hz"] = [int(r) for r in re.findall(r"\d+", rates.group(1))]
    return out


def _hdmi_monitor(host: Host, card: int) -> Optional[str]:
    """Name of a monitor that takes audio on this HDMI card ('' when unnamed); None when none is connected."""
    for name in host.listdir("/proc/asound/card{}".format(card)):
        if name.startswith("eld#"):
            text = host.read("/proc/asound/card{}/{}".format(card, name)) or ""
            if re.search(r"monitor_present\s+1", text):
                match = re.search(r"monitor_name\s+(.+)", text)
                return match.group(1).strip() if match else ""
    return None


# --------------------------------------------------------------------------------------------------- screen and input

BTN_TOUCH = 330
INPUT_PROP_DIRECT = 1


def _bit(bitmap: str, bit: int) -> bool:
    """Is ``bit`` set in a /proc/bus/input bitmap (space-separated words, most significant first)?"""
    words = bitmap.split()
    if not words:
        return False
    index = len(words) - 1 - bit // 64  # words are kernel longs (64-bit on every supported robot)
    return index >= 0 and bool(int(words[index], 16) >> (bit % 64) & 1)


def touchscreens(host: Host) -> List[dict]:
    found = []
    for block in (host.read("/proc/bus/input/devices") or "").split("\n\n"):
        name = re.search(r'^N: Name="(.*)"', block, re.M)
        props = re.search(r"^B: PROP=(.*)$", block, re.M)
        keys = re.search(r"^B: KEY=(.*)$", block, re.M)
        abs_ = re.search(r"^B: ABS=(.*)$", block, re.M)
        ids = re.search(r"^I: Bus=\S+ Vendor=(\w+) Product=(\w+)", block, re.M)
        if not (name and props and keys and abs_):
            continue
        if _bit(props.group(1), INPUT_PROP_DIRECT) and _bit(keys.group(1), BTN_TOUCH) and _bit(abs_.group(1), 0):
            found.append({"name": name.group(1), "usb_id": "{}:{}".format(*ids.groups()) if ids else None})
    return found


def probe_displays(host: Host) -> List[dict]:
    touch = touchscreens(host)
    displays = []
    current = None
    for line in (host.run(["xrandr", "--query"]) or "").splitlines():
        head = re.match(r"(\S+) (connected|disconnected)( primary)?\s*(?:(\d+)x(\d+)\+\d+\+\d+)?", line)
        if head:
            current = None
            if head.group(2) == "connected":
                size = re.search(r"(\d+)mm x (\d+)mm", line)
                current = {"output": head.group(1), "primary": bool(head.group(3)),
                           "resolution": [int(head.group(4)), int(head.group(5))] if head.group(4) else None,
                           "native": None, "size_mm": [int(size.group(1)), int(size.group(2))] if size else None,
                           "source": "xrandr"}
                displays.append(current)
            continue
        mode = re.match(r"\s+(\d+)x(\d+)\S*\s+(.*)$", line)
        if current is not None and mode and "+" in mode.group(3):
            if current["native"] is None:
                current["native"] = [int(mode.group(1)), int(mode.group(2))]
    if not displays:
        size = re.match(r"(\d+),(\d+)", host.read("/sys/class/graphics/fb0/virtual_size") or "")
        if size:
            displays.append({"output": "fb0", "primary": True, "resolution": [int(size.group(1)), int(size.group(2))],
                             "native": None, "size_mm": None, "source": "framebuffer"})
    for i, display in enumerate(displays):
        display["touch"] = touch[i]["name"] if i < len(touch) else None
    return displays


# --------------------------------------------------------------------------------------------------- lidar, base, IMU, battery

LIDAR_LINKS = {"ydlidar": "YDLidar", "rplidar": "SLAMTEC RPLIDAR", "lidar": "lidar"}
SCAN_TOPIC = "/scan"                                   # where a lidar driver publishes (REP 105 / Nav2 convention)
BASE_TOPICS = ("/odom", "/cognitus/base/state")        # the base driver's odometry, its state as the motion layer reads it


def load_body(path: Optional[str]) -> Optional[dict]:
    """The robot profile at ``path`` (``{"profile": its contents, "folder": its folder}``), or None for none."""
    if not path:
        return None
    import yaml
    with open(path) as handle:
        profile = yaml.safe_load(handle) or {}
    if not isinstance(profile, dict) or not profile.get("name"):
        raise ValueError("{}: not a robot profile".format(path))
    return {"profile": profile, "folder": os.path.dirname(os.path.abspath(path))}


def _device(host: Host, path: Optional[str]) -> Optional[bool]:
    """Whether a device node (or a link to one, such as ``/dev/serial/by-id/...``) is on the host; None for none."""
    if not path:
        return None
    if host.readlink(path):
        return True
    return os.path.basename(path) in host.listdir(os.path.dirname(path) or "/dev")


def _driver_parameters(body: dict, driver: dict) -> dict:
    """A driver's parameters as the motion launch gives them: its ``parameters``, or its node's in ``parameters_file``."""
    params = dict(driver.get("parameters") or {})
    if driver.get("parameters_file"):
        import yaml
        with open(os.path.join(body["folder"], driver["parameters_file"])) as handle:
            sections = yaml.safe_load(handle) or {}
        params.update(next((v.get("ros__parameters") or {} for v in sections.values() if isinstance(v, dict)), {}))
    return params


def probe_lidar(host: Host, body: Optional[dict] = None, topics: Optional[Dict[str, str]] = None) -> List[dict]:
    """The lidar the robot profile declares, checked on the host; without one, lidars that udev names."""
    topics = topics or {}
    profile = (body or {}).get("profile") or {}
    if profile.get("lidar"):
        driver = next((d for d in profile.get("drivers") or [] if "port" in _driver_parameters(body, d)), None)
        params = _driver_parameters(body, driver) if driver else {}
        port = params.get("port")
        low, high = params.get("range_min"), params.get("range_max")
        return [{"name": profile["lidar"].get("model") or "lidar", "device": port, "port": port,
                 "port_present": _device(host, port), "driver": driver["package"] if driver else None,
                 "range_m": [float(low), float(high)] if low is not None and high is not None else None,
                 "scan_hz": float(params["frequency"]) if params.get("frequency") is not None else None,
                 "driver_running": SCAN_TOPIC in topics, "source": "robot profile {}".format(profile["name"])}]
    found = []
    by_id = {}
    for name in host.listdir("/dev/serial/by-id"):
        target = host.readlink("/dev/serial/by-id/" + name)
        if target:
            by_id[os.path.basename(target)] = name
    for name in host.listdir("/dev"):
        if name not in LIDAR_LINKS:
            continue
        target = host.readlink("/dev/" + name)
        if not target:
            continue
        tty = os.path.basename(target)
        found.append({"name": LIDAR_LINKS[name], "device": "/dev/" + name, "port": "/dev/" + tty, "port_present": True,
                      "driver": None, "adapter": by_id.get(tty), "range_m": None, "scan_hz": None,
                      "driver_running": SCAN_TOPIC in topics, "source": "udev link"})
    return found


def probe_motion(host: Host, topics: Dict[str, str], body: Optional[dict] = None) -> dict:
    """Drive base, IMU and battery: the ones the robot profile declares (behind the base's driver, which discovery
    does not start: the robot does not move before the motion stage), each with its device and whether its topics
    are live; an IMU or a battery the kernel itself knows is reported as found."""
    base = imu = None
    battery: Optional[dict] = None
    profile = (body or {}).get("profile") or {}
    driver = next((d for d in profile.get("drivers") or [] if d.get("cmd_vel")), None)
    if driver is not None:
        params = _driver_parameters(body, driver)
        port = params.get("port_name") or params.get("port")
        port = port if not port or port.startswith("/") else "/dev/" + port
        live = [t for t in BASE_TOPICS if t in topics]
        base = {"name": "{} drive base".format(profile.get("description") or profile["name"]),
                "driver": driver["package"], "port": port, "port_present": _device(host, port),
                "driver_running": bool(live), "topics": live}
    if profile.get("imu"):
        topic = profile["imu"].get("topic")
        imu = {"name": profile["imu"].get("name") or "IMU", "driver_running": topic in topics,
               "topics": [topic] if topic in topics else []}
    if profile.get("battery"):
        battery = {"name": profile["battery"].get("name") or "battery", "level": None,
                   "note": "read through the drive base's state (/cognitus/base/state) while motion runs",
                   "driver_running": "/cognitus/base/state" in topics}
    for name in host.listdir("/sys/bus/iio/devices"):
        files = host.listdir("/sys/bus/iio/devices/" + name)
        if any(f.startswith("in_accel") for f in files) and any(f.startswith("in_anglvel") for f in files):
            imu = {"name": _first_line(host.read("/sys/bus/iio/devices/{}/name".format(name))) or name,
                   "driver_running": True, "topics": []}
    for name in host.listdir("/sys/class/power_supply"):
        root = "/sys/class/power_supply/" + name
        if _first_line(host.read(root + "/type")) == "Battery":
            battery = {"name": name, "level": _int(host.read(root + "/capacity")),
                       "status": _first_line(host.read(root + "/status")) or None, "driver_running": True}
    return {"drive_base": base, "imu": imu, "battery": battery}


def probe_robot(body: Optional[dict], lidar: List[dict], motion: dict) -> dict:
    """The robot the installation declares, with what of it was found on the host."""
    profile = (body or {}).get("profile") or {}
    if not profile:
        return {"model": None, "profile": None, "evidence": []}
    evidence = ["robot profile {} (the installation's)".format(profile["name"])]
    for what, part in [("lidar", p) for p in lidar] + [("drive base", motion.get("drive_base"))]:
        if part and part.get("port"):
            evidence.append("{} on {}: {}".format(what, part["port"], "present" if part.get("port_present")
                                                  else "NOT FOUND"))
    return {"model": profile.get("description") or profile["name"], "profile": profile["name"], "evidence": evidence}


# --------------------------------------------------------------------------------------------------- profile


def load_override(path: Optional[str]) -> Optional[dict]:
    """The stored manual override (``profile: <name>``); None when there is no file."""
    if not path or not os.path.isfile(path):
        return None
    import yaml
    with open(path) as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError("{}: expected a mapping such as 'profile: limo_dabai'".format(path))
    return data


def profile_for(report: dict, override: Optional[dict] = None) -> dict:
    """The sensor profile (``cognitus_spatial.profiles``) the robot's camera is measured with.

    A stored override always wins; otherwise the depth camera found decides; with no known depth camera there is no
    live profile and only recorded scenes (which carry their own profile) can be played."""
    from cognitus_spatial.profiles import PHYSICAL, PROFILES
    name, source, reason = None, "discovered", "no known depth camera found: recorded scenes only"
    wanted = (override or {}).get("profile")
    if wanted is not None:
        if wanted not in PROFILES:
            raise ValueError("override names unknown profile {!r}; known: {}".format(wanted, sorted(PROFILES)))
        name, source, reason = wanted, "override", "stored manual override"
    else:
        for camera in report.get("cameras", []):
            if camera["role"] == "depth" and camera["usb_id"] in SENSOR_PROFILES:
                name = SENSOR_PROFILES[camera["usb_id"]]
                reason = "{} found on USB ({})".format(camera["model"] or camera["name"], camera["usb_id"])
                break
            if camera["role"] == "depth":
                reason = "depth camera {} ({}) has no calibrated profile; set one in the override file".format(
                    camera["name"], camera["usb_id"])
    out = {"name": name, "source": source, "reason": reason, "depth_range_m": None, "camera_height_min_m": None}
    if name is not None:
        out["depth_range_m"] = [PROFILES[name].d_min, PROFILES[name].d_max]
        if name in PHYSICAL:
            out["camera_height_min_m"] = PHYSICAL[name].camera_height_min
    return out


# --------------------------------------------------------------------------------------------------- capabilities

def capabilities(report: dict) -> List[dict]:
    """Short capability lines (``id``, ``label``) for the Console's System page, one for each part that was found."""
    lines = []
    compute = report["compute"]
    jetson = compute.get("jetson") or {}
    brain = jetson.get("module") or compute.get("model") or compute.get("cpu") or "this computer"
    gpu = next((a for a in compute["accelerators"] if a["kind"] == "gpu"), None)
    detail = ["{} CPU cores".format(compute["cpu_cores"])] if compute.get("cpu_cores") else []
    if compute.get("memory_gib"):
        detail.append("{} GiB memory".format(compute["memory_gib"]))
    if gpu:
        detail.append(gpu["name"] + (" ({} CUDA cores)".format(gpu["cuda_cores"]) if gpu.get("cuda_cores") else ""))
    if jetson.get("jetpack"):
        detail.append("JetPack {}".format(jetson["jetpack"]))
    if jetson.get("power_mode"):
        detail.append("power mode {}".format(jetson["power_mode"]))
    lines.append({"id": "compute", "label": "Compute: {}{}".format(brain, ", " + ", ".join(detail) if detail else "")})

    depth = next((c for c in report["cameras"] if c["role"] == "depth"), None)
    colour = next((c for c in report["cameras"] if c["role"] == "colour"), None)
    rng = report["profile"].get("depth_range_m")
    if depth:
        label = "Depth camera: {}".format(depth["model"] or depth["name"])
        if rng:
            label += ", trusted {:g}-{:g} m".format(*rng)
        if depth.get("colour_from"):
            label += "; colour from a {}".format(depth["colour_from"])
        lines.append({"id": "eyes", "label": label})
    elif colour:
        lines.append({"id": "eyes", "label": "Colour camera: {} (no depth)".format(colour["name"])})
    else:
        lines.append({"id": "eyes", "label": "No camera found"})

    audio = report["audio"]
    if audio["microphones"] or audio["speakers"]:
        mic = audio["microphones"][0]["name"] if audio["microphones"] else None
        spk = audio["speakers"][0]["name"] if audio["speakers"] else None
        label = "Audio: " + "; ".join(p for p in ("microphone {}".format(mic) if mic else "",
                                                  "speaker {}".format(spk) if spk else "") if p)
        lines.append({"id": "voice", "label": label})

    if report["displays"]:
        display = report["displays"][0]
        size = display.get("native") or display.get("resolution")
        label = "Screen: {}".format(display["output"]) + (" {}x{}".format(*size) if size else "")
        if display.get("touch"):
            label += ", touch ({})".format(display["touch"])
        lines.append({"id": "screen", "label": label})

    for lidar in report["lidar"]:
        label = "Lidar: {} on {}".format(lidar["name"], lidar["port"])
        if lidar.get("port_present") is False:
            label += " (NOT FOUND)"
        elif lidar.get("range_m"):
            label += ", range up to {:g} m".format(lidar["range_m"][1])
        lines.append({"id": "lidar", "label": label})
        break

    base = report["drive_base"]
    if base:
        state = ("device NOT FOUND" if base["port_present"] is False else "driver running" if base["driver_running"]
                 else "driver not started (motion off)")
        lines.append({"id": "wheels", "label": "Drive base: {} on {}, {}".format(base["name"], base["port"], state)})
    return lines


# --------------------------------------------------------------------------------------------------- report


def build_report(host: Host, ros: Optional[dict] = None, override: Optional[dict] = None,
                 clock: Callable[[], float] = time.time, body: Optional[dict] = None) -> dict:
    """The full report.  ``ros``: ``{"topics": {name: type}, "camera_info": {topic: CameraInfo fields}}`` or None;
    ``body``: the installation's robot profile (:func:`load_body`), None for a host that declares none."""
    ros = ros or {}
    topics = dict(ros.get("topics") or {})
    compute = probe_compute(host)
    devices = usb_devices(host)
    cameras = probe_cameras(host, devices)
    attach_camera_info(cameras, ros.get("camera_info") or {})
    motion = probe_motion(host, topics, body)
    lidar = probe_lidar(host, body, topics)
    hostname = _first_line(host.read("/proc/sys/kernel/hostname")) or None
    report = {"schema": SCHEMA, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(clock())),
              "host": hostname, "robot": probe_robot(body, lidar, motion), "compute": compute,
              "cameras": cameras, "audio": probe_audio(host, str(((body or {}).get("profile") or {}).get("speaker") or "")),
              "displays": probe_displays(host),
              "lidar": lidar, **motion,
              "ros": {"checked": bool(ros), "topics": len(topics),
                      "camera_info_topics": sorted(ros.get("camera_info") or {})},
              "usb": [{"usb_id": d["usb_id"], "product": d["product"], "maker": d["maker"], "path": d["path"]}
                      for d in devices]}
    report["profile"] = profile_for(report, override)
    report["capabilities"] = capabilities(report)
    report["notes"] = notes(report)
    return report


def notes(report: dict) -> List[str]:
    """Findings that need attention."""
    out = []
    for display in report["displays"]:
        if display.get("native") and display.get("resolution") and display["native"] != display["resolution"]:
            out.append("screen {} runs {}x{}; the panel's native mode is {}x{}".format(
                display["output"], *(display["resolution"] + display["native"])))
    for camera in report["cameras"]:
        if camera["role"] == "colour" and camera["held_by_user_space_driver"]:
            out.append("colour camera {} is held by a user-space driver (V4L2 formats not readable now)".format(
                camera["name"]))
        if report["ros"]["checked"] and camera["intrinsics"] is None:
            out.append("no camera_info topic for the {} camera: intrinsics unknown until its driver runs".format(
                camera["role"]))
    if report["profile"]["name"] is None:
        out.append(report["profile"]["reason"])
    for what, part in [("lidar", p) for p in report["lidar"]] + [("drive base", report["drive_base"])]:
        if part and part.get("port_present") is False:
            out.append("the robot profile's {} is not on this host ({} missing)".format(what, part["port"]))
    return out


def changed(old: Optional[dict], new: dict) -> bool:
    """Does ``new`` differ from ``old`` apart from its time stamp?"""
    if old is None:
        return True
    strip = lambda r: {k: v for k, v in r.items() if k != "time"}  # noqa: E731
    return strip(old) != strip(new)


def default_override_path(root: str) -> str:
    return os.path.join(root, "data", "platform_override.yaml")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Discover the hardware COGNITUS runs on (read-only).")
    parser.add_argument("--json", action="store_true", help="print the full JSON report")
    parser.add_argument("--ros", type=float, default=0.0, metavar="SECONDS",
                        help="also read live ROS topics (camera intrinsics) for this long; needs rclpy")
    parser.add_argument("--override", default=None,
                        help="override file (default: ./data/platform_override.yaml when it exists)")
    parser.add_argument("--robot-profile", default=None, help="the installation's robot profile (profile.yaml)")
    parser.add_argument("--record", default=None, help="save every answer of this host as a replayable fixture")
    parser.add_argument("--fixture", default=None, help="replay a recorded host instead of reading this one")
    args = parser.parse_args(argv)

    if args.fixture:
        with open(args.fixture) as handle:
            fixture = json.load(handle)
        host: Host = FixtureHost(fixture["host"])
        ros = fixture.get("ros")
    else:
        host = RecordingHost() if args.record else Host()
        ros = None
        if args.ros > 0:
            from .ros_probe import collect
            ros = collect(args.ros)
    report = build_report(host, ros, load_override(args.override or default_override_path(os.getcwd())),
                          body=load_body(args.robot_profile))
    if args.record:
        with open(args.record, "w") as handle:
            json.dump({"host": host.record, "ros": ros}, handle, indent=1, sort_keys=True)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("{} ({})".format(report["robot"]["model"] or report["host"], report["host"]))
        for line in report["capabilities"]:
            print("  - " + line["label"])
        print("Sensor profile: {} ({}: {})".format(report["profile"]["name"], report["profile"]["source"],
                                                   report["profile"]["reason"]))
        for note in report["notes"]:
            print("  note: " + note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
