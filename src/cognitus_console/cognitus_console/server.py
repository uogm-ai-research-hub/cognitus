"""The Console server: web front end, fonts and logo, camera and depth images, and the WebSocket hub.

One server, two sources: a recorded session played on its
own clock (:class:`cognitus_console.replay.ReplaySource`, this module's command line) or the live ROS 2 stack
(:mod:`cognitus_console.live_node`).  A source implements::

    mode: str                    "replay" | "live"
    speed: float                 session seconds per wall second
    cacheable: bool              whether its images may be cached by the browser
    info() -> dict               hello fields (state.HELLO_FIELDS) except credits
    clock() -> float             session seconds now
    async start(hub), async stop()
    activate() -> None           the start screen's Activate button
    deactivate() -> str | None   the Sleep button: back to the start screen; an error text where not available
    ask() -> str | None          the Ask button's tap to talk; an error text when not available
    select_input(kind) -> str | None          the selector's input: dataset | camera; an error text when refused
    scene(action, item, on) -> str | None     load <item> | play | pause | stop | loop <on>; an error text
    answer(step, value) -> str | None         a touch answer to the onboarding question; an error text
    record(on) -> str | None                  the Record toggle (a full session with images); an error text
    delete_recordings() -> str | None         delete the recordings made with Record; an error text
    forget() -> str | None                    the robot forgets everything it remembers; an error text
    mount(command) -> str | None              measure the camera mount from the floor, or set it by hand
                                 (``state.parse_mount``); an error text
    stop_robot() -> str | None                the STOP button (stage 3): the motion governor's stop latch; an error
                                 text where nothing moves
    language_model(mode, api_key) -> str | None    the language model's mode (local | cloud) and, optionally, a new
                                 API key for the cloud (``state.parse_llm``); an error text
    rgb(key) -> ndarray | None   BGR camera image ``key`` (blocking; called in a worker thread)
    rgb_file(key) -> (Path, int) | None       (optional) ``(sequence, frame)`` when image ``key`` is a recorded frame:
                                 its boosted JPEG is made once and kept next to the sequence (``enhanced/``)
    depth(key) -> ndarray | None depth image ``key`` in metres, NaN or 0 = no reading (blocking)
    watch(rgb, depth) -> None    (optional) whether some browser shows the camera picture, the depth picture
    stream(offer) -> None        (optional) the camera picture at the camera's rate (``/media/camera.mjpg``): from
                                 now on hand every new picture to ``offer(recorded=(sequence, frame))`` or
                                 ``offer(bgr=make)`` (``make()`` gives the BGR array; any thread); ``None``: stop
    thumbnail(item) -> ndarray | None         BGR picture of a library item (blocking)
    audio(path) -> Path | None   a WAV file of the session

and publishes ``library`` and ``player`` messages (the selector), ``platform`` (the hardware report),
``onboarding`` (the question card), ``recording`` (the recorder's state), ``camera`` (the camera mount and
checks) and ``llm`` (the language model's mode and state, never its key) through the hub like any other message.

Images travel as URLs: each is encoded once, on request, in a worker thread, and kept in a small LRU cache.  A
recorded frame gets the studio's contrast boost once and keeps it on disk; a live camera picture gets a cheaper boost
(the luma of YCrCb); the depth panel is shrunk before it is coloured.  Browsers say which pictures they show
(``watch``), so the live source takes camera pictures only while one does.  A source that can (``stream``) also
sends the camera picture at the camera's rate as MJPEG (``/media/camera.mjpg``, the way robots' camera views reach
browsers): each new picture is encoded once and sent to every browser that shows it, a slow one getting the newest
next, and the source takes pictures only while one is connected (:class:`FrameStream`).
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import os
import re
import socket
import sys
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Deque, Dict, Hashable, List, Optional, Set, Tuple

import cv2
import numpy as np
from aiohttp import WSMsgType, web

from .state import hello_message, parse_answer, parse_llm, parse_mount

CACHE_SIZE = 32                    # encoded images kept per kind
DEPTH_PANEL = (320, 240)           # size of the colourised depth image
NO_READING_BGR = (22, 16, 14)      # #0e1016
JPEG_QUALITY = 85
BOUNDARY = "cognitus-frame"        # between the pictures of the MJPEG stream
STREAM_IDLE_S = 2.0                # without a new picture this long, the stream checks that its browser is still there
STREAM_WRITE_S = 5.0               # a picture (about 75 kB) not taken by the browser by then: it has gone without a word
EVENT_TAIL_S = 0.6                 # speech / question stay in the snapshot this long after they end
QUESTION_MIN_S = 2.5
VIEWS = ("face", "panels", "scenes", "system")
INPUT_KINDS = ("dataset", "camera")
SCENE_ACTIONS = ("load", "play", "pause", "stop", "loop")
CONFIRMED = ("forget", "llm", "mount", "screen")   # commands whose effect the browser sees late or never: `done`
THUMBNAIL_WIDTH = 320
KEEP_ENHANCED = True               # keep a recorded frame's boosted JPEG next to its sequence (tests turn it off)
LASTING = ("library", "player", "platform", "onboarding", "recording", "conversation",
           "camera", "llm", "motion")   # kept across epochs: not part of a scene
COALESCED = ("frame", "player", "platform", "onboarding", "recording", "conversation",
             "camera", "llm", "motion")  # a slow browser needs only the newest
FONT_NAME = re.compile(r"[A-Za-z0-9-]+")
CONTENT_TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml",
                 ".json": "application/json", ".png": "image/png", ".ttf": "font/ttf", ".wav": "audio/wav"}


# ------------------------------------------------------------------ assets
def find_root(explicit: Optional[str] = None) -> Path:
    """The repository checkout that holds the fonts and the logo: ``explicit``, ``$COGNITUS_ROOT``, else the first
    parent of this package that contains ``tools/studio/fonts``."""
    for candidate in (explicit, os.environ.get("COGNITUS_ROOT")):
        if candidate:
            root = Path(candidate).expanduser().resolve()
            if (root / "tools" / "studio" / "fonts").is_dir():
                return root
            raise SystemExit(f"console: {root} has no tools/studio/fonts (not a COGNITUS checkout)")
    for parent in Path(__file__).resolve().parents:
        if (parent / "tools" / "studio" / "fonts").is_dir():
            return parent
    raise SystemExit("console: cannot find the COGNITUS checkout (tools/studio/fonts); pass --root or set "
                     "COGNITUS_ROOT")


def find_web_dir() -> Path:
    """``web/`` next to the package sources, else the installed share directory."""
    source = Path(__file__).resolve().parent.parent / "web"
    if source.is_dir():
        return source
    try:
        from ament_index_python.packages import get_package_share_directory
    except ImportError:
        raise SystemExit("console: no web/ directory next to the package and ament_index_python is missing")
    return Path(get_package_share_directory("cognitus_console")) / "web"


def read_credits(root: Path) -> dict:
    """Authors and affiliation from ``tools/studio/brand.py``, read as text (it imports PIL)."""
    text = (root / "tools" / "studio" / "brand.py").read_text()

    def constant(name: str) -> str:
        match = re.search(rf'^{name}\s*=\s*"([^"]*)"', text, re.MULTILINE)
        return match.group(1) if match else ""

    return {"authors": constant("AUTHORS"), "affiliation": constant("AFFILIATION"), "logo": "/brand/logo.png"}


def inside(base: Path, relative: str) -> Optional[Path]:
    """``base / relative`` when it is an existing file inside ``base`` (no escaping with ``..``)."""
    base = base.resolve()
    path = (base / relative).resolve()
    try:
        path.relative_to(base)
    except ValueError:
        return None
    return path if path.is_file() else None


# ---------------------------------------------------------------- encoding
def enhance(bgr: np.ndarray) -> np.ndarray:
    """The studio's contrast boost (``render.enhance``): CLAHE on the L channel, clip 1.6, 8x8 tiles."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def enhance_live(bgr: np.ndarray) -> np.ndarray:
    """The contrast boost of a live camera picture: CLAHE on the luma of YCrCb, a cheaper colour round trip than the
    studio's LAB (a picture is boosted once and seen for half a second)."""
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    ycc[:, :, 0] = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8)).apply(ycc[:, :, 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def enhanced_frame(sequence: Path, frame: int, keep: bool = True) -> Optional[bytes]:
    """The boosted JPEG of ``frame`` of a recorded sequence: made once and kept next to it (``enhanced/``), so a
    scene played again costs nothing; made each time where the sequence cannot be written (or without ``keep``)."""
    cached = Path(sequence) / "enhanced" / f"{frame:06d}.jpg"
    try:
        return cached.read_bytes()
    except OSError:
        pass
    bgr = cv2.imread(str(Path(sequence) / "rgb" / f"{frame:06d}.jpg"))
    if bgr is None:
        return None
    data = jpeg(enhance(bgr))
    if not keep:
        return data
    try:
        cached.parent.mkdir(exist_ok=True)
        partial = cached.with_name(f".{cached.name}.tmp")
        partial.write_bytes(data)
        os.replace(partial, cached)
    except OSError:
        pass
    return data


def colourise_depth(depth_m: np.ndarray, depth_range: Tuple[float, float],
                    size: Tuple[int, int] = DEPTH_PANEL) -> np.ndarray:
    """The studio's depth colouring (``render.depth_colour``): TURBO, near = red, over ``depth_range``.  The depth
    is shrunk to the panel first, averaging only the pixels with a reading (a panel pixel with readings on less than
    half its area shows none), then coloured: a quarter of the work of colouring the full image."""
    near, far = depth_range
    d = np.nan_to_num(depth_m.astype(np.float32), nan=0.0)
    valid = (d > 0).astype(np.float32)
    weight = cv2.resize(valid, size, interpolation=cv2.INTER_AREA)
    total = cv2.resize(d * valid, size, interpolation=cv2.INTER_AREA)
    small = np.where(weight >= 0.5, total / np.maximum(weight, 1e-6), 0.0)
    norm = np.clip((small - near) / max(far - near, 1e-6), 0, 1)
    col = cv2.applyColorMap((255 * (1 - norm)).astype(np.uint8), cv2.COLORMAP_TURBO)
    col[small <= 0] = NO_READING_BGR
    return col


def depth_bar(width: int = 160, height: int = 8) -> bytes:
    """Colour bar of the depth map: left = near, right = far."""
    ramp = np.array([[int(255 * (1 - i / (width - 1))) for i in range(width)]], np.uint8)
    bar = np.repeat(cv2.applyColorMap(ramp, cv2.COLORMAP_TURBO), height, axis=0)
    return cv2.imencode(".png", bar)[1].tobytes()


def jpeg(bgr: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()


def thumbnail_jpeg(bgr: np.ndarray, width: int = THUMBNAIL_WIDTH) -> bytes:
    """A library card's picture: the studio's contrast boost, ``width`` pixels wide."""
    height = max(1, round(bgr.shape[0] * width / bgr.shape[1]))
    return jpeg(enhance(cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)))


class ImageCache:
    """Encoded images by key, LRU; concurrent requests for one key share one encoding."""

    def __init__(self, size: int = CACHE_SIZE):
        self.size = size
        self._items: "OrderedDict[Hashable, bytes]" = OrderedDict()
        self._pending: Dict[Hashable, "asyncio.Future"] = {}

    async def get(self, key: Hashable, make: Callable[[], Optional[bytes]], executor) -> Optional[bytes]:
        if key in self._items:
            self._items.move_to_end(key)
            return self._items[key]
        if key not in self._pending:
            self._pending[key] = asyncio.get_running_loop().run_in_executor(executor, make)
        future = self._pending[key]
        try:
            data = await asyncio.shield(future)
        finally:
            if future.done():
                self._pending.pop(key, None)
        if data is not None:
            self._items[key] = data
            while len(self._items) > self.size:
                self._items.popitem(last=False)
        return data


class FrameStream:
    """The camera picture at the camera's rate for every browser that shows it (``/media/camera.mjpg``).  The source
    offers each new picture (``offer``, from any thread); the newest is encoded in a worker thread, once, however many
    browsers watch, and a picture offered while one is being encoded replaces any other waiting, so a slow encoder or
    browser skips pictures instead of falling behind.  The source is told when the first browser comes and the last
    one goes (``source.stream(offer)`` / ``source.stream(None)``)."""

    def __init__(self, source, executor):
        self.source, self.executor = source, executor
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.watchers = 0
        self.frame: Optional[bytes] = None
        self.number = 0                         # pictures encoded so far
        self._offered: Optional[Callable[[], Optional[bytes]]] = None
        self._encoding = False
        self._changed: Optional[asyncio.Condition] = None

    def attach(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self._changed = asyncio.Condition()

    def offer(self, recorded: Optional[Tuple[Path, int]] = None,
              bgr: Optional[Callable[[], Optional[np.ndarray]]] = None) -> None:
        """A new picture: a recorded frame (its boosted JPEG is kept on disk) or a live one (``bgr()`` gives it)."""
        def make() -> Optional[bytes]:
            if recorded is not None:
                return enhanced_frame(*recorded, keep=KEEP_ENHANCED)
            image = bgr() if bgr is not None else None
            return None if image is None else jpeg(enhance_live(image))
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._take, make)

    def _take(self, make: Callable[[], Optional[bytes]]) -> None:
        if not self.watchers:
            return
        self._offered = make
        if not self._encoding:
            self._encoding = True
            asyncio.ensure_future(self._encode())

    async def _encode(self) -> None:
        try:
            while self._offered is not None:
                make, self._offered = self._offered, None
                try:
                    data = await self.loop.run_in_executor(self.executor, make)
                except Exception as exc:  # one bad picture must not stop the stream
                    print(f"console: a camera picture could not be encoded: {exc}", file=sys.stderr)
                    continue
                if data:
                    async with self._changed:
                        self.frame, self.number = data, self.number + 1
                        self._changed.notify_all()
        finally:
            self._encoding = False

    def join(self) -> None:
        self.watchers += 1
        if self.watchers == 1:
            self.source.stream(self.offer)

    def leave(self) -> None:
        self.watchers -= 1
        if self.watchers == 0:
            self.source.stream(None)
            self.frame, self._offered = None, None

    async def after(self, number: int, timeout: float) -> Optional[Tuple[int, bytes]]:
        """The newest picture once it is newer than picture ``number``; None after ``timeout`` without one."""
        async with self._changed:
            try:
                await asyncio.wait_for(self._changed.wait_for(lambda: self.number > number and self.frame), timeout)
            except asyncio.TimeoutError:
                return None
            return self.number, self.frame


# --------------------------------------------------------------------- hub
class _Client:
    """One browser: messages queue here and a writer sends them in order; a client that falls behind keeps only
    the newest of each COALESCED kind (``frame``, ``player``, ...; never drops ``state``, ``speech``, ``question``
    or ``search``)."""

    def __init__(self, ws: web.WebSocketResponse):
        self.ws = ws
        self.pending: Deque[Tuple[str, str]] = deque()
        self.wake = asyncio.Event()

    def push(self, kind: str, text: str) -> None:
        if kind in COALESCED and any(k == kind for k, _ in self.pending):
            self.pending = deque(p for p in self.pending if p[0] != kind)
        self.pending.append((kind, text))
        self.wake.set()

    async def run(self) -> None:
        try:
            while not self.ws.closed:
                await self.wake.wait()
                self.wake.clear()
                while self.pending and not self.ws.closed:
                    _, text = self.pending.popleft()
                    await self.ws.send_str(text)
        except (ConnectionError, RuntimeError):
            return                       # the browser went away mid-send (a kiosk reload): nothing to report


class Hub:
    """Connected browsers and the snapshot a newly connected one receives after ``hello``."""

    def __init__(self, source, credits: dict, view: str = "face"):
        self.source = source
        self.credits = credits
        self.epoch = 0
        self._activated = False
        self._since = time.monotonic()           # when the robot was last activated or put to sleep
        self.view = view
        self.clients: Set[_Client] = set()
        self._watching: Dict[_Client, Tuple[bool, bool]] = {}   # which pictures each browser shows
        self._watched = (False, False)
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self._last: Dict[str, dict] = {}
        self._lasting: Dict[str, dict] = {}       # last library, player, platform, onboarding: they outlive an epoch

    def attach(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    @property
    def activated(self) -> bool:
        return self._activated

    @activated.setter
    def activated(self, value: bool) -> None:
        if value != self._activated:
            self._since = time.monotonic()
        self._activated = value

    def screen(self) -> dict:
        """For the robot screen's kiosk (``kiosk.py``): whether the robot is active, else how long it has slept."""
        asleep = None if self.activated else round(time.monotonic() - self._since, 1)
        return {"activated": self.activated, "asleep_s": asleep}

    # -- messages out
    def hello(self) -> dict:
        info = dict(self.source.info(), credits=self.credits)
        return hello_message(info, self.epoch, self.source.clock(), self.source.speed, self.activated, self.view)

    def snapshot(self) -> List[dict]:
        """``hello``, the last frame and state, the speech / question / search still on screen, then the selector's
        ``library`` and ``player``, the hardware ``platform`` report, the ``onboarding`` state and ``recording``."""
        now = self.source.clock()
        out = [self.hello()]
        for kind in ("frame", "state", "question", "speech", "search"):
            msg = self._last.get(kind)
            if msg is not None and self._active(msg, now):
                out.append(msg)
        return out + [self._lasting[kind] for kind in LASTING if kind in self._lasting]

    @staticmethod
    def _active(msg: dict, now: float) -> bool:
        kind = msg["type"]
        if kind == "speech":
            return now < msg["t"] + msg["duration"] + EVENT_TAIL_S
        if kind == "question":
            return now < msg["t"] + max(msg["duration"], QUESTION_MIN_S) + EVENT_TAIL_S
        if kind == "search":
            return now < msg["until"]
        return True

    def publish(self, msg: dict) -> None:
        """The only entry for sources; safe from any thread."""
        self._on_loop(self._dispatch, msg)

    def restart(self) -> None:
        """A replay starts again: new epoch, empty snapshot, ``hello`` to everyone (clients clear their store)."""
        self.epoch += 1
        self._last.clear()
        self._on_loop(self._send_hello)

    def show_while_moving(self) -> None:
        """The robot started to move: the screen leaves the face for the panels (what the robot sees and measures,
        on the live picture); any other view a person chose stays."""
        self._on_loop(self._show_panels)

    def _show_panels(self) -> None:
        if self.view == "face":
            self.view = "panels"
            self._broadcast({"type": "view", "t": round(self.source.clock(), 3), "view": self.view})

    def set_activated(self, active: bool) -> None:
        """The robot's own activation (live): the start screen follows it, whoever activated the robot."""
        self._on_loop(self._apply_activated, active)

    def _apply_activated(self, active: bool) -> None:
        if active == self.activated:
            return
        self.activated = active
        self._broadcast({"type": "activated" if active else "deactivated", "t": round(self.source.clock(), 3)})

    def refresh_hello(self) -> None:
        """The source's description changed (live: camera intrinsics, relation engine): ``hello`` again."""
        self._on_loop(self._send_hello)

    def _on_loop(self, fn, *args) -> None:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self.loop:
            fn(*args)
        elif self.loop is not None:
            self.loop.call_soon_threadsafe(fn, *args)

    def _send_hello(self) -> None:
        self._broadcast(self.hello())

    def _dispatch(self, msg: dict) -> None:
        if msg["type"] in ("frame", "state", "speech", "question", "search"):
            self._last[msg["type"]] = msg
        elif msg["type"] in LASTING:
            self._lasting[msg["type"]] = msg
        self._broadcast(msg)

    def _broadcast(self, msg: dict) -> None:
        if not self.clients:
            return                       # nobody to send it to: not even serialised
        text = json.dumps(msg, separators=(",", ":"))
        for client in list(self.clients):
            client.push(msg["type"], text)

    # -- messages in
    def join(self, client: _Client) -> None:
        for msg in self.snapshot():
            client.push(msg["type"], json.dumps(msg, separators=(",", ":")))
        self.clients.add(client)

    def leave(self, client: _Client) -> None:
        self.clients.discard(client)
        self._watching.pop(client, None)
        self._update_watch()

    def receive(self, client: _Client, text: str) -> None:
        """A browser's message.  A refusal answers it with ``error`` (naming the refused ``command`` when the message
        had a type); a ``CONFIRMED`` command that went through answers with ``done``, so the browser says it is done
        only then."""
        kind, error = self._handle(text, client)
        if error:
            reply = {"type": "error", "message": error, **({"command": kind} if kind is not None else {})}
        elif kind in CONFIRMED:
            reply = {"type": "done", "command": kind}
        else:
            return
        client.push(reply["type"], json.dumps(reply, separators=(",", ":")))

    def _update_watch(self) -> None:
        """Tell the source which pictures some browser shows, when that changes."""
        wanted = (any(w[0] for w in self._watching.values()), any(w[1] for w in self._watching.values()))
        if wanted != self._watched:
            self._watched = wanted
            watch = getattr(self.source, "watch", None)
            if watch is not None:
                watch(*wanted)

    def _handle(self, text: str, client: Optional[_Client] = None) -> tuple[Optional[str], Optional[str]]:
        """``(the message's type, None when it has none; an error text or None)``."""
        try:
            msg = json.loads(text)
        except ValueError:
            return None, "malformed message (not JSON)"
        if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
            return None, "malformed message (no type)"
        return msg["type"], self._command(msg, client)

    def _command(self, msg: dict, client: Optional[_Client]) -> Optional[str]:
        kind = msg["type"]
        if kind == "activate":
            if not getattr(self.source, "confirms_activation", True):
                return self.source.activate()    # live: the brain wakes; its latched activation wakes the screens
            first = not self.activated
            self.activated = True
            self._broadcast({"type": "activated", "t": round(self.source.clock(), 3)})
            if first:
                self.source.activate()
            return None
        if kind == "deactivate":
            if not self.activated:
                return None
            error = self.source.deactivate()
            if error:
                return error
            self.activated = False
            self._broadcast({"type": "deactivated", "t": round(self.source.clock(), 3)})
            return None
        if kind == "view":
            if msg.get("view") not in VIEWS:
                return f"unknown view {msg.get('view')!r} ({', '.join(VIEWS)})"
            self.view = msg["view"]
            self._broadcast({"type": "view", "t": round(self.source.clock(), 3), "view": self.view})
            return None
        if kind == "ask":
            return self.source.ask()
        if kind == "stop":
            return self.source.stop_robot()
        if kind == "source":
            if msg.get("kind") not in INPUT_KINDS:
                return "source needs kind dataset or camera"
            return self.source.select_input(msg["kind"])
        if kind == "scene":
            action = msg.get("action")
            if action not in SCENE_ACTIONS:
                return f"scene needs action {', '.join(SCENE_ACTIONS)}"
            if action == "load" and not isinstance(msg.get("id"), str):
                return "scene load needs an id"
            if action == "loop" and not isinstance(msg.get("on"), bool):
                return "scene loop needs on (true or false)"
            return self.source.scene(action, msg.get("id"), bool(msg.get("on")))
        if kind == "record":
            if not isinstance(msg.get("on"), bool):
                return "record needs on (true or false)"
            return self.source.record(msg["on"])
        if kind == "watch":
            if client is not None:
                self._watching[client] = (msg.get("rgb") is True, msg.get("depth") is True)
                self._update_watch()
            return None
        if kind == "delete_recordings":
            return self.source.delete_recordings()
        if kind == "forget":
            return self.source.forget()
        if kind == "screen":
            if msg.get("target") != "desktop":
                return "screen needs target desktop"
            return self.source.screen(msg["target"])
        if kind == "answer":
            error, answer = parse_answer(msg)
            return error or self.source.answer(answer["step"], answer["value"])
        if kind == "mount":
            error, command = parse_mount(msg)
            return error or self.source.mount(command)
        if kind == "llm":
            error, command = parse_llm(msg)
            return error or self.source.language_model(command["mode"], command["api_key"])
        return f"unknown message type {kind!r}"


# --------------------------------------------------------------------- app
HUB = web.AppKey("hub", Hub)


def trusted_host(host: str) -> bool:
    """Whether a request's ``Host`` names this machine as people reach it: an IP address, ``localhost`` or the
    machine's name (``.local`` too).  A web page under another name that resolves here (DNS rebinding) is not."""
    name = host.strip()
    if name.startswith("["):                          # [IPv6]:port
        name = name[1:name.find("]")]
    elif name.count(":") == 1:
        name = name.split(":")[0]
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        pass
    me = socket.gethostname().lower()
    return name.lower() in ("localhost", me, f"{me}.local")


@web.middleware
async def same_origin(request: web.Request, handler):
    """Requests only for this machine's own names, and the WebSocket (which drives the robot) only from pages this
    server served: a web page opened elsewhere in a browser on the network cannot use the Console."""
    if not trusted_host(request.host):
        raise web.HTTPForbidden(text="unknown host")
    origin = request.headers.get("Origin")
    if request.path == "/ws" and origin and origin.split("://", 1)[-1].rstrip("/") != request.host:
        raise web.HTTPForbidden(text="another origin")
    return await handler(request)


def make_app(source, root: Path, web_dir: Path) -> web.Application:
    """The Console's aiohttp application for ``source``; assets from ``root``, front end from ``web_dir``."""
    root, web_dir = Path(root), Path(web_dir)
    app = web.Application(middlewares=[same_origin])
    hub = Hub(source, read_credits(root))
    executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="console-images")
    caches = {"rgb": ImageCache(), "depth": ImageCache(), "thumb": ImageCache()}
    stream = FrameStream(source, executor) if hasattr(source, "stream") else None
    fonts = root / "tools" / "studio" / "fonts"
    logo = root / "media" / "brand" / "ugm_primary_white.png"
    bar = depth_bar()
    app[HUB] = hub
    image_cache = "max-age=3600" if source.cacheable else "no-store"

    def file(path: Optional[Path], cache: str = "no-cache") -> web.StreamResponse:
        if path is None or not path.is_file():
            raise web.HTTPNotFound()
        headers = {"Cache-Control": cache}
        if path.suffix in CONTENT_TYPES:
            headers["Content-Type"] = CONTENT_TYPES[path.suffix]
        return web.FileResponse(path, headers=headers)

    async def index(request: web.Request) -> web.StreamResponse:
        return file(web_dir / "index.html")

    async def static(request: web.Request) -> web.StreamResponse:
        return file(inside(web_dir, request.match_info["path"]))

    async def font(request: web.Request) -> web.StreamResponse:
        name = request.match_info["name"]
        return file(fonts / f"{name}.ttf" if FONT_NAME.fullmatch(name) else None, "max-age=86400")

    async def brand_logo(request: web.Request) -> web.StreamResponse:
        return file(logo, "max-age=86400")

    async def image(request: web.Request) -> web.Response:
        kind, key = request.match_info["kind"], int(request.match_info["key"])
        if kind == "rgb":
            recorded = getattr(source, "rgb_file", lambda key: None)(key)

            def make() -> Optional[bytes]:
                if recorded is not None:
                    return enhanced_frame(*recorded, keep=KEEP_ENHANCED)
                bgr = source.rgb(key)
                return None if bgr is None else jpeg(enhance_live(bgr))
        else:
            depth_range = tuple(source.info()["depth_range_m"])

            def make() -> Optional[bytes]:
                depth = source.depth(key)
                return None if depth is None else jpeg(colourise_depth(depth, depth_range))
        data = await caches[kind].get(key, make, executor)
        if data is None:
            raise web.HTTPNotFound()
        return web.Response(body=data, content_type="image/jpeg", headers={"Cache-Control": image_cache})

    async def thumbnail(request: web.Request) -> web.Response:
        item = request.match_info["item"]

        def make() -> Optional[bytes]:
            bgr = source.thumbnail(item)
            return None if bgr is None else thumbnail_jpeg(bgr)
        data = await caches["thumb"].get(item, make, executor)
        if data is None:
            raise web.HTTPNotFound()
        return web.Response(body=data, content_type="image/jpeg", headers={"Cache-Control": "max-age=300"})

    async def depthbar(request: web.Request) -> web.Response:
        return web.Response(body=bar, content_type="image/png", headers={"Cache-Control": "max-age=86400"})

    async def audio(request: web.Request) -> web.StreamResponse:
        return file(source.audio(request.match_info["path"]), "max-age=3600")

    async def camera(request: web.Request) -> web.StreamResponse:
        """The camera picture at the camera's rate, as MJPEG, while the browser keeps the connection."""
        if stream is None:
            raise web.HTTPNotFound()
        response = web.StreamResponse(headers={"Content-Type": f"multipart/x-mixed-replace; boundary={BOUNDARY}",
                                               "Cache-Control": "no-store"})
        stream.join()
        try:
            await response.prepare(request)
            number = 0
            while request.transport is not None and not request.transport.is_closing():
                got = await stream.after(number, STREAM_IDLE_S)    # no picture for a while: see if the browser left
                if got is None:
                    continue
                number, data = got
                await asyncio.wait_for(response.write(
                    b"--%s\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n"
                    % (BOUNDARY.encode(), len(data), data)), STREAM_WRITE_S)
        except (ConnectionResetError, ConnectionError, asyncio.TimeoutError):
            pass                                 # the browser left (a vanished one stops taking pictures)
        finally:
            stream.leave()
        return response

    async def screen(request: web.Request) -> web.Response:
        return web.json_response(hub.screen(), headers={"Cache-Control": "no-store"})

    async def websocket(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=20.0)
        await ws.prepare(request)
        client = _Client(ws)
        hub.join(client)
        writer = asyncio.ensure_future(client.run())
        try:
            async for message in ws:
                if message.type == WSMsgType.TEXT:
                    hub.receive(client, message.data)
                elif message.type == WSMsgType.ERROR:
                    break
        finally:
            hub.leave(client)
            writer.cancel()
        return ws

    async def on_startup(app: web.Application) -> None:
        hub.attach(asyncio.get_running_loop())
        if stream is not None:
            stream.attach(asyncio.get_running_loop())
        await source.start(hub)

    async def on_shutdown(app: web.Application) -> None:
        await source.stop()
        for client in list(hub.clients):
            await client.ws.close()

    async def on_cleanup(app: web.Application) -> None:
        executor.shutdown(wait=False)

    app.router.add_get("/", index)
    app.router.add_get("/web/{path:.+}", static)
    app.router.add_get("/fonts/{name}.ttf", font)
    app.router.add_get("/brand/logo.png", brand_logo)
    app.router.add_get(r"/media/{kind:rgb|depth}/{key:\d+}.jpg", image)
    app.router.add_get(r"/media/thumb/{item:[A-Za-z0-9_.-]+}.jpg", thumbnail)
    app.router.add_get("/media/depthbar.png", depthbar)
    app.router.add_get("/media/camera.mjpg", camera)
    app.router.add_get("/media/audio/{path:.+}", audio)
    app.router.add_get("/api/screen", screen)
    app.router.add_get("/ws", websocket)
    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)
    app.on_cleanup.append(on_cleanup)
    return app


# --------------------------------------------------------------------- CLI
def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="console", description="COGNITUS Console: replay a recorded session (or, with "
                                 "--live, follow the running ROS 2 stack) on the robot screen or any browser.")
    ap.add_argument("session", nargs="?", type=Path, help="session directory to replay")
    ap.add_argument("--session", dest="session_opt", type=Path, help="same as the positional SESSION")
    ap.add_argument("--live", action="store_true", help="follow the live ROS 2 stack (needs rclpy)")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed (session seconds per second)")
    ap.add_argument("--loop", action="store_true", help="restart the replay 2 s after it ends")
    ap.add_argument("--autostart", action="store_true",
                    help="start the replay at once instead of on Activate (a live robot is activated by a person)")
    ap.add_argument("--audio", action="store_true", help="let the browser play the session's recorded audio")
    ap.add_argument("--sessions", type=Path, default=None,
                    help="recorded sessions offered on the robot screen (default: the session's parent directory)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--root", default=None, help="COGNITUS checkout with tools/studio/fonts and media/brand")
    args = ap.parse_args(argv)
    session = args.session or args.session_opt

    if args.live:
        if session is not None:
            ap.error("--live and a session directory exclude each other")
        if args.autostart:
            ap.error("--autostart is for a replay: a live robot is activated by a person")
        from .live_node import main as live_main
        params = [f"host:={args.host}", f"port:={args.port}"]
        if args.root:
            params.append(f"root:={args.root}")
        live_main(["console", "--ros-args"] + [p for param in params for p in ("-p", param)])
        return
    if session is None:
        ap.error("give a session directory to replay, or --live")
    if not (session / "meta.json").is_file():
        ap.error(f"{session} is not a session directory (no meta.json)")
    if args.speed <= 0:
        ap.error("--speed must be positive")

    from .replay import ReplaySource

    root = find_root(args.root)
    source = ReplaySource(session, root, speed=args.speed, loop=args.loop, autostart=args.autostart,
                          audio=args.audio, sessions_dir=args.sessions)
    app = make_app(source, root, find_web_dir())
    print(f"COGNITUS Console: replay of {session} on http://{args.host}:{args.port}/", file=sys.stderr)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
