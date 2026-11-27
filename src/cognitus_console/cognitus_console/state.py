"""Everything the Console shows, as WebSocket messages built from the stack's records.

Pure Python (no ROS, no aiohttp), shared by the replay and the live source:

* message builders for ``hello``, ``frame``, ``speech``, ``question``, ``search``, ``state``, ``library``,
  ``player``, ``platform``, ``onboarding`` and ``recording``, and the check of a browser's onboarding ``answer``
  (:func:`parse_answer`);
* :class:`FrameBuilder`: one ``frame`` message per scene graph, with the stable informative relations and the
  place estimate of the scene memory (live: the brain's own, published on ``/cognitus/scene/view``; a recorded
  session: one fed with its graphs, through the same :func:`cognitus_spatial.language.memory_view`) and the
  per-stage cost medians;
* :func:`replay_states`: the robot's state over a recorded session;
* :class:`LiveState`: the robot's state followed from the live topics.

Only measured facts are listed as facts: undecided srm-v3 edges (``state: unknown``) are counted, never listed.
"""

from __future__ import annotations

import math
import re
from collections import deque
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from cognitus_sim.session import answered_question, first_answers
from cognitus_spatial import SceneFrame, SceneMemory
from cognitus_spatial.language import memory_view

from . import PROTOCOL

TIMING_KEYS = ("detect", "depth", "relations")
TIMING_WINDOW = 15            # graphs behind each cost median, as in the studio
TAIL_S = 0.6                  # a subtitle stays this long after its sentence ends
FOUND_HOLD_S = 1.5            # the found / unsure face after a search
MIN_SEGMENT_S = 0.05
SEARCH_SHOWN_S = 4.0          # a found object stays on the camera view this long without an answer

IDLE = {"state": "idle", "detail": "observing", "refs": [], "tone": None}

# The measurement behind a srm-v1 / srm-v2 edge, read from its attributes (cognitus_perception.conversions
# .relation_value semantics; that module imports ROS messages, so it cannot be used without ROS).
_VALUE_KEY = {
    "near_refined": "d_3d", "near_three_d": "d_3d", "overlap_refined": "iou",
    "occludes": "iou", "occluded_by": "iou", "coplanar": "d_p50_delta", "on_refined": "d_delta",
}


# ------------------------------------------------------------------ helpers
def number(value, digits: int) -> Optional[float]:
    """``value`` rounded, or None when missing or not finite (JSON has no NaN)."""
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return round(value, digits) if math.isfinite(value) else None


def vector(values, digits: int) -> Optional[List[float]]:
    """A metric vector, or None when any component is missing."""
    if values is None:
        return None
    out = [number(v, digits) for v in values]
    return None if not out or any(v is None for v in out) else out


def edge_value(label: str, attributes: dict) -> Optional[float]:
    """The measurement that decided an edge: srm-v3 carries it as ``value``; srm-v1/v2 as named attributes."""
    try:
        if "value" in attributes:
            value = attributes["value"]
        elif label == "in_front_of":
            value = attributes["d_p10_j"] - attributes["d_p90_i"]
        elif label == "behind":
            value = attributes["d_p10_i"] - attributes["d_p90_j"]
        else:
            value = attributes.get(_VALUE_KEY.get(label, ""))
    except (KeyError, TypeError):
        return None
    return number(value, 3)


def missing_queries(search: dict) -> List[str]:
    found = {hit.get("query") for hit in search.get("found", [])}
    return [q for q in search.get("queries", []) if q not in found]


def camera_info(camera_matrix, size: Sequence[int]) -> dict:
    """``hello.camera`` from a 3x3 camera matrix (nested or row-major flat) and the image size of the graphs."""
    K = np.asarray(camera_matrix, dtype=float).reshape(3, 3)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    return {"size": [int(size[0]), int(size[1])], "fx": round(float(fx), 2), "fy": round(float(fy), 2),
            "cx": round(float(cx), 2), "cy": round(float(cy), 2),
            "hfov_half_deg": round(math.degrees(math.atan2(cx, fx)), 2)}


# ----------------------------------------------------------------- messages
HELLO_FIELDS = ("mode", "title", "scene", "source", "sensor", "engine", "llm", "llm_mode", "detector", "duration_s",
                "camera",
                "depth_range_m", "credits", "capabilities")


def hello_message(info: dict, epoch: int, t: float, speed: float, activated: bool, view: str) -> dict:
    """``hello``: protocol, playback and what the session or the live stack is (``info`` holds HELLO_FIELDS)."""
    msg = {"type": "hello", "protocol": PROTOCOL, "mode": info["mode"], "epoch": epoch, "t": round(t, 3),
           "speed": speed, "activated": activated, "view": view}
    msg.update({key: info.get(key) for key in HELLO_FIELDS if key != "mode"})
    return msg


def state_message(t: float, state: dict) -> dict:
    return {"type": "state", "t": round(t, 3), "state": state["state"], "detail": state["detail"],
            "refs": list(state["refs"]), "tone": state["tone"]}


def speech_message(e: dict, tone: Optional[str], audio: Optional[str], default_model: Optional[str]) -> dict:
    """``speech`` from a session-log speech record (or the live equivalent)."""
    return {"type": "speech", "t": round(float(e["t"]), 3), "duration": round(float(e.get("duration") or 0.0), 3),
            "kind": e.get("kind") or "narration", "text": e["text"], "refs": list(e.get("refs") or []),
            "question": e.get("question") or None, "latency_s": number(e.get("latency_s"), 2),
            "model": e.get("model") or default_model or None, "tone": tone, "audio": audio}


def question_message(q: dict, audio: Optional[str]) -> dict:
    return {"type": "question", "t": round(float(q["t"]), 3), "duration": round(float(q.get("duration") or 0.0), 3),
            "text": q["text"], "audio": audio}


def search_message(s: dict, until: float, image_for: Callable[[float], Optional[str]]) -> dict:
    """``search`` from a search record (times already in session seconds); ``image_for(captured)`` is the URL of
    the view a hit was found in, or None."""
    found = []
    for hit in s.get("found", []):
        captured = number(hit.get("captured"), 3)
        found.append({"query": hit.get("query"), "label": hit.get("label"),
                      "confidence": number(hit.get("confidence"), 3),
                      "bbox": [round(float(v), 1) for v in hit.get("bbox", [])], "captured": captured,
                      "distance_m": number(hit.get("distance"), 2), "position_m": vector(hit.get("position"), 3),
                      "bearing_deg": number(hit.get("bearing_deg"), 1),
                      "image": None if captured is None else image_for(captured)})
    return {"type": "search", "t": round(float(s["t"]), 3), "queries": list(s.get("queries", [])),
            "frames_searched": int(s.get("frames_searched", 0)), "elapsed_s": number(s.get("elapsed_s"), 3),
            "found": found, "until": round(until, 3)}


def library_message(t: float, kind: str, items: Sequence[dict]) -> dict:
    """``library``: what the selector offers, ``kind`` ``scenes`` (the robot's recorded scenes) or ``sessions``
    (recorded sessions of a replay).  Items carry ``id``, ``title``, ``room``, ``duration_s``; the message adds the
    URL of each item's picture (``/media/thumb/<id>.jpg``)."""
    return {"type": "library", "t": round(t, 3), "kind": kind,
            "items": [{"id": str(i["id"]), "title": i.get("title") or str(i["id"]), "room": i.get("room") or None,
                       "duration_s": number(i.get("duration_s"), 1), "thumbnail": f"/media/thumb/{i['id']}.jpg"}
                      for i in items]}


def player_message(t: float, source: Optional[str], status: Optional[dict], live_available: bool,
                   live_reason: str, live_state: Optional[str] = None) -> dict:
    """``player``: the input in use (``dataset`` | ``camera`` | ``replay``; None while perception has not said),
    the scene or session being played and where, whether the live camera can be chosen (else why not) and the
    camera's state (``/cognitus/camera/state``: ``unavailable | off | starting | on | failed``; None when unknown).
    ``status``: the dataset player's status fields ``scene``, ``title``, ``room``, ``state``, ``t``, ``duration_s``,
    ``loop`` (``t`` = position in the scene now)."""
    s = status or {}
    state = s.get("state") if s.get("state") in ("playing", "paused", "stopped") else "stopped"
    return {"type": "player", "t": round(t, 3), "source": source, "scene": s.get("scene"), "title": s.get("title"),
            "room": s.get("room"), "state": state, "position_s": number(s.get("t"), 2) or 0.0,
            "duration_s": number(s.get("duration_s"), 2), "loop": bool(s.get("loop")),
            "live": {"available": bool(live_available), "reason": None if live_available else live_reason,
                     "state": live_state}}


ONBOARDING_FIELDS = ("phase", "site", "question", "profile")
ANSWER_MAX_CHARS = 120        # a typed answer (an object's name) is short
ANSWER_MAX_ITEMS = 40         # objects chosen on the multi-choice card


def platform_message(t: float, report: dict) -> dict:
    """``platform``: the hardware discovery report (``cognitus_platform``, schema ``cognitus.platform/1``) as
    published on ``/cognitus/platform``, unchanged."""
    return {"type": "platform", "t": round(t, 3), "report": report}


def onboarding_message(t: float, state: dict) -> dict:
    """``onboarding``: the activation / onboarding dialogue's state (``Onboarding.state()`` of the brain), for the
    question card: ``phase``, ``site``, ``question`` (null until it has been spoken) and ``profile``."""
    msg = {"type": "onboarding", "t": round(t, 3)}
    msg.update({key: state.get(key) for key in ONBOARDING_FIELDS})
    return msg


def _count(value) -> Optional[int]:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0 else None


def recording_message(t: float, state: dict) -> dict:
    """``recording``: the recorder's state (``/cognitus/recorder/state``): whether a full session with images is
    being written (the Record toggle), its directory name and since when (Unix seconds); ``stopped``: why the last
    recording ended by itself or could not start (the time limit, the disk); ``space``: the recordings on the disk
    (``recordings``, ``used_bytes``), the free space and the floor below which no recording starts
    (``free_bytes``, ``min_free_bytes``), or None when the recorder does not report it."""
    since = state.get("since")
    space = state.get("space") if isinstance(state.get("space"), dict) else None
    return {"type": "recording", "t": round(t, 3), "recording": bool(state.get("recording")),
            "session": state.get("session") or None,
            "since": float(since) if isinstance(since, (int, float)) and not isinstance(since, bool) else None,
            "kind": state.get("kind") or None, "stopped": str(state["stopped"]) if state.get("stopped") else None,
            "space": None if space is None else {key: _count(space.get(key)) for key in
                                                 ("recordings", "used_bytes", "free_bytes", "min_free_bytes")}}


def conversation_message(t: float, state: dict) -> dict:
    """``conversation``: whether a person is talking to the robot (``/cognitus/conversation``, after the wake
    phrase) and the wake phrase the face shows while nobody is."""
    return {"type": "conversation", "t": round(t, 3), "awake": bool(state.get("awake")),
            "wake_phrase": str(state.get("wake_phrase") or "")}


def camera_message(t: float, mount: Optional[dict], check: Optional[dict]) -> dict:
    """``camera``: the robot camera's mount as perception measured or was given it (``/cognitus/camera/mount``:
    state, pitch, roll, height, source, noise law, warning) and the registration's checks (``/cognitus/camera/check``:
    calibration errors and warnings, per-quadrant edge alignment, colour/depth time offsets), each None until
    reported."""
    return {"type": "camera", "t": round(t, 3), "mount": mount, "check": check}


def parse_mount(msg: dict) -> Tuple[Optional[str], Optional[dict]]:
    """A browser's ``mount`` message checked: ``(error, None)`` or ``(None, command)``; ``{"action": "measure"}``
    or ``{"action": "set", "pitch_deg", "roll_deg", "height_m"}`` (numbers; perception checks their limits)."""
    action = msg.get("action")
    if action == "measure":
        return None, {"action": "measure"}
    if action != "set":
        return "mount needs action measure or set", None
    values = {k: msg.get(k) for k in ("pitch_deg", "roll_deg", "height_m")}
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values.values()):
        return "mount set needs pitch_deg, roll_deg and height_m as numbers", None
    return None, {"action": "set", **{k: float(v) for k, v in values.items()}}


LLM_MODES = ("local", "cloud")
API_KEY_CHARS = re.compile(r"^[A-Za-z0-9._\-]{20,200}$")   # Google API keys: letters, digits, '.', '_', '-'


def parse_llm(msg: dict) -> Tuple[Optional[str], Optional[dict]]:
    """A browser's ``llm`` message checked: ``(error, None)`` or ``(None, {"mode", "api_key"})``: the language model
    mode (``local`` | ``cloud``) and, optionally, a new API key for the cloud (``api_key`` None: keep the one stored).
    The key is never sent back to a browser nor published on ROS."""
    mode, key = msg.get("mode"), msg.get("api_key")
    if mode not in LLM_MODES:
        return f"llm needs mode {' or '.join(LLM_MODES)}", None
    if key is not None:
        if not isinstance(key, str) or not API_KEY_CHARS.match(key.strip()):
            return "the API key is 20 to 200 letters, digits, '.', '_' or '-'", None
        key = key.strip()
    return None, {"mode": mode, "api_key": key}


def llm_message(t: float, state: dict) -> dict:
    """The language model's state for the browsers (never the key): mode, whether a key is stored, the model
    answering, whether it is ready, and the last error."""
    return {"type": "llm", "t": round(t, 3), "mode": state.get("mode", "cloud"), "key_set": bool(state.get("key_set")),
            "model": state.get("model"), "ready": bool(state.get("ready")), "error": state.get("error") or None}


def parse_answer(msg: dict) -> Tuple[Optional[str], Optional[dict]]:
    """A browser's ``answer`` message checked: ``(error, None)`` or ``(None, {"step", "value"})``.  ``value`` is a
    string (typed text, an option, ``yes`` / ``no``, ``skip``) or a list of strings (the objects; ``[]`` =
    nothing)."""
    step, value = msg.get("step"), msg.get("value")
    if not isinstance(step, str) or not step.strip():
        return "answer needs a step (the question's step)", None
    if isinstance(value, str):
        value = value.strip()
        if not value or len(value) > ANSWER_MAX_CHARS:
            return f"answer needs a value of 1 to {ANSWER_MAX_CHARS} characters", None
    elif isinstance(value, list):
        if len(value) > ANSWER_MAX_ITEMS or not all(isinstance(v, str) and 0 < len(v.strip()) <= ANSWER_MAX_CHARS
                                                    for v in value):
            return f"answer needs a list of at most {ANSWER_MAX_ITEMS} names", None
        value = [v.strip() for v in value]
    else:
        return "answer needs a value (text or a list of names)", None
    return None, {"step": step.strip(), "value": value}


class FrameBuilder:
    """One ``frame`` message per scene graph, with the derivations of the studio.  The stable relations, the depth
    relation of each pair and the place come from a scene view (:func:`memory_view`): the brain's, given to
    :meth:`build` (live), or that of a scene memory of the builder's own (``own_memory``, a recorded session)."""

    def __init__(self, own_memory: bool = True):
        self.memory = SceneMemory() if own_memory else None
        self._recent: Dict[str, Deque[float]] = {}
        self._seq = 0

    def build(self, frame: SceneFrame, t: float, captured: Optional[float], image: dict,
              view: Optional[dict] = None) -> dict:
        """``image``: ``{"rgb", "depth", "size"}`` (URLs; ``size`` is used when the graph carries none);
        ``view``: the brain's scene view (ignored with a memory of the builder's own)."""
        if self.memory is not None:
            self.memory.update(frame)
            view = memory_view(self.memory)
        view = view or {}
        supports = frame.support or []
        names = {i: o.name for i, o in enumerate(frame.objects) if o.confirmed and o.name}

        objects = []
        for i, o in enumerate(frame.objects):
            if i not in names:
                continue
            objects.append({
                "name": o.name, "label": o.label, "confidence": number(o.confidence, 3),
                "bbox": [round(float(v), 1) for v in o.bbox],
                "contour": [round(float(v), 1) for v in o.contour],
                "has_depth": bool(o.has_depth),
                "distance_m": number(o.distance, 3) if o.has_depth else None,
                "position_m": vector(o.position, 3) if o.has_depth else None,
                "bearing_deg": number(o.bearing_deg, 1), "size_m": [number(v, 3) for v in o.size_m],
                "label_alternatives": list(o.label_alternatives), "label_certainty": number(o.label_certainty, 3),
                "support": self._support(supports[i] if i < len(supports) else None, frame.objects, names),
            })

        relations = []
        decided = 0
        for e in frame.relations:
            if e.attributes.get("state") == "unknown":
                continue
            decided += 1
            if e.src_idx in names and e.dst_idx in names:
                relations.append({"src": names[e.src_idx], "label": e.label, "dst": names[e.dst_idx],
                                  "value": edge_value(e.label, e.attributes)})
        listed = {(r["src"], r["label"], r["dst"]) for r in relations}
        for r in [r for r in relations if r["label"] == "on"]:     # what rests on something is above it
            if (r["src"], "above", r["dst"]) not in listed:
                relations.append({"src": r["src"], "label": "above", "dst": r["dst"], "value": None, "implied": "on"})

        size = [frame.width, frame.height] if frame.width > 0 and frame.height > 0 else image.get("size")
        self._seq += 1
        return {
            "type": "frame", "t": round(t, 3), "seq": self._seq, "captured": number(captured, 3),
            "image": {"rgb": image.get("rgb"), "depth": image.get("depth"),
                      "size": None if size is None else [int(size[0]), int(size[1])]},
            "engine": frame.engine or None, "gravity": frame.gravity or None,
            "objects": objects, "relations": relations,
            "counts": {"objects": len(frame.objects), "decided": decided,
                       "undecided": len(frame.relations) - decided},
            "stable": list(view.get("stable", [])), "pairs": dict(view.get("pairs", {})), "place": view.get("place"),
            "timing_ms": self._timing(frame.timing_ms or {}),
        }

    @staticmethod
    def _support(s: Optional[dict], objects, names: Dict[int, str]) -> Optional[dict]:
        if not s:
            return None
        h = s.get("holder")
        index = h if isinstance(h, int) and 0 <= h < len(objects) else None
        return {"holder": names.get(index) if index is not None else None,
                "holder_label": objects[index].label if index is not None else None,
                "holder_kind": s.get("holder_kind"), "type": s.get("type"), "measured": bool(s.get("measured")),
                "evidence": s.get("evidence")}

    def _timing(self, timing: dict) -> Dict[str, float]:
        for key in TIMING_KEYS:
            value = number(timing.get(key), 3)
            if value is not None:
                self._recent.setdefault(key, deque(maxlen=TIMING_WINDOW)).append(value)
        return {key: round(float(np.median(values)), 1) for key, values in self._recent.items()}


# ------------------------------------------------------------ replay states
_PRIORITY = {"speaking": 5, "listening": 4, "found": 3, "unsure": 3, "searching": 2, "thinking": 1}


def answer_tone(e: dict, questions: Sequence[dict], searches: Sequence[dict]) -> Optional[str]:
    """``found`` / ``unsure`` when the last search between an answer's question and its start found every query /
    missed one; None otherwise (and for anything that is not an answer)."""
    q = answered_question(e, questions)
    if q is None:
        return None
    between = [s for s in searches if q["t"] <= s["t"] <= e["t"]]
    if not between:
        return None
    return "unsure" if missing_queries(max(between, key=lambda s: s["t"])) else "found"


def search_detail(s: dict) -> str:
    return f"searching my last {s.get('frames_searched', 0)} views for '{', '.join(s.get('queries', []))}'"


def replay_states(speech: Sequence[dict], questions: Sequence[dict], searches: Sequence[dict]) -> List[dict]:
    """The robot's state over a session: ordered, non-overlapping segments ``{t0, t1, state, detail, refs, tone}``.

    Gaps between segments are ``idle`` (see :func:`state_timeline`).  Where windows overlap the higher priority wins
    (speaking > listening > found = unsure > searching > thinking); between equals, the later one.
    """
    speech = sorted(speech, key=lambda e: e["t"])
    windows: List[Tuple[float, float, int, dict]] = []

    def add(t0: float, t1: float, state: str, detail: str, refs=(), tone: Optional[str] = None) -> None:
        if t1 > t0:
            windows.append((t0, t1, _PRIORITY[state],
                            {"state": state, "detail": detail, "refs": list(refs), "tone": tone}))

    for e in speech:
        add(e["t"], e["t"] + e["duration"], "speaking", e.get("kind") or "", e.get("refs") or [],
            answer_tone(e, questions, searches))
        if e.get("t_request") is not None:
            add(e["t_request"], e["t"], "thinking", "thinking", e.get("refs") or [])
    for q, answer in zip(questions, first_answers(speech, questions)):
        end = q["t"] + q["duration"]
        add(q["t"], end, "listening", "listening")
        if answer is not None:
            add(end, answer["t"], "thinking", "thinking")
    for s in searches:
        add(s["t"] - s.get("elapsed_s", 0.0), s["t"], "searching", search_detail(s))
        next_speech = next((e["t"] for e in speech if e["t"] >= s["t"]), math.inf)
        missing = missing_queries(s)
        if missing:
            add(s["t"], min(s["t"] + FOUND_HOLD_S, next_speech), "unsure", f"could not find {', '.join(missing)}")
        else:
            add(s["t"], min(s["t"] + FOUND_HOLD_S, next_speech), "found", f"found {', '.join(s.get('queries', []))}")

    bounds = sorted({b for w in windows for b in w[:2]})
    segments: List[dict] = []
    for t0, t1 in zip(bounds, bounds[1:]):
        live = [w for w in windows if w[0] <= t0 < w[1]]
        if not live:
            continue
        seg = max(live, key=lambda w: (w[2], w[0]))[3]
        last = segments[-1] if segments else None
        if last is not None and abs(last["t1"] - t0) < 1e-9 and all(last[k] == seg[k] for k in seg):
            last["t1"] = t1
        else:
            segments.append(dict(seg, t0=t0, t1=t1))
    return [dict(s, t0=round(s["t0"], 3), t1=round(s["t1"], 3)) for s in segments
            if s["t1"] - s["t0"] >= MIN_SEGMENT_S]


def state_timeline(segments: Sequence[dict]) -> List[Tuple[float, dict]]:
    """The ``(t, state)`` changes a replay emits: every segment start, and ``idle`` (observing) in every gap."""
    events: List[Tuple[float, dict]] = []
    cursor = 0.0
    for seg in segments:
        if seg["t0"] - cursor >= MIN_SEGMENT_S or not events:
            if not events or events[-1][1]["state"] != "idle":
                events.append((cursor, dict(IDLE)))
        events.append((seg["t0"], {k: seg[k] for k in ("state", "detail", "refs", "tone")}))
        cursor = seg["t1"]
    if not events or events[-1][1]["state"] != "idle":
        events.append((cursor, dict(IDLE)))
    return [(t, s) for n, (t, s) in enumerate(events) if n + 1 == len(events) or events[n + 1][0] > t]


# --------------------------------------------------------------- live state
class LiveState:
    """The robot's state followed from the live topics; ``now`` is the Console's clock (seconds).

    Callbacks change the state; :meth:`tick` returns the ``state`` message to send when it changed (the node calls
    it after every callback, and once more when :meth:`next_due` says a timeout falls due).
    """

    THINKING_TIMEOUT_S = 30.0
    PENDING_UTTERANCES = 8        # utterances waiting for their audio (none arrives while the TTS node is down)

    def __init__(self):
        self._state = dict(IDLE)
        self._since = 0.0
        self._expiry: Optional[Tuple[float, dict]] = None
        self._before_listening: Optional[dict] = None
        self._sent: Optional[dict] = None
        self._utterances: Dict[str, dict] = {}
        self._speech: Optional[dict] = None
        self._search_tone: Optional[str] = None

    @property
    def state(self) -> dict:
        return dict(self._state)

    def _set(self, now: float, state: str, detail: str = "", refs=(), tone: Optional[str] = None,
             expiry: Optional[Tuple[float, dict]] = None) -> None:
        self._state = {"state": state, "detail": detail, "refs": list(refs), "tone": tone}
        self._since = now
        self._expiry = expiry

    def _listen(self, now: float) -> None:
        if self._state["state"] != "listening":
            self._before_listening = dict(IDLE) if self._state["state"] == "speaking" else dict(self._state)
        self._set(now, "listening", "listening")

    # -- inputs
    def person_speaking(self, active: bool, now: float) -> None:
        if active:
            self._listen(now)
        elif self._state["state"] == "listening":
            before = self._before_listening or dict(IDLE)
            self._set(now, before["state"], before["detail"], before["refs"], before["tone"])

    def question(self, text: str, now: float) -> dict:
        self._search_tone = None
        self._set(now, "thinking", "thinking")
        return question_message({"t": now, "duration": 0.0, "text": text}, None)

    def search(self, record: dict, now: float) -> dict:
        """``record``: a search record with ``t`` and hit ``captured`` already on the Console's clock."""
        missing = missing_queries(record)
        self._search_tone = "unsure" if missing else "found"
        after = {"state": "thinking", "detail": search_detail(record).replace("searching", "searched", 1),
                 "refs": [], "tone": None}
        if missing:
            self._set(now, "unsure", f"could not find {', '.join(missing)}", expiry=(now + FOUND_HOLD_S, after))
        else:
            self._set(now, "found", f"found {', '.join(record.get('queries', []))}",
                      expiry=(now + FOUND_HOLD_S, after))
        return search_message(record, record["t"] + SEARCH_SHOWN_S, lambda captured: None)

    def utterance(self, kind: str, text: str, refs: Sequence[str], question: str, latency_s: float, model: str,
                  now: float) -> None:
        self._utterances.pop(text, None)                    # a repeated sentence moves to the newest place
        self._utterances[text] = {"kind": kind, "refs": list(refs), "question": question, "latency_s": latency_s,
                                  "model": model}
        while len(self._utterances) > self.PENDING_UTTERANCES:
            del self._utterances[next(iter(self._utterances))]
        if self._state["state"] != "speaking":
            self._set(now, "thinking", "thinking", refs)

    def speech_audio(self, text: str, kind: str, refs: Sequence[str], duration_s: float, now: float,
                     utterance: str = "", last: bool = True) -> dict:
        """``text`` starts to sound: the sentence ``utterance`` (``text`` itself when empty), or a part of it (``last``
        its last part)."""
        whole = utterance or text
        said = (self._utterances.pop(whole, None) if last else self._utterances.get(whole)) or {}
        tone = self._search_tone if kind == "answer" else None
        record = {"t": now, "duration": duration_s, "kind": kind, "text": text, "refs": list(refs),
                  "question": said.get("question"), "latency_s": said.get("latency_s"), "model": said.get("model")}
        self._speech = {"kind": kind, "refs": list(refs), "tone": tone}
        self._set(now, "speaking", kind, refs, tone)
        return speech_message(record, tone, None, None)

    def speaking(self, active: bool, now: float) -> None:
        if active:
            current = self._speech
            if current is None and self._utterances:        # the floor is claimed before playback starts
                pending = list(self._utterances.values())[-1]
                current = {"kind": pending["kind"], "refs": pending["refs"],
                           "tone": self._search_tone if pending["kind"] == "answer" else None}
            current = current or {"kind": "", "refs": [], "tone": None}
            self._set(now, "speaking", current["kind"], current["refs"], current["tone"])
        else:
            self._speech = None
            self._set(now, "idle", IDLE["detail"])

    def next_due(self, now: float) -> Optional[float]:
        """Seconds until :meth:`tick` may change the state by itself (a timeout); None when nothing is pending."""
        due = []
        if self._expiry is not None:
            due.append(self._expiry[0] - now)
        if self._state["state"] == "thinking":
            due.append(self._since + self.THINKING_TIMEOUT_S - now)
        return max(0.0, min(due)) if due else None

    def tick(self, now: float) -> Optional[dict]:
        if self._expiry is not None and now >= self._expiry[0]:
            after = self._expiry[1]
            self._set(now, after["state"], after["detail"], after["refs"], after["tone"])
        if self._state["state"] == "thinking" and now - self._since >= self.THINKING_TIMEOUT_S:
            self._set(now, "idle", IDLE["detail"])
        if self._state == self._sent:
            return None
        self._sent = dict(self._state)
        return state_message(now, self._state)


# ---------------------------------------------------------- live selector
NO_CAMERA = "no live camera on this robot"


class LiveSelector:
    """The live Console's source selector (pure; ``now`` = the Console's clock in seconds).

    Follows perception's input (``/cognitus/input/active``), the dataset player (``/cognitus/dataset/status`` and
    ``/library``) and the robot's camera: its state from the camera supervisor (``/cognitus/camera/state``; the
    camera runs only while it is the input, so it can be chosen unless it is ``unavailable``) or, without a
    supervisor (a camera the host starts), its camera info arriving; builds the ``library`` and ``player`` messages and turns
    a browser's ``source`` / ``scene`` message into the service requests to make, in order: ``("select", source)``
    for ``/cognitus/input/select``, ``("command", command, scene, loop)`` for ``/cognitus/dataset/command``.
    """

    CAMERA_FRESH_S = 2.0          # the camera counts as live while its camera info is at most this old
    PLAYER_DRIFT_S = 0.5          # browsers carry the position forward; a status further off than this is sent

    def __init__(self):
        self.input: Optional[str] = None
        self.depth_range: Optional[List[float]] = None
        self.status: Optional[dict] = None
        self._status_at = 0.0
        self._camera_at: Optional[float] = None
        self.camera: Optional[dict] = None       # the camera supervisor's state
        self.scenes: Dict[str, dict] = {}
        self._player_sent: Optional[Tuple[tuple, float, float]] = None   # (what, position, when) last sent

    # -- inputs
    def input_announced(self, announcement: dict) -> bool:
        """Perception's input; True when it changed."""
        changed = announcement.get("input") != self.input
        self.input = announcement.get("input")
        self.depth_range = [float(v) for v in announcement.get("depth_range_m") or []] or None
        return changed

    def dataset_status(self, status: dict, now: float) -> bool:
        """The player's status; True when another scene is loaded."""
        changed = self.status is None or status.get("scene") != self.status.get("scene")
        self.status, self._status_at = status, now
        return changed

    def library(self, library: dict, now: float) -> dict:
        """The player's library as a ``library`` message."""
        self.scenes = {s["id"]: s for s in library.get("scenes", [])}
        return library_message(now, "scenes", list(self.scenes.values()))

    def camera_seen(self, now: float) -> None:
        self._camera_at = now

    def camera_state(self, state: dict) -> bool:
        """The camera supervisor's state; True when it changed."""
        changed = state != self.camera
        self.camera = state
        return changed

    def _camera_fresh(self, now: float) -> bool:
        return self._camera_at is not None and now - self._camera_at <= self.CAMERA_FRESH_S

    def camera_available(self, now: float) -> bool:
        known = self.camera is not None and self.camera.get("state") not in (None, "unavailable")
        return known or self._camera_fresh(now)

    def camera_reason(self) -> str:
        """Why the live camera cannot be chosen."""
        return (self.camera or {}).get("reason") or NO_CAMERA

    def live_state(self, now: float) -> Optional[str]:
        if self.camera is not None and self.camera.get("state"):
            return self.camera["state"]
        return "on" if self._camera_fresh(now) else None

    # -- outputs
    def player(self, now: float) -> dict:
        status = dict(self.status or {})
        if status.get("state") == "playing":         # the status is at most 0.5 s old: carry it forward
            position = float(status.get("t") or 0.0) + now - self._status_at
            status["t"] = min(position, float(status.get("duration_s") or position))
        return player_message(now, self.input, status, self.camera_available(now), self.camera_reason(),
                              self.live_state(now))

    def player_update(self, now: float, force: bool = False) -> Optional[dict]:
        """The ``player`` message when the browsers need it: something other than the position changed, the
        position is off what they carry forward by more than ``PLAYER_DRIFT_S``, or ``force`` (a command's answer);
        else None."""
        msg = self.player(now)
        what = (msg["source"], msg["scene"], msg["state"], msg["loop"], msg["duration_s"],
                tuple(sorted(msg["live"].items())))
        sent = self._player_sent
        if not force and sent is not None and sent[0] == what:
            expected = sent[1] + (now - sent[2] if msg["state"] == "playing" else 0.0)
            if abs(msg["position_s"] - expected) <= self.PLAYER_DRIFT_S:
                return None
        self._player_sent = (what, msg["position_s"], now)
        return msg

    def describe(self) -> Optional[dict]:
        """``hello`` fields of a recorded scene played into the live stack (None while the camera is the input)."""
        s = self.status or {}
        if self.input != "dataset":
            return None
        rate = s.get("playback_rate")
        source = s.get("source") or "NYU Depth V2 raw"
        return {"title": s.get("title") or "Recorded scenes", "scene": s.get("scene"),
                "source": f"{source} · playback {rate:g}×" if rate else source, "sensor": s.get("sensor") or None}

    def plan_source(self, kind: str, now: float) -> Tuple[Optional[str], List[tuple]]:
        """(error, requests) for a browser's ``source`` message."""
        if kind == "camera":
            if not self.camera_available(now):
                return self.camera_reason(), []
            requests: List[tuple] = [] if self.input == "camera" else [("select", "camera")]
            if (self.status or {}).get("state") in ("playing", "paused"):
                requests.append(("command", "stop", "", False))      # nobody watches the scene any more
            return None, requests
        return None, [] if self.input == "dataset" else [("select", "dataset")]

    def plan_record(self, on: bool) -> Optional[str]:
        """The Record toggle: recording with images is allowed only while perception reads the camera; an error
        text, or None when the request may go to the recorder (turning it off is always allowed)."""
        if on and self.input != "camera":
            return "switch to the live camera to record"
        return None

    def plan_scene(self, action: str, item: Optional[str], on: bool) -> Tuple[Optional[str], List[tuple]]:
        """(error, requests) for a browser's ``scene`` message; loading a scene makes the dataset the input."""
        if action == "load":
            if item not in self.scenes:
                return f"no scene {item!r} on this robot", []
            select = [] if self.input == "dataset" else [("select", "dataset")]
            return None, select + [("command", "load", item, False)]
        if action == "loop":
            return None, [("command", "loop", "", bool(on))]
        if not (self.status or {}).get("scene"):
            return "choose a scene first", []
        return None, [("command", action, "", False)]
