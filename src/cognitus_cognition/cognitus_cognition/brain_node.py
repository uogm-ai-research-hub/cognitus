"""ROS wrapper around :class:`Brain`.

Inputs: ``/cognitus/heard`` (what the microphone heard: answered only after the wake phrase "Hey Kogi", see
:mod:`.conversation`), ``/cognitus/scene_graph`` (perception), ``/cognitus/question`` (speech
recognition, or typed with ``ros2 topic pub``), ``/cognitus/speaking`` (TTS),
``/cognitus/person_speaking`` (voice activity), ``/cognitus/perception/labels`` (latched: the detector's
labels, which a question's words are matched to), ``/cognitus/scene/reset`` (a new
world: another recorded scene or another input; the scene memory, the
conversation and the episodic session start again), ``/cognitus/console/forget``
(the Console's "forget everything": every episodic memory is deleted at once).  Output:
``/cognitus/memory/forgotten`` (``std_msgs/UInt32``, latched: how many times everything was forgotten, kept with the
object maps; the place manager then leaves no place explored, so the next Activate explores again),
``/cognitus/utterance``, ``/cognitus/asked`` (``std_msgs/String``: every question the brain takes, typed or heard
after the wake phrase, as it understood it; the Console shows it and the recorder keeps it),
``/cognitus/scene/view`` (``std_msgs/String`` JSON, latched: the scene memory as
:func:`cognitus_spatial.language.memory_view` gives it, at once when its facts change and otherwise once a second;
the Console and the live record show this one memory instead of keeping copies of their own),
``/cognitus/names/preload`` (``std_msgs/Empty``: the language model reads what a question takes for granted, so a
search may follow and perception loads its name encoder meanwhile) and
``/cognitus/conversation`` (latched JSON ``{"awake", "wake_phrase"}``: whether the person is talking to the robot,
for the Console's face).

Activation and onboarding (:mod:`.onboarding`): ``/cognitus/console/activate``
(the Console's Activate button) makes the robot introduce itself from the
hardware report (``/cognitus/platform``, latched).  "Hey Kogi" wakes a sleeping
robot too, without the introduction, and asking it to go to sleep puts it to
sleep after its reply, as the Sleep button does; a voice wake is not the
screen's Activate: the mission manager starts no
exploring of its own after it.  When perception reads the
robot's camera (``/cognitus/input/active``) the introduction is followed by the
onboarding question (what to keep an eye out for); with the recorded scenes as
input only a short introduction is spoken, and the question follows the first
time the input switches to the camera.  Transcripts go to onboarding while it
asks; touch answers come from the Console on ``/cognitus/onboarding/answer``
and the pending question is latched on ``/cognitus/onboarding/state`` (both
``std_msgs/String`` JSON).  The brain stays quiet meanwhile and then uses the
site's profile (the objects to watch for); the node asks perception once which
detector label each watched name means (``/cognitus/find_objects``), and keeps
those matches across worlds.

The language model has two modes, kept in ``settings_dir``
(:mod:`.llm_settings`; the Console's settings write it and announce the mode on
``/cognitus/settings/llm``): *local*, Ollama on the robot, and *cloud*, Google
Gemini (:class:`.llm_client.GeminiClient`, with the key from its private file).
In cloud mode Ollama's model is never loaded (one left loaded from before is
released).  A change of mode is made on its own thread while no request starts;
the state is latched on ``/cognitus/llm/state`` (JSON: mode, model, ready,
error; never the key) for the Console.

Two model roles (local mode): short jobs (overviews, narration) go to ``narration_model``, greetings, the
reading of questions and answers to ``llm_model``.  By default both
are the same small model, so only one is held in memory.  At start the model
is unloaded and loaded again only once perception has announced its input
(at most ``perception_wait_s``), so the two largest memory users never start
together; it is warmed up with the answer prompt, which then stays in
Ollama's prefix cache.  Answers and chat replies are streamed: the first
sentence is spoken while the rest is generated.

In live mode, after ``camera_silent_s`` without a frame taken by perception
(``/cognitus/perception/ready``, its scene graphs) the robot says it cannot see
(its camera stopped sending pictures, or, while the camera's own camera info as
perception announced it on ``/cognitus/input/active`` still arrives, it stopped
taking them in: a perception hung or gone), answers that it cannot see, and
volunteers nothing until views arrive again.  Perception busy with a search
takes no frame meanwhile: no silence is judged while a search may still run.

The robot starts asleep, and ``/cognitus/console/deactivate`` (the Console's
Sleep button) puts it to sleep again until the next Activate: asleep it neither
speaks nor answers (no greeting, no narration, whatever the input), and what was
being said, asked or remembered of the scene is dropped.

Whether the robot is active (Activate .. Sleep; not after a start) is latched on
``/cognitus/robot/active`` (``std_msgs/Bool``): the one state the Console's
screen, the motion governor and the mission manager follow, so nothing moves before
the robot has been activated, and Sleep stops it.

Object map (:mod:`cognitus_spatial.object_map`, kept in ``object_db`` by
:mod:`cognitus_spatial.object_store`): with the motion stack, the map of the
place the place manager names is held (loaded when the place changes; two
places found to be one merge, renumbered, and the records of one object fold
together once RTAB-Map's graph has moved them), fed the live camera's frames
while the robot knows where it is, re-anchored to RTAB-Map's node poses
(``/rtabmap/mapGraph``, read raw: :mod:`.map_graph`), written every
``OBJECT_SAVE_S`` and at the end; objects gone for 30 days are deleted hourly,
and "forget everything" clears it too.

Episodic memory (:mod:`.episodic`): one file (``episodic_db``) for the robot's
life; each world is a session in it.  Answers recall every session of the same
site within two days: for the live camera the place the place manager says the robot is in (the ``site`` parameter
without the motion stack),
``scene:<id>`` for a recorded scene, whose earlier memories are deleted when it
runs again.  Old memories are deleted hourly.

The language model call runs on a worker thread; the brain itself is only
touched from the executor thread, so it needs no locking.

Brain v2 (``brain`` parameter ``v2``): every sentence said to the
robot (after the wake phrase, or typed on ``/cognitus/question``) is one turn of :class:`.agent.Agent`: the language
model understands it with the robot's context and answers or calls the robot's tools (:mod:`.skills`), which reach the
brain only through :meth:`BrainNode._dispatch` (run on the executor thread, woken by a guard condition, no polling).
Rules no longer decide what a sentence is; the one reflex left is "stop", which stops all motion at once, before the
model, which then answers too.  Proactive speech (greeting, overview, narration, fixed replies) stays as above.

Both brains answer a question about particular objects with the answering engine the ``answer_engine`` parameter
names (:mod:`.answering`: ``answer-v2``, the default, or the baseline ``answer-v1``).
"""

from __future__ import annotations

import json
import math
import queue
import signal
import struct
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Optional

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import Bool, Empty, String, UInt32

from cognitus_msgs.msg import Place, SceneGraph, SceneReset, SpeechAudio, Utterance
from cognitus_msgs.srv import FindObjects, SelectInput
from cognitus_perception.conversions import msg_to_frame, msg_to_object, sec_to_stamp, stamp_to_sec
from cognitus_spatial import INDOOR_VOCABULARY, Found, SceneMemory, SearchResult
from cognitus_spatial.language import memory_view, view_facts
from cognitus_spatial.object_map import ObjectMap, ObjectMapConfig, PoseGraph
from cognitus_spatial.object_store import ObjectStore

from . import skills
from .agent import NO_KEY, NOT_READY, OFFLINE, OFFLINE_LOCAL, Agent, Reply
from .answering import LATEST_ANSWER, answer_engine
from .brain import (NARRATIVE, PERSON_SPEAKING_MAX_S, READING_KINDS, SYSTEM_PROMPT, Brain, Request, speech_end_lost,
                    spoken_time)
from .clock import ClockTrust
from .conversation import GOODBYE_REPLIES, WAKE_PHRASE, WAKE_REPLIES, Conversation, is_stop, pick, split_wake
from .episodic import EpisodeStore, EpisodicMemory
from . import llm_settings
from .llm_client import GeminiClient, OllamaClient, first_sentence
from .map_graph import node_poses
from .onboarding import Onboarding, ProfileStore
from .trace import Latency, Tracer

WOKEN = "I'm awake. How can I help?"     # "Hey Kogi" woke a sleeping robot
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
VIEW_REFRESH_S = 1.0     # the scene view's measured values (distances, gaps, place certainty) refresh this often
OBJECT_SAVE_S = 2.0      # the object map's changes are written this often
DISPATCH_TIMEOUT_S = 10.0   # a tool's call into the brain not started by then is abandoned (it never runs)
LOST = "the model stopped answering"     # the state while the brain connects again after a turn found it offline
# With recorded scenes as the input the questions wait for the camera.
DATASET_CLOSING = "Pick a scene and I'll tell you what I see."
CAMERA_LEAD = "Now I see through my own camera."


class BrainNode(Node):
    def __init__(self):
        super().__init__("brain")
        p = self.declare_parameter
        p("llm_url", "http://localhost:11434")
        p("llm_model", "qwen3:1.7b")
        p("narration_model", "")
        p("llm_threads", 0)
        p("llm_context", 2048)               # tokens of prompt and reply (the prompts take under 1k)
        p("episodic_db", "/workspace/data/cognitus/episodes.sqlite")
        p("object_db", "/workspace/data/cognitus/objects.sqlite")
        p("settings_dir", "/workspace/data/cognitus")   # the language model's mode and the cloud's key
        p("llm_mode_default", llm_settings.DEFAULT_MODE)  # the mode before one is chosen (the PC simulation: local)
        p("min_gap_s", 2.5)
        p("conversation_window_s", 20.0)     # after "Hey Kogi", sentences are taken without it for this long
        p("world_frame", "map")              # stage 3: the robot's pose in this frame (TF), for "go to X"; "" never
        p("narration", "quiet")              # quiet: on activation, when asked, on meaningful change; full: narrates
        p("speaking_timeout_s", 30.0)
        p("search_timeout_s", 15.0)
        p("site", "home")                    # the site without a place manager (the motion stack off)
        p("profile_dir", "/workspace/data/cognitus/profiles")
        p("answer_timeout_s", 8.0)
        p("perception_wait_s", 180.0)        # the language model loads after perception, or after this long
        p("camera_silent_s", 3.0)            # live: no frame reaches perception for this long: the camera is silent
        p("camera_start_s", 30.0)            # live: a camera with no frame this long after it was chosen never started
                                             # (the camera supervisor's own start timeout)
        p("brain", "rules")                  # rules: the rule-based conversation; v2: the language model with tools
        p("answer_engine", LATEST_ANSWER)    # how a question about objects is answered (answering.ANSWER_ENGINES)
        p("robot_profile", "")               # the robot's profile (cognitus_motion): its outline for motion commands
        g = lambda name: self.get_parameter(name).value  # noqa: E731

        self._motion_limits = None            # the robot's outline for motion commands (none in the PC simulation)
        if g("robot_profile"):
            from cognitus_motion.commands import MotionLimits
            from cognitus_motion.robot import load_profile
            try:
                self._motion_limits = MotionLimits.for_robot(load_profile(g("robot_profile")))
            except (OSError, ValueError, KeyError) as exc:
                self.get_logger().error(f"robot profile {g('robot_profile')} not read ({exc}): motion commands keep "
                                        "their distances from the robot's centre")
        self.onboarding = Onboarding(ProfileStore(g("profile_dir")), g("site"), vocabulary=INDOOR_VOCABULARY,
                                     answer_timeout_s=g("answer_timeout_s"))
        self._report: Optional[dict] = None   # the hardware report of /cognitus/platform
        self._input: Optional[str] = None     # what perception reads (camera | dataset)
        self._ask_on_camera = False           # the questions wait for the camera input
        self._camera_chosen = False           # the brain chose the camera at an activation with the wheels on
        self._onboarding_active = False
        self._onboarding_state = ""

        self.db = Path(g("episodic_db"))
        self.db.parent.mkdir(parents=True, exist_ok=True)
        self.store = EpisodeStore(str(self.db), log=self.get_logger().warning)
        self.store.maintain(force=True)          # memories past their retention time go at start, then hourly
        Path(g("object_db")).parent.mkdir(parents=True, exist_ok=True)
        self.object_store = ObjectStore(str(g("object_db")), log=self.get_logger().warning)
        self.object_store.maintain()
        self.objects: Optional[ObjectMap] = None  # the object map of the place the robot is in (or was last in)
        self._located = False                    # the place manager knows which place that is
        self._node_graph = PoseGraph()           # RTAB-Map's latest node poses
        self._fold = False                       # two places merged: fold their duplicates once the graph moved them
        self._pending_place = None               # (place, merged) not entered yet (the map could not be written)
        self.clock_ok = ClockTrust()
        self.site = g("site")
        self._memory_site = self.site            # the live site, or scene:<id> while a recorded scene plays
        self._place = ""                         # the place manager's place, when the motion stack runs
        self._merged: set = set()                # places found to be another, whose memories were moved
        self._place_state = None                 # the place manager's last state (None before its first message)
        self.min_gap_s = g("min_gap_s")
        self._world = 0                      # counts the worlds (scene resets); results of an older one are dropped
        self._carried_world: Optional[int] = None   # ... but for the voice wake's reply from the world it ended
        self._reset_at = 0.0                 # graphs stamped before this belong to the previous world
        self._depth_noise = None                 # the camera's measured depth noise law (None: the default)
        self._answer_engine = answer_engine(g("answer_engine")).name   # unknown: fails here, at start
        self._names: Dict[str, str] = {}         # names matched to the detector's labels: kept across worlds
        self._labels: tuple = ()                 # the detector's labels (perception's latched topic)
        self._wheels = False                     # the governor runs enabled (its latched state): the node's, not a
                                                 # world's: a new world's brain is told at once
        self.brain = self._new_brain()
        self.conversation = Conversation(window_s=g("conversation_window_s"))
        self._said_last = ""                     # the last wake / goodbye reply, not repeated next time
        self._person_since: Optional[float] = None   # a person started speaking then; no end reported yet
        self._awake: Optional[bool] = None       # the conversation state last published
        self._ended = False                      # the conversation ended: the agent forgets it once no turn runs
        self.settings_dir = Path(g("settings_dir"))
        self._local = dict(url=g("llm_url"), model=g("llm_model"), narration=g("narration_model") or g("llm_model"),
                           threads=g("llm_threads"), context=g("llm_context"))
        self.llm = self.narrator = None          # set once the mode's model is ready (_connect)
        self._llm_lock = threading.Lock()
        self._llm_generation = 0                 # each change of mode starts a new one; an older one gives way
        self._llm_mode = ""
        self._llm_key = ""                       # the cloud key in use (never logged nor published)
        self.llm_state_pub = self.create_publisher(String, "/cognitus/llm/state", LATCHED)
        self.speaking_timeout_s = g("speaking_timeout_s")
        self.search_timeout_s = g("search_timeout_s")
        self.perception_wait_s = g("perception_wait_s")
        self.camera_silent_s = g("camera_silent_s")
        self.camera_start_s = g("camera_start_s")
        self._frame_at = time.monotonic()        # when perception last took a frame
        self._camera_at = -math.inf              # when the camera last sent a picture (its camera info)
        self._search_until = -math.inf           # a search may hold perception's frames until then
        self._frame_seen = False                 # one has arrived since the input last changed
        self._camera_info_sub = None             # the live camera's pictures, while it is the input
        self._input_at = time.monotonic()        # when the input last changed
        self._spoken = {}                        # id(request) -> the first sentence already said of its reply
        self._served: Dict[int, str] = {}    # the model that writes each request (a mode may change meanwhile)

        self.utterance_pub = self.create_publisher(Utterance, "/cognitus/utterance", 10)
        self.asked_pub = self.create_publisher(String, "/cognitus/asked", 10)
        self.preload_pub = self.create_publisher(Empty, "/cognitus/names/preload", 10)
        self.forgotten_pub = self.create_publisher(UInt32, "/cognitus/memory/forgotten", LATCHED)
        self._publish_forgotten()
        self.create_subscription(SceneGraph, "/cognitus/scene_graph", self._on_graph, 10)
        self.create_subscription(Empty, "/cognitus/perception/ready", self._on_frame, 10, raw=True)
        self.create_subscription(String, "/cognitus/question", self._on_question, 10)
        self.create_subscription(String, "/cognitus/heard", self._on_heard, 10)
        self.create_subscription(String, "/cognitus/heard/timing", self._on_heard_timing, 10)
        self.create_subscription(SpeechAudio, "/cognitus/speech_audio", self._on_speech_audio, 10)
        self.create_subscription(Bool, "/cognitus/speaking", self._on_speaking, LATCHED)
        self.create_subscription(Bool, "/cognitus/person_speaking", self._on_person, 10)
        self.create_subscription(SceneReset, "/cognitus/scene/reset", self._on_reset, 10)
        self.create_subscription(String, "/cognitus/platform", self._on_platform, LATCHED)
        self.create_subscription(String, "/cognitus/input/active", self._on_input, LATCHED)
        self.create_subscription(String, "/cognitus/camera/mount", self._on_mount, LATCHED)
        self.create_subscription(String, "/cognitus/perception/labels", self._on_labels, LATCHED)
        self.create_subscription(Place, "/cognitus/place", self._on_place, LATCHED)
        self.create_subscription(Empty, "/cognitus/place/forgotten", self._on_places_forgotten, 10)
        try:                                     # with the motion stack: RTAB-Map's node poses, read raw
            from rtabmap_msgs.msg import MapGraph
            # RTAB-Map latches the graph and publishes it again only when it changes: a brain started while the
            # robot stands still gets the current one only as a late joiner of a latched topic
            self.create_subscription(MapGraph, "/rtabmap/mapGraph", self._on_map_graph, LATCHED, raw=True)
        except ImportError:
            self.get_logger().info("rtabmap_msgs is not installed: object positions are not re-anchored")
        self.create_subscription(Empty, "/cognitus/console/activate", self._on_activate, 10)
        self.create_subscription(Empty, "/cognitus/console/deactivate", self._on_deactivate, 10)
        self.create_subscription(Empty, "/cognitus/console/forget", self._on_forget, 10)
        self._asleep = True                      # from the start and after Sleep, until Activate
        self.active_pub = self.create_publisher(Bool, "/cognitus/robot/active", LATCHED)
        self._set_active(False)                  # a start is not an activation
        self.create_subscription(String, "/cognitus/onboarding/answer", self._on_answer, 10)
        self.onboarding_pub = self.create_publisher(String, "/cognitus/onboarding/state", LATCHED)
        self.conversation_pub = self.create_publisher(String, "/cognitus/conversation", LATCHED)
        self.view_pub = self.create_publisher(String, "/cognitus/scene/view", LATCHED)
        # stage 3: plans for the mission manager, the stop latch of the governor, and what motion reports back
        self.plan_pub = self.create_publisher(String, "/cognitus/motion/plan", 10)
        self.stop_pub = self.create_publisher(Bool, "/cognitus/motion/stop", 10)
        self.create_subscription(String, "/cognitus/motion/governor", self._on_governor, LATCHED)
        self.create_subscription(String, "/cognitus/navigation/state", self._on_navigation, LATCHED)
        self.create_subscription(String, "/cognitus/motion/state", self._on_motion, LATCHED)
        self.create_subscription(Bool, "/cognitus/motion/stop", self._on_stop, 10)      # also the Console's STOP
        self.create_subscription(Empty, "/cognitus/speech/stop", self._on_cut_in, 10)   # a person cut the robot short
        self.create_subscription(Empty, "/cognitus/console/ask", self._on_tap_to_talk, 10)   # the screen's Ask
        self._view_facts, self._view_at = None, -math.inf
        self._publish_view(force=True)
        self.find_client = self.create_client(FindObjects, "/cognitus/find_objects")
        self.select_client = self.create_client(SelectInput, "/cognitus/input/select")
        self._searching = False
        self._search_kind = "search"             # search (for a question) | names (the watched names' labels)
        self._search_started = 0.0
        self._held = None                    # an answer waiting for a person to finish speaking
        self.create_timer(0.1, self._tick)
        self.create_timer(1.0, self._governor_alive)
        self.tf_buffer = None
        if self.get_parameter("world_frame").value:
            try:                                 # only the motion stack publishes TF; without it there is no pose
                from tf2_ros import Buffer, TransformListener
                self.tf_buffer = Buffer()
                self._tf_listener = TransformListener(self.tf_buffer, self)
                self.create_timer(0.5, self._update_pose)
            except ImportError:
                self.get_logger().warning("tf2_ros is not installed: no pose in the map, no \"go to\"")
        self.create_timer(600.0, self._maintain)            # deletes at most hourly (EpisodeStore.maintain)
        self.create_timer(OBJECT_SAVE_S, self._save_objects)

        self._ready = False
        self._thinking = False
        self._sleep_after_reply = False          # asked to go to sleep: once its reply has been said
        self._woke_to_camera = False             # a voice wake chose the camera: its new world keeps the conversation
        self._woke_at: Optional[float] = None    # ... since when (monotonic): its request waits for the camera's eyes
        self._turn_running = False               # a Brain v2 turn's thread runs (until its result is drained, even
                                                 # when a Sleep, forget or new scene left it behind): no second one
        self._speaking = False
        self._speaking_since = 0.0
        self._spoke_from = -math.inf             # when the robot last began to speak (brain clock)
        self._results: "queue.Queue[tuple]" = queue.Queue()
        # Brain v2
        self._v2 = g("brain") == "v2"
        self.agent: Optional[Agent] = None
        self._agent_mode: Optional[str] = None   # the language model's mode the agent was made for
        self._robot = NodeRobot(self)
        self._tracer = Tracer(str(self.settings_dir / "traces")) if self._v2 else None
        self._turns: deque = deque()             # sentences said to the robot, waiting for their turn
        self._turn_first = ""                    # the first sentence of the reply being written, already said
        self._cut_turn = False                   # a person cut the robot short: the rest of this reply is not said
        self._turn_reply: Optional[Reply] = None   # the reply of the turn under way, once written
        self._turn_sounded: list = []            # its sentences that started to sound (what the person heard)
        self._navigation = ""                    # Nav2's state as its supervisor latches it ("" without motion)
        self._mission: Optional[dict] = None     # the mission manager's command under way (running, exploring)
        self._started_wall = time.time()         # what the mission manager said before this is not said again
        self._heard_timing: Dict[str, dict] = {}   # speech recognition's timing of the latest sentence, by its text
        self._turn_timing: Dict[str, dict] = {}    # ... of the sentences waiting in _turns, by what they ask
        self._turn_heard: Dict[str, str] = {}      # the sentence each waiting turn was heard as (to join a late timing)
        self._latency_heard = ""                   # the sentence the turn being answered was heard as
        self._latency: Optional[Latency] = None    # the turn being answered, until its first sentence sounds
        self._place_name = ""
        self._executor_thread = threading.get_ident()
        self._calls: "queue.Queue[tuple]" = queue.Queue()
        self._calls_lock = threading.Lock()      # a call's start against its caller giving up (_dispatch)
        self._calls_ready = self.create_guard_condition(self._run_calls)
        self._llm_default = g("llm_mode_default")
        self._llm_error: Optional[str] = None    # why the language model is not ready, as last reported
        self._start_llm(llm_settings.read_mode(self.settings_dir, self._llm_default))
        self.create_subscription(String, "/cognitus/settings/llm", self._on_llm_settings, LATCHED)
        self._publish_onboarding()

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _new_brain(self) -> Brain:
        """A brain that knows nothing of the scene yet; its episodes form a session of their own, which recalls the
        site's earlier sessions."""
        session = f"{time.strftime('%Y%m%d-%H%M%S')}-{self._world}"
        episodic = EpisodicMemory(self.store, session=session, site=self._memory_site, clock_ok=self.clock_ok)
        brain = Brain(SceneMemory(), episodic, min_gap_s=self.min_gap_s,
                      vocabulary=INDOOR_VOCABULARY, profile=self.onboarding.profile,
                      narration=self.get_parameter("narration").value, names=self._names,
                      answer_engine=self._answer_engine, depth_noise=self._depth_noise,
                      objects=self._live_objects(), objects_since=self._now(), labels=self._labels)
        brain.motion_ready = self._wheels        # the governor speaks only when its state changes
        brain.motion_limits = self._motion_limits
        return brain

    # ------------------------------------------------------------ the object map
    def _live_objects(self) -> Optional[ObjectMap]:
        """The object map the brain feeds: the place's, while the robot knows where it is and looks through its own
        camera (a recorded scene is not in the robot's map)."""
        return self.objects if self._located and self._input == "camera" else None

    def _object_config(self) -> ObjectMapConfig:
        return ObjectMapConfig(depth_noise=self._depth_noise) if self._depth_noise else ObjectMapConfig()

    def _enter_place(self, place: str, merged: list) -> None:
        """The object map of ``place``, with the places found to be it (``merged``) folded in.  Nothing changes
        while the map in hand cannot be written or the file read (tried again with every save): an empty map would
        hand out ids that overwrite the stored records, and links would point at other objects."""
        self._pending_place = None
        current = self.objects
        if current is not None and current.place == place and not merged:
            return
        if current is not None and not self.object_store.save(current):
            self._pending_place = (place, merged)
            return
        links = dict(current.links) if current is not None and current.place == place else {}
        for n, alias in enumerate(merged):
            offset = self.object_store.merge_places(alias, place)
            if offset is None:
                self._pending_place = (place, merged[n:])
                return
            if current is not None and current.place == alias:       # a tentative one (id below 0) is not kept
                links = {track: oid + offset for track, oid in current.links.items() if oid > 0}
        objects = self.object_store.load(place, self._object_config())
        if objects is None:
            self._pending_place = (place, [])
            self.objects = None
            self.brain.objects = None
            return
        objects.links = {track: oid for track, oid in links.items() if oid in objects.objects}
        objects.set_graph(self._node_graph)
        if merged:
            folded = objects.consolidate()
            self._fold = True                    # again once RTAB-Map's graph has the merged maps
            self.get_logger().info(f"object map of {place}: {', '.join(merged)} merged in, {folded} records folded")
        self.objects = objects
        self.brain.objects_since = self._now()   # a frame in flight from before has the frame of before
        self.get_logger().info(f"object map of {place}: {len(objects.present())} objects there, "
                               f"{len(objects.objects) - len(objects.present())} found gone")

    def _on_map_graph(self, data: bytes) -> None:
        try:
            ids, poses = node_poses(data)
        except (ValueError, IndexError, struct.error) as exc:     # another layout: logged, not fatal
            self.get_logger().warning(f"RTAB-Map's graph not readable: {exc}", throttle_duration_sec=60.0)
            return
        self._node_graph = PoseGraph(ids, poses)
        if self.objects is None:
            return
        self.objects.set_graph(self._node_graph)
        if self._fold:
            self._fold = False
            folded = self.objects.consolidate()
            if folded:
                self.get_logger().info(f"object map of {self.objects.place}: {folded} records of one object folded")

    def _save_objects(self) -> None:
        if self._pending_place is not None:
            self._enter_place(*self._pending_place)
            self.brain.objects = self._live_objects()
        if self.objects is not None:
            self.object_store.save(self.objects)

    def _maintain(self) -> None:
        self.store.maintain()
        if self.objects is not None:             # the retention applies to the map in hand too
            self.objects.prune(self.object_store.wall() - self.object_store.keep_gone_s)
            self.object_store.save(self.objects)
        self.object_store.maintain()

    def _publish_forgotten(self) -> None:
        self.forgotten_pub.publish(UInt32(data=self.object_store.forgotten()))

    def _on_places_forgotten(self, _msg: Empty) -> None:
        """Every place was forgotten (the place manager reset RTAB-Map's maps): so are their objects, and no map is
        held until the place manager names the next place."""
        self.object_store.forget_all()
        self._publish_forgotten()
        self.objects, self._pending_place = None, None
        self.brain.objects = None
        self.get_logger().info("every place forgotten: the object maps with them")

    def _on_reset(self, msg: SceneReset) -> None:
        stamp = stamp_to_sec(msg.stamp)
        if stamp <= self._reset_at:
            return                               # already in this world
        self._reset_at = stamp
        # the camera a voice wake chose: the wake's reply (waiting, or on its way to the voice) and the request it came
        # with are this world's too, and the people here have been spoken to
        woke, self._woke_to_camera = self._woke_to_camera and msg.input == "camera", False
        self._carried_world = self._world if woke else None
        self._world += 1
        replies = self.brain.replies() if woke else []
        self.brain.close()                       # the spans still open end where each object was last seen
        if msg.input == "dataset" and msg.scene:
            self._memory_site = f"scene:{msg.scene}"
            self.store.forget_site(self._memory_site)     # a recorded scene that runs again starts its memory anew
        elif not (msg.input == "dataset" and self._memory_site.startswith("scene:")):
            self._memory_site = self._place or self.site  # (a perception started again goes on in the same scene)
        if self.objects is not None:
            self.objects.end_session()           # perception's tracks start again
        self.brain = self._new_brain()
        for text in replies:
            self.brain.reply(text)
        if woke:
            self.brain.spoken_to()
        self._publish_view(force=True)
        self._thinking = self._searching = False  # a reply or search still running belongs to the old world
        self._held = None
        if not woke:
            self._new_conversation()
        self.get_logger().info(f"new world ({msg.reason}): scene memory "
                               + ("starts again, the conversation goes on" if woke else "and conversation start again"))

    # ------------------------------------------------------------ the language model's mode
    def _on_llm_settings(self, msg: String) -> None:
        """The Console's settings: the mode (and, in cloud mode, a key that may have changed in its file)."""
        try:
            mode = json.loads(msg.data).get("mode")
        except (ValueError, AttributeError):
            return
        if mode not in llm_settings.MODES:
            return
        if mode != self._llm_mode or (mode == "cloud" and llm_settings.read_key(self.settings_dir) != self._llm_key):
            self._start_llm(mode)

    def _start_llm(self, mode: str) -> None:
        """Make ``mode``'s model ready on its own thread; no request starts meanwhile."""
        with self._llm_lock:
            self._llm_generation += 1
            generation = self._llm_generation
            self._llm_mode, self._ready = mode, False
        self._publish_llm(mode, None, False, None)
        threading.Thread(target=self._connect, args=(mode, generation), daemon=True).start()

    def _publish_llm(self, mode: str, model: Optional[str], ready: bool, error: Optional[str]) -> None:
        self._llm_error = None if ready else error
        self.llm_state_pub.publish(String(data=json.dumps({"mode": mode, "model": model, "ready": ready,
                                                           "error": error})))

    def _current(self, generation: int) -> bool:
        return rclpy.ok() and generation == self._llm_generation

    def _use(self, generation: int, mode: str, llm, narrator) -> None:
        with self._llm_lock:
            if generation != self._llm_generation:
                return                           # another mode was chosen meanwhile
            self.llm, self.narrator, self._ready = llm, narrator, True
            if self._v2 and self.agent is not None and mode == self._agent_mode:
                self.agent.client = llm          # connected again: the dialogue (and an action waiting for a yes)
            elif self._v2:                       # goes on; another mode starts a new one
                self.agent = Agent(llm, skills.build(self._robot, self._answer_engine), tracer=self._tracer,
                                   offline=OFFLINE if mode == "cloud" else OFFLINE_LOCAL)
                self._agent_mode = mode
        self._publish_llm(mode, llm.model, True, None)
        self.get_logger().info(f"language model ready ({mode}): {llm.model} (answers), {narrator.model} (narration)")

    def _connect(self, mode: str, generation: int) -> None:
        if mode == "cloud":
            self._connect_cloud(generation)
        else:
            self._connect_local(generation)

    def _connect_cloud(self, generation: int) -> None:
        key = llm_settings.read_key(self.settings_dir)
        self._llm_key = key
        if not key:
            self._publish_llm("cloud", None, False, "no Google API key: give one in the Console's settings")
            return
        try:
            client = GeminiClient(key)
        except Exception as exc:  # the SDK missing, a malformed key
            self._publish_llm("cloud", None, False, f"Gemini cannot start: {type(exc).__name__}")
            self.get_logger().error(f"Gemini cannot start: {exc}")
            return
        reported = None
        while self._current(generation) and not self._quietly(client.ready):
            if client.last_error != reported:    # the network may come up after the robot; said once per error
                reported = client.last_error
                self._publish_llm("cloud", client.model, False, client.last_error)
                self.get_logger().warning(f"Gemini not reachable yet: {client.last_error}")
            time.sleep(2.0)
        self._release_local()                    # in cloud mode Ollama's model is never loaded
        while self._current(generation):
            try:
                client.warm_up(SYSTEM_PROMPT)
                break
            except Exception as exc:  # network
                self._publish_llm("cloud", client.model, False, f"{type(exc).__name__}")
                if client.last_error != reported:
                    reported = client.last_error
                    self.get_logger().warning(f"Gemini's first request failed: {client.last_error}")
                time.sleep(2.0)
        if self._current(generation):
            self._use(generation, "cloud", client, client)

    def _release_local(self) -> None:
        """Ollama's models, if one is still loaded from before, released (asked only when loaded: an unload request
        for a model not loaded would load it first)."""
        for model in dict.fromkeys((self._local["model"], self._local["narration"])):
            client = OllamaClient(self._local["url"], model)
            if self._quietly(lambda: client.placement() is not None):
                self._quietly(client.unload)
                self.get_logger().info(f"{model} released: the language model is in the cloud")

    def _connect_local(self, generation: int) -> None:
        c = self._local
        llm = OllamaClient(c["url"], c["model"], num_thread=c["threads"], context=c["context"])
        narrator = OllamaClient(c["url"], c["narration"], num_thread=c["threads"], context=c["context"])
        clients = list({llm.model: llm, narrator.model: narrator}.values())
        for client in clients:
            self.get_logger().info(f"waiting for {client.model} at {client.base_url} ...")
            while self._current(generation) and not self._quietly(client.ready):
                time.sleep(2.0)
            self._quietly(client.unload)         # a model kept loaded from before must not start with perception
        waited = time.monotonic()
        while self._current(generation) and self._input is None and time.monotonic() - waited < self.perception_wait_s:
            time.sleep(1.0)                      # perception first: it takes the largest block of memory at start
        if self._input is None:
            self.get_logger().warning(f"perception has not announced its input after {self.perception_wait_s:g} s; "
                                      "loading the language model anyway")
        for client in clients:
            while self._current(generation):
                try:
                    client.warm_up(SYSTEM_PROMPT)
                    break
                except Exception as exc:  # server restarting or model still loading
                    self.get_logger().warning(f"{client.model} not usable yet: {exc}")
                time.sleep(2.0)
            placed = client.placement()
            if placed is not None:
                self.get_logger().info(f"{client.model}: {placed[0] / 2**20:.0f} of {placed[1] / 2**20:.0f} MiB in "
                                       "GPU memory")
        if self._current(generation):
            self._use(generation, "local", llm, narrator)

    def _quietly(self, call) -> bool:
        """``call()`` with server errors taken as "not now"."""
        try:
            result = call()
        except Exception as exc:  # server restarting or not reachable yet
            self.get_logger().debug(f"language model server: {exc}")
            return False
        return result is None or bool(result)

    def _on_frame(self, _raw: bytes) -> None:
        """Perception took a frame (measured, or left unmeasured while the base turned): the robot sees."""
        self._frame_at, self._frame_seen = time.monotonic(), True
        self.brain.camera_back()

    def _on_camera_picture(self, _raw: bytes) -> None:
        """The camera sent a picture (read only for its arrival): it is on, whatever perception does with it."""
        self._camera_at = time.monotonic()

    def _on_graph(self, msg: SceneGraph) -> None:
        stamp = stamp_to_sec(msg.header.stamp)
        self._on_frame(b"")
        if stamp >= self._reset_at:                              # not a frame of the previous world in flight
            self.brain.observe(msg_to_frame(msg))
            self._publish_view(stamp)

    def _publish_view(self, stamp: Optional[float] = None, force: bool = False) -> None:
        """The scene memory for the Console and the live record: at once when its facts change, otherwise once a
        second (the measured values move a little all the time)."""
        facts = view_facts(self.brain.memory)
        now = time.monotonic()
        if not force and facts == self._view_facts and now - self._view_at < VIEW_REFRESH_S:
            return
        self._view_facts, self._view_at = facts, now
        view = memory_view(self.brain.memory)
        view["t"] = round(self._now() if stamp is None else stamp, 3)
        self.view_pub.publish(String(data=json.dumps(view)))

    # -- activation and onboarding
    def _on_platform(self, msg: String) -> None:
        try:
            self._report = json.loads(msg.data)
        except ValueError:
            self.get_logger().warning("unreadable hardware report on /cognitus/platform")

    def _on_input(self, msg: String) -> None:
        announced = json.loads(msg.data)
        name = announced.get("input")
        changed = name != self._input
        if self._camera_info_sub is not None and (changed or name != "camera"):
            self.destroy_subscription(self._camera_info_sub)
            self._camera_info_sub = None
        if name == "camera" and self._camera_info_sub is None and announced.get("camera_info_topic"):
            # the camera's own pictures, read only for their arrival
            self._camera_info_sub = self.create_subscription(CameraInfo, announced["camera_info_topic"],
                                                             self._on_camera_picture, 10, raw=True)
        if changed:
            self._frame_seen = False             # a camera that never delivered is not "stopped" ...
            self._input_at = time.monotonic()    # ... but one that delivers nothing for camera_start_s never started
        self._input = name
        self.brain.objects = self._live_objects()
        if self._input == "camera" and changed:
            if self._camera_chosen:          # chosen at an activation, which already onboarded for the camera
                self._camera_chosen = False
            else:
                self._ask_on_camera = True   # questions left out of a recorded-scene activation follow now

    def _on_place(self, msg) -> None:
        """The place manager's place: the live camera's memories are filed under it, the memories of places found to
        be it move to it, and a place it knows, recognised while the robot is awake (after finding out where it is, or
        in a place it took for new), is said aloud, with the place's name when it has one."""
        merged = []
        for alias in msg.aliases:
            if alias not in self._merged:
                self._merged.add(alias)
                merged.append(alias)
                self.store.merge_sites(alias, msg.id)
                self.get_logger().info(f"place {alias} is {msg.id}: its memories move there")
        self._located = msg.state in (Place.KNOWN, Place.NEW)
        if self._located:
            self._enter_place(msg.id, merged)
        self.brain.objects = self._live_objects()
        recognised = msg.state == Place.KNOWN and self._place_state in (Place.RECOGNISING, Place.NEW)
        if msg.state == Place.KNOWN and (self._place_state != Place.KNOWN or msg.id != self._place):
            self.brain.forget_poses()           # RTAB-Map moved the map's frame to that place's
        self._place_state = msg.state
        self._place_name = msg.name
        if recognised and self._active:
            self.brain.reply(f"I know this place: {msg.name}." if msg.name else
                             "I know this place; I've been here before.")
        place = msg.id if msg.state in (Place.KNOWN, Place.NEW) else ""
        if not place or place == self._place:
            return                                  # finding out, or carried: memories stay with the last place
        self._place = place
        if not self._memory_site.startswith("scene:"):
            self._memory_site = self.brain.episodic.site = place
            self.get_logger().info(f"in {place}" + (f" ({msg.name})" if msg.name else ""))

    def _on_labels(self, msg: String) -> None:
        """The detector's labels, which a question's words are matched to (``measured_scene``)."""
        try:
            labels = json.loads(msg.data)
        except ValueError:
            return
        if isinstance(labels, list):
            self._labels = self.brain.labels = tuple(str(label) for label in labels)

    def _on_mount(self, msg: String) -> None:
        """The camera's measured depth noise law: the object map's position gates use it."""
        try:
            noise = json.loads(msg.data).get("noise")
        except (ValueError, AttributeError):
            return
        if isinstance(noise, list) and len(noise) == 2:
            self._depth_noise = self.brain.depth_noise = (float(noise[0]), float(noise[1]))
            if self.objects is not None:
                self.objects.config = self._object_config()

    def _set_active(self, active: bool) -> None:
        self._active = active
        self.active_pub.publish(Bool(data=active))

    def _on_deactivate(self, _msg: Empty) -> None:
        """The Sleep button (or a person asking the robot to sleep): stop talking and listening until the next
        Activate or "Hey Kogi"; scene memory starts again."""
        self._sleep_after_reply = False
        self._asleep = True
        self._set_active(False)
        self.onboarding.on_sleep()
        self._publish_onboarding()               # no question open: the latched state says so while asleep
        self.conversation.end()
        self._world += 1                         # a reply or search still running is dropped
        self.brain.close()
        self.brain = self._new_brain()
        self._publish_view(force=True)
        self._thinking = self._searching = False
        self._held = None
        self._speaking = False
        self._new_conversation()
        self.get_logger().info("asleep: quiet until Activate")

    def _on_forget(self, _msg: Empty) -> None:
        """The Console's "forget everything": every episodic memory and every turn's trace are deleted, and the scene
        memory starts again (the recorder deletes the live records)."""
        self.brain.close()
        self.store.forget_all()
        self.object_store.forget_all()
        self._publish_forgotten()
        if self._tracer is not None:
            self._tracer.forget()
        self._latency, self._turn_sounded = None, []     # a turn running from before writes nothing of itself
        if self.objects is not None:
            self.objects = ObjectMap(self.objects.place, self._object_config())
            self.objects.set_graph(self._node_graph)
        self._world += 1
        self.brain = self._new_brain()
        self._publish_view(force=True)
        self._thinking = self._searching = False
        self._held = None
        self._new_conversation()
        self.get_logger().info("every memory deleted (forget everything)")

    def _on_activate(self, _msg: Empty) -> None:
        self._asleep = False
        self._set_active(True)
        if self.brain.motion_ready and self._input != "camera":
            self._choose_camera("activated with the wheels on")   # it looks where it goes, not at a recording
            started = self.onboarding.on_activate(self._report)
        elif self._input == "camera":
            started = self.onboarding.on_activate(self._report)
        else:
            started = self.onboarding.on_activate(self._report, onboard=False, closing=DATASET_CLOSING)
        if started:
            self._ask_on_camera = False
            self.get_logger().info(f"activated ({self._input or 'no input yet'}): introducing myself"
                                   + ("" if self._report else " without a hardware report"))

    def _wake_by_voice(self, text: str) -> None:
        """"Hey Kogi" while asleep: awake and looking through its own camera, without the introduction, and not the
        screen's Activate: nothing explores on its own after it.  The sentence then goes on
        as heard: the wake phrase alone is answered "I'm awake.", a request with it is a turn."""
        self._asleep = False
        self._set_active(True)
        if self._input != "camera":
            self._woke_to_camera, self._woke_at = True, time.monotonic()
            self._choose_camera("woken by voice")
        self.get_logger().info("woken by voice")
        if self._v2:
            self._heard_v2(text, self._now(), woken=True)
        else:
            self._on_heard(String(data=text))

    def _camera_ready_for_turn(self) -> bool:
        """Whether a turn may start: not while a voice wake's switch to the camera is under way (its new world not
        come yet, or its first measured frame not), as a person waits for someone to open their eyes before asking
        what they see; at most ``camera_start_s`` after the wake (a camera that never comes is reported as such)."""
        if self._woke_at is None:
            return True
        waiting = self._woke_to_camera or (self._input == "camera" and not self._frame_seen)
        if waiting and time.monotonic() - self._woke_at < self.camera_start_s:
            return False
        self._woke_at = None
        return True

    def _choose_camera(self, why: str) -> None:
        if not self.select_client.service_is_ready():
            self.get_logger().warning(f"{why}, but perception takes no input selection")
            return
        self._camera_chosen = True
        self.select_client.call_async(SelectInput.Request(source="camera"))
        self.get_logger().info(f"{why}: the camera is perception's input")

    def _on_answer(self, msg: String) -> None:
        try:
            answer = json.loads(msg.data)
            step, value = answer["step"], answer["value"]
        except (ValueError, KeyError, TypeError):
            self.get_logger().warning(f"unreadable onboarding answer: {msg.data!r}")
            return
        accepted = self.onboarding.on_touch(step, value)
        self.get_logger().info(f"touch answer {step} = {value!r}: {'taken' if accepted else 'not taken'}")
        self._publish_onboarding()

    def _publish_onboarding(self) -> None:
        state = json.dumps(self.onboarding.state())
        if state != self._onboarding_state:
            self._onboarding_state = state
            self.onboarding_pub.publish(String(data=state))

    def _onboarding_tick(self) -> bool:
        """Activation and onboarding own the conversation; True while they do (the brain then stays quiet)."""
        if self._ask_on_camera and self._input == "camera" and not self.onboarding.active:
            self._ask_on_camera = False
            self.onboarding.begin_onboarding(CAMERA_LEAD)
        active = self.onboarding.active
        if active and not self._speaking and self._held is None:
            now = self._now()
            say = self.onboarding.next_utterance(now)
            if say is not None:
                self._speak(Utterance(stamp=sec_to_stamp(now), kind=say.kind, text=say.text))
        if self._onboarding_active and not self.onboarding.active:
            self.brain.use_profile(self.onboarding.profile)      # its answers are final now
        self._onboarding_active = self.onboarding.active
        self._publish_onboarding()
        return self._onboarding_active

    def _on_question(self, msg: String) -> None:
        if self._asleep:
            return
        if self.onboarding.on_heard(msg.data):
            self.get_logger().info(f'heard during onboarding: "{msg.data}"')
            self._publish_onboarding()
            return
        if self._v2:
            self._turns.append(msg.data)
            return
        understood = self.brain.ask(msg.data, self._now())
        if understood:
            self.asked_pub.publish(String(data=understood))
        note = f' (understood as "{understood}")' if understood != msg.data.strip() else ""
        self.get_logger().info(f'question: "{msg.data}"{note}')

    def _on_heard(self, msg: String) -> None:
        """A sentence the microphone heard: the onboarding's answer, or part of a conversation once addressed; asleep,
        only "Hey Kogi" counts: it wakes the robot."""
        if self._asleep:
            if split_wake(msg.data)[0]:
                self._wake_by_voice(msg.data)
            return
        if self.onboarding.on_heard(msg.data):
            self.get_logger().info(f'heard during onboarding: "{msg.data}"')
            self._publish_onboarding()
            return
        now = self._now()
        if self._v2:
            self._heard_v2(msg.data, now)
            return
        actions = self.conversation.hear(msg.data, now, self.brain.known_labels)   # labels only if addressed
        if not actions:
            self.get_logger().info(f'heard, not addressed: "{msg.data}"')
        for action, text in actions:
            if action == "wake":
                self._said_last = pick(WAKE_REPLIES, self._said_last)
                self.brain.reply(self._said_last)
            elif action == "goodbye":
                self._said_last = pick(GOODBYE_REPLIES, self._said_last)
                self.brain.reply(self._said_last)
            elif action == "chat":
                self.brain.chat(text, now)
            elif action == "stop":
                self._stop_motion()
                self.brain.reply("Stopping.")
            elif action == "move":
                self.brain.move(text, now)
            else:
                self._on_question(String(data=text))
            self.get_logger().info(f"conversation: {action}" + (f' "{text}"' if text else ""))

    def _update_pose(self) -> None:
        """The robot's place in the map (x, y, yaw), or None while no map or pose exists."""
        from rclpy.time import Time
        try:
            tf = self.tf_buffer.lookup_transform(self.get_parameter("world_frame").value, "base_link", Time())
        except Exception:
            self.brain.pose = None
            return
        t, q = tf.transform.translation, tf.transform.rotation
        self.brain.note_pose(self._now(), (t.x, t.y, math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                                                                 1.0 - 2.0 * (q.y * q.y + q.z * q.z))))

    def _stop_motion(self) -> None:
        self._void_motion()
        self.stop_pub.publish(Bool(data=True))
        self.get_logger().info("motion: stop")

    def _on_stop(self, msg: Bool) -> None:
        """A stop from anywhere voids what the brain has not sent yet (a plan never lifts a later stop)."""
        if msg.data:
            self._void_motion()

    def _void_motion(self) -> None:
        """Requests waiting, plans not sent, a Brain v2 turn's motion still being decided (its stop count is behind
        now: :meth:`Brain.plan_motion`) and an action waiting for a yes are void."""
        self.brain.stop_motion()
        if self.agent is not None:
            self.agent.drop_pending()

    def _on_tap_to_talk(self, _msg: Empty) -> None:
        """The screen's Ask button: a tap opens the conversation as the wake phrase alone does.
        Asleep the screen shows Activate, and while onboarding asks its card takes the answer: nothing then."""
        if self._asleep or self.onboarding.active:
            self.get_logger().info("tap to talk ignored: " + ("asleep" if self._asleep else "onboarding asks"))
            return
        self.get_logger().info("tap to talk")
        self._on_heard(String(data=WAKE_PHRASE))

    def _on_cut_in(self, _msg: Empty) -> None:
        """A person cut the robot's sentence (the wake phrase or "stop" over it): the rest of that reply is not said,
        and the conversation keeps only what sounded of it."""
        self._held = None
        self._cut_turn = True
        if self._turn_reply is not None and self.agent is not None:   # once a turn: its reply is written
            self.agent.cut_short(" ".join(self._turn_sounded))
        self._turn_reply = None

    def _on_navigation(self, msg: String) -> None:
        """Nav2's state from its supervisor (starting | ready | stopping | stopped | failed): the motion tools are
        offered only while it is ready (the mission manager holds a command only briefly otherwise)."""
        try:
            self._navigation = str(json.loads(msg.data).get("state") or "")
        except (ValueError, AttributeError):
            pass

    def _governor_alive(self) -> None:
        """A governor that went away without its last word (a crash) leaves no motion behind it; a place manager that
        went away (the motion stack stopped) leaves the robot not knowing where it is: no place is claimed, and the
        memories stay filed under the last place (without the motion stack the robot does not drive away)."""
        if self._wheels and self.count_publishers("/cognitus/motion/governor") == 0:
            self._wheels = self.brain.motion_ready = False
            self.get_logger().warning("the motion governor is gone: no motion")
        if self._mission is not None and self.count_publishers("/cognitus/motion/state") == 0:
            self._mission = None                 # the mission manager is gone: nothing is under way
        if self._place_state not in (None, Place.NONE) and self.count_publishers("/cognitus/place") == 0:
            self._located, self._place_state, self._place_name = False, Place.NONE, ""
            self.brain.objects = self._live_objects()
            self.get_logger().info("the place manager is gone: where I am is not known now")

    def _on_governor(self, msg: String) -> None:
        """The motion governor's state: the robot may plan motion only while it runs enabled."""
        try:
            state = json.loads(msg.data)
        except ValueError:
            return
        self._wheels = self.brain.motion_ready = bool(state.get("enabled"))

    def _on_motion(self, msg: String) -> None:
        """What the mission manager reports: exploring started or ended (said as it says), a command done or
        failed (the reason, a sentence, said as it is; a stop the person asked for needs no word).  None of these
        sentences holds "stop": while the wheels are on, speech recognition hears the robot's own voice too."""
        try:
            state = json.loads(msg.data)
        except ValueError:
            return
        kind = state.get("state")
        self._mission = state if kind in ("running", "exploring") else None    # for the model's context
        if isinstance(state.get("t"), (int, float)) and state["t"] < self._started_wall:
            return                               # latched from before this brain started: its state, not its words
        if kind in ("exploring", "explored") and state.get("said"):
            self.brain.reply(state["said"])
        elif kind == "done":
            self.brain.reply("Done.")
        elif kind == "failed" and state.get("reason") not in (None, "", "stopped"):
            self.brain.reply(state["reason"])

    def _publish_plans(self) -> None:
        """Validated plans go to the mission manager and the governor; a plan asked after a stop lifts it there (its
        ``asked_at``: a stop latched after the person asked holds, wherever it was pressed)."""
        from cognitus_motion.commands import plan_to_json
        while self.brain.plans:
            plan = self.brain.plans.popleft()
            if not self._active and plan.command.kind != "stop":
                self.get_logger().info(f"motion plan dropped: not activated ({plan.command.kind})")
                continue
            if plan.command.kind == "stop":
                self._stop_motion()
            self.plan_pub.publish(String(data=plan_to_json(plan)))
            self.get_logger().info(f"motion plan: {plan.command.kind} {plan.command.target}".strip())

    def _on_person(self, msg: Bool) -> None:
        now = self._now()
        if msg.data and self._person_since is None:
            self._person_since = now
        elif not msg.data:
            self._person_since = None
        until = math.inf if msg.data else now
        self.brain.person_speaking(until)
        self.onboarding.person_speaking(until)

    def _on_speaking(self, msg: Bool) -> None:
        if self._speaking and not msg.data:
            self.brain.spoke_until(self._now())
            self.onboarding.spoke_until(self._now())
            self.conversation.keep(self._now(), self._spoke_from)   # the person may answer: it stays open
        elif msg.data and not self._speaking:
            self._spoke_from = self._now()
        self._speaking = msg.data
        self._speaking_since = time.monotonic()

    def _tick(self) -> None:
        self._publish_plans()
        awake = self.conversation.is_open(self._now())
        if awake != self._awake:
            self._awake, self._ended = awake, not awake
            if not awake and self.agent is not None:
                self.agent.drop_pending()        # a yes counts only while the conversation that asked is open
            self.conversation_pub.publish(String(data=json.dumps({"awake": awake, "wake_phrase": WAKE_PHRASE})))
        if self._ended and self.agent is not None and not (self._turn_running or self._speaking
                                                           or self._held is not None):
            self._ended = False                  # by silence or a goodbye: the
            self.agent.reset()                   # next one, maybe with someone else, starts with nothing said
        while not self._results.empty():
            world, item = self._results.get()
            if item[0] == "turn":
                self._turn_running = False       # its thread ended, in this world or an earlier one
            carried = world == self._carried_world and isinstance(item[0], Request) and bool(item[0].text)
            if world != self._world and not carried:   # asked in a previous world: dropped with its bookkeeping
                if isinstance(item[0], Request):
                    self._spoken.pop(id(item[0]), None)
                    self._served.pop(id(item[0]), None)
                continue
            if item[0] in ("search", "names"):
                self._search_result(*item)
            elif item[0] == "turn_first":
                self._say_first(*item[1:])
            elif item[0] == "turn":
                self._finish_turn(*item[1:])
            elif item[0] == "first":
                self._publish_first(*item[1:])
            else:
                self._publish(*item)
        if self._input == "camera" and not self._asleep and time.monotonic() > self._search_until:
            now = time.monotonic()
            camera_on = now - self._camera_at <= self.camera_silent_s
            if self._frame_seen and now - self._frame_at > self.camera_silent_s:
                self.brain.camera_silent(self._now() - (now - self._frame_at), camera_on=camera_on)
            elif not self._frame_seen and now - self._input_at > self.camera_start_s:
                self.brain.camera_silent(self._now() - (now - self._input_at), started=False, camera_on=camera_on)
        if self._speaking and time.monotonic() - self._speaking_since > self.speaking_timeout_s:
            self._speaking = False      # TTS died mid-sentence; do not stay silent forever
        if speech_end_lost(self._person_since, self._now()):
            self.get_logger().warning(f"no end of speech after {PERSON_SPEAKING_MAX_S:g} s; taken as ended")
            self._person_since = None   # the speech recogniser died or a message was lost; do not stay silent
            self.brain.person_speaking(self._now())
            self.onboarding.person_speaking(self._now())
        if self._searching and time.monotonic() - self._search_started > self.search_timeout_s:
            self._searching = False
            if self._search_kind == "names":
                self.get_logger().warning("matching the watched names timed out; their own names are used")
                self.brain.names_matched({name: "" for name in self.brain.names_to_match()})
            else:
                self.get_logger().warning("object search timed out; answering from memory only")
                self.brain.search_done(SearchResult(list(self.brain.pending_search() or []), [], [], 0))
        if self._held is not None and not self.brain.person_is_speaking(self._now()) and not self._speaking:
            self._speak(self._held)
            self._held = None
        if self._sleep_after_reply and not (self._thinking or self._turn_running or self._speaking
                                            or self._held is not None):
            self.get_logger().info("going to sleep: a person asked")
            self._on_deactivate(Empty())
        if self._asleep or self._onboarding_tick():
            return
        if self._thinking or self._turn_running or self._speaking or self._searching or self._held is not None:
            return
        if not self._ready:
            self._answer_not_ready()
            return
        if self._v2 and self._turns and self.agent is not None:
            if not self._camera_ready_for_turn():
                return                           # the request it woke with waits for the camera's first frame
            self._start_turn()
            return
        phrases = self.brain.pending_search()
        if phrases:
            self._start_search(phrases)
            return
        unmatched = self.brain.names_to_match()          # watched-for names: matched to the detector's labels once
        if unmatched and self.find_client.service_is_ready():
            self._start_search(unmatched, "names")
            return
        request = self.brain.next_request(self._now())
        if request is not None:
            if request.kind in READING_KINDS:    # a search may follow: perception loads its name encoder meanwhile
                self.preload_pub.publish(Empty())
            self._thinking = True
            threading.Thread(target=self._think, args=(request, self._world), daemon=True).start()

    def _answer_not_ready(self) -> None:
        """The language model is not ready (starting, no key, the cloud not reached yet): a turn is answered at once
        in fixed words and dropped, never kept to be answered minutes later; sentences in fixed words (the wake reply,
        camera and motion notices) still go out."""
        if self._turns:
            self._turns.clear()
            self._turn_timing.clear()
            self._turn_heard.clear()
            error = self._llm_error or ""
            offline = OFFLINE if self._llm_mode == "cloud" else OFFLINE_LOCAL
            self.brain.reply(NO_KEY if error.startswith("no Google API key") else offline if error else NOT_READY)
        request = self.brain.next_reply()
        if request is not None:
            self._thinking = True
            self._think(request, self._world)     # fixed words: no model, the result is queued at once

    def _start_search(self, phrases, kind: str = "search") -> None:
        """Ask perception to search its recent views for ``phrases`` (``kind`` "search": for the question being
        answered; "names": only for the labels the watched-for names mean)."""
        if not self.find_client.service_is_ready():
            self.get_logger().warning("object search unavailable; answering from memory only")
            self.brain.search_done(SearchResult(list(phrases), [], [], 0))
            return
        self._searching, self._search_kind = True, kind
        self._search_started = time.monotonic()
        self._search_until = max(self._search_until, self._search_started + self.search_timeout_s)
        self.get_logger().info(f"searching recent views for {phrases}" if kind == "search" else
                               f"matching the watched names {phrases} to the detector's labels")
        future = self.find_client.call_async(FindObjects.Request(queries=list(phrases)))
        world = self._world
        future.add_done_callback(lambda f: self._results.put((world, (kind, list(phrases), f.result()))))

    def _search_result(self, kind, phrases, response) -> None:
        if not self._searching:
            return                               # arrived after the timeout; already answered without it
        self._searching, self._search_until = False, time.monotonic()      # perception takes frames again
        if kind == "names":
            labels = {m.query: m.labels[0] if m.labels else "" for m in response.matched}
            self.brain.names_matched({q: labels.get(q, "") for q in phrases})
            return
        self.brain.search_done(self._search_found(phrases, response))

    def _search_found(self, phrases, response) -> SearchResult:
        """Perception's answer to a search as the brain takes it."""
        now = self._now()

        def found(m) -> Found:
            obj = msg_to_object(m.observation)
            return Found(m.query, obj.label, obj.confidence, obj.bbox, obj.features, obj.bearing_deg,
                         now - m.age_s, [(label, int(t)) for label, t in zip(m.relation_labels, m.relation_tracks)],
                         obj.range_m, obj.low_m, obj.high_m, obj.track_id, obj.colour_names, obj.extent_m,
                         obj.extent_whole, obj.name)

        return SearchResult(phrases, [found(m) for m in response.found], [found(m) for m in response.similar],
                            response.frames_searched, response.elapsed_s,
                            {m.query: list(m.labels) for m in response.matched if m.labels})

    def _think(self, request: Request, world: int) -> None:
        try:
            first = (lambda sentence: self._results.put((world, ("first", request, sentence)))) \
                if request.kind in ("answer", "chat") and not request.text else None
            text, latency_s, model, completion = request.complete(self.llm, self.narrator, on_sentence=first)
            if completion is not None:           # (fixed wording asks no model)
                self._served[id(request)] = model
                self.get_logger().info(f"{request.kind}: {completion.prompt_tokens} prompt tokens in "
                                       f"{completion.prefill_s:.2f} s, {completion.output_tokens} written in "
                                       f"{completion.decode_s:.2f} s")
            self._results.put((world, (request, text, latency_s)))
        except Exception as exc:  # network or server error: drop this request, keep running
            self.get_logger().error(f"language model call failed: {exc}")
            self._results.put((world, (request, "", 0.0)))

    def _publish(self, request: Request, text: str, latency_s: float) -> None:
        self._thinking = False
        now = self._now()
        spoken = self._spoken.pop(id(request), "")
        model = self._served.pop(id(request), "")
        if not text:
            self.brain.abandon(request)
            return
        if request.kind in READING_KINDS or request.kind == "move":
            self.brain.finish(request, text, latency_s, now)   # a search or a motion plan may follow; said later
            return
        if self.onboarding.active:
            self.brain.abandon(request)          # asked before Activate; the introduction comes first
            return
        if request.kind in NARRATIVE and self._turns:
            self.brain.abandon(request)          # a comment of its own never goes before a person's waiting turn
            return
        utterance = self.brain.finish(request, text, latency_s, now, spoken)
        if utterance is None:
            return
        message = Utterance(stamp=sec_to_stamp(now), kind=utterance.kind, text=utterance.text,
                            question=utterance.question, refs=utterance.refs, latency_s=float(latency_s),
                            model=model)
        if self.brain.person_is_speaking(now):
            self._held = message                 # never talk over a person; say it when they stop
            return
        self._speak(message)

    def _publish_first(self, request: Request, sentence: str) -> None:
        """The first sentence of an answer or chat reply still being written: said at once, unless a person is
        speaking (the whole reply then waits for them, as always)."""
        now = self._now()
        if self.onboarding.active or self.brain.person_is_speaking(now):
            return
        first = self.brain.first_sentence(request, sentence)
        if first is None:
            return
        self._spoken[id(request)] = first.text
        self._speak(Utterance(stamp=sec_to_stamp(now), kind=first.kind, text=first.text, question=first.question,
                              refs=first.refs, latency_s=0.0, model=self._served.get(id(request), "")))

    def _speak(self, message: Utterance) -> None:
        self._speaking = True              # until TTS reports otherwise
        self._speaking_since = time.monotonic()
        if self._latency is not None and message.kind == "answer" and message.question == self._latency.said:
            self._latency.handed_over(message.text, time.time())
        self.utterance_pub.publish(message)

    def _on_heard_timing(self, msg: String) -> None:
        """Speech recognition's timing of a sentence it heard.  ROS does not order two topics, so it may come after
        the sentence: it then joins the turn waiting for it, or the one already being answered."""
        try:
            timing = json.loads(msg.data)
            text = timing["text"]
        except (ValueError, KeyError, TypeError):
            return
        for rest, heard in self._turn_heard.items():
            if heard == text and rest not in self._turn_timing:
                self._turn_timing[rest] = timing
                return
        if self._latency is not None and not self._latency.heard and self._latency_heard == text:
            self._latency.heard = timing
            return
        self._heard_timing = {text: timing}

    def _on_speech_audio(self, msg: SpeechAudio) -> None:
        """A sentence starts to sound: a reply's is remembered as said (only what sounds is: a cut or a held reply
        drops the rest); the turn's first one closes its latency by stage, in the trace and the log."""
        if self._v2 and msg.kind == "answer":
            self._turn_sounded.append(msg.text)
            self.brain.remember_said(msg.text, self._now())
        latency = self._latency
        # a long sentence sounds in parts (its first part opens it)
        if latency is None or latency.handed is None or not msg.text or not latency.handed_text.startswith(msg.text):
            return
        self._latency = None
        record = latency.record(time.time())
        if self._tracer is not None:
            self._tracer.write(record)
        self.get_logger().info(Latency.line(record))

    # ------------------------------------------------------------ Brain v2
    def _heard_v2(self, text: str, now: float, woken: bool = False) -> None:
        """A sentence the microphone heard: a turn of the conversation once the robot is addressed.  "Stop" stops
        all motion at once, before the language model, which then answers too (it knows "don't stop talking").  The
        conversation's window is counted to when the person stopped speaking (speech recognition's timing, when it
        came first), not to when the slower decoding delivered the sentence."""
        timing = self._heard_timing.get(text)
        said_at = now - max(0.0, time.time() - float(timing["utterance_end"])) if timing else None
        woke, rest = self.conversation.address(text, now, said_at)
        if rest is None:
            self.get_logger().info(f'heard, not addressed: "{text}"')
            return
        if rest and is_stop(rest):
            self._stop_motion()
        if not rest:
            if woke:
                self._said_last = WOKEN if woken else pick(WAKE_REPLIES, self._said_last)
                self.brain.reply(self._said_last)
            return
        self._turns.append(rest)
        self._turn_heard[rest] = text
        if text in self._heard_timing:
            self._turn_timing[rest] = self._heard_timing.pop(text)
        self.get_logger().info(f'turn: "{rest}"')

    def _start_turn(self) -> None:
        said = self._turns.popleft()
        self._cut_turn = False
        self._turn_reply, self._turn_sounded = None, []
        heard = self._turn_timing.pop(said, None)
        self._latency_heard = self._turn_heard.pop(said, "")
        understood = self.brain.note(said, self._now())
        if not understood:
            return
        self._latency = Latency(understood, heard, time.time())
        self.asked_pub.publish(String(data=understood))
        context = self._model_context()
        self._robot.said_last = understood
        self._robot.asked_at_stop = self.brain.stops       # a stop while the model decides voids the turn's motion
        # when the person asked (the end of their sentence, as speech recognition timed it): the turn's plans carry
        # it, and a stop latched after it holds over them wherever it was pressed
        now = self._now()
        self._robot.asked_at = now - max(0.0, time.time() - float(heard["utterance_end"])) \
            if heard and heard.get("utterance_end") else now
        self._robot.world = self._world                    # its tools act in this world only
        self._thinking = self._turn_running = True
        threading.Thread(target=self._converse, args=(understood, context, self._world), daemon=True).start()

    def _converse(self, said: str, context: str, world: int) -> None:
        reply = self.agent.respond(said, context,
                                   on_sentence=lambda s: self._results.put((world, ("turn_first", said, s))))
        self.get_logger().info(f'turn "{said}": {reply.kind} in {reply.latency_s:.2f} s: "{reply.text}"')
        self._results.put((world, ("turn", said, reply)))

    def _model_context(self) -> str:
        """The robot's state and what it measures now, for the language model's every turn."""
        # the time only from a clock the robot trusts (one not yet synchronised says nothing)
        lines = [f"It is {spoken_time(datetime.now())}."] if self.clock_ok() else []
        if self.brain.motion_ready and self._input != "camera":
            lines.append("My wheels are on, but I am not looking through my own camera: I cannot move now.")
        elif self.brain.motion_ready and self._navigation != "ready":
            lines.append("My wheels are on, but my navigation is still starting: I cannot move yet.")
        else:
            lines.append("My wheels are on: I can move." if self.brain.motion_ready else
                         "My wheels are off: I cannot move right now.")
        if self._mission is not None:            # what the robot is doing now, as the mission manager reports it
            doing = self._mission.get("command") or "moving"
            target = str(self._mission.get("target") or "").split("#")[0]     # the plain name, no track number
            lines.append("I am exploring this place on my own." if doing == "explore" else
                         f"I am carrying out: {doing.replace('_', ' ')}" + (f" ({target})." if target else "."))
        if self._input == "dataset":
            lines.append("I am watching a recorded scene, not through my own camera.")
        if self._located:
            lines.append(f"I am in {self._place_name}." if self._place_name else
                         "I am in a place I know." if self._place_state == Place.KNOWN else "I am mapping this place.")
        return "\n".join(lines) + "\n" + self.brain.context()

    def _say_first(self, said: str, sentence: str) -> None:
        """The first sentence of a reply still being written: said at once, unless a person is speaking (the whole
        reply then waits for them) or the introduction is on."""
        now = self._now()
        if self._turn_first or self.onboarding.active or self.brain.person_is_speaking(now):
            return
        self._turn_first = sentence
        self._speak(Utterance(stamp=sec_to_stamp(now), kind="answer", text=sentence, question=said,
                              model=getattr(self.llm, "model", "")))

    def _finish_turn(self, said: str, reply: Reply) -> None:
        self._thinking = False
        if reply.kind == "offline" and self._ready:     # the model stopped answering: connect again in the
            self.get_logger().warning("the language model stopped answering: connecting again")   # background
            self._start_llm(self._llm_mode)
            self._llm_error = LOST
        if reply.kind in ("offline", "failed") and is_stop(said):
            reply.text = "Stopping."                 # the stop already went out as a reflex: say that, not the fault
        now = self._now()
        spoken, self._turn_first = self._turn_first, ""
        if spoken and reply.text.startswith(spoken):
            rest = reply.text[len(spoken):].strip()
        else:
            rest = "" if reply.text == spoken else reply.text
        kept = reply.kind not in ("offline", "failed")          # the agent wrote it into the conversation
        self._turn_reply = None if self._cut_turn or not kept else reply   # a later cut-in truncates it (once)
        if self._cut_turn and kept and self.agent is not None:
            self.agent.cut_short(" ".join(self._turn_sounded))   # cut while it was written: only what sounded
        elif self.onboarding.active and kept and self.agent is not None:
            self.agent.cut_short("")             # not said while onboarding asks: nothing of it (nor its question)
        if not rest or self.onboarding.active or self._cut_turn:
            return
        message = Utterance(stamp=sec_to_stamp(now), kind="answer", text=rest, question=said, refs=reply.refs,
                            latency_s=float(reply.latency_s), model=reply.model)
        if self.brain.person_is_speaking(now):
            self._held = message
            return
        # nothing said early: the first sentence goes alone, so speech synthesis makes it first and the rest while it
        # sounds (the speech node synthesises one utterance ahead of the one playing)
        head = "" if spoken else (first_sentence(rest + " ") or "")
        if head and head != rest:
            self._speak(Utterance(stamp=message.stamp, kind="answer", text=head, question=said, refs=reply.refs,
                                  latency_s=message.latency_s, model=reply.model))
            message.text = rest[len(head):].strip()
        self._speak(message)

    def _new_conversation(self) -> None:
        """A new world, sleep or forgetting: no sentence waits, the agent remembers no turn."""
        self._turns.clear()
        self._turn_timing.clear()
        self._turn_heard.clear()
        self._turn_first = ""
        self._latency = None
        if self.agent is not None:
            self.agent.reset()

    def _dispatch(self, fn: Callable[[], object]) -> object:
        """``fn()`` on the executor thread, where the brain lives (at once when already there); a tool's worker
        thread waits for it.  A call the executor has not started within ``DISPATCH_TIMEOUT_S`` is abandoned and never
        runs (a motion reported as failed must not move the robot later); one already started is waited for."""
        if threading.get_ident() == self._executor_thread:
            return fn()
        done, box = threading.Event(), {}
        self._calls.put((fn, box, done))
        self._calls_ready.trigger()
        if not done.wait(DISPATCH_TIMEOUT_S):
            with self._calls_lock:
                abandoned = not box.get("started")
                box["abandoned"] = abandoned
            if abandoned:
                raise TimeoutError(f"the brain did not answer within {DISPATCH_TIMEOUT_S:.0f} s")
            done.wait()
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def _run_calls(self) -> None:
        while not self._calls.empty():
            fn, box, done = self._calls.get()
            with self._calls_lock:
                if box.get("abandoned"):
                    continue
                box["started"] = True
            try:
                box["value"] = fn()
            except Exception as exc:  # handed to the caller's thread
                box["error"] = exc
            done.set()

    def _search_now(self, phrases) -> SearchResult:
        """Perception's search of its recent views, from a tool's worker thread (the answer completes on the
        executor); nothing found when it is unavailable or slower than ``search_timeout_s``."""
        if not self.find_client.service_is_ready():
            return SearchResult(list(phrases), [], [], 0)
        done, box = threading.Event(), {}
        self._search_until = max(self._search_until, time.monotonic() + self.search_timeout_s)   # holds the frames
        # no name-encoder preload here: perception loads it only for a name it must embed,
        # and a load started now would hold the search and stop perception's frames for nothing
        future = self.find_client.call_async(FindObjects.Request(queries=list(phrases)))
        future.add_done_callback(lambda f: (box.update(response=f.result()), done.set()))
        answered = done.wait(self.search_timeout_s)
        self._search_until = time.monotonic()                     # perception takes frames again
        if not answered or box.get("response") is None:
            self.get_logger().warning("object search timed out; answering from memory only")
            return SearchResult(list(phrases), [], [], 0)
        return self._dispatch(lambda: self._search_found(list(phrases), box["response"]))

    def _end_conversation(self) -> str:
        self.conversation.end()
        self._said_last = pick(GOODBYE_REPLIES, self._said_last)
        return self._said_last

    def _place_info(self) -> Dict[str, object]:
        return {"name": self._place_name, "known": self._located,
                "visited_before": self._place_state == Place.KNOWN}


class NodeRobot(skills.Robot):
    """What the tools need from the robot, through the brain's node (:class:`skills.Robot`)."""

    def __init__(self, node: BrainNode):
        self.node = node
        self.said_last = ""
        self.world = 0               # the world the turn under way was asked in

    def dispatch(self, fn):
        """``fn(brain)`` on the executor thread, in the turn's own world only: after a Sleep, forget or new scene a
        turn still running neither reads the new brain nor plans motion in it (its tool fails, its reply is
        dropped)."""
        world = self.world

        def run():
            if self.node._world != world:
                raise RuntimeError("the turn was asked before a Sleep, forget or new scene")
            return fn(self.node.brain)
        return self.node._dispatch(run)

    def search(self, phrases):
        return self.node._search_now(phrases)

    def ask(self, request):
        """The reply of the language model the conversation uses to ``request`` (its fixed words without one)."""
        text, _, _, _ = request.complete(self.node.llm, self.node.narrator)
        return text

    def motion_ready(self) -> bool:
        """Motion only on what the robot's own camera measures (a recorded scene's objects are not in this room)."""
        return self.node.brain.motion_ready and self.node._navigation == "ready" and self.node._input == "camera"

    def active(self) -> bool:
        return self.node._active

    def stop(self) -> None:
        self.node._dispatch(self.node._stop_motion)

    def end_conversation(self) -> str:
        return self.node._dispatch(self.node._end_conversation)

    def place(self) -> Dict[str, object]:
        return self.node._dispatch(self.node._place_info)

    def sleep(self) -> None:
        self.node._dispatch(lambda: setattr(self.node, "_sleep_after_reply", True))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = BrainNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:                                    # raised by a callback the stop overtook (it published
        if rclpy.ok():                                   # after the context was shut down): the stop's, no fault
            raise
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)    # the stop is under way: a repeated signal (a launch
        signal.signal(signal.SIGTERM, signal.SIG_IGN)   # passes on one its group already had) must not cut it
        node.brain.close()                      # the spans still open are written
        node.store.close()
        node._save_objects()
        node.object_store.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
