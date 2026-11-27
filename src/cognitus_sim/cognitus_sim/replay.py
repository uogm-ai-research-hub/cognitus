"""Run the whole COGNITUS chain on a recorded sequence without ROS.

This is a discrete-event replay of what the ROS graph does live:

* the camera publishes sequence frame ``k`` at ``timestamp_k / playback_rate``;
* perception takes as long as it really takes on this machine, and frames
  that arrive meanwhile are dropped, exactly as the node drops them;
* each frame is finished as perception finishes it (``SpatialPipeline.finish``: outlines, and the colour names
  of its confirmed objects, and of every detection of a keyframe, from the colour-name table when it is given);
* the brain sees every scene graph in time order and, when it is neither
  thinking nor speaking, asks the local LLM; the model's real latency and the
  synthesised speech's real duration advance the clock;
* a simulated person asks the scenario's questions with a second voice,
  waiting (like a polite person) until the robot has been quiet for a moment;
* a question is first looked at by the model as the answering engine asks (``--answer-engine``: answer-v2 reads
  what it takes for granted, answer-v1 names its objects); when the brain needs to search for an object, the
  open-vocabulary search runs on the recent keyframes and its real duration advances the clock.

Every number in the session is therefore a measured one; only the
concurrency is serialised.  The ROS launch (``sim.launch.py``) runs the same
components as concurrent nodes and records the same session format.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from cognitus_cognition.answering import LATEST_ANSWER, answer_engine
from cognitus_cognition.brain import READING_KINDS, Brain
from cognitus_cognition.episodic import EpisodeStore, EpisodicMemory
from cognitus_cognition.llm_client import OllamaClient
from cognitus_spatial import (INDOOR_VOCABULARY, Detector, KeyframeBuffer, ObjectFinder, ObjectTracker, SceneMemory,
                              TrackingConfig, depth_to_metres, search_record)
from cognitus_spatial.colour_names import ColourNames
from cognitus_spatial.ego_motion import ImageShift
from cognitus_spatial.naming import NameMatcher, TextEncoder, reference_categories
from cognitus_spatial.engines import LATEST, RelationEngine, engine
from cognitus_spatial.profiles import tracking
from cognitus_spatial.tracking import LATEST_NAMING
from cognitus_voice.speech import Speaker

from .library import load_scenario
from .session import SessionWriter


def _graph_record(t: float, frame_idx: int, frame) -> dict:
    record = frame.to_dict()
    record.pop("stamp", None)
    record.update(t=round(t, 3), frame=frame_idx)
    return record


def replay(scenario: dict, root: Path, out_dir: Path, llm: OllamaClient, narrator: OllamaClient, robot: Speaker,
           human: Speaker, detector: Detector, finder: ObjectFinder, relation_engine: RelationEngine,
           sensor_profile: str, tracking_config: TrackingConfig, max_seconds: Optional[float] = None,
           quiet_s: float = 0.6, colour_names: Optional[ColourNames] = None,
           answers: str = LATEST_ANSWER) -> Path:
    seq_dir = root / scenario["sequence"]
    seq = json.loads((seq_dir / "meta.json").read_text())
    rate = float(scenario["playback_rate"])
    stamps = [s / rate for s in seq["timestamps_s"]]
    end = stamps[-1] if max_seconds is None else min(stamps[-1], max_seconds)

    session = SessionWriter(out_dir, {
        "scene": scenario["scene"], "title": scenario.get("title", scenario["scene"]), "sequence": str(seq_dir),
        "playback_rate": rate, "source": "offline replay", "llm": llm.model, "narration_llm": narrator.model,
        "detector": detector.engine_path or detector.model_path,
        "relation_engine": relation_engine.name, "naming_engine": tracking_config.naming_engine,
        "answer_engine": answer_engine(answers).name,
        "voice": Path(robot.voice_path).stem, "voice_effect": robot.effect,
        "camera_matrix": seq["camera_matrix"], "sensor": seq["sensor"],
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    pipeline = relation_engine.pipeline(sensor_profile, detector)
    pipeline.set_intrinsics(np.array(seq["camera_matrix"]).ravel())
    pipeline.colour_names = colour_names
    finder.pipeline = pipeline                 # searches measure with the same chain
    tracker = ObjectTracker(tracking_config)
    ego = ImageShift()                         # the hand-held camera's image motion between processed frames
    keyframes = KeyframeBuffer()
    episodic = EpisodicMemory(EpisodeStore(str(out_dir / "episodes.sqlite")), site=f"scene:{scenario['scene']}")
    brain = Brain(SceneMemory(), episodic, vocabulary=INDOOR_VOCABULARY, labels=tuple(detector.labels),
                  answer_engine=answers)

    for k, t in enumerate(stamps):
        if t <= end:
            session.write("frames", {"t": round(t, 3), "frame": k})

    questions = []
    for n, q in enumerate(sorted(scenario["questions"], key=lambda q: q["t"])):
        audio = human.synthesize(q["text"])
        wav = f"audio/question_{n:02d}.wav"
        audio.write_wav(out_dir / wav)
        questions.append({"scheduled": float(q["t"]), "duration": round(audio.duration_s, 3),
                          "text": q["text"], "wav": wav})

    clock = Clock()
    perception_free_at = 0.0
    n_utt = 0
    for k, t in enumerate(stamps):
        if t > end:
            break
        if t < perception_free_at:
            continue                                    # dropped while perception was busy
        bgr = cv2.imread(str(seq_dir / "rgb" / f"{k:06d}.jpg"))
        raw = cv2.imread(str(seq_dir / "depth" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED)
        depth = depth_to_metres(raw)
        started = time.perf_counter()
        frame = pipeline.process(bgr, depth, stamp=t)
        tracker.update(frame, ego.update(bgr))
        keyframe = keyframes.wants(t)
        pipeline.finish(frame, bgr, depth, keyframe=keyframe)
        now = t + (time.perf_counter() - started)
        perception_free_at = now
        frame.stamp = now
        session.write("graphs", _graph_record(now, k, frame))
        brain.observe(frame)
        if keyframe:
            keyframes.offer(now, frame, raw if pipeline.physical is None else None)

        # the simulated person: hands over a finished question, then asks the next one when it is
        # time, the robot is not speaking, and the previous question has been answered
        if clock.pending_question and now >= clock.person_until:
            brain.ask(clock.pending_question["text"], clock.person_until)
            clock.pending_question = None
        if questions and clock.pending_question is None and not brain.answering \
                and now >= questions[0]["scheduled"] and now >= clock.speaking_until + quiet_s:
            q = questions.pop(0)
            q["t"] = round(now, 3)
            session.write("questions", q)
            clock.person_until = now + q["duration"]
            brain.person_speaking(clock.person_until)
            clock.pending_question = q

        if now < clock.robot_busy_until:
            continue
        request = brain.next_request(now)
        decided_at = now
        # the engine's first look at a question, and the search it asks for (also without one: answer-v1 searches
        # at once for a known object out of view)
        while (request is not None and request.kind in READING_KINDS) or (request is None and brain.pending_search()):
            if request is not None:
                text, latency_s, _, _ = request.complete(llm, narrator)
                now += latency_s
                brain.finish(request, text, latency_s, now)
            phrases = brain.pending_search()
            if phrases:
                searched = time.perf_counter()
                result = finder.search(phrases, keyframes.frames)
                result.elapsed_s = time.perf_counter() - searched
                session.write("searches", search_record(now, result))
                now += result.elapsed_s
                brain.search_done(result)
            request = brain.next_request(now)
        if request is None:
            if now > decided_at:                              # its first look or searching took time
                clock.robot_busy_until = now
            continue
        text, latency_s, model, completion = request.complete(llm, narrator)   # as the robot: fixed words ask none
        t_request = now
        utterance = brain.finish(request, text, latency_s, now + latency_s)
        now += latency_s
        if utterance is None:
            print(f"{now:6.1f}s ({request.kind} dropped: its objects left the view while it was phrased)",
                  flush=True)
            clock.robot_busy_until = now
            continue
        synth_started = time.perf_counter()
        audio = robot.synthesize(utterance.text)
        start = now + (time.perf_counter() - synth_started)
        wav = f"audio/speech_{n_utt:02d}.wav"
        audio.write_wav(out_dir / wav)
        n_utt += 1
        session.write("speech", {
            "t": round(start, 3), "duration": round(audio.duration_s, 3), "kind": utterance.kind,
            "text": utterance.text, "refs": utterance.refs, "question": utterance.question,
            "latency_s": round(latency_s, 3), "t_request": round(t_request, 3),
            "model": model, "prompt_tokens": completion.prompt_tokens if completion else 0,
            "output_tokens": completion.output_tokens if completion else 0, "wav": wav,
        })
        clock.robot_busy_until = clock.speaking_until = start + audio.duration_s
        brain.spoke_until(clock.robot_busy_until)
        print(f"{start:6.1f}s [{utterance.kind}] {utterance.question + ' -> ' if utterance.question else ''}"
              f"{utterance.text}", flush=True)

    session.update_meta(duration_s=round(max(end, clock.robot_busy_until), 3))
    session.close()
    return out_dir


class Clock:
    """Who holds the floor in the replayed conversation."""

    def __init__(self):
        self.robot_busy_until = 0.0     # thinking or speaking
        self.speaking_until = 0.0       # robot audio playing
        self.person_until = 0.0         # a question is being spoken
        self.pending_question: Optional[dict] = None


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay a recorded RGB-D sequence through COGNITUS offline.")
    ap.add_argument("scenario", type=Path)
    ap.add_argument("--root", type=Path, default=Path("."), help="repository root (sequence paths are relative)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--llm-url", default="http://localhost:11434")
    ap.add_argument("--llm-model", default="qwen3:1.7b")
    ap.add_argument("--narration-model", default=None, help="defaults to --llm-model")
    ap.add_argument("--llm-threads", type=int, default=0)
    ap.add_argument("--detector", default="models/yolo/yoloe-26s-seg-pf.pt",
                    help="continuous perception (prompt-free YOLOE; its <stem>_fp16.engine is used when it exists)")
    ap.add_argument("--text-encoder", default="models/yolo/mobileclip_blt.ts",
                    help="YOLOE's MobileCLIP text encoder: matches asked names to the detector's labels")
    ap.add_argument("--name-index", default="models/yolo/name_index", help="its cached embeddings")
    ap.add_argument("--colour-names", type=Path, default=Path("models/colour_names/w2c.txt"),
                    help="the colour-name table (missing: object colours are not read)")
    ap.add_argument("--confidence", type=float, default=0.25)
    ap.add_argument("--robot-voice", default="models/piper/en_US-ryan-medium.onnx")
    ap.add_argument("--voice-effect", default="subtle")
    ap.add_argument("--human-voice", default="models/piper/en_US-amy-medium.onnx")
    ap.add_argument("--profile", default="nyu_kinect", help="sensor profile (calibrated thresholds + depth range)")
    ap.add_argument("--engine", default=LATEST,
                    help="relation engine: srm-v4 (physical, default), srm-v3 (frozen baseline), srm-v2 (depth-aware "
                         "boxes) or srm-v1 (2D)")
    ap.add_argument("--naming-engine", default=LATEST_NAMING,
                    help="naming engine: naming-v2 (hierarchical naming, default) or naming-v1 (label vote)")
    ap.add_argument("--answer-engine", default=LATEST_ANSWER,
                    help="answering engine: answer-v2 (measurement-grounded abstention, default) or answer-v1 (look-up "
                         "baseline)")
    ap.add_argument("--max-seconds", type=float, default=None)
    args = ap.parse_args()

    scenario = load_scenario(args.scenario)
    out = args.out or args.root / "sessions" / f"{scenario['scene']}-{time.strftime('%Y%m%d-%H%M%S')}"
    llm = OllamaClient(args.llm_url, args.llm_model, num_thread=args.llm_threads)
    narrator = OllamaClient(args.llm_url, args.narration_model or args.llm_model, num_thread=args.llm_threads)
    llm.warm_up()
    narrator.warm_up()
    relation_engine = engine(args.engine)
    detector = Detector(args.detector, vocabulary=list(INDOOR_VOCABULARY), confidence=args.confidence)
    detector(np.zeros((480, 640, 3), np.uint8))   # load before the clock starts
    encoder = TextEncoder(args.text_encoder)
    matcher = NameMatcher(encoder.encode, reference_categories(), cache_dir=args.name_index, cache_key=encoder.key)
    matcher.prepare()
    matcher.set_labels(detector.labels)
    encoder.release()
    finder = ObjectFinder(matcher.match_all, relation_engine.pipeline(args.profile), encoder.release)
    replay(scenario, args.root, out, llm, narrator, Speaker(args.robot_voice, args.voice_effect),
           Speaker(args.human_voice, "none"), detector, finder, relation_engine, args.profile,
           tracking(args.profile, naming_engine=args.naming_engine), args.max_seconds,
           colour_names=ColourNames.read(args.colour_names) if args.colour_names.exists() else None,
           answers=args.answer_engine)
    print(f"session written to {out}")


if __name__ == "__main__":
    main()
