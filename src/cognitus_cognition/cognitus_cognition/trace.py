"""Per-turn traces of the conversation (Brain v2): what was heard, what the model asked for, what the gate decided,
what each tool returned and how long every step took, and what was said.  One JSON line per turn, one file per day
under ``directory``; files older than ``keep_days`` are deleted when a tracer starts and when a new day's file
begins (a brain runs for days).  Times carry the robot's time zone.  Read them to see why the robot
said something, and how its time was spent.  When the turn's first sentence starts to sound, a second line gives the
time from the end of the person's speech to that sound, by stage (:class:`Latency`)."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional


class TurnTrace:
    def __init__(self, heard: str, clock: Callable[[], float] = time.perf_counter, since: int = 0):
        self.since = since                        # the tracer's forgetting it began after (:meth:`Tracer.forgets`)
        self._clock = clock
        self._start = clock()
        self.record = {"t": datetime.now().astimezone().isoformat(timespec="milliseconds"), "heard": heard,
                       "steps": []}

    def elapsed(self) -> float:
        return self._clock() - self._start

    def step(self, kind: str, **data: Any) -> None:
        self.record["steps"].append({"kind": kind, "at_s": round(self.elapsed(), 3), **data})

    def finish(self, **data: Any) -> dict:
        self.record.update(data, total_s=round(self.elapsed(), 3))
        return self.record


class Latency:
    """One turn's time from the end of the person's speech to the robot's first sound, by stage, on the wall clock the
    nodes of one machine share: ``pause`` the quiet the voice-activity detector waits for before it ends an utterance,
    ``recognition`` speech to text, ``queue`` the text waiting for the brain, ``first_sentence`` the model and its
    tools until the first sentence is handed to speech, ``speech`` synthesis until it sounds.  ``heard``: speech
    recognition's timing of the sentence (``/cognitus/heard/timing``); without it (a typed question) the record starts
    at the brain."""

    def __init__(self, said: str, heard: Optional[Dict[str, Any]], started: float):
        self.said, self.heard, self.started = said, heard or {}, started
        self.handed_text, self.handed = "", None          # the first sentence handed to speech, and when

    def handed_over(self, text: str, at: float) -> None:
        if self.handed is None:
            self.handed_text, self.handed = text, at

    def record(self, sounded: float) -> dict:
        h, stages = self.heard, {}
        if {"utterance_end", "text_at", "pause_s"} <= set(h):
            stages = {"pause_s": h["pause_s"], "recognition_s": h["text_at"] - h["utterance_end"],
                      "queue_s": self.started - h["text_at"]}
        stages.update(first_sentence_s=self.handed - self.started, speech_s=sounded - self.handed)
        stages = {k: round(float(v), 3) for k, v in stages.items()}
        return {"t": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                "latency": {"said": self.said, **stages, "total_s": round(sum(stages.values()), 3)}}

    @staticmethod
    def line(record: dict) -> str:
        """The record as one log line: each stage and the total."""
        r = record["latency"]
        parts = [f"{k[:-2].replace('_', ' ')} {v:.2f} s" for k, v in r.items() if k.endswith("_s") and k != "total_s"]
        return f'latency "{r["said"]}": ' + " + ".join(parts) + f' = {r["total_s"]:.2f} s'


class Tracer:
    def __init__(self, directory: Optional[str], keep_days: int = 14):
        self.directory = Path(directory) if directory else None
        self.keep_days = keep_days
        self.forgets = 0                          # "forget everything" so far: a turn begun before one is not written
        self._failed = False
        self._day = ""                            # the day of the file written last
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            self._prune()

    def _prune(self) -> None:
        cutoff = time.time() - self.keep_days * 86400
        for old in self.directory.glob("*.jsonl"):
            if old.stat().st_mtime < cutoff:
                old.unlink(missing_ok=True)

    def forget(self) -> None:
        """"Forget everything": every trace (what was heard and said, a turn at a time) is deleted, and a turn
        still running from before it is never written."""
        self.forgets += 1
        if self.directory is not None:
            for path in self.directory.glob("*.jsonl"):
                path.unlink(missing_ok=True)

    def write(self, record: dict, since: Optional[int] = None) -> None:
        """One record appended (``since``: the forgetting its turn began after; one forgotten since is not written); a
        trace that cannot be written (a full disk) never stops the conversation: said once on stderr."""
        if self.directory is None or (since is not None and since != self.forgets):
            return
        day = f"{datetime.now():%Y-%m-%d}"
        if day != self._day:                      # a new day's file: the old ones past keep_days go
            self._day = day
            self._prune()
        path = self.directory / f"{day}.jsonl"
        try:
            with open(path, "a") as f:
                f.write(json.dumps(record, default=str) + "\n")
        except OSError as exc:
            if not self._failed:
                print(f"traces cannot be written to {path}: {exc}", file=sys.stderr)
            self._failed = True
            return
        self._failed = False
