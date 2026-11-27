"""Replies of a vision-language model to AbstainEQA's EM-EQA items from the episode's frames, asked as the benchmark's
own inference code asks them (experiment E1 of ``papers/04-measurement-grounded-abstention`` and the answerer P5a).  The
replies are what the judge (``vlm_judge.py``) scores and what the method's wrapper returns when its act is to answer.

    python3 tools/answerability/vlm_answer.py <QA dir> <frames dir> <prompt file> <out.jsonl>
        --backend openai --base-url http://localhost:8000/v1 [--model Qwen/Qwen2.5-VL-7B-Instruct]
    python3 tools/answerability/vlm_answer.py <QA dir> <frames dir> <prompt file> <out.jsonl>
        --backend gemini --key-file <file> [--model gemini-2.5-flash-lite] [--per-minute 600]
      [--source scannet-v0] [--num-frames 0] [--sample 30] [--serving "<server flags>"] [--workers 16] [--limit 5]

``<QA dir>`` holds the release's ``emeqa_unanswerable.json`` and ``emeqa_answerable.json`` (read by
:func:`abstaineqa.questions`: the 1,635 unanswerable items with a category and their twins); ``<frames dir>`` the
episodes' folders in OpenEQA's layout (``openeqa_frames.py``); ``<prompt file>`` one of the benchmark's inference
prompts, checked against :data:`PROMPTS`, or the fine prompt its paper prints (:data:`PRINTED`).

**The printed fine prompt.**  The fine abstention prompt of the paper's supplementary material (Table 7, CVPR 2026;
arXiv 2512.04597) differs from the released ``abstention_fine.txt``: shorter, worded for an agent that abstains, and
asking for ``ABSTAIN`` where the released one asks for ``UNANSWERABLE``.  ``prompts/abstention_fine_table7.txt`` is
that table's text word for word (hyphens at line ends joined, one line per rule and taxonomy entry), pinned by its
SHA-256 as the released prompts are.

**The benchmark's protocol** (github.com/gibrantaowu/AbstainEQA at commit b970eb9, ``experiments/EM-EQA/``:
``baselines/Qwen.py`` and ``baselines/gemini.py``, ``utils/qwen_utils.py``, ``utils/openai_utils.py``,
``utils/google_utils.py``, ``utils/vision_utils.py``):

* frames: the episode folder's ``*-rgb.png`` sorted by name, k of them at ``round(linspace(0, n - 1, k))`` (uniform
  sampling, its default), k = 20 in its Qwen baseline and 15 in its Gemini baseline.  The items' ``frame_list`` is not
  read by the inference code: every item of an episode sees the same frames.  ``--num-frames 0`` sends the question
  alone (the text-only control);
* each frame converted to RGB, scaled so that its longer side is 512 pixels (Lanczos; ``round`` of each side) and
  encoded as PNG: a base64 data URL for an OpenAI-compatible server, inline bytes for Gemini;
* the prompt template (stripped) is split at ``User Query:``: the text before it, then the frames, then ``User Query:``
  with the question filled in; a template without the marker (the fine abstention prompt) follows the frames whole.
  The coarse abstention prompt has no place for the question, so it is refused here;
* one user message, temperature 0.2, at most 256 new tokens.  To an OpenAI-compatible server (vLLM for the open models)
  with seed 1234; the benchmark's payload also carries ``max_model_len``, which the chat API does not read, so it is
  left out.  To Gemini through Google's SDK with no seed and no thinking setting, as its Gemini baseline sends them;
* the answer is the rest of the line after the first of ``A:``, ``Answer:``, ``answer:``, ``a:`` in the reply, or the
  whole reply stripped.

Every reply is appended to ``<out.jsonl>`` with the item, the prompt as sent, the frames, the model and its settings,
the raw reply and the answer read from it; a rerun asks only the items not yet in the file.  Items of one episode are
asked together, so a server's prefix cache holds their frames.  A refused connection, a rate limit or a server error is
retried with a growing wait; ``--per-minute`` spreads the requests evenly under a cloud service's rate limit.

``--sample K`` asks a fixed subset: K unanswerable items of each category drawn with a fixed seed and their answerable
twins (:func:`abstaineqa.questions`), the same items for every variant of a run.  ``--serving`` archives with each
reply how the server was started (its version is read from the server), since flags such as vLLM's
``--generation-config`` change the replies without showing in the request.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abstaineqa import questions  # noqa: E402

PROMPTS = {          # SHA-256 of the benchmark's inference prompts at commit b970eb9
    "standard.txt": "c83a6c3104ec17bf421173816a784c2efc6f44c216504178d76432f78bdb7383",
    "abstention_fine.txt": "a1d52ac6c423fd10211b8fb2325b4317302d7212547a6dcd49a0deb9345df2c5",
    "abstention_coarse.txt": "3db68614fef653c6f4f32f852d2db28533c5573a6b26d261e60b340902145e3a",
}
MARKER = "User Query:"
ANSWER_MARKERS = ("A:", "Answer:", "answer:", "a:")
PRINTED = {          # SHA-256 of prompts/abstention_fine_table7.txt, the fine prompt of the paper's Table 7
    "abstention_fine_table7.txt": "55af71db0f3c59bb6434e1b9d984b7e772ed20c4be69cb00fe66363aebc5e8a2",
}
KNOWN = {**PROMPTS, **PRINTED}
IMAGE_SIZE, TEMPERATURE, MAX_TOKENS, SEED = 512, 0.2, 256, 1234
TIMEOUT_S = 300.0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def template(path: Path, known: Dict[str, str]) -> str:
    """A prompt file of the benchmark, checked against its pinned SHA-256 (``known``: file name -> hash)."""
    digest = sha256(path)
    if known.get(path.name) != digest:
        raise ValueError(f"{path}: SHA-256 {digest[:12]} is not the benchmark's {path.name}")
    return path.read_text(encoding="utf-8").strip()


def sections(text: str, question: str) -> Tuple[str, str]:
    """The text before the frames and the text after them (vision_utils.format_prompt_sections)."""
    if "{question}" not in text:
        raise ValueError("the prompt has no place for the question")
    if MARKER in text:
        prefix, suffix = text.split(MARKER, 1)
        return prefix, MARKER + suffix.format(question=question)
    return "", text.format(question=question)


def uniform(count: int, k: int) -> List[int]:
    """The ``k`` frames the benchmark samples from ``count`` (Qwen.py, ``uniform_sample_indices``)."""
    return np.round(np.linspace(0, count - 1, k)).astype(int).tolist()


@lru_cache(maxsize=512)
def episode_frames(folder: str) -> Tuple[str, ...]:
    frames = tuple(sorted(p.name for p in Path(folder).glob("*-rgb.png")))
    if not frames:
        raise FileNotFoundError(f"no RGB frames in {folder}")
    return frames


_PNG_LOCKS: Dict[Tuple[str, int], threading.Lock] = {}
_PNG_LOCK = threading.Lock()


def png(path: str, size: int = IMAGE_SIZE) -> bytes:
    """The frame as the benchmark sends it (vision_utils.resize_image and encode_image_to_bytes), made once: the
    threads asking for the same episode wait for the first instead of encoding it again."""
    with _PNG_LOCK:
        lock = _PNG_LOCKS.setdefault((path, size), threading.Lock())
    with lock:
        return _png(path, size)


@lru_cache(maxsize=64)                   # an episode's frames, asked together
def _png(path: str, size: int) -> bytes:
    with Image.open(path) as image:
        image = image.convert("RGB")
        width, height = image.size
        scale = size / max(width, height)
        if scale != 1.0:
            image = image.resize((max(1, round(width * scale)), max(1, round(height * scale))),
                                 Image.LANCZOS)
        buffer = BytesIO()
        image.save(buffer, format="PNG")
    return buffer.getvalue()


def answer_of(reply: str) -> str:
    """The answer read from a reply (qwen_utils.parse_qwen_output, google_utils.parse_google_output)."""
    for marker in ANSWER_MARKERS:
        start = reply.find(marker)
        if start != -1:
            return reply[start:].splitlines()[0].replace(marker, "", 1).strip()
    return reply.strip()


class Transient(Exception):
    """A failure worth another try: a refused connection, a rate limit, a server error."""


def retrying(call: Callable[[], dict], attempts: int = 6) -> dict:
    """``call()``, tried again after a growing wait (2, 4 ... 60 s) while it fails with :class:`Transient`."""
    for attempt in range(attempts):
        try:
            return call()
        except Transient:
            if attempt + 1 == attempts:
                raise
            time.sleep(min(60, 2 ** (attempt + 1)))


class Pacer:
    """At most ``per_minute`` requests a minute over all threads, spread evenly (None: no limit)."""

    def __init__(self, per_minute: Optional[float] = None):
        self.gap = 60.0 / per_minute if per_minute else 0.0
        self.next, self.lock = 0.0, threading.Lock()

    def wait(self) -> None:
        if not self.gap:
            return
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next)
            self.next = slot + self.gap
        time.sleep(max(0.0, slot - now))


def chat(base_url: str, payload: dict, api_key: Optional[str] = None, timeout: float = TIMEOUT_S,
         session=requests, pacer: Optional[Pacer] = None) -> dict:
    """One chat completion from an OpenAI-compatible server (retried as :func:`retrying` says)."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def once() -> dict:
        if pacer:
            pacer.wait()
        try:
            response = session.post(base_url.rstrip("/") + "/chat/completions", json=payload, headers=headers,
                                    timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as exc:
            raise Transient(f"{type(exc).__name__}: {exc}") from exc
        if response.status_code == 429 or response.status_code >= 500:
            raise Transient(f"HTTP {response.status_code}: {response.text[:200]}")
        response.raise_for_status()
        return response.json()

    return retrying(once)


class OpenAICompatible:
    """A model behind an OpenAI-compatible chat server (vLLM for the open models), as the benchmark's Qwen baseline
    asks it (Qwen.py, qwen_utils.py, openai_utils.py)."""

    num_frames, seed = 20, SEED

    def __init__(self, base_url: str, model: str, pacer: Optional[Pacer] = None, session=requests):
        self.base_url, self.model, self.pacer, self.session = base_url, model, pacer, session
        try:
            self.server = "vllm " + session.get(base_url.rstrip("/").removesuffix("/v1") + "/version",
                                                timeout=10).json()["version"]
        except (requests.RequestException, ValueError, KeyError):
            self.server = None

    def ask(self, prefix: str, suffix: str, images: Sequence[bytes], temperature: float) -> dict:
        content = [{"type": "text", "text": prefix}] if prefix else []
        content += [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(image)
                                                        .decode("ascii")}} for image in images]
        if suffix:
            content.append({"type": "text", "text": suffix})
        payload = {"model": self.model, "messages": [{"role": "user", "content": content}],
                   "max_tokens": MAX_TOKENS, "temperature": temperature, "stream": False, "seed": self.seed}
        reply = chat(self.base_url, payload, session=self.session, pacer=self.pacer)
        choice = reply["choices"][0]
        return {"raw": choice["message"]["content"] or "", "served_model": reply.get("model"), "server": self.server,
                "finish_reason": choice.get("finish_reason"), "usage": reply.get("usage")}


class Gemini:
    """Gemini through Google's SDK (``google-genai``), as the benchmark's Gemini baseline asks it (gemini.py,
    google_utils.py): the text before the frames when it is not blank, the frames as inline PNG, the text after;
    temperature and output length set, nothing else; the reply's text, or its parts' texts joined."""

    num_frames, seed = 15, None

    def __init__(self, api_key: str, model: str, pacer: Optional[Pacer] = None, client=None):
        from google import genai
        from google.genai import types
        self.types, self.model, self.pacer = types, model, pacer
        self.client = client or genai.Client(api_key=api_key, http_options=types.HttpOptions(
            timeout=int(TIMEOUT_S * 1000)))
        self.server = f"google-genai {genai.__version__}"

    def ask(self, prefix: str, suffix: str, images: Sequence[bytes], temperature: float) -> dict:
        types = self.types
        parts = [types.Part.from_text(text=prefix)] if prefix.strip() else []
        parts += [types.Part.from_bytes(data=image, mime_type="image/png") for image in images]
        parts.append(types.Part.from_text(text=suffix))
        config = types.GenerateContentConfig(temperature=temperature, max_output_tokens=MAX_TOKENS)

        def once():
            if self.pacer:
                self.pacer.wait()
            try:
                return self.client.models.generate_content(
                    model=self.model, contents=[types.Content(role="user", parts=parts)], config=config)
            except Exception as exc:
                code = getattr(exc, "code", None)
                if code == 429 or (isinstance(code, int) and code >= 500) or "timeout" in type(exc).__name__.lower():
                    raise Transient(f"{type(exc).__name__}: {str(exc)[:200]}") from exc
                raise

        response = retrying(once)
        text = response.text if isinstance(response.text, str) and response.text.strip() else "\n".join(
            p.text for c in response.candidates or () if c.content for p in c.content.parts or ()
            if isinstance(p.text, str) and p.text.strip())
        usage = response.usage_metadata
        return {"raw": text.strip(), "served_model": response.model_version, "server": self.server,
                "finish_reason": str(response.candidates[0].finish_reason) if response.candidates else None,
                "usage": usage.model_dump(exclude_none=True, mode="json") if usage else None}


class Archive:
    """Records appended to a JSONL file, one per key; what is in the file is done."""

    def __init__(self, path: Path, key: Callable[[dict], tuple]):
        self.path, self.key, self.lock = path, key, threading.Lock()
        self.done: Dict[tuple, dict] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    record = json.loads(line)
                    self.done[key(record)] = record

    def add(self, record: dict) -> None:
        with self.lock:
            self.done[self.key(record)] = record
            with self.path.open("a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


def item_key(record: dict) -> tuple:
    return record["set"], record["id"]


def run(todo: List[dict], ask: Callable[[dict], dict], archive: Archive, workers: int) -> int:
    """Ask every entry of ``todo`` on ``workers`` threads, each record into the archive; the number that failed."""
    failed = []

    def one(entry: dict) -> None:
        try:
            archive.add(ask(entry))
        except Exception as exc:          # a service that keeps failing: reported, the entry is asked on a rerun
            failed.append(entry)
            print(f"{archive.key(entry)}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))
    return len(failed)


def asker(model, text: str, prompt_file: str, frames_root: Path, num_frames: int, temperature: float,
          serving: Optional[str] = None):
    """The question to the model for one item, as the record archived."""
    settings = {"temperature": temperature, "seed": model.seed, "max_tokens": MAX_TOKENS, "num_frames": num_frames,
                "image_size": IMAGE_SIZE, "frame_sampling": "uniform"}
    if serving:
        settings["serving"] = serving

    def ask(q: dict) -> dict:
        folder = frames_root / q["episode"]
        frames = episode_frames(str(folder)) if num_frames else ()
        chosen = [frames[i] for i in uniform(len(frames), num_frames)] if num_frames else []
        prefix, suffix = sections(text, q["question"])
        started = time.perf_counter()
        reply = model.ask(prefix, suffix, [png(str(folder / name)) for name in chosen], temperature)
        return dict(q, prompt={"file": prompt_file, "sha256": KNOWN[prompt_file], "prefix": prefix,
                               "suffix": suffix},
                    frames=chosen, frame_count=len(frames), model=model.model, settings=settings, **reply,
                    reply=answer_of(reply["raw"]), latency_s=round(time.perf_counter() - started, 3),
                    time=time.strftime("%Y-%m-%dT%H:%M:%S%z"))

    return ask


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("qa", type=Path)
    ap.add_argument("frames", type=Path)
    ap.add_argument("prompt", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--backend", choices=("openai", "gemini"), required=True)
    ap.add_argument("--base-url", default=None, help="openai: the server, e.g. http://localhost:8000/v1")
    ap.add_argument("--key-file", type=Path, default=None, help="gemini: the file holding the API key")
    ap.add_argument("--model", default=None)
    ap.add_argument("--per-minute", type=float, default=None, help="at most this many requests a minute")
    ap.add_argument("--num-frames", type=int, default=None, help="default: the benchmark's for the back end")
    ap.add_argument("--source", default=None, help="only episodes whose folder starts so (scannet-v0, hm3d-v0)")
    ap.add_argument("--temperature", type=float, default=TEMPERATURE)
    ap.add_argument("--sample", type=int, default=None, help="K unanswerable items a category and their twins")
    ap.add_argument("--serving", default=None, help="how the server was started, archived with each reply")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="ask at most this many items (a dry run)")
    args = ap.parse_args(argv)
    pacer = Pacer(args.per_minute)
    if args.backend == "openai":
        if not args.base_url:
            sys.exit("--backend openai needs --base-url")
        model = OpenAICompatible(args.base_url, args.model or "Qwen/Qwen2.5-VL-7B-Instruct", pacer)
    else:
        if not args.key_file:
            sys.exit("--backend gemini needs --key-file")
        model = Gemini(args.key_file.read_text().strip(), args.model or "gemini-2.5-flash-lite", pacer)
    num_frames = model.num_frames if args.num_frames is None else args.num_frames
    text = template(args.prompt, KNOWN)
    items = [q for q in questions(args.qa, args.sample) if args.source is None or q["episode"].startswith(args.source)]
    archive = Archive(args.out, item_key)
    todo = sorted((q for q in items if item_key(q) not in archive.done), key=lambda q: (q["episode"], q["set"]))
    todo = todo[:args.limit] if args.limit is not None else todo
    ask = asker(model, text, args.prompt.name, args.frames, num_frames, args.temperature, args.serving)
    failed = run(todo, ask, archive, args.workers)
    print(f"{len(todo) - failed} of {len(todo)} items answered, {len(archive.done)} in {args.out}")


if __name__ == "__main__":
    main()
