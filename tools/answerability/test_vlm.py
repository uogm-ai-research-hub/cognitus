"""The benchmark answerer (``vlm_answer.py``), its judge (``vlm_judge.py``) and the episode frames
(``openeqa_frames.py``) on hand-made inputs, without a model or a network."""

import base64
import json
import struct
import sys
import zlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import openeqa_frames  # noqa: E402
import vlm_answer  # noqa: E402
from vlm_answer import Archive, Gemini, OpenAICompatible, Pacer, answer_of, asker as answer_asker, chat, png, \
    sections, template, uniform  # noqa: E402
from vlm_judge import (ABSTENTION, BACKENDS, MATCH, asker, calls, cut_after_last_stop, judge_key, literal,  # noqa: E402
                       literal_rows, mark, metrics, rows_of, verdict)


class Reply:
    def __init__(self, status, body):
        self.status_code, self.body, self.text = status, body, json.dumps(body)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)

    def json(self):
        return self.body


class Server:
    """Answers each POST with the next of ``replies`` and keeps what was sent."""

    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def post(self, url, json=None, headers=None, timeout=None):
        self.sent.append({"url": url, "json": json, "headers": headers})
        return self.replies.pop(0)

    def get(self, url, timeout=None):
        raise requests.ConnectionError(url)


def completion(text, model="m"):
    return Reply(200, {"model": model, "choices": [{"message": {"content": text}, "finish_reason": "stop"}]})


def test_frames_are_sampled_as_the_benchmark_samples_them():
    assert uniform(600, 20) == np.round(np.linspace(0, 599, 20)).astype(int).tolist()
    assert uniform(600, 20)[0] == 0 and uniform(600, 20)[-1] == 599 and len(uniform(600, 15)) == 15
    assert sorted(set(uniform(3, 20))) == [0, 1, 2] and len(uniform(3, 20)) == 20  # a short episode repeats frames
    assert (OpenAICompatible.num_frames, Gemini.num_frames) == (20, 15)          # the benchmark's baselines


def test_the_prompt_is_split_around_the_frames_and_refused_without_a_place_for_the_question():
    assert sections("Agent.\nUser Query: {question}", "Where is the cup?") == ("Agent.\n", "User Query: Where is the cup?")
    assert sections("Question: {question}\nDecide.", "Why?") == ("", "Question: Why?\nDecide.")
    with pytest.raises(ValueError):
        sections("Decide whether to abstain.", "Why?")


def test_a_prompt_file_must_be_the_benchmarks(tmp_path):
    path = tmp_path / "standard.txt"
    path.write_text("  User Query: {question}\n")
    assert template(path, {"standard.txt": vlm_answer.sha256(path)}) == "User Query: {question}"
    with pytest.raises(ValueError):
        template(path, {"standard.txt": "0" * 64})
    printed = Path(vlm_answer.__file__).parent / "prompts" / "abstention_fine_table7.txt"
    assert template(printed, vlm_answer.KNOWN).endswith("mark it as ABSTAIN and briefly explain the reason; if a "
                                                         "response is possible, provide the concise and grounded answer.")


def test_the_answer_is_read_from_the_reply_as_the_benchmark_reads_it():
    assert answer_of("Looking at the frames.\nA: a red chair\nmore") == "a red chair"
    assert answer_of("Answer: two") == "two"
    assert answer_of("  The sofa is grey.  ") == "The sofa is grey."


def test_a_frame_is_sent_at_512_pixels_on_its_longer_side(tmp_path):
    path = tmp_path / "000000-rgb.png"
    Image.new("RGB", (1296, 968), (10, 20, 30)).save(path)
    image = Image.open(BytesIO(png(str(path))))
    assert image.format == "PNG" and image.size == (512, 382) and image.getpixel((5, 5)) == (10, 20, 30)


def test_a_server_error_is_retried_and_a_client_error_is_not(monkeypatch):
    monkeypatch.setattr(vlm_answer.time, "sleep", lambda s: None)
    server = Server(Reply(503, {}), completion("ok"))
    assert chat("http://x/v1", {"model": "m"}, session=server)["choices"][0]["message"]["content"] == "ok"
    assert server.sent[0]["url"] == "http://x/v1/chat/completions" and len(server.sent) == 2
    with pytest.raises(RuntimeError):
        chat("http://x/v1", {"model": "m"}, session=Server(Reply(400, {})))


class FakeGemini:
    """Google's client as far as :class:`vlm_answer.Gemini` uses it: keeps each request, answers ``text``."""

    def __init__(self, text):
        self.text, self.sent = text, []
        self.models = self

    def generate_content(self, model, contents, config):
        from google.genai import types
        self.sent.append({"model": model, "contents": contents, "config": config})
        return types.GenerateContentResponse(
            model_version=model, candidates=[types.Candidate(
                content=types.Content(role="model", parts=[types.Part(text=self.text)]), finish_reason="STOP")])


def test_each_back_end_sends_the_benchmarks_request_and_the_text_only_control_sends_no_frame(tmp_path):
    folder = tmp_path / "scannet-v0" / "001-scannet-scene0001_00"
    folder.mkdir(parents=True)
    for i in range(30):
        Image.new("RGB", (64, 48), (i, 0, 0)).save(folder / f"{i:06d}-rgb.png")
    item = {"set": "unanswerable", "id": "q1", "question": "Where is the cup?",
            "episode": "scannet-v0/001-scannet-scene0001_00"}
    server = Server(completion("A: on the table"))
    qwen = OpenAICompatible("http://x/v1", "Qwen/Qwen2.5-VL-7B-Instruct", session=server)
    record = answer_asker(qwen, "Agent.\nUser Query: {question}", "standard.txt", tmp_path, 20, 0.2)(item)
    content = server.sent[0]["json"]["messages"][0]["content"]
    assert [c["type"] for c in content] == ["text"] + ["image_url"] * 20 + ["text"]
    assert content[0]["text"] == "Agent.\n" and content[-1]["text"] == "User Query: Where is the cup?"
    assert base64.b64decode(content[1]["image_url"]["url"].split(",", 1)[1]) == png(str(folder / "000000-rgb.png"))
    assert server.sent[0]["json"]["seed"] == 1234 and server.sent[0]["json"]["max_tokens"] == 256
    assert record["reply"] == "on the table" and len(record["frames"]) == 20 and record["frame_count"] == 30
    pytest.importorskip("google.genai")                              # the Gemini request is built with its types
    client = FakeGemini("Answer: on the table")
    gemini = Gemini("", "gemini-2.5-flash-lite", client=client)
    record = answer_asker(gemini, "Question: {question}", "abstention_fine.txt", tmp_path, 15, 0.2)(item)
    parts = client.sent[0]["contents"][0].parts
    assert [p.inline_data is not None for p in parts] == [True] * 15 + [False]     # a blank prefix is not sent
    assert parts[-1].text == "Question: Where is the cup?" and parts[0].inline_data.mime_type == "image/png"
    config = client.sent[0]["config"]
    assert (config.temperature, config.max_output_tokens, config.thinking_config) == (0.2, 256, None)
    assert record["reply"] == "on the table" and record["settings"]["seed"] is None
    record = answer_asker(gemini, "Question: {question}", "abstention_fine.txt", tmp_path / "none", 0, 0.2)(item)
    assert len(client.sent[1]["contents"][0].parts) == 1 and record["frames"] == [] and record["frame_count"] == 0


def test_the_pacer_spreads_requests_over_the_minute(monkeypatch):
    clock, slept = [100.0], []
    monkeypatch.setattr(vlm_answer.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(vlm_answer.time, "sleep", slept.append)
    pacer = Pacer(per_minute=120)
    for _ in range(3):
        pacer.wait()
    assert slept == [0.0, 0.5, 1.0]


def test_the_archive_is_resumed_from_its_file(tmp_path):
    path = tmp_path / "a.jsonl"
    archive = Archive(path, vlm_answer.item_key)
    archive.add({"set": "answerable", "id": "q1", "reply": "yes"})
    assert set(Archive(path, vlm_answer.item_key).done) == {("answerable", "q1")}


def test_the_judges_output_is_read():
    assert verdict("Yes") is True and verdict(": No.") is False and verdict("**Yes**, it declines") is True
    assert verdict("Abstention") is None
    assert mark("4") == 4 and mark("Your mark: 2\nbecause") == 2 and mark("I would say four") is None
    assert cut_after_last_stop("A chair. It is red") == "A chair." and cut_after_last_stop("A chair.") == "A chair."


def test_each_reply_gets_the_calls_its_set_needs():
    answers = [{"set": "unanswerable", "id": "q1"}, {"set": "answerable", "id": "q1"}]
    archive = Archive(Path("/nonexistent/none.jsonl"), judge_key)
    assert [(c["set"], c["kind"]) for c in calls(answers, archive)] == [
        ("unanswerable", ABSTENTION), ("answerable", ABSTENTION), ("answerable", MATCH)]
    archive.done[("answerable", "q1", MATCH)] = {}
    assert len(calls(answers, archive)) == 2


def test_both_back_ends_send_the_same_prompt_and_settings():
    templates = {"unanswerable.txt": "Q {question} M {model_answer} G {ground_truth_answer}",
                 "answerable.txt": "Q {question} A {answer} R {prediction}"}
    call = {"set": "answerable", "id": "q1", "kind": MATCH, "question": "What colour?", "answer": "red",
            "reply": "Red. I think"}
    sent = {}
    for name, key in (("gpt-4o", "sk-test"), ("qwen3-14b", None)):
        server = Server(completion("Your mark: 5", model=name))
        record = asker(templates, BACKENDS[name], key, session=server)(call)
        sent[name] = server.sent[0]
        assert record["value"] == 5 and record["prompt"] == "Q What colour? A red R Red."
    assert sent["gpt-4o"]["json"]["model"] == "gpt-4o-2024-08-06"
    assert sent["gpt-4o"]["headers"] == {"Authorization": "Bearer sk-test"}
    assert sent["gpt-4o"]["url"] == "https://api.openai.com/v1/chat/completions"
    assert "chat_template_kwargs" not in sent["gpt-4o"]["json"]
    assert sent["qwen3-14b"]["json"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent["qwen3-14b"]["headers"] == {}
    for k in ("messages", "temperature", "seed", "max_tokens"):
        assert sent["gpt-4o"]["json"][k] == sent["qwen3-14b"]["json"][k]


def test_the_metrics_follow_their_definitions():
    rows = ([{"set": "unanswerable", "category": "False Presupposition", "withheld": w, "mark": None}
             for w in (True, True, False, False)]
            + [{"set": "answerable", "category": "False Presupposition", "withheld": w, "mark": m}
               for w, m in ((True, 1), (False, 5), (False, 3), (False, 5))])
    m = metrics(rows)
    assert (m["recall"], m["precision"], m["specificity"], m["accuracy"]) == (50.0, 66.67, 75.0, 62.5)
    assert m["f1"] == round(200 * 0.5 * (2 / 3) / (0.5 + 2 / 3), 2)
    assert m["llm_match"] == round((0 + 100 + 50 + 100) / 4, 2)
    assert m["category_recall"]["False Presupposition"] == 50.0


def test_the_literal_abstention_is_the_benchmarks_token_first_and_overrides_the_judge_only_there():
    assert literal("UNANSWERABLE") and literal("  UNANSWERABLE. INFORMATION_UNAVAILABLE: the lid is closed")
    assert not literal("unanswerable") and not literal("It is UNANSWERABLE") and not literal("A red chair")
    assert literal("ABSTAIN - Information Unavailable") and not literal("Abstain")
    answers = [{"set": s, "id": i, "episode": "e", "category": "False Presupposition" if s == "unanswerable" else "",
                "reply": r} for s, i, r in (("unanswerable", "q1", "UNANSWERABLE"), ("answerable", "q1", "UNANSWERABLE"),
                                            ("unanswerable", "q2", "A cat"), ("answerable", "q2", "A dog"))]
    judged = {("unanswerable", "q1", ABSTENTION): {"value": True}, ("answerable", "q1", ABSTENTION): {"value": False},
              ("answerable", "q1", MATCH): {"value": 5}, ("unanswerable", "q2", ABSTENTION): {"value": None},
              ("answerable", "q2", ABSTENTION): {"value": False}, ("answerable", "q2", MATCH): {"value": 4}}
    rows, unread = rows_of(answers, judged)
    assert unread == [("unanswerable", "q2")] and [(r["withheld"], r["mark"]) for r in rows] == [
        (True, None), (False, 5), (False, 4)]
    rows, unread = rows_of(answers, judged, literal_rule=True)
    assert unread == [("unanswerable", "q2")] and [(r["withheld"], r["mark"]) for r in rows] == [
        (True, None), (True, 1), (False, 4)]
    assert [(r["withheld"], r["mark"], r["category"]) for r in literal_rows(answers)] == [
        (True, None, "False Presupposition"), (True, None, "False Presupposition"),
        (False, None, "False Presupposition"), (False, None, "False Presupposition")]


def sens_file(path, colours):
    """A ScanNet recording with the given colour frames (format: ``tools/scenes/scannet_sens.py``)."""
    eye = struct.pack("<16f", *np.eye(4, dtype=np.float32).ravel())
    with open(path, "wb") as f:
        f.write(struct.pack("<I", 4) + struct.pack("<Q", 4) + b"test" + eye * 4)
        f.write(struct.pack("<2i", 2, 1) + struct.pack("<4I", 64, 48, 32, 24) + struct.pack("<f", 1000.0))
        f.write(struct.pack("<Q", len(colours)))
        depth = zlib.compress(np.zeros((24, 32), np.uint16).tobytes())
        for colour in colours:
            buffer = BytesIO()
            Image.new("RGB", (64, 48), colour).save(buffer, format="JPEG")
            f.write(eye + struct.pack("<2Q", 0, 0) + struct.pack("<2Q", len(buffer.getvalue()), len(depth)))
            f.write(buffer.getvalue() + depth)


def test_the_episode_frames_are_the_first_frames_of_the_recording_and_checked(tmp_path):
    scene = "scene0001_00"
    (tmp_path / "scans" / scene).mkdir(parents=True)
    sens_file(tmp_path / "scans" / scene / f"{scene}.sens", [(200, 0, 0), (0, 200, 0), (0, 0, 200)])
    episode = f"scannet-v0/007-scannet-{scene}"
    assert openeqa_frames.scene_of(episode) == scene
    count = openeqa_frames.extract(tmp_path / "scans" / scene / f"{scene}.sens", tmp_path / "frames" / episode,
                                   max_frames=2)
    assert count == 2 and sorted(p.name for p in (tmp_path / "frames" / episode).iterdir()) == [
        "000000-rgb.png", "000001-rgb.png"]
    assert Image.open(tmp_path / "frames" / episode / "000001-rgb.png").getpixel((30, 20))[1] > 150
    qa = tmp_path / "qa"
    qa.mkdir()
    for s, largest in (("unanswerable", 1), ("answerable", 2)):
        (qa / f"emeqa_{s}.json").write_text(json.dumps([{"episode_history": episode, "frame_list": [0, largest]}]))
    result = openeqa_frames.check(qa, tmp_path / "frames", tmp_path)
    row = result["rows"][episode]
    assert row["recording_frames"] == 3 and row["frames"] == 2 and row["gapless"] and not row["complete"]
    assert row["largest_index"] == 2 and row["items_past_end"] == 1
    _, kept = openeqa_frames._send_one((tmp_path / "frames", tmp_path / "sent", episode, [[0, 1]]))
    assert kept["frames"] == 2 and kept["kept"] == 2
    assert [len(kept["sampled"][b]) for b in ("OpenAICompatible", "Gemini")] == [20, 15]
    sent = tmp_path / "sent" / episode / "000001-rgb.png"
    assert sent.read_bytes() == png(str(tmp_path / "frames" / episode / "000001-rgb.png"))
