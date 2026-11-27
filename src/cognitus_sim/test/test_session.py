"""Session files: what survives a power cut, a full disk and two records started in one second."""

import errno
import json

from cognitus_sim.session import SessionWriter, answered_question, first_answers, read_stream, unique_dir


def test_a_torn_last_line_is_left_out(tmp_path):
    (tmp_path / "graphs.jsonl").write_text('{"t": 0.0}\n{"t": 0.5}\n{"t": 1.0, "obj')
    assert read_stream(tmp_path, "graphs") == [{"t": 0.0}, {"t": 0.5}]


def test_two_records_started_in_one_second_get_two_folders(tmp_path):
    first = unique_dir(tmp_path, "live-20261007-101500")
    first.mkdir()
    second = unique_dir(tmp_path, "live-20261007-101500")
    assert first.name == "live-20261007-101500" and second.name == "live-20261007-101500-2"


def test_a_disk_error_is_kept_and_nothing_is_written_after_it(tmp_path):
    writer = SessionWriter(tmp_path / "s", {"scene": "x"}, streams=("graphs",), audio=False)
    assert writer.write("graphs", {"t": 0.0})

    class Full:
        def write(self, text):
            raise OSError(errno.ENOSPC, "No space left on device")

        def flush(self):
            pass

        def close(self):
            pass

    healthy, writer._files["graphs"] = writer._files["graphs"], Full()
    assert not writer.write("graphs", {"t": 0.5}) and "No space left" in writer.error
    writer._files["graphs"] = healthy
    assert not writer.write("graphs", {"t": 1.0})          # dropped: the session is already broken
    writer.update_meta(duration_s=1.0)                       # ignored, never raises
    writer.close()
    assert read_stream(tmp_path / "s", "graphs") == [{"t": 0.0}]
    assert json.loads((tmp_path / "s" / "meta.json").read_text()) == {"scene": "x"}


def test_an_answer_replies_to_the_latest_question_before_its_request_whatever_speech_recognition_heard():
    questions = [{"t": 10.0, "duration": 2.0, "text": "Is there anyone here?"},
                 {"t": 30.0, "duration": 2.0, "text": "Is there a coffee machine?"}]
    speech = [{"t": 2.0, "duration": 2.0, "kind": "greeting", "text": "Hello.", "question": ""},
              {"t": 15.0, "duration": 1.5, "kind": "answer", "text": "No one.", "question": "is throne here?",
               "t_request": 13.0},
              {"t": 36.0, "duration": 1.5, "kind": "answer", "text": "1.1 m away.",
               "question": "is there a coffee machine?", "t_request": 33.0},
              {"t": 34.0, "duration": 1.5, "kind": "answer", "text": "I saw the coffee machine,",
               "question": "is there a coffee machine?", "t_request": 33.0}]
    assert answered_question(speech[0], questions) is None                # not an answer
    assert answered_question(speech[1], questions) is questions[0]        # heard as "is throne here?"
    assert answered_question(speech[2], questions) is questions[1]
    assert first_answers(speech, questions) == [speech[1], speech[3]]    # the first part that sounded
    before = {"t": 5.0, "duration": 1.0, "kind": "answer", "text": "Yes.", "question": "what?"}
    assert answered_question(before, questions) is None                   # nothing was asked before it
