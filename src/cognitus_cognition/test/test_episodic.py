"""Episodic memory: recall across the sessions of a site, retention, forgetting, old files and damaged files."""

import os
import sqlite3

from cognitus_cognition.episodic import KEEP_S, EpisodeStore, EpisodicMemory

DAY = 86400.0


class Wall:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def store(tmp_path, **kw):
    return EpisodeStore(str(tmp_path / "episodes.sqlite"), **kw)


def saw(memory, t, name, label):
    memory.record(t, "appeared", f"{name} appeared", subject=name, label=label, distance=1.5, bearing="ahead")


def test_a_session_recalls_the_earlier_sessions_of_its_site_and_nothing_else(tmp_path):
    s = store(tmp_path)
    first = EpisodicMemory(s, session="monday", site="home")
    saw(first, 5.0, "chair#1", "chair")
    first.flush()
    later = EpisodicMemory(s, session="tuesday", site="home")
    assert [e.session for e in later.about_labels(["chair"])] == ["monday"]
    assert later.labels() == ["chair"]
    elsewhere = EpisodicMemory(s, session="scene", site="scene:kitchen_0010")
    assert elsewhere.about_labels(["chair"]) == [] and elsewhere.labels() == []


def test_labels_come_from_memory_and_survive_a_restart(tmp_path):
    s = store(tmp_path)
    m = EpisodicMemory(s, session="a", site="home")
    saw(m, 1.0, "cup#1", "cup")
    assert m.labels() == ["cup"]                       # queued, not yet written: already known
    s.close()
    again = EpisodicMemory(store(tmp_path), session="b", site="home")
    assert again.labels() == ["cup"]


def test_labels_of_earlier_sessions_are_known_though_a_new_one_wrote_first(tmp_path):
    s = store(tmp_path)
    m = EpisodicMemory(s, session="a", site="home")
    saw(m, 1.0, "cup#1", "cup")
    m.flush()
    s.close()
    again = EpisodicMemory(store(tmp_path), session="b", site="home")
    saw(again, 2.0, "chair#1", "chair")                # the camera's first sighting comes before any question
    assert sorted(again.labels()) == ["chair", "cup"]


def test_memories_older_than_two_days_are_deleted_oldest_first(tmp_path):
    wall = Wall()
    s = store(tmp_path, wall=wall)
    m = EpisodicMemory(s, session="a", site="home")
    saw(m, 1.0, "kettle#1", "kettle")
    m.flush()
    wall.t += KEEP_S - 60.0
    saw(m, 2.0, "kettle#2", "kettle")
    m.flush()
    wall.t += 120.0                                    # the first one is now past two days
    assert s.maintain(force=True) == 1
    assert [e.subject for e in m.about_labels(["kettle"])] == ["kettle#2"]
    assert [e.subject for e in m.search(["kettle"])] == ["kettle#2"]
    s._db.execute("INSERT INTO episodes_fts(episodes_fts) VALUES ('integrity-check')")   # index kept in step


def test_the_size_cap_deletes_the_oldest_memories(tmp_path):
    wall = Wall()
    s = store(tmp_path, wall=wall, max_bytes=64 * 1024)
    m = EpisodicMemory(s, session="a", site="home")
    for k in range(3000):
        wall.t += 1.0
        m.record(float(k), "relation", f"the cup {k} is on the table number {k} in the long kitchen",
                 subject=f"cup#{k}", label="cup")
    m.flush()
    assert s.size_bytes() > 64 * 1024
    deleted = s.maintain(force=True)
    assert 0 < deleted < 3000 and s.size_bytes() <= 64 * 1024
    newest = m.about_labels(["cup"], limit=1)[0]
    assert newest.subject == "cup#2999"                # the newest stay


def test_maintenance_runs_at_most_hourly_unless_forced(tmp_path):
    wall = Wall()
    s = store(tmp_path, wall=wall)
    s.maintain()
    m = EpisodicMemory(s, session="a", site="home")
    saw(m, 1.0, "old#1", "kettle")
    m.flush()
    wall.t += KEEP_S + 10.0
    s._maintained = wall.t - 60.0                      # it ran a minute ago
    assert s.maintain() == 0
    wall.t += 3600.0
    assert s.maintain() == 1


def test_search_is_stemmed_ranked_and_leaves_out_questions_and_the_robots_own_words(tmp_path):
    m = EpisodicMemory(store(tmp_path), session="a", site="home")
    m.record(1.0, "relation", "the kettle is on the counter", subject="kettle#1", label="kettle", relation="on",
             obj="counter#1")
    m.record(2.0, "question", "Someone asked: what was on the counter?")
    m.record(3.0, "utterance", "The counter is clean.")
    found = m.search("what was on the counters".split(), stop={"what", "was", "the", "on"})
    assert [e.text for e in found] == ["the kettle is on the counter"]
    assert m.search(["the", "was"], stop={"the", "was"}) == []


def test_a_recorded_scene_that_runs_again_starts_its_memory_anew(tmp_path):
    s = store(tmp_path)
    run1 = EpisodicMemory(s, session="r1", site="scene:kitchen")
    saw(run1, 1.0, "fridge#1", "refrigerator")
    home = EpisodicMemory(s, session="h", site="home")
    saw(home, 1.0, "sofa#1", "sofa")
    s.flush()
    s.forget_site("scene:kitchen")
    run2 = EpisodicMemory(s, session="r2", site="scene:kitchen")
    assert run2.about_labels(["refrigerator"]) == [] and run2.labels() == []
    assert [e.subject for e in home.about_labels(["sofa"])] == ["sofa#1"]


def test_forget_everything_deletes_every_memory(tmp_path):
    s = store(tmp_path)
    m = EpisodicMemory(s, session="a", site="home")
    saw(m, 1.0, "cup#1", "cup")
    m.record(2.0, "chat", "Someone said: my keys are in the drawer")
    s.forget_all()
    assert m.labels() == [] and m.about_labels(["cup"]) == [] and m.search(["keys"]) == []
    assert s._db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 0


def test_a_file_of_the_old_schema_is_brought_up_to_date(tmp_path):
    path = str(tmp_path / "episodes.sqlite")
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE episodes (id INTEGER PRIMARY KEY, session TEXT NOT NULL, wall_time REAL NOT NULL,
            scene_time REAL NOT NULL, kind TEXT NOT NULL, subject TEXT, label TEXT, relation TEXT, object TEXT,
            distance REAL, bearing TEXT, text TEXT);
        CREATE INDEX episodes_label ON episodes(label);
        CREATE VIRTUAL TABLE episodes_fts USING fts5(text, content='episodes', content_rowid='id');
        CREATE TRIGGER episodes_ai AFTER INSERT ON episodes BEGIN
            INSERT INTO episodes_fts(rowid, text) VALUES (new.id, new.text);
        END;
        INSERT INTO episodes (session, wall_time, scene_time, kind, label, text)
            VALUES ('old', 1.0, 1.0, 'appeared', 'lamp', 'lamp#1 appeared');
    """)
    db.commit()
    db.close()
    s = EpisodeStore(path, wall=Wall())
    columns = {r[1] for r in s._db.execute("PRAGMA table_info(episodes)")}
    assert {"site", "end_time", "clock_ok"} <= columns
    assert s._db.execute("PRAGMA user_version").fetchone()[0] == 2
    assert s._db.execute("PRAGMA auto_vacuum").fetchone()[0] == 2
    assert s.maintain(force=True) == 1                  # the old row is long past its retention time
    s._db.execute("INSERT INTO episodes_fts(episodes_fts) VALUES ('integrity-check')")


def test_a_damaged_file_is_moved_aside_and_memory_carries_on(tmp_path):
    path = tmp_path / "episodes.sqlite"
    path.write_bytes(b"this is not a database at all, just bytes" * 200)
    logged = []
    s = EpisodeStore(str(path), log=logged.append)
    m = EpisodicMemory(s, session="a", site="home")
    saw(m, 1.0, "cup#1", "cup")
    assert [e.subject for e in m.about_labels(["cup"])] == ["cup#1"]
    assert s.errors == 1 and any("damaged" in line for line in logged)
    assert any(name.startswith("episodes.sqlite.corrupt-") for name in os.listdir(tmp_path))


def test_a_database_error_never_reaches_the_brain(tmp_path):
    logged = []
    s = store(tmp_path, log=logged.append)
    m = EpisodicMemory(s, session="a", site="home")
    s._db.close()                                       # every statement now fails
    saw(m, 1.0, "cup#1", "cup")
    m.flush()
    assert m.about_labels(["cup"]) == [] and s.errors >= 1 and logged


def test_a_span_is_extended_while_the_object_stays_in_view(tmp_path):
    m = EpisodicMemory(store(tmp_path), session="a", site="home")
    m.record(10.0, "seen", "cup#1 seen", subject="cup#1", label="cup", end_time=10.0)
    m.extend("cup#1", "seen", 42.0)
    assert m.about_labels(["cup"])[0].end_time == 42.0
