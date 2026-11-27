"""When a memory is from, said with the scene clock or a trustworthy wall clock."""

from datetime import datetime

from cognitus_cognition.clock import EARLIEST_TRUSTED, ClockTrust, ago, clock_text, when


def test_ago():
    assert ago(3) == "just now"
    assert ago(12) == "12 seconds ago" and ago(44) == "40 seconds ago"
    assert ago(65) == "a minute ago" and ago(600) == "10 minutes ago"
    assert ago(3700) == "about an hour ago" and ago(3 * 3600 + 5) == "3 hours ago"


def test_this_session_uses_the_scene_clock():
    assert when(0.0, False, 0.0, False, scene_dt=125.0) == "2 minutes ago"


def test_an_earlier_session_gets_a_clock_time_only_when_the_clock_was_trusted_then_and_now():
    now = datetime(2026, 10, 8, 10, 0).timestamp()
    yesterday = datetime(2026, 10, 7, 15, 20).timestamp()
    assert when(yesterday, True, now, True) == "yesterday at 3:20 pm"
    assert when(yesterday, False, now, True) == "in an earlier session"
    assert when(yesterday, True, now, False) == "in an earlier session"
    assert when(datetime(2026, 10, 8, 7, 5).timestamp(), True, now, True) == "today at 7:05 am"
    assert when(now - 600, True, now, True) == "10 minutes ago"
    assert when(datetime(2026, 10, 6, 9, 0).timestamp(), True, now, True) == "on Tuesday at 9:00 am"
    assert clock_text(datetime(2026, 1, 1, 0, 30)) == "12:30 am"


def test_clock_trust_needs_a_set_clock_and_network_time(tmp_path):
    flag = tmp_path / "synchronized"
    t = [0.0]
    trust = ClockTrust(flag=str(flag), wall=lambda: EARLIEST_TRUSTED + 10, monotonic=lambda: t[0],
                       ask_timedatectl=False)
    assert trust() is False
    flag.write_text("")
    assert trust() is False                       # checked at most once a minute
    t[0] = 61.0
    assert trust() is True
    unset = ClockTrust(flag=str(flag), wall=lambda: 1_000_000.0, ask_timedatectl=False)
    assert unset() is False                       # 1970: never set, whatever the flag says
