"""The evidence of one relation: margins, the per-viewpoint ceiling, hysteresis and change detection."""

from cognitus_spatial.evidence import ENTER, TOTAL_CAP, VIEW_CAP, Channel, Viewpoint, margin


def feed(channel, frames, start=0.0, view=0, dt=0.5):
    entered = []
    for k, (held, value) in enumerate(frames):
        if channel.observe(start + k * dt, held, {"value": value} if held else None, view, dt):
            entered.append(k)
    return entered


def test_a_clear_measurement_counts_more_than_a_borderline_one():
    assert margin("near", {"value": 0.1}) == 8.0 and abs(margin("near", {"value": 0.49}) - 0.2) < 1e-9
    assert margin("on", {"value": None}) is None and margin("near", {}) is None
    clear, borderline = Channel("near"), Channel("near")
    feed(clear, [(True, 0.1)] * 3)
    feed(borderline, [(True, 0.49)] * 3)
    assert clear.stable and not borderline.stable


def test_a_first_sighting_or_a_return_after_a_gap_counts_one_frame_not_a_full_vote():
    channel = Channel("near")
    assert not feed(channel, [(True, 0.1)], dt=0.25)          # one frame at 4 Hz: a quarter of a vote, 2 at most
    assert abs(channel.evidence - 0.5) < 1e-9
    assert feed(channel, [(True, 0.1)] * 6, start=0.25, dt=0.25) == [4]     # stated on its sixth frame
    before, gap = channel.evidence, 3.0 - channel.seen_at
    channel.observe(3.0, False, None, 0, 0.25)                 # back after 1.5 s unseen, now FALSE: one frame's worth
    assert abs(channel.evidence - (before * 0.5 ** (gap / 6.0) - 0.25)) < 1e-9 and channel.stable


def test_one_viewpoint_gives_at_most_its_ceiling_and_a_new_one_adds_to_it():
    channel = Channel("on")
    feed(channel, [(True, None)] * 40)
    assert abs(channel.evidence - VIEW_CAP) < 1e-9
    feed(channel, [(True, None)] * 40, start=20.0, view=1)
    assert VIEW_CAP < channel.evidence <= TOTAL_CAP


def test_a_value_that_jumps_and_stays_starts_the_evidence_again():
    channel = Channel("near")
    feed(channel, [(True, 0.1)] * 10)
    assert channel.stable and channel.evidence >= ENTER
    feed(channel, [(True, 0.4)] * 3, start=5.0)              # the cup was moved: 0.3 m further, three times
    assert not channel.stable and channel.evidence < ENTER
    assert feed(channel, [(True, 0.4)] * 6, start=6.5)       # stated again, from the new measurements


def test_the_viewpoint_changes_when_the_camera_moves_not_when_it_turns():
    view = Viewpoint()
    assert view.update({1: 1.0, 2: 2.0, 3: 3.0}) == 0
    assert view.update({1: 1.05, 2: 1.98, 3: 3.02}) == 0     # noise, or a turn: ranges stay
    assert view.update({1: 1.5, 2: 2.5, 3: 3.4}) == 1         # stepped back half a metre
