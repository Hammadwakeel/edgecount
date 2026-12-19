import pytest

from edgecount.config import LineConfig
from edgecount.counter import LineCounter, anchor_point, segments_intersect, side_of_line


def horiz(**kw):
    # horizontal line y=100 from x=0 to x=200, drawn left-to-right: "in" = moving down
    return LineCounter(LineConfig("door", (0, 100), (200, 100), **kw))


def walk(counter, tid, points, start=0):
    events = []
    for i, p in enumerate(points):
        events += counter.update(start + i, [(tid, p)])
    return events


def test_side_of_line_sign_convention():
    # y grows downwards in images: below a left-to-right line is the right-hand side (+)
    assert side_of_line((0, 100), (200, 100), (50, 150)) == pytest.approx(50)
    assert side_of_line((0, 100), (200, 100), (50, 40)) == pytest.approx(-60)


def test_segments_intersect():
    assert segments_intersect((0, 0), (10, 10), (0, 10), (10, 0))
    assert not segments_intersect((0, 0), (1, 1), (5, 5), (6, 0))
    assert segments_intersect((5, 0), (5, 5), (0, 5), (10, 5))  # touching end point


def test_downward_crossing_counts_in():
    c = horiz()
    ev = walk(c, 1, [(50, 60), (50, 90), (50, 110), (50, 140)])
    assert (c.count_in, c.count_out) == (1, 0)
    assert len(ev) == 1 and ev[0].direction == "in" and ev[0].track_id == 1 and ev[0].frame == 2


def test_upward_crossing_counts_out():
    c = horiz()
    walk(c, 7, [(80, 150), (80, 120), (80, 95), (80, 50)])
    assert (c.count_in, c.count_out) == (0, 1)
    assert c.net == -1


def test_invert_swaps_direction():
    c = horiz(invert=True)
    walk(c, 1, [(50, 60), (50, 140)])
    assert (c.count_in, c.count_out) == (0, 1)


def test_crossing_outside_segment_is_ignored():
    c = horiz()
    walk(c, 1, [(300, 60), (300, 140)])  # passes the line's extension, beyond x=200
    assert (c.count_in, c.count_out) == (0, 0)


def test_walking_around_end_then_back_does_not_count():
    c = horiz()
    # goes below by walking around the end (no count), then comes back up through the segment (counts out once)
    walk(c, 1, [(300, 60), (300, 140), (150, 140), (150, 60)])
    assert (c.count_in, c.count_out) == (0, 1)


def test_multiple_tracks_and_round_trip():
    c = horiz()
    for f, (a, b) in enumerate([((10, 50), (100, 150)), ((10, 150), (100, 150)), ((10, 150), (100, 50))]):
        c.update(f, [(1, a), (2, b)])
    # track 1: 50 -> 150 -> 150 (in); track 2: 150 -> 150 -> 50 (out)
    assert (c.count_in, c.count_out) == (1, 1)


def test_person_who_returns_is_counted_both_ways():
    c = horiz()
    walk(c, 3, [(50, 50), (50, 150), (50, 50)])
    assert (c.count_in, c.count_out) == (1, 1)


def test_hysteresis_suppresses_jitter():
    jitter = [(50, 80), (50, 102), (50, 98), (50, 103), (50, 97), (50, 140)]
    no_h = horiz()
    walk(no_h, 1, jitter)
    assert no_h.count_in + no_h.count_out > 1  # jitter near the line double counts without hysteresis
    with_h = horiz(hysteresis_px=5)
    walk(with_h, 1, jitter)
    assert (with_h.count_in, with_h.count_out) == (1, 0)


def test_first_observation_never_counts():
    c = horiz()
    assert c.update(0, [(1, (50, 150))]) == []
    assert (c.count_in, c.count_out) == (0, 0)


def test_stale_tracks_are_forgotten():
    c = LineCounter(LineConfig("door", (0, 100), (200, 100)), max_age_frames=5)
    c.update(0, [(1, (50, 50))])
    c.update(10, [(2, (60, 60))])  # frame 10: track 1 is 10 frames old -> expired
    c.update(11, [(1, (50, 150))])  # re-appearing ID is a new observation, no crossing
    assert (c.count_in, c.count_out) == (0, 0)


def test_diagonal_line_direction():
    # vertical line drawn top-to-bottom: right-hand side (facing down the image) is screen-left
    c = LineCounter(LineConfig("v", (100, 0), (100, 200)))
    walk(c, 1, [(150, 100), (50, 100)])  # right-to-left on screen
    assert (c.count_in, c.count_out) == (1, 0)


def test_anchor_point():
    assert anchor_point((10, 20, 30, 60)) == (20, 60)
    assert anchor_point((10, 20, 30, 60), "center") == (20, 40)


def test_reset():
    c = horiz()
    walk(c, 1, [(50, 50), (50, 150)])
    c.reset()
    assert (c.count_in, c.count_out) == (0, 0)


def test_cooldown_suppresses_jitter_double_counts():
    jitter = [(50, 80), (50, 120), (50, 90), (50, 125)]  # out of band each time, flips within 3 frames
    no_cd = horiz()
    walk(no_cd, 1, jitter)
    assert no_cd.count_in + no_cd.count_out == 3
    cd = horiz(cooldown_frames=10)
    walk(cd, 1, jitter)
    assert (cd.count_in, cd.count_out) == (1, 0)
    walk(cd, 1, [(50, 60)], start=20)  # after the cooldown a real return is counted
    assert (cd.count_in, cd.count_out) == (1, 1)


def test_id_switch_without_linking_loses_the_crossing():
    c = horiz()
    walk(c, 1, [(50, 60), (52, 85)])  # track 1 approaches, then is lost (occlusion)
    walk(c, 2, [(55, 130), (56, 160)], start=5)  # re-detected past the line with a new id
    assert (c.count_in, c.count_out) == (0, 0)


def test_fragment_linking_recovers_crossing_after_id_switch():
    c = horiz(link_radius_px=60, link_max_gap_frames=10)
    walk(c, 1, [(50, 60), (52, 85)])
    ev = walk(c, 2, [(55, 130), (56, 160)], start=5)
    assert (c.count_in, c.count_out) == (1, 0) and ev[0].track_id == 2


def test_linking_respects_radius_gap_and_live_tracks():
    far = horiz(link_radius_px=20, link_max_gap_frames=10)
    walk(far, 1, [(50, 60), (52, 85)])
    walk(far, 2, [(150, 130)], start=5)  # too far away
    late = horiz(link_radius_px=60, link_max_gap_frames=3)
    walk(late, 1, [(50, 60), (52, 85)])
    walk(late, 2, [(55, 130)], start=10)  # lost too long ago
    live = horiz(link_radius_px=60, link_max_gap_frames=10)
    live.update(0, [(1, (50, 60))])
    live.update(1, [(1, (52, 85)), (2, (55, 130))])  # track 1 still visible: no hand-over
    for c in (far, late, live):
        assert (c.count_in, c.count_out) == (0, 0)


def test_count_once_ignores_back_and_forth():
    from edgecount.config import LineConfig as LC

    ln = LC("l", (0, 50), (100, 50), 2.0, count_once=True)
    c = LineCounter(ln)
    ys = [40, 60, 40, 60, 40]  # crosses four times (e.g. an ID swap near the line)
    for f, y in enumerate(ys):
        c.update(f, [(1, (50.0, float(y)))])
    assert (c.count_in + c.count_out) == 1


def test_rearm_requires_walking_away_before_counting_again():
    from edgecount.config import LineConfig as LC

    c = LineCounter(LC("l", (0, 50), (100, 50), 2.0, rearm_px=20.0))
    for f, y in enumerate([40, 60, 40, 60]):  # flips near the line: one count only
        c.update(f, [(1, (50.0, float(y)))])
    assert c.count_in + c.count_out == 1
    for f, y in enumerate([90, 40, 10, 60], start=10):  # walks 40 px away, comes back: counts again
        c.update(f, [(1, (50.0, float(y)))])
    assert c.count_in + c.count_out == 3
