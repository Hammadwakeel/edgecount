import numpy as np

from edgecount.config import LineConfig
from edgecount.counter import LineCounter
from edgecount.heads import associate_heads, virtual_foot
from edgecount.stitcher import StitchConfig, TrackletStitcher


def _feed(st, frames):
    out = []
    for f, items in frames:
        out += st.push(f, items)
    return out + st.flush()


def _walk(tid, f0, f1, y0, vy, h=100.0, emb=None):
    return {f: (tid, (50.0, y0 + vy * (f - f0)), h, emb) for f in range(f0, f1)}


def _frames(*tracks, n=60):
    return [(f, [t[f] for t in tracks if f in t]) for f in range(n)]


def test_stitcher_links_track_broken_by_occlusion():
    a = _walk(1, 0, 10, 40.0, 3.0)  # walks down 3 px/frame, lost at frame 9 (y=67)
    b = _walk(2, 20, 40, 100.0, 3.0)  # reappears at frame 20 near the extrapolated y=97
    st = TrackletStitcher(StitchConfig(delay_frames=15, max_gap_frames=30, min_dead_frames=3))
    out = _feed(st, _frames(a, b))
    gids = {g for _, items in out for g, _ in items}
    assert gids == {1} and st.links and st.links[0][:2] == (1, 2)
    # the stitched trajectory crosses y=80 once and is counted once
    c = LineCounter(LineConfig("l", (0, 80), (200, 80)))
    for f, items in out:
        c.update(f, items)
    assert (c.count_in, c.count_out) == (1, 0)


def test_stitcher_respects_motion_gate_and_gap():
    a = _walk(1, 0, 10, 40.0, 3.0)
    far = _walk(2, 20, 40, 400.0, 3.0)  # 3+ box heights away from the extrapolation
    late = _walk(3, 50, 60, 70.0, 0.0)  # gap of 40 > max_gap 30
    st = TrackletStitcher(StitchConfig(delay_frames=15, max_gap_frames=30, motion_gate=2.0, min_dead_frames=3))
    _feed(st, _frames(a, far, late))
    assert st.links == []


def test_stitcher_uses_appearance_to_pick_the_right_candidate():
    red, blue = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    a = _walk(1, 0, 10, 40.0, 3.0, emb=red)
    b1 = _walk(2, 20, 40, 100.0, 3.0, emb=blue)
    b2 = _walk(3, 20, 40, 110.0, 3.0, emb=red)  # slightly worse motion, same appearance
    st = TrackletStitcher(StitchConfig(delay_frames=15, max_gap_frames=30, min_dead_frames=3))
    _feed(st, _frames(a, b1, b2))
    assert [(x, y) for x, y, _ in st.links] == [(1, 3)]


def test_stitcher_output_is_delayed_and_complete():
    a = _walk(1, 0, 30, 40.0, 1.0)
    st = TrackletStitcher(StitchConfig(delay_frames=10, min_dead_frames=3))
    first = st.push(0, [a[0]])
    assert first == []
    out = _feed(st, _frames(a, n=30)[1:])
    assert [f for f, _ in out] == list(range(30))


def test_associate_heads_and_virtual_foot():
    bodies = np.array([[0, 0, 40, 160], [100, 20, 140, 180]], float)
    heads = np.array([[110, 22, 130, 42], [10, 2, 30, 22], [300, 300, 320, 320]], float)
    m = associate_heads(heads, bodies)
    assert m.tolist() == [1, 0, -1]
    assert virtual_foot(heads[0], bodies[1]) == (120.0, 180.0)
    assert virtual_foot(heads[2], None) == (310.0, 320 + 6.5 * 20)
    # a body box too short for the head (truncated) is ignored
    assert virtual_foot(heads[1], np.array([0, 0, 40, 30.0]))[1] == 22 + 6.5 * 20


def test_stitcher_waits_until_track_is_dead_and_revokes_revived_links():
    # a is lost for 4 frames then revived by the tracker under its own id; b is a false fragment
    a = {**_walk(1, 0, 10, 40.0, 3.0), **_walk(1, 14, 30, 82.0, 3.0)}
    b = _walk(2, 11, 13, 73.0, 3.0)
    # with a dead-time longer than the gap, a is never treated as ended: no link
    st = TrackletStitcher(StitchConfig(delay_frames=15, max_gap_frames=30, min_dead_frames=6))
    _feed(st, _frames(a, b, n=30))
    assert not st.links
    # with a too-short dead-time the link is made, then revoked when a reappears
    st = TrackletStitcher(StitchConfig(delay_frames=15, max_gap_frames=30, min_dead_frames=1, min_tracklet_frames=1))
    out = _feed(st, _frames(a, b, n=30))
    assert st.links and st.revoked == 1
    assert {g for f, items in out if f >= 14 for g, _ in items} == {1}


def test_stitcher_skips_ambiguous_links():
    a = _walk(1, 0, 10, 40.0, 3.0)
    b = _walk(2, 20, 40, 100.0, 3.0)
    c = _walk(3, 20, 40, 101.0, 3.0)  # a second candidate at almost the same place
    cfg = dict(delay_frames=15, max_gap_frames=30, min_dead_frames=3)
    st = TrackletStitcher(StitchConfig(**cfg))
    _feed(st, _frames(a, b, c))
    assert st.links
    st = TrackletStitcher(StitchConfig(**cfg, ambiguity_margin=0.2))
    _feed(st, _frames(a, b, c))
    assert not st.links


def test_tracker_drops_non_finite_rows():
    from edgecount import detector

    class _T:
        def update(self, boxes, frame):
            return [[0, 0, 10, 10, 1, 0.9, 0, 0], [np.nan, 0, 10, 10, 2, 0.9, 0, 1]]

    t = detector.Tracker.__new__(detector.Tracker)
    t._t = _T()
    det = detector.Detections(np.zeros((2, 4)), np.ones(2), np.zeros(2), object())
    assert t.update(det, None)[:, 4].tolist() == [1.0]
