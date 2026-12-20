import numpy as np

from edgecount.fusion import FusedIdentity, RelinkConfig, Relinker


def _row(x1, y1, x2, y2, tid):
    return [x1, y1, x2, y2, tid, 0.9, 0, 0]


def test_fused_identity_survives_body_occlusion_and_rejoins_new_body_track():
    f = FusedIdentity(bind_votes=2)
    head = lambda y: np.array([_row(45, y, 55, y + 10, 7)], np.float32)  # noqa: E731
    ids = []
    for t in range(3):  # body track 1 + head track 7 bound
        items = f.update(np.array([_row(30, 10 + t, 70, 110 + t, 1)], np.float32), head(12 + t))
        ids.append(items[0][0])
    for t in range(3, 6):  # body occluded: identity continues through the head
        items = f.update(np.zeros((0, 8), np.float32), head(12 + t))
        ids.append(items[0][0])
    for t in range(6, 9):  # body re-detected as a new track 2: joins the same identity
        items = f.update(np.array([_row(30, 10 + t, 70, 110 + t, 2)], np.float32), head(12 + t))
        ids.append(items[0][0])
    assert len(set(ids)) == 1 and len(items) == 1


def test_fused_identity_never_merges_two_visible_bodies():
    f = FusedIdentity(bind_votes=1)
    bodies = np.array([_row(0, 0, 40, 100, 1), _row(100, 0, 140, 100, 2)], np.float32)
    heads = np.array([_row(15, 2, 25, 12, 5), _row(115, 2, 125, 12, 6)], np.float32)
    items = f.update(bodies, heads)
    assert len({i[0] for i in items}) == 2


def test_relinker_needs_proximity_and_appearance():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    r = Relinker(RelinkConfig(radius=0.5, max_gap_frames=10, min_similarity=0.8))
    r.process(0, [(1, (100.0, 100.0), 100.0, a)])
    out = r.process(3, [(2, (110.0, 100.0), 100.0, a)])  # close, same look: takes id 1
    assert out[0][0] == 1
    out = r.process(6, [(3, (300.0, 100.0), 100.0, a)])  # far away: new id
    assert out[0][0] == 3
    out = r.process(9, [(4, (300.0, 100.0), 100.0, b)])  # id 3 lost, close but different look
    assert out[0][0] == 4


def test_relinker_never_emits_an_identity_twice():
    a = np.array([1.0, 0.0])
    r = Relinker(RelinkConfig(radius=1.0, max_gap_frames=10, min_similarity=0.5))
    r.process(0, [(1, (100.0, 100.0), 100.0, a)])
    r.process(2, [(2, (105.0, 100.0), 100.0, a)])  # 2 -> 1
    r.process(4, [(3, (110.0, 100.0), 100.0, a)])  # 3 -> 1 (2 lost)
    out = r.process(5, [(1, (100.0, 100.0), 100.0, a), (3, (110.0, 100.0), 100.0, a)])
    assert len({o[0] for o in out}) == 2
