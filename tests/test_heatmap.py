import numpy as np
import pytest

from edgecount.config import ZoneConfig
from edgecount.heatmap import HeatmapAccumulator, ZoneMonitor, point_in_polygon


def test_accumulates_person_frames_per_cell():
    h = HeatmapAccumulator(100, 50, cell=10)
    assert h.grid.shape == (5, 10)
    h.add([(5, 5), (7, 3), (95, 45)])
    h.add([(5, 5)])
    assert h.grid[0, 0] == 3
    assert h.grid[4, 9] == 1
    assert h.grid.sum() == 4
    assert h.frames == 2


def test_out_of_frame_points_are_dropped():
    h = HeatmapAccumulator(100, 50, cell=10)
    h.add([(-1, 5), (100, 5), (50, 50), (50, -0.1)])
    assert h.grid.sum() == 0


def test_non_divisible_size_rounds_up():
    h = HeatmapAccumulator(105, 51, cell=10)
    assert h.grid.shape == (6, 11)
    h.add([(104, 50)])
    assert h.grid[5, 10] == 1


def test_empty_frame_and_normalized():
    h = HeatmapAccumulator(40, 40, cell=10)
    h.add([])
    assert not h.normalized().any()
    h.add([(1, 1), (1, 1), (35, 35)])
    n = h.normalized()
    assert n.max() == pytest.approx(1.0) and n[3, 3] == pytest.approx(0.5)


def test_decay():
    h = HeatmapAccumulator(10, 10, cell=10, decay=0.5)
    h.add([(1, 1)])
    h.add([])
    assert h.grid[0, 0] == pytest.approx(0.5)


def test_hottest_cells():
    h = HeatmapAccumulator(100, 100, cell=10)
    for _ in range(3):
        h.add([(55, 55)])
    h.add([(5, 5)])
    top = h.hottest_cells(5)
    assert top[0] == (55, 55, 3.0)
    assert len(top) == 2


@pytest.mark.parametrize("bad", [dict(width=0, height=10), dict(width=10, height=10, cell=0),
                                 dict(width=10, height=10, decay=0)])
def test_invalid_args(bad):
    with pytest.raises(ValueError):
        HeatmapAccumulator(**bad)


SQUARE = ((10, 10), (50, 10), (50, 50), (10, 50))


def test_point_in_polygon():
    assert point_in_polygon((30, 30), SQUARE)
    assert not point_in_polygon((5, 30), SQUARE)
    concave = ((0, 0), (40, 0), (40, 40), (20, 10), (0, 40))
    assert not point_in_polygon((20, 30), concave)
    assert point_in_polygon((5, 20), concave)


def test_zone_dwell_and_occupancy():
    z = ZoneMonitor(ZoneConfig("aisle", SQUARE), fps=10)
    ev = z.update(0, [(1, (30, 30)), (2, (100, 100))])
    assert [e.event for e in ev] == ["enter"] and z.occupancy == 1
    for f in range(1, 20):
        z.update(f, [(1, (30, 30))])
    ev = z.update(20, [(1, (80, 80))])
    assert ev[0].event == "exit" and ev[0].dwell_s == pytest.approx(2.0)
    assert z.occupancy == 0 and z.visits == 1 and z.mean_dwell_s == pytest.approx(2.0)


def test_zone_lost_track_times_out():
    z = ZoneMonitor(ZoneConfig("aisle", SQUARE), fps=10, max_age_frames=5)
    z.update(0, [(1, (30, 30))])
    z.update(3, [(1, (30, 30))])
    ev = z.update(9, [])  # last seen at frame 3, 6 frames ago
    assert ev and ev[0].event == "exit" and ev[0].dwell_s == pytest.approx(0.3)


def test_zone_flush():
    z = ZoneMonitor(ZoneConfig("aisle", SQUARE), fps=5)
    z.update(0, [(1, (30, 30)), (2, (20, 20))])
    ev = z.flush(10)
    assert len(ev) == 2 and all(e.dwell_s == pytest.approx(2.0) for e in ev)
    assert z.occupancy == 0


def test_render_needs_opencv():
    cv2 = pytest.importorskip("cv2")
    h = HeatmapAccumulator(64, 32, cell=8)
    h.add([(10, 10)])
    img = h.render()
    assert img.shape == (32, 64, 3) and img.dtype == np.uint8
    del cv2
