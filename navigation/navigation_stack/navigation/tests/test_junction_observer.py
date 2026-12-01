import math
from dataclasses import replace

import numpy as np

from test_continuous_mission import Base, Clock, ContinuousExplorer, Pose2D, frame


def observe(explorer, stamp, exits, yaw=0, missing=False):
    angles = np.radians(np.arange(360) + .5)
    world = np.degrees(angles) + yaw
    ranges = np.ones(360)
    for bearing in exits:
        ranges[abs((world - bearing + 180) % 360 - 180) < 20] = 3
    if missing:
        ranges[:30] = np.nan
    scan = replace(frame(stamp), angles_rad=angles, ranges_m=ranges)
    explorer.update(Pose2D(0, 0, math.radians(yaw)), scan)
    return explorer.mission_metadata()


def test_two_similar_junctions_separated_by_corridor():
    explorer = ContinuousExplorer(Base(), clock=Clock())
    explorer.set_control_active(True)
    junction = (0, 90, 180)
    for stamp in (1, 2, 3):
        result = observe(explorer, stamp, junction)
    assert result['junction_passages'] == 1
    assert result['last_junction_exit_bearings_deg'] == (180, 0, 90)
    for stamp in range(4, 8):
        assert observe(explorer, stamp, junction, yaw=180)['junction_passages'] == 1
    for stamp in range(8, 11):
        observe(explorer, stamp, (0, 180))
    for stamp in range(11, 14):
        result = observe(explorer, stamp, junction, yaw=180)
    assert result['junction_passages'] == 2
    assert result['last_junction_exit_bearings_deg'] == (0, 90, 180)


def test_duplicate_and_incomplete_scans_cannot_confirm():
    explorer = ContinuousExplorer(Base(), clock=Clock())
    explorer.set_control_active(True)
    for stamp, missing in [(1, False), (1, False), (1, False), (2, True),
                           (3, False), (4, False)]:
        assert observe(explorer, stamp, (0, 90, 180), missing=missing)['junction_passages'] == 0
