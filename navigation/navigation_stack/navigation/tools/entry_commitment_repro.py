"""Deterministic stationary-preview regression; test map, no ROS or hardware."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.root/'navigation/tests'))
    from test_continuous_mission import Base, Clock, frame
    from navi_intent_core.exploration import Pose2D
    from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer
    base, clock = Base(), Clock()
    base.config = replace(base.config, entry_distance_m=.5)
    ex = ContinuousExplorer(base, ContinuousConfig(startup_min_scans=1,
        known_unvisited_routes_enabled=False), clock)
    ex.set_control_active(False)
    ex._add_branch('side', (.05, .45), 'frontier')
    ex._add_branch('rear', (-.35, -.05), 'frontier')
    ex._last_refresh = 1.e6  # Preserve exact same pre-existing test ledger.
    observations = []
    for index in range(5):
        clock.t = index*.1
        if index == 3:
            ex.set_control_active(True)
        result = ex.update(Pose2D(0., 0., 0.), frame(100.+clock.t))
        observations.append(dict(t=clock.t, active=ex.control_active,
            pose=[0., 0., 0.], reason=result.reason, waypoint=result.waypoint_xy,
            selected_branch=ex._selected_id))
    source = args.root/'navigation/src/navi_intent_ros/navi_intent_core/exploration/continuous_mission.py'
    report = dict(scope=__doc__, root=str(args.root), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        preserved_inward_commitment=all(item['reason'] == 'continuous_entry_tracking'
            and item['waypoint'][0] > .2 and abs(item['waypoint'][1]) < .15 for item in observations),
        ledger_ids=[item['id'] for item in ex._ledger], observations=observations)
    args.output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
