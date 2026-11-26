"""Independent junction regressions; synthetic observations, never robot calls.

The side-junction fixtures feed an empty real occupancy mapper only ray scans.
The smaller exact-geometry cases explicitly use recorded occupancy snapshots
to isolate state transitions and physical-disk constraints; they are not
represented as perception tests. NAVI_REGRESSION_CORE_ROOT permits the same
tests to run against the preceding release without editing either release.
"""
from dataclasses import replace
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = Path(os.environ.get('NAVI_REGRESSION_CORE_ROOT', str(ROOT)))
sys.path.insert(0, str(CORE_ROOT / 'src/navi_intent_ros'))
from navi_intent_core.exploration import (
    ExplorerConfig, GridMapSnapshot, LaserScan2D, Pose2D, FREE, UNKNOWN, OCCUPIED,
    OccupancyMapConfig, PlannerConfig, TraversabilityConfig)
from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer
from navi_intent_core.exploration.turn_return import TurnReturnExplorer
from navi_intent_core.exploration.types import ExplorationDecision, ExplorationState
from navi_intent_ros.intent_core import IntentConfig, IntentEngine, Pose


REPORTS = []


def snapshot(cells, resolution, origin):
    return GridMapSnapshot(np.where(cells == FREE, .1, np.where(cells == OCCUPIED, .9, .5)),
        cells != UNKNOWN, cells, resolution, origin)


def config(resolution=.05):
    return ExplorerConfig(map=OccupancyMapConfig(resolution_m=resolution,
        size_x_m=8., size_y_m=8., center_xy=(0., 0.)),
        traversability=TraversabilityConfig(robot_radius_m=.25, safety_margin_m=.01),
        planner=PlannerConfig(waypoint_lookahead_m=.45, waypoint_reached_m=.15,
            minimum_waypoint_distance_m=.25, replan_interval_updates=5),
        bootstrap_scans=1, entry_distance_m=0., exit_detection_enabled=False,
        return_home_enabled=True)


class Clock:
    t = 0.
    def __call__(self):
        return self.t


class RecordedBase:
    """A recorded-map state fixture, retaining the real supervisor/geometry."""
    def __init__(self, value):
        self.config = config(value.resolution_m)
        self.value = value
        self.grid = self
        self.scan_count = 0
        self.mission_phase = 'exploring'
    def snapshot(self):
        return self.value
    def _planning_snapshot(self):
        return self.value
    @property
    def known_fraction(self):
        return self.value.known_fraction
    def update_scan(self, pose, scan):
        self.scan_count += 1
    def update(self, pose, scan, upper_open_fraction=None):
        self.update_scan(pose, scan)
        return ExplorationDecision(ExplorationState.FAILED, None, np.empty((0, 2)),
            0, self.known_fraction, True, 'recorded_route_unavailable', 0.)
    def mission_metadata(self):
        return {'mission_phase': self.mission_phase}


class Junction:
    """Independent physical L junction; ray caster alone owns its full grid."""
    def __init__(self, sign=1):
        self.sign = sign
        resolution, origin = .025, (-2., -2.)
        rows, cols = np.indices((160, 160))
        x, y = origin[0]+(cols+.5)*resolution, origin[1]+(rows+.5)*resolution
        free = (((x >= -1.8) & (x < .35) & (np.abs(y) < .45)) |
                ((x >= -.45) & (x < .35) & (sign*y >= 0.) & (sign*y < 1.8)))
        self.value = snapshot(np.where(free, FREE, OCCUPIED).astype(np.int8), resolution, origin)
        self.obstacles = np.column_stack((x[~free], y[~free]))
        self.angles = np.deg2rad(np.arange(-180., 180.))
        self.visible = np.abs(self.angles) <= math.pi/2.
        self.distances = np.arange(.025, 4.001, .0125)
        self.bx = np.cos(self.angles[self.visible])[:, None]*self.distances
        self.by = np.sin(self.angles[self.visible])[:, None]*self.distances
    def scan(self, pose, stamp):
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        x, y = pose.x+c*self.bx-s*self.by, pose.y+s*self.bx+c*self.by
        col = np.floor((x-self.value.origin_xy[0])/self.value.resolution_m).astype(int)
        row = np.floor((y-self.value.origin_xy[1])/self.value.resolution_m).astype(int)
        inside = (row >= 0) & (col >= 0) & (row < 160) & (col < 160)
        hits = np.ones(row.shape, dtype=bool)
        hits[inside] = self.value.classification[row[inside], col[inside]] == OCCUPIED
        found = hits.any(axis=1)
        observed = np.full(len(self.bx), np.inf)
        observed[found] = self.distances[np.argmax(hits[found], axis=1)]
        ranges = np.full(len(self.angles), np.nan)
        ranges[self.visible] = observed
        return LaserScan2D(ranges, self.angles, 4., stamp)
    def physical_reserve(self, point, radius=.25):
        gaps = np.maximum(np.abs(self.obstacles-np.asarray(point))-.0125, 0.)
        return float(np.linalg.norm(gaps, axis=1).min())-radius


def intent(engine, explorer, result, pose, t):
    metadata, stamp = explorer.mission_metadata(False), 100.+t
    engine.ingest(dict(state=result.state.value, reason=result.reason, should_stop=result.should_stop,
        scan_stamp_s=stamp, global_plan_stamp_s=metadata['global_plan_stamp_s'],
        route_revalidated=metadata['route_revalidated'], revalidation_stamp_s=metadata['revalidation_stamp_s'],
        revalidation_pose_stamp_s=stamp, global_frame='odom', base_frame='base_link',
        decision_pose_xy_yaw=[pose.x, pose.y, pose.yaw], waypoint_xy=result.waypoint_xy,
        motion_mode=result.motion_mode, target_yaw_rad=result.target_yaw_rad,
        target_yaw_tolerance_rad=result.target_yaw_tolerance_rad, turn_direction=result.turn_direction), t)
    return engine.sample(stamp, t, Pose(pose.x, pose.y, pose.yaw, stamp))


def move(pose, v, w, dt=.1):
    if abs(w) > 1.e-12:
        x = pose.x+v/w*(math.sin(pose.yaw+w*dt)-math.sin(pose.yaw))
        y = pose.y+v/w*(-math.cos(pose.yaw+w*dt)+math.cos(pose.yaw))
    else:
        x, y = pose.x+v*dt*math.cos(pose.yaw), pose.y+v*dt*math.sin(pose.yaw)
    return Pose2D(x, y, math.atan2(math.sin(pose.yaw+w*dt), math.cos(pose.yaw+w*dt)))


def engine():
    return IntentEngine(IntentConfig(max_speed_mps=.05, max_yaw_rate_rps=.1,
        goal_tolerance_m=.05, slowdown_distance_m=.25))


class JunctionGeometryRegressionTests(unittest.TestCase):
    def make(self, base):
        clock = Clock()
        ex = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False,
            known_unvisited_routes_enabled=False), clock)
        return ex, clock

    def seeded_waiting_junction(self, sign):
        scene, base, pose = Junction(sign), TurnReturnExplorer(config()), Pose2D(0., 0., 0.)
        self.assertFalse(np.any(base.grid.snapshot().observed))
        # Real scan fusion only: the planner is never given the physical grid.
        for index in range(20):
            base.grid.update_scan(pose, scene.scan(pose, 98.+.1*index))
        observed = base.grid.snapshot()
        self.assertEqual(observed.classification[observed.world_to_cell((-.2, 0.))], UNKNOWN)
        goal = (.025, sign*.9)
        self.assertEqual(observed.classification[observed.world_to_cell(goal)], FREE)
        ex, clock = self.make(base)
        ex._add_branch('old_unavailable', (.7, 0.), 'observed_frontier')
        ex._add_branch('observed_side', goal, 'observed_frontier')
        ex._selected_id = 'old_unavailable'
        ex._last_refresh = math.inf  # Isolate already recorded task lifecycle.
        ex._phase = 'waiting'
        ex._phase_origin = (0., 0., 0.)
        ex._recovery_due_to_block = True
        return ex, clock, scene, pose

    def observed_side_case(self, sign):
        ex, clock, scene, pose = self.seeded_waiting_junction(sign)
        output, reasons, modes, selected = engine(), set(), set(), set()
        minimum, first_turn, first_translation = scene.physical_reserve((0., 0.)), None, None
        for index in range(600):
            clock.t = index*.1
            result = ex.update(pose, scene.scan(pose, 100.+clock.t))
            advice = intent(output, ex, result, pose, clock.t)
            reasons.add(result.reason)
            modes.add(result.motion_mode)
            selected.add(ex.mission_metadata(False).get('selected_branch_id'))
            if first_turn is None and abs(advice['wz_rps']) > .01:
                first_turn = math.copysign(1., advice['wz_rps'])
            if first_translation is None and advice['vx_mps'] > 1.e-5:
                first_translation = clock.t
            pose = move(pose, advice['vx_mps'], advice['wz_rps'])
            minimum = min(minimum, scene.physical_reserve((pose.x, pose.y)))
            if minimum < 0. or sign*pose.y >= .35:
                break
        record = dict(case='observed_left' if sign > 0 else 'observed_right',
            sensor_scope='empty real map plus forward 180-degree synthetic ray scans',
            physical_map_fed_to_planner=False, final_pose=[pose.x, pose.y, pose.yaw],
            first_turn_sign=first_turn, minimum_physical_disk_reserve_m=minimum,
            reasons=sorted(reasons), motion_modes=sorted(modes), selected_ids=sorted(x for x in selected if x),
            frames=index+1, simulated_s=clock.t, first_translation_s=first_translation,
            physical_radius_m=ex.config.traversability.robot_radius_m,
            safety_margin_m=ex.config.traversability.safety_margin_m)
        REPORTS.append(record)
        self.assertGreaterEqual(minimum, 0., record)
        self.assertNotIn('back_up', modes, record)
        self.assertEqual(ex.config.traversability.robot_radius_m, math.hypot(.2, .15))
        self.assertEqual(first_turn, float(sign), record)
        self.assertGreaterEqual(sign*pose.y, .35, record)
        self.assertIn('observed_side', selected, record)
        old = next(item for item in ex.mission_metadata()['branch_ledger'] if item['id'] == 'old_unavailable')
        self.assertNotEqual(old['status'], 'visited')

    def test_waiting_reselects_observed_left_route_after_old_target_fails(self):
        self.observed_side_case(1)

    def test_waiting_reselects_observed_right_route_after_old_target_fails(self):
        self.observed_side_case(-1)

    def escape_case(self, sign, wall_column=51):
        # .2625 m wall distance leaves the real .25 disk and .01 execution
        # reserve intact, yet the grid's conservative half-diagonal inflates
        # the start. A 90-degree route preserves then increases clearance.
        cells = np.full((81, 81), FREE, dtype=np.int8)
        cells[20:41, wall_column:wall_column+4] = OCCUPIED
        cells[:, :40] = UNKNOWN  # The occluded rear is not an alternative exit.
        if sign < 0:
            cells = cells[::-1].copy()
        value = snapshot(cells, .025, (-1.0125, -1.0125))
        base = RecordedBase(value)
        ex, clock = self.make(base)
        pose, output, reasons, modes = Pose2D(0., 0., 0.), engine(), set(), set()
        occupied = np.argwhere(cells == OCCUPIED)
        centers = np.column_stack((value.origin_xy[0]+(occupied[:, 1]+.5)*.025,
                                   value.origin_xy[1]+(occupied[:, 0]+.5)*.025))
        def reserve(p):
            gap = np.maximum(np.abs(centers-np.array([p.x, p.y]))-.0125, 0.)
            return float(np.linalg.norm(gap, axis=1).min())-.25
        minimum = reserve(pose)
        first, first_translation = None, None
        for index in range(400):
            clock.t = index*.1
            scan = LaserScan2D(np.full(181, np.nan), np.linspace(-math.pi/2, math.pi/2, 181), 4., 100.+clock.t)
            result = ex.update(pose, scan)
            advice = intent(output, ex, result, pose, clock.t)
            reasons.add(result.reason)
            modes.add(result.motion_mode)
            first = first or result
            if first_translation is None and advice['vx_mps'] > 1.e-5:
                first_translation = clock.t
            pose = move(pose, advice['vx_mps'], advice['wz_rps'])
            minimum = min(minimum, reserve(pose))
            if sign*pose.y >= .08 or minimum < 0.:
                break
        record = dict(case=('left' if sign > 0 else 'right')+'_soft_inflation_escape',
            sensor_scope='explicit recorded occupancy geometry, not a perception test',
            final_pose=[pose.x, pose.y, pose.yaw], first_reason=first.reason,
            reasons=sorted(reasons), modes=sorted(modes), minimum_physical_disk_reserve_m=minimum,
            physical_radius_m=base.config.traversability.robot_radius_m, safety_margin_m=.01,
            map_resolution_m=.025, rear_cells_unobserved=True, frames=index+1,
            simulated_s=clock.t, first_translation_s=first_translation)
        REPORTS.append(record)
        return record, ex

    def test_observed_left_short_escape_keeps_quarter_metre_disk(self):
        record, ex = self.escape_case(1)
        self.assertGreaterEqual(record['minimum_physical_disk_reserve_m'], 0., record)
        self.assertGreaterEqual(record['final_pose'][1], .08, record)
        self.assertNotIn('back_up', record['modes'])
        self.assertEqual(ex.config.traversability.robot_radius_m, .25)

    def test_observed_right_short_escape_keeps_quarter_metre_disk(self):
        record, ex = self.escape_case(-1)
        self.assertGreaterEqual(record['minimum_physical_disk_reserve_m'], 0., record)
        self.assertLessEqual(record['final_pose'][1], -.08, record)
        self.assertNotIn('back_up', record['modes'])
        self.assertEqual(ex.config.traversability.robot_radius_m, .25)

    def test_unknown_rear_is_not_promoted_or_used_for_automatic_reverse(self):
        cells = np.full((80, 80), UNKNOWN, dtype=np.int8)
        cells[35:45, 40:47] = FREE
        cells[35:45, 47:49] = OCCUPIED
        ex, clock = self.make(RecordedBase(snapshot(cells, .05, (-2., -2.))))
        pose, output = Pose2D(.025, .025, 0.), engine()
        for index in range(80):
            clock.t = index*.5
            result = ex.update(pose, LaserScan2D(np.full(181, np.nan),
                np.linspace(-math.pi/2, math.pi/2, 181), 4., 100.+clock.t))
            self.assertNotEqual(result.motion_mode, 'back_up')
            advice = intent(output, ex, result, pose, clock.t)
            self.assertGreaterEqual(advice['vx_mps'], 0.)
            if result.waypoint_xy is not None:
                self.assertGreaterEqual(result.waypoint_xy[0], 0.)
        self.assertEqual(ex.grid.snapshot().classification[40, 39], UNKNOWN)
        self.assertEqual(ex.config.traversability.robot_radius_m, .25)
        REPORTS.append(dict(case='unknown_rear', frames=80, final_reason=result.reason,
            rear_cell_classification=int(ex.grid.snapshot().classification[40, 39]), no_reverse=True))

    def test_a_wall_inside_physical_disk_cannot_be_excused_by_side_clearance(self):
        cells = np.full((81, 81), FREE, dtype=np.int8)
        cells[20:41, 50:54] = OCCUPIED  # Wall starts x=.2375, inside the .25 disk.
        cells[:, :40] = UNKNOWN
        ex, clock = self.make(RecordedBase(snapshot(cells, .025, (-1.0125, -1.0125))))
        pose, output = Pose2D(0., 0., 0.), engine()
        for index in range(20):
            clock.t = index*.5
            result = ex.update(pose, LaserScan2D(np.full(181, np.nan),
                np.linspace(-math.pi/2, math.pi/2, 181), 4., 100.+clock.t))
            advice = intent(output, ex, result, pose, clock.t)
            self.assertTrue(result.should_stop)
            self.assertEqual((advice['vx_mps'], advice['wz_rps']), (0., 0.))
            self.assertEqual(ex.config.traversability.robot_radius_m, .25)
        REPORTS.append(dict(case='preexisting_physical_disk_intersection',
            sensor_scope='recorded invalid starting geometry; rejection test',
            initial_wall_distance_m=.2375, physical_radius_m=.25, rejected_motion=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    sources = ('continuous_mission.py', 'forward_escape.py')
    hashes = {name: hashlib.sha256((CORE_ROOT/'src/navi_intent_ros/navi_intent_core/exploration'/name).read_bytes()).hexdigest()
              for name in sources}
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    report = dict(core_root=str(CORE_ROOT), source_sha256=hashes, tests_run=result.testsRun,
        success=result.wasSuccessful(), failures=[dict(test=str(test), traceback=error) for test, error in result.failures],
        errors=[dict(test=str(test), traceback=error) for test, error in result.errors], scenarios=REPORTS,
        limitations=['No ROS, BPX SDK, real radar, FAST-LIO drift, TF transport or body dynamics tested.',
            'Sensor cases receive only synthetic front-half rays; recorded-map geometry cases are labeled separately.'])
    report['source_sha256_end'] = {name: hashlib.sha256((CORE_ROOT/'src/navi_intent_ros/navi_intent_core/exploration'/name).read_bytes()).hexdigest()
                                    for name in sources}
    report['source_unchanged_during_run'] = hashes == report['source_sha256_end']
    report['success'] &= report['source_unchanged_during_run']
    if args.report:
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    raise SystemExit(0 if report['success'] else 1)
