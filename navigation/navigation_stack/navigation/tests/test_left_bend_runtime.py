"""Recorded-map equivalence and deterministic worker/intent deadline checks.

The portable field fixture is a FINAL map, not the scan history at the bend.
All-NaN scans deliberately add no evidence: these are computation/status tests,
not live sensor acceptance or a claim of continuous validity on the robot.
The reference is the pre-optimization entrance-apron A* definition. No measured
wall-clock duration is used as a pass criterion.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/navi_intent_ros'))
import test_planner_publication_cost as callbacks
from benchmark_observed_field import read_profile, restore_mission
from navi_intent_core.exploration import occupancy, types, turn_return
from navi_intent_core.exploration import continuous_mission as cm
from navi_intent_core.exploration import LaserScan2D, Pose2D
from navi_intent_core.exploration.planning import astar_path
from navi_intent_ros.intent_core import IntentConfig, IntentEngine, Pose

FIXTURE = ROOT / 'tests/fixtures/navi_left_bend_20261103_final.npz'
POSES = ROOT / 'tests/fixtures/navi_left_bend_20261103_poses.jsonl'


def original_entrance_apron(self, point, snapshot, mask, **unused_context):
    """Frozen c81041be behavior; retain the original per-goal A* tie order."""
    progress = ((point[0]-self._home[0])*math.cos(self._initial_yaw)
                +(point[1]-self._home[1])*math.sin(self._initial_yaw))
    if progress >= -.5:
        return False
    start = snapshot.world_to_cell(self.last_pose_xy_yaw[:2])
    goal = snapshot.world_to_cell(point)
    if start is None or goal is None or not mask[start] or not mask[goal]:
        return False
    cells = astar_path(mask, start, goal, snapshot.resolution_m)
    if not len(cells):
        return False
    points = cm.path_to_world(snapshot, cells)
    near_home = np.flatnonzero(np.linalg.norm(points-np.asarray(self._home), axis=1) <= .5)
    if not len(near_home) or near_home[-1]+1 >= len(points):
        return False
    departure = points[near_home[-1]+1]-np.asarray(self._home)
    yaw = math.atan2(departure[1], departure[0])
    return abs(cm.angle_error(yaw, self._initial_yaw)) >= math.radians(120.)


def behavior(explorer, decision):
    return dict(state=decision.state.value, reason=decision.reason,
        stop=decision.should_stop, mode=decision.motion_mode,
        target_yaw=decision.target_yaw_rad, yaw_tolerance=decision.target_yaw_tolerance_rad,
        direction=decision.turn_direction, waypoint=decision.waypoint_xy,
        path=np.asarray(decision.path_xy).tolist(), selected=explorer._selected_id,
        ledger=deepcopy(explorer._ledger), commitment=deepcopy(explorer._branch_commitment),
        returning=explorer._auto_return, explicit_return=explorer._explicit_return)


class RecordedWorker:
    """Actual adapter methods/worker; transport and time are deterministic."""
    def fail(self, message):
        raise AssertionError(message)

    def __init__(self, explorer, pose, source_stamp):
        callbacks.PlannerPublicationTests.setUp(self)
        self.source_stamp = source_stamp
        self.pose = pose
        self.now = source_stamp+.05
        self.node._explorer = explorer
        explorer._clock = self.monotonic
        self.node._lookup_pose = lambda message: self.pose
        self.node._convert_scan = lambda message, stamp: LaserScan2D(
            np.full(360, np.nan), np.deg2rad(np.arange(-180., 180.)), 8., stamp)
        self.node._entry_distance_m = explorer.config.entry_distance_m
        for name in ('_map_publisher', '_path_publisher', '_waypoint_publisher', '_local_goal_publisher'):
            getattr(self.node, name).get_subscription_count = lambda: 0
        self.engine = IntentEngine(IntentConfig(max_speed_mps=.05, max_yaw_rate_rps=.1,
            max_plan_age_s=.8, max_pose_age_s=.5, max_route_age_s=15.))

    def monotonic(self):
        return 1000.+(self.now-self.source_stamp)

    def advice(self, status):
        self.engine.ingest(status, self.monotonic())
        return self.engine.sample(self.now, self.monotonic(),
            Pose(self.pose.x, self.pose.y, self.pose.yaw, self.now))

    def step(self, elapsed):
        stamp = self.source_stamp+elapsed
        self.now = stamp+.05
        self.node._last_pose_stamp_s = stamp
        ns = round(stamp*1e9)
        message = NS(header=NS(frame_id='base_link', stamp=NS(
            sec=ns//1_000_000_000, nanosec=ns%1_000_000_000)))
        self.node._scan_callback(message)
        assert self.node._worker.run_one()
        status = json.loads(self.messages[-1].data)
        advice = self.advice(status)
        # Use the same invalid->inactive feedback which exposed prior stalls.
        self.node._worker.submit_control('control_active', bool(advice['valid']))
        assert self.node._worker.run_one()
        return status, advice


class LeftBendRecordedRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not FIXTURE.is_file() or not POSES.is_file():
            raise unittest.SkipTest('Portable left-bend final NPZ and pose fixture are required.')
        with np.load(FIXTURE, allow_pickle=False) as raw:
            cls.raw = {key: raw[key].copy() for key in raw.files}
        cls.metadata = json.loads(str(cls.raw['metadata_json']))
        cls.mission = cls.metadata['mission']
        cls.poses = [json.loads(line) for line in POSES.read_text('utf8').splitlines() if line.strip()]
        cls.poses = [pose for pose in cls.poses if pose['stamp_s'] <= cls.metadata['scan_stamp_s']]
        cls.profile = read_profile(ROOT.parent / 'profiles/continuous_explore.yaml')
        cls.pose = Pose2D(*cls.mission['last_pose_xy_yaw'])

    def explorer(self, reference=False):
        modules = dict(types=types, continuous_mission=cm, turn_return=turn_return, occupancy=occupancy)
        explorer = restore_mission(modules, self.raw, self.mission, self.poses, self.profile)
        explorer._branch_commitment = deepcopy(self.mission['branch_commitment'])
        if reference:
            explorer._leaves_home_backwards = MethodType(original_entrance_apron, explorer)
        self.assertEqual(len(explorer._actual_trail), self.mission['recorded_actual_pose_count'])
        return explorer

    def assert_evidence_unchanged(self, explorer):
        np.testing.assert_array_equal(explorer.grid._log_odds, self.raw['log_odds'])
        np.testing.assert_array_equal(explorer.grid._observed, self.raw['observed'])
        self.assertEqual(explorer.grid.origin_xy, tuple(self.raw['origin_xy']))

    def test_portable_fixture_preserves_original_recording_and_geometry(self):
        self.assertEqual(hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
            'eb89e1b98d1b9de7f864b6ecc62ad9b8b9e270755dfa18deeeba2e991cee5308')
        self.assertEqual(hashlib.sha256(POSES.read_bytes()).hexdigest(),
            '7c956caafab59d66a707b326f8bdd28dcad2acb9f5743832d4820980f4ecbefe')
        explorer = self.explorer()
        self.assertEqual(explorer.config.traversability.robot_radius_m, .20)
        self.assertTrue(explorer.continuous_config.oriented_footprint_enabled)
        self.assertEqual(explorer.continuous_config.footprint_length_m, .40)
        self.assertEqual(explorer.continuous_config.footprint_width_m, .30)
        self.assertEqual(explorer.config.traversability.safety_margin_m, .01)
        self.assertEqual(explorer._selected_id, 'route_42')
        self.assertEqual(len(explorer._ledger), 43)
        self.assertEqual(len(explorer._pending()), 21)

    def test_whole_ledger_and_chosen_route_equal_original_per_goal_astar(self):
        outputs = []
        for reference in (True, False):
            explorer = self.explorer(reference)
            snapshot, mask, inflated = explorer._global_layers()
            explorer._refresh_ledger(self.pose, snapshot, mask, inflated=inflated)
            decision = explorer._choose_pending(self.pose, snapshot, mask)
            self.assertIsNotNone(decision)
            self.assertFalse(decision.should_stop)
            self.assertEqual(explorer._selected_id, 'route_42')
            outputs.append(behavior(explorer, decision))
            self.assert_evidence_unchanged(explorer)
        self.assertEqual(outputs[0], outputs[1])

    def test_full_worker_updates_across_refreshes_preserve_validity_and_branch_obligations(self):
        harnesses = [RecordedWorker(self.explorer(reference), self.pose,
            self.metadata['scan_stamp_s']) for reference in (True, False)]
        original_pending = {item['id'] for item in self.mission['branch_ledger']
                            if item['status'] == 'pending'}
        # Less than the deployed four-second motion-stall threshold: stationary
        # pose here isolates computation/freshness, not movement progress.
        for index in range(25):
            results = []
            for harness in harnesses:
                status, advice = harness.step(index*.1)
                self.assertTrue(advice['valid'], advice['reason'])
                self.assertTrue(harness.node._explorer.control_active)
                self.assertTrue(status['route_revalidated'])
                self.assertAlmostEqual(status['revalidation_stamp_s'],
                    self.metadata['scan_stamp_s']+index*.1, places=6)
                self.assertEqual(status['revalidation_stamp_s'], status['revalidation_pose_stamp_s'])
                self.assertEqual(status['selected_branch_id'], 'route_42')
                self.assertFalse(status['continuous_returning_home'])
                explorer = harness.node._explorer
                self.assertTrue(original_pending <= {item['id'] for item in explorer._ledger
                    if item['status'] in ('pending', 'deferred')})
                self.assert_evidence_unchanged(explorer)
                results.append(behavior(explorer, explorer._decision))
            self.assertEqual(results[0], results[1])
        for harness in harnesses:
            self.assertGreaterEqual(harness.node._explorer._planning_metrics['ledger_refreshes'], 3)

    def test_overrun_expires_without_heartbeat_renewal_and_next_fresh_scan_recovers(self):
        explorer = self.explorer()
        harness = RecordedWorker(explorer, self.pose, self.metadata['scan_stamp_s'])
        _, first = harness.step(0.)
        self.assertTrue(first['valid'])
        first_status = harness.messages[-1].data
        obligations = deepcopy(explorer._ledger)
        original_refresh = explorer._refresh_ledger
        heartbeat_advice = []

        def delayed_refresh(*args, **kwargs):
            result = original_refresh(*args, **kwargs)
            harness.now += .928  # Recorded hotspot duration; deterministic, no sleep.
            harness.node._publish_last_status()
            self.assertEqual(harness.messages[-1].data, first_status)
            heartbeat_advice.append(harness.advice(json.loads(harness.messages[-1].data)))
            return result

        with patch.object(explorer, '_refresh_ledger', side_effect=delayed_refresh):
            expired, advice = harness.step(.1)
        self.assertEqual(expired['state'], 'result_expired')
        self.assertFalse(advice['valid'])
        self.assertFalse(explorer.control_active)
        self.assertFalse(heartbeat_advice[0]['valid'])
        self.assertEqual(heartbeat_advice[0]['reason'], 'route_revalidation_stale_or_invalid')
        self.assertEqual((advice['vx_mps'], advice['wz_rps']), (0., 0.))
        self.assertEqual(explorer._ledger, obligations)
        resumed, advice = harness.step(1.2)
        self.assertTrue(advice['valid'], advice['reason'])
        self.assertEqual(resumed['selected_branch_id'], 'route_42')
        self.assertFalse(resumed['continuous_returning_home'])
        self.assertTrue(explorer.control_active)
        self.assert_evidence_unchanged(explorer)


if __name__ == '__main__':
    unittest.main()
