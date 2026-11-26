"""Real continuous-planner turns must pass the matching intent session gate."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/navi_intent_ros'))
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer
from navi_intent_core.exploration.types import UNKNOWN, ExplorationDecision, ExplorationState
from navi_intent_ros.intent_core import IntentEngine, Pose
from test_continuous_mission import Base, Clock, frame, snapshot


class TurnSessionStampTests(unittest.TestCase):
    def make_explorer(self, *, active=False, unknown=False, turn=False):
        clock = Clock()
        value = snapshot(np.full((70, 90), UNKNOWN, dtype=np.int8)) if unknown else None
        explorer = ContinuousExplorer(Base(value), ContinuousConfig(
            known_unvisited_routes_enabled=False, startup_gate_enabled=False), clock)
        if not active or turn:
            explorer.base.output = self.turn_decision()
        explorer.set_control_active(active)
        return explorer, clock

    def turn_decision(self):
        # Fixed recovery sweeps were removed. Mission-directed return turns
        # still pass through the same real ContinuousExplorer status producer.
        return ExplorationDecision(ExplorationState.TRACK, (1., .05),
            np.empty((0, 2)), 0, 1., False, 'mission_return_turn', 0.,
            'turn_in_place', 1., .05, 1)

    def publish(self, explorer, stamp=100.1, decision_id=1):
        decision = explorer.update(Pose2D(1., .05, 0.), frame(stamp))
        # This is the exploration_node status envelope: the real producer's
        # metadata is combined with decision fields, scan pose and session.
        payload = dict(explorer.mission_metadata(include_ledger=False),
            state=decision.state.value, reason=decision.reason,
            should_stop=decision.should_stop, motion_mode=decision.motion_mode,
            waypoint_xy=None if decision.waypoint_xy is None else list(decision.waypoint_xy),
            target_yaw_rad=decision.target_yaw_rad,
            target_yaw_tolerance_rad=decision.target_yaw_tolerance_rad,
            turn_direction=decision.turn_direction,
            global_frame='odom', base_frame='base_link', scan_stamp_s=stamp,
            revalidation_pose_stamp_s=stamp, session_scan_not_before_s=100.,
            navigation_session_id='nav-current', localization_session_id='lio-current',
            localization_session_started_s=100., session_acknowledged=True,
            decision_id=decision_id)
        # Exercise the explicit JSON null that caused the production failure.
        return json.loads(json.dumps(payload))

    def sample(self, payload, *, now=100.1, pose_stamp=None):
        engine = IntentEngine()
        engine.ingest(payload, 10.)
        return engine.sample(now, 10., Pose(1., .05, 0., now if pose_stamp is None else pose_stamp))

    def assert_blocked(self, payload, expected, **kwargs):
        out = self.sample(payload, **kwargs)
        self.assertFalse(out['valid'])
        self.assertEqual(out['reason'], expected)
        self.assertEqual((out['vx_mps'], out['vy_mps'], out['wz_rps']), (0., 0., 0.))

    def test_mission_turn_preview_with_null_revalidation_is_current(self):
        explorer, clock = self.make_explorer()
        for index in range(3):
            with self.subTest(frame=index):
                stamp = 100.1 + index*.1
                clock.t = index*.1
                payload = self.publish(explorer, stamp, index+1)
                self.assertEqual(payload['reason'], 'mission_return_turn')
                self.assertFalse(payload['route_revalidated'])
                self.assertIsNone(payload['revalidation_stamp_s'])
                self.assertEqual(payload['global_plan_stamp_s'], stamp)
                out = self.sample(payload, now=stamp)
                self.assertTrue(out['valid'], out['reason'])
                self.assertEqual(out['motion_mode'], 'turn_in_place')
                self.assertGreater(out['wz_rps'], 0.)

    def test_active_mission_turn_with_null_revalidation_is_current(self):
        explorer, _ = self.make_explorer(active=True, turn=True)
        payload = self.publish(explorer)
        self.assertEqual(payload['motion_mode'], 'turn_in_place')
        self.assertFalse(payload['route_revalidated'])
        self.assertIsNone(payload['revalidation_stamp_s'])
        out = self.sample(payload)
        self.assertTrue(out['valid'], out['reason'])
        self.assertGreater(out['wz_rps'], 0.)

    def test_forward_route_to_mission_turn_uses_scan_after_revalidation_is_cleared(self):
        explorer, clock = self.make_explorer(active=True)
        initial = self.publish(explorer)
        self.assertEqual(initial['motion_mode'], 'track')
        self.assertTrue(initial['route_revalidated'])
        self.assertTrue(self.sample(initial)['valid'])
        explorer._cancel_recovery()
        explorer.base.output = self.turn_decision()
        clock.t = 4.1
        turn = self.publish(explorer, 100.2, 2)
        self.assertEqual(turn['motion_mode'], 'turn_in_place')
        self.assertFalse(turn['route_revalidated'])
        self.assertIsNone(turn['revalidation_stamp_s'])
        out = self.sample(turn, now=100.2)
        self.assertTrue(out['valid'], out['reason'])
        self.assertEqual(out['source_stamp_s'], 100.2)

    def test_turn_rejects_pre_session_scan_or_pose(self):
        explorer, _ = self.make_explorer()
        payload = self.publish(explorer)
        old_scan = dict(payload, scan_stamp_s=99.9, global_plan_stamp_s=100.1)
        self.assert_blocked(old_scan, 'waiting_for_current_session_scan_and_pose')
        self.assert_blocked(payload, 'waiting_for_current_session_scan_and_pose', pose_stamp=99.9)

    def test_turn_rejects_missing_or_invalid_scan_with_fresh_global_plan(self):
        explorer, _ = self.make_explorer()
        payload = self.publish(explorer)
        for stamp in (None, float('nan'), float('inf'), True):
            with self.subTest(scan_stamp=stamp):
                self.assert_blocked(dict(payload, scan_stamp_s=stamp),
                                    'waiting_for_current_session_scan_and_pose')
        del payload['scan_stamp_s']
        self.assert_blocked(payload, 'waiting_for_current_session_scan_and_pose')

    def test_inactive_revalidation_metadata_cannot_override_current_scan(self):
        explorer, _ = self.make_explorer()
        payload = self.publish(explorer)
        for stamp in (None, 99.9):
            with self.subTest(unused_revalidation_stamp=stamp):
                out = self.sample(dict(payload, revalidation_stamp_s=stamp))
                self.assertTrue(out['valid'], out['reason'])
        del payload['revalidation_stamp_s']
        self.assertTrue(self.sample(payload)['valid'])

    def test_claimed_revalidation_cannot_fall_back_when_stamp_missing_null_or_old(self):
        explorer, _ = self.make_explorer(active=True)
        payload = self.publish(explorer)
        self.assertTrue(payload['route_revalidated'])
        self.assertTrue(self.sample(payload)['valid'])
        for stamp in (None, 99.9, float('nan'), True):
            with self.subTest(revalidation_stamp=stamp):
                self.assert_blocked(dict(payload, revalidation_stamp_s=stamp),
                                    'waiting_for_current_session_scan_and_pose')
        del payload['revalidation_stamp_s']
        self.assert_blocked(payload, 'waiting_for_current_session_scan_and_pose')

    def test_claimed_revalidation_still_checks_revalidation_pose_and_age(self):
        explorer, _ = self.make_explorer(active=True)
        payload = self.publish(explorer)
        self.assert_blocked(dict(payload, revalidation_pose_stamp_s=None),
                            'route_revalidation_stale_or_invalid')
        self.assert_blocked(payload, 'route_revalidation_stale_or_invalid', now=102.2)


if __name__ == '__main__':
    unittest.main()
