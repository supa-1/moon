"""Real mission metadata must survive the actual callback/worker status path.

ROS transport and sensor/map input use existing offline fixtures. The mission
updates, entry gate, metadata producers, worker and status publishers are real.
"""
import ast
from copy import deepcopy
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import test_planner_publication_cost as callbacks
from test_adaptive_recovery import course
from test_continuous_mission import Clock, frame, snapshot
from test_turn_return import mission
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer


class StatusMetadataMergeTests(unittest.TestCase):
    def setUp(self):
        # Reuse the actual ExplorationNode methods, without inheriting and
        # accidentally running every publication-cost test a second time.
        callbacks.PlannerPublicationTests.setUp(self)
        self.clock = Clock()
        self.pose = Pose2D(0., 0., 0.)
        self.node._lookup_pose = lambda message: self.pose
        self.node._convert_scan = lambda message, stamp: frame(stamp)
        for name in ('_map_publisher', '_path_publisher', '_waypoint_publisher',
                     '_local_goal_publisher'):
            getattr(self.node, name).get_subscription_count = lambda: 0

        # Include the production continuous adapter's super() forwarding too;
        # its imports/constructor need ROS, but this method does not.
        source = callbacks.SOURCE.with_name('continuous_exploration_node.py')
        owner = next(item for item in ast.parse(source.read_text(encoding='utf-8')).body
                     if isinstance(item, ast.ClassDef) and item.name == 'ContinuousExplorationNode')
        method = next(item for item in owner.body
                      if isinstance(item, ast.FunctionDef) and item.name == '_publish_status')
        adapter = ast.ClassDef(name='ActualContinuousStatusAdapter',
            bases=[ast.Name(id='CallbackBase', ctx=ast.Load())], keywords=[],
            body=[method], decorator_list=[])
        module = ast.fix_missing_locations(ast.Module(body=[adapter], type_ignores=[]))
        scope = {'CallbackBase': type(self.node)}
        exec(compile(module, str(source), 'exec'), scope)
        self.node.__class__ = scope['ActualContinuousStatusAdapter']
        self.node._progress_archive = None
        self.node._record_error = None

    def install_explorer(self, base):
        self.explorer = ContinuousExplorer(base,
            ContinuousConfig(startup_min_scans=1, known_unvisited_routes_enabled=False),
            self.clock)
        self.node._explorer = self.explorer
        self.node._entry_distance_m = base.config.entry_distance_m

    def step(self, index, pose):
        self.clock.t = index * .1
        stamp = 100. + self.clock.t
        self.now = stamp + .05
        self.pose = pose
        self.node._last_pose_stamp_s = stamp
        ns = round(stamp * 1e9)
        message = NS(header=NS(frame_id='base_link',
                              stamp=NS(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)))
        previous = len(self.messages)
        self.node._scan_callback(message)
        self.assertTrue(self.node._worker.run_one())
        self.assertEqual(self.node._worker.status()['failures'], 0)
        self.assertEqual(len(self.messages), previous + 1)
        result = json.loads(self.messages[-1].data)
        self.assertEqual(result['scan_stamp_s'], stamp)
        self.assertEqual(result['decision_pose_xy_yaw'], [pose.x, pose.y, pose.yaw])
        self.assertEqual(result['state'], self.explorer._decision.state.value)
        self.assertEqual(result['reason'], self.explorer._decision.reason)
        self.assertNotIn('planner worker failed', result['reason'])
        self.assertEqual(result['planner_processing']['decision_id'], result['decision_id'])
        return result

    def assert_metadata_preserved(self, payload, metadata):
        # JSON normalizes tuples to arrays, including real course coordinates.
        expected = json.loads(json.dumps(metadata, allow_nan=False))
        for key, value in expected.items():
            with self.subTest(metadata_key=key):
                self.assertEqual(payload[key], value)

    def test_real_continuous_metadata_publishes_through_entry_release(self):
        self.install_explorer(mission(snapshot(), entry_distance_m=.5, bootstrap_scans=1))
        statuses = []
        for index, x in enumerate((0., .25, .5, .55)):
            status = self.step(index, Pose2D(x, 0., 0.))
            statuses.append(status)
            metadata = self.explorer.mission_metadata(include_ledger=False)
            self.assertIn('entry_progress_m', metadata)  # The original natural collision.
            self.assert_metadata_preserved(status, metadata)
            self.assertAlmostEqual(status['entry_progress_m'], x)
            self.assertTrue(status['continuous_enabled'])
            self.assertNotIn('branch_ledger', status)
        self.assertTrue(statuses[0]['entry_active'])
        self.assertTrue(statuses[1]['entry_commitment_active'])
        self.assertFalse(statuses[2]['entry_active'])
        self.assertTrue(statuses[2]['entry_released'])
        self.assertFalse(statuses[3]['entry_commitment_active'])
        self.assertEqual([item['decision_id'] for item in statuses], [1, 2, 3, 4])
        self.assertEqual(self.node._worker.status()['completed_scans'], 4)

    def test_current_decision_overrides_collisions_without_mutating_metadata(self):
        self.install_explorer(mission(snapshot(), entry_distance_m=.5, bootstrap_scans=1))
        genuine_metadata = self.explorer.mission_metadata
        returned = []
        conflicts = dict(state='obsolete', reason='obsolete', motion_mode='obsolete',
            scan_stamp_s=1., decision_pose_xy_yaw=[99., 99., 99.],
            entry_progress_m=-99., entry_active=False, entry_released=True,
            should_stop=True, waypoint_xy=[99., 99.], revalidation_pose_stamp_s=1.)

        def metadata_with_collisions(*args, **kwargs):
            metadata = genuine_metadata(*args, **kwargs)
            metadata.update(conflicts)
            metadata['extension_metadata'] = {'preserve': ['mission-owned', 7]}
            returned.append((metadata, deepcopy(metadata)))
            return metadata

        with patch.object(self.explorer, 'mission_metadata', side_effect=metadata_with_collisions):
            for index, x in enumerate((0., .2)):
                status = self.step(index, Pose2D(x, 0., 0.))
                decision = self.explorer._decision
                self.assertEqual(status['reason'], 'continuous_entry_tracking')
                self.assertEqual(status['motion_mode'], decision.motion_mode)
                self.assertEqual(status['should_stop'], decision.should_stop)
                self.assertFalse(status['should_stop'])
                self.assertEqual(status['waypoint_xy'], list(decision.waypoint_xy))
                self.assertTrue(status['entry_active'])
                self.assertFalse(status['entry_released'])
                self.assertAlmostEqual(status['entry_progress_m'], x)
                self.assertEqual(status['revalidation_pose_stamp_s'], 100. + index * .1)
                original, before = returned[-1]
                self.assertEqual(original, before)
                self.assert_metadata_preserved(status,
                    {key: value for key, value in before.items() if key not in conflicts})
        self.assertEqual(len(returned), 2)
        self.assertEqual(self.node._worker.status()['completed_scans'], 2)

    def test_real_continuous_course_metadata_survives_multiple_worker_decisions(self):
        self.install_explorer(course())
        statuses = []
        for index, x in enumerate((0., .1, .2)):
            status = self.step(index, Pose2D(x, 0., 0.))
            statuses.append(status)
            metadata = self.explorer.mission_metadata(include_ledger=False)
            self.assertIn('entry_progress_m', metadata)
            self.assert_metadata_preserved(status, metadata)
            self.assertTrue(status['continuous_enabled'])
            self.assertEqual(status['coverage_scope'], 'configured_course_terminals')
            self.assertIn('course_anchor_xy_yaw', status)
            self.assertNotIn('branch_ledger', status)
        self.assertEqual([item['decision_id'] for item in statuses], [1, 2, 3])
        self.assertEqual(self.node._worker.status()['completed_scans'], 3)
        last_encoded = self.messages[-1].data
        self.node._publish_last_status()
        self.assertEqual(self.messages[-1].data, last_encoded)


if __name__ == '__main__':
    unittest.main()
