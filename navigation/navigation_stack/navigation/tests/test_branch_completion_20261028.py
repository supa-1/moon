"""Physical route coverage and return-to-entrance regressions (no ROS/robot)."""
from dataclasses import replace
import math
import unittest

import numpy as np

from test_continuous_mission import (
    Base, Clock, ContinuousConfig, ContinuousExplorer, FREE, OCCUPIED,
    Pose2D, frame, snapshot, ExplorationDecision, ExplorationState,
)


class AllBranchesCompletionTests(unittest.TestCase):
    def make(self, value=None, **settings):
        base, clock = Base(value), Clock()
        settings.setdefault('known_unvisited_routes_enabled', False)
        settings.setdefault('startup_gate_enabled', False)  # test mission coverage after input startup
        explorer = ContinuousExplorer(base, ContinuousConfig(**settings), clock)
        return explorer, base, clock

    def test_short_seen_side_arm_is_walked_before_claiming_all_complete(self):
        # A fully mapped 0.8 m side arm has no frontier. Its navigable end is
        # y=.65, over two visit radii from the main-axis trajectory y=.05.
        # The old .75 m trail tube silently calls this arm already travelled.
        cells = np.full((70, 90), OCCUPIED, dtype=np.int8)
        cells[32:38, 5:80] = FREE
        cells[35:43, 45:53] = FREE
        explorer, _, clock = self.make(snapshot(cells),
                                      known_unvisited_routes_enabled=True)
        x, y, yaw = 1.05, .05, 0.
        maximum_y = y
        for index in range(650):
            clock.t = index*.2
            decision = explorer.update(Pose2D(x, y, yaw), frame(100.+clock.t))
            maximum_y = max(maximum_y, y)
            if decision.state in (ExplorationState.COMPLETE, ExplorationState.FAILED):
                break
            if decision.should_stop:
                continue
            if decision.motion_mode == 'turn_in_place':
                yaw = decision.target_yaw_rad
                continue
            dx, dy = decision.waypoint_xy[0]-x, decision.waypoint_xy[1]-y
            distance = math.hypot(dx, dy)
            if distance:
                step = min(.1, distance)
                x += step*dx/distance
                y += step*dy/distance
                yaw = math.atan2(dy, dx)
        self.assertGreater(maximum_y, .35, explorer.mission_metadata())
        self.assertTrue(decision.should_stop, explorer.mission_metadata())
        self.assertEqual(explorer.mission_metadata()['mission_result'],
                         'all_known_branches_visited')
        self.assertLessEqual(math.dist((x, y), (1.05, .05)), .25)

    def test_short_cave_below_dead_end_departure_distance_still_returns(self):
        explorer, _, clock = self.make()
        explorer.update(Pose2D(.05, .05, 0.), frame())
        explorer._cancel_recovery()
        explorer._add_branch('short_end', (.65, .05), 'observed_unvisited_route')
        clock.t = 1.
        decision = explorer.update(Pose2D(.65, .05, 0.), frame(101.))
        self.assertEqual(explorer.mission_metadata()['visited_count'], 1)
        self.assertEqual(decision.reason, 'continuous_route_corner_align')
        self.assertEqual(decision.motion_mode, 'turn_in_place')
        self.assertGreater(abs(decision.target_yaw_rad), math.pi/2.)
        self.assertLess(explorer._route_cache['goal'][0], .65)
        clock.t = 2.
        first_home = explorer.update(Pose2D(.05, .05, 0.), frame(102.))
        self.assertEqual(first_home.reason, 'continuous_confirming_all_branches_home')
        clock.t = 4.1
        arrived = explorer.update(Pose2D(.05, .05, 0.), frame(104.1))
        self.assertTrue(arrived.should_stop)
        self.assertEqual(explorer.mission_metadata()['mission_result'],
                         'all_known_branches_visited')

    def test_new_pending_arm_interrupts_automatic_completion_return(self):
        explorer, _, clock = self.make()
        explorer.update(Pose2D(1.05, .05, 0.), frame())
        explorer._cancel_recovery()
        explorer._auto_return = True
        explorer._add_branch('newly_observed_arm', (4.05, .05), 'observed_unvisited_route')
        clock.t = 1.
        decision = explorer.update(Pose2D(3.05, .05, 0.), frame(101.))
        self.assertFalse(explorer.mission_metadata()['continuous_returning_home'])
        self.assertEqual(decision.reason, 'continuous_revisit_pending_branch')
        self.assertGreater(decision.waypoint_xy[0], 3.05)

    def test_explicit_return_keeps_unvisited_arm_and_does_not_claim_all_visited(self):
        explorer, _, clock = self.make()
        explorer.update(Pose2D(1.05, .05, 0.), frame())
        explorer._cancel_recovery()
        explorer._add_branch('unfinished_arm', (4.05, .05), 'observed_unvisited_route')
        explorer.request_return_home()
        clock.t = 1.
        decision = explorer.update(Pose2D(3.05, .05, 0.), frame(101.))
        self.assertEqual(decision.reason, 'continuous_route_corner_align')
        self.assertEqual(decision.motion_mode, 'turn_in_place')
        self.assertGreater(abs(decision.target_yaw_rad), math.pi/2.)
        self.assertLess(explorer._route_cache['goal'][0], 3.05)
        clock.t = 2.
        arrived = explorer.update(Pose2D(1.05, .05, 0.), frame(102.))
        self.assertTrue(arrived.should_stop)
        self.assertEqual(explorer.mission_metadata()['pending_count'], 1)
        self.assertEqual(explorer.mission_metadata()['mission_result'],
                         'returned_with_unresolved_branches')

    def test_completion_refreshes_discovery_before_declaring_home_complete(self):
        cells = np.full((70, 90), OCCUPIED, dtype=np.int8)
        cells[32:38, 5:80] = FREE
        explorer, base, clock = self.make(snapshot(cells),
                                         known_unvisited_routes_enabled=True)
        explorer.update(Pose2D(1.05, .05, 0.), frame())
        # Entire initial main route has really been traversed. A new side arm
        # becomes visible just before the ordinary ledger refresh is due.
        explorer._actual_trail = [(float(x), .05) for x in np.arange(-.35, 6.96, .1)]
        for item in explorer._ledger:
            item['status'] = 'visited'
            item['visited_s'] = explorer._time
        explorer._ever_departed = True
        explorer._auto_return = True
        explorer._cancel_recovery()
        cells[35:60, 45:53] = FREE
        base.grid.value = snapshot(cells)
        clock.t = .1  # < frontier_refresh_s (1 second)
        decision = explorer.update(Pose2D(1.05, .05, 0.), frame(100.1))
        self.assertFalse(decision.should_stop, explorer.mission_metadata())
        self.assertGreater(explorer.mission_metadata()['pending_count'], 0)
        self.assertNotEqual(explorer.mission_metadata()['mission_result'],
                            'all_known_branches_visited')

    def test_repeated_failed_motion_recovery_defers_instead_of_resetting_debt(self):
        explorer, base, clock = self.make(stuck_s=1., recovery_target_timeout_s=1.,
            alignment_grace_s=1., recovery_cycles_before_defer=2)
        # The map/path remains valid but actual pose never advances. Returning
        # to TRACK for one cycle is not evidence that recovery succeeded.
        base.output = ExplorationDecision(ExplorationState.TRACK, (2., .05),
            np.asarray(((1., .05), (2., .05))), 0, 1., False, 'tracking', 0.)
        explorer._add_branch('unexecuted_arm', (2., .05), 'observed_unvisited_route')
        explorer._selected_id = 'unexecuted_arm'
        for index in range(12):
            clock.t = index*1.1
            explorer.update(Pose2D(1., .05, 0.), frame(100.+clock.t))
            if explorer._ledger[0]['status'] == 'deferred':
                break
        self.assertEqual(explorer._ledger[0]['status'], 'deferred',
                         explorer.mission_metadata())
        self.assertGreaterEqual(explorer._ledger[0]['attempts'], 1)
        self.assertIsNone(explorer._ledger[0]['visited_s'])


if __name__ == '__main__':
    unittest.main()
