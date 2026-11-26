"""ROS-free regression checks for the independently vendored planner.

Run with ``python3 -m unittest discover -s tests -p 'test_planner_smoke.py'``.
These tests exercise real NumPy planning plus actual status-publication methods;
they do not claim ROS/DDS, TF, sensor, or robot-runtime validation.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
import unittest

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1] / "src/navi_intent_ros"
sys.path.insert(0, str(PACKAGE))

from navi_intent_core.exploration import (  # noqa: E402
    FREE, OCCUPIED, UNKNOWN, ExplorerConfig, ExplorationState,
    FrontierConfig, FrontierExplorer, GridMapSnapshot, LaserScan2D,
    OccupancyMapConfig, PlannerConfig, Pose2D, TraversabilityConfig,
)
from navi_intent_core.exploration.frontier import extract_frontier_clusters  # noqa: E402
from navi_intent_core.exploration.planning import (  # noqa: E402
    select_frontier, traversable_line_of_sight,
)
from navi_intent_core.exploration.traversability import (  # noqa: E402
    reachable_mask, traversable_mask,
)


def bent_corridor(block_crossing: bool = False) -> GridMapSnapshot:
    """An observed L corridor with one unobserved opening at its far end."""
    cells = np.full((30, 30), OCCUPIED, dtype=np.int8)
    cells[3:8, 3:22] = FREE
    cells[3:24, 17:22] = FREE
    cells[24:, 17:22] = UNKNOWN
    if block_crossing:
        cells[3:8, 13] = OCCUPIED
    return GridMapSnapshot(
        probability=np.where(cells == FREE, 0.1,
                             np.where(cells == OCCUPIED, 0.9, 0.5)),
        observed=cells != UNKNOWN,
        classification=cells,
        resolution_m=0.1,
        origin_xy=(0.0, 0.0),
    )


class PlannerSmokeTests(unittest.TestCase):
    def plan(self, snapshot):
        start = (5, 5)
        mask = traversable_mask(snapshot, TraversabilityConfig(
            robot_radius_m=0.05, safety_margin_m=0.0))
        reachable = reachable_mask(mask, start)
        frontiers = extract_frontier_clusters(
            snapshot, reachable, mask, FrontierConfig(min_cluster_cells=3))
        x, y = snapshot.cell_to_world(start)
        plan = select_frontier(snapshot, mask, Pose2D(x, y, 0.0), start,
                               frontiers, PlannerConfig())
        return mask, frontiers, plan

    def test_real_frontier_search_follows_bend_without_cutting_wall(self):
        snapshot = bent_corridor()
        mask, frontiers, plan = self.plan(snapshot)
        self.assertEqual(len(frontiers), 1)
        self.assertIsNotNone(plan)
        path = plan.path_cells
        self.assertTupleEqual(tuple(path[0]), (5, 5))
        self.assertGreater(np.ptp(path[:, 0]), 15)
        self.assertGreater(np.ptp(path[:, 1]), 10)
        self.assertGreater(plan.path_length_m, 2.5)
        self.assertTrue(np.all(mask[path[:, 0], path[:, 1]]))
        steps = np.diff(path, axis=0)
        self.assertTrue(np.all(np.max(np.abs(steps), axis=1) == 1))
        for first, second in zip(path[:-1], path[1:]):
            if np.all(first != second):
                self.assertTrue(mask[first[0], second[1]])
                self.assertTrue(mask[second[0], first[1]])
        # A line to the far frontier crosses the inside wall; the valid route
        # first travels across the horizontal arm, then up the vertical arm.
        self.assertTrue(np.any((path[:, 1] >= 17) & (path[:, 0] <= 7)))
        self.assertTrue(np.any((path[:, 1] >= 17) & (path[:, 0] >= 20)))

    def test_sealed_corridor_cannot_reach_frontier(self):
        _, frontiers, plan = self.plan(bent_corridor(block_crossing=True))
        self.assertEqual(frontiers, [])
        self.assertIsNone(plan)

    def test_one_meter_l_corridor_with_delivered_robot_geometry(self):
        # Each arm is exactly ten 0.1m known-free cells wide.  This uses the
        # delivered 0.40 x 0.30m centered body's circumscribed radius (0.25m)
        # and 0.03m margin, rather than the smaller algorithm-only fixture.
        cells = np.full((55, 50), OCCUPIED, dtype=np.int8)
        cells[5:15, 5:40] = FREE
        cells[5:45, 30:40] = FREE
        cells[45:, 30:40] = UNKNOWN
        snapshot = GridMapSnapshot(
            probability=np.where(cells == FREE, 0.1,
                                 np.where(cells == OCCUPIED, 0.9, 0.5)),
            observed=cells != UNKNOWN,
            classification=cells,
            resolution_m=0.1,
            origin_xy=(0.0, 0.0),
        )
        start = (10, 10)
        traversable = traversable_mask(snapshot, TraversabilityConfig(
            robot_radius_m=0.25, safety_margin_m=0.03))
        self.assertTrue(traversable[start])
        reachable = reachable_mask(traversable, start)
        frontiers = extract_frontier_clusters(snapshot, reachable, traversable,
                                             FrontierConfig(min_cluster_cells=1))
        self.assertEqual(len(frontiers), 1)
        x, y = snapshot.cell_to_world(start)
        plan = select_frontier(snapshot, traversable, Pose2D(x, y, 0.0),
                               start, frontiers, PlannerConfig(
                                   waypoint_lookahead_m=0.45,
                                   waypoint_reached_m=0.15,
                                   minimum_waypoint_distance_m=0.25,
                                   path_clearance_weight=0.75,
                                   path_clearance_target_m=0.50,
                               ))
        self.assertIsNotNone(plan)
        path = plan.path_cells
        self.assertTupleEqual(tuple(path[0]), start)
        self.assertGreaterEqual(path[-1, 0], 44)
        self.assertGreater(plan.path_length_m, 4.5)
        self.assertTrue(np.all(traversable[path[:, 0], path[:, 1]]))
        self.assertFalse(traversable_line_of_sight(
            traversable, start, tuple(path[-1])))
        self.assertTrue(np.any((path[:, 1] >= 32) & (path[:, 0] <= 14)))
        self.assertTrue(np.any((path[:, 1] >= 32) & (path[:, 0] >= 40)))
        for first, second in zip(path[:-1], path[1:]):
            self.assertEqual(int(np.max(np.abs(second - first))), 1)
            if np.all(first != second):
                self.assertTrue(traversable[first[0], second[1]])
                self.assertTrue(traversable[second[0], first[1]])

    def test_scan_mapping_and_external_stop_through_real_explorer(self):
        explorer = FrontierExplorer(ExplorerConfig(
            map=OccupancyMapConfig(resolution_m=0.1, size_x_m=6.0,
                                   size_y_m=6.0, auto_expand=False),
            traversability=TraversabilityConfig(robot_radius_m=0.10,
                                                 safety_margin_m=0.0),
            exit_detection_enabled=False,
        ))
        pose = Pose2D(0.0, 0.0, 0.0)
        angles = np.linspace(-np.pi, np.pi, 360, endpoint=False)
        for index in range(4):
            scan = LaserScan2D(np.full(360, 2.0), angles, 4.0,
                               stamp_s=100.0 + index * 0.1)
            decision = explorer.update(pose, scan)
            self.assertIsInstance(decision.state, ExplorationState)
            self.assertTrue(np.isfinite(decision.path_xy).all())
        self.assertGreater(explorer.grid.snapshot().known_fraction, 0.1)
        explorer.request_stop("object_detected")
        stopped = explorer.update(pose, scan)
        self.assertTrue(stopped.should_stop)
        self.assertEqual(stopped.reason, "external_stop:object_detected")
        self.assertIsNone(stopped.waypoint_xy)
        self.assertEqual(stopped.path_xy.shape, (0, 2))

    def test_core_imports_are_isolated_from_old_navi_and_ros(self):
        prohibited = {"navi", "bpx", "rclpy", "torch", "scipy"}
        for source in (PACKAGE / "navi_intent_core").rglob("*.py"):
            tree = ast.parse(source.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports = [item.name for item in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    imports = [node.module or ""]
                else:
                    continue
                for name in imports:
                    self.assertNotIn(name.split(".")[0], prohibited,
                                     f"unexpected import in {source.name}")


class AtomicStatusTests(unittest.TestCase):
    def setUp(self):
        source = PACKAGE / "navi_intent_ros/exploration_node.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        node_class = next(item for item in tree.body
                          if isinstance(item, ast.ClassDef)
                          and item.name == "ExplorationNode")
        methods = [item for item in node_class.body
                   if isinstance(item, ast.FunctionDef)
                   and item.name in {"_publish_status", "_publish_last_status"}]
        import threading
        import time
        namespace = {"Any": Any, "String": SimpleNamespace, "json": json,
                     "threading": threading, "time": time}
        exec(compile(ast.Module(body=methods, type_ignores=[]),
                     str(source), "exec"), namespace)
        node_type = type("ActualPlannerPublisher", (),
                         {method.name: namespace[method.name] for method in methods})
        self.node = node_type()
        self.node._state_lock = threading.RLock()
        self.node._owner_thread_ident = None
        self.node._active_work_generation = None
        self.node._processing_started_wall = None
        self.node._decision_id = 0
        self.node._session_fields_locked = lambda: dict(decision_id=self.node._decision_id)
        self.node._refresh_quality_locked = lambda: None
        self.node._worker = SimpleNamespace(status=lambda: {})
        self.node._presentation_worker = SimpleNamespace(status=lambda: {})
        self.node._last_presentation_phases = {}
        self.node._presentation_error = None
        self.node._last_worker_phases = {}
        self.node._last_callback_total_s = 0.
        self.node._last_callback_diagnostics = {}
        self.node._quality_gate = SimpleNamespace(snapshot=lambda *args: {})
        self.node._ros_now = lambda: 10.
        self.node._runtime_publisher = SimpleNamespace(get_subscription_count=lambda: 0)
        self.node._shadow_only = True
        self.node._global_frame = "odom"
        self.node._base_frame = "base_link"
        self.node._last_status = {}
        self.node._last_status_signature = None
        self.messages = []
        self.node._status_publisher = SimpleNamespace(
            publish=lambda message: self.messages.append(json.loads(message.data)))

    def test_each_decision_carries_its_matching_stamp_and_waypoint(self):
        for stamp, waypoint in ((10.0, [1.0, 0.0]), (10.1, [1.0, 0.2])):
            self.node._publish_status(state="track", reason="tracking_reachable_frontier",
                                      scan_stamp_s=stamp, waypoint_xy=waypoint,
                                      should_stop=False)
        self.assertEqual(len(self.messages), 2)
        self.assertEqual([(item["scan_stamp_s"], item["waypoint_xy"])
                          for item in self.messages],
                         [(10.0, [1.0, 0.0]), (10.1, [1.0, 0.2])])
        self.assertTrue(all(item["actuation_enabled"] is False
                            for item in self.messages))

    def test_heartbeat_preserves_original_decision_age(self):
        self.node._publish_status(state="track", reason="tracking_reachable_frontier",
                                  scan_stamp_s=10.0, waypoint_xy=[1.0, 0.0],
                                  should_stop=False)
        self.node._publish_last_status()
        self.assertEqual(self.messages[0], self.messages[1])
        self.assertEqual(self.messages[1]["scan_stamp_s"], 10.0)


if __name__ == "__main__":
    unittest.main()
