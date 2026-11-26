"""Opt-in measured-course task over live scans; original ROS outputs retained."""
import time
import rclpy
from rclpy.executors import MultiThreadedExecutor

from .exploration_node import ExplorationNode, _configure_cpu_affinity_from_environment
from navi_intent_core.exploration.course_mission import CourseConfig, CourseExplorer


class CourseExplorationNode(ExplorationNode):
    def _declare_parameters(self):
        super()._declare_parameters()
        self.declare_parameter('course_width_m', .90)
        self.declare_parameter('course_terminal_standoff_m', .50)
        self.declare_parameter('course_goal_tolerance_m', .10)
        self.declare_parameter('course_mirror_lateral', False)
        self.declare_parameter('course_require_observed_turn_space', True)
        self.declare_parameter('course_fallback_motion', False)
        self.declare_parameter('course_fallback_lookahead_m', .30)
        self.declare_parameter('course_adaptive_radius_enabled', False)
        self.declare_parameter('course_reduced_robot_radius_m', .18)
        self.declare_parameter('course_reduced_safety_margin_m', .01)
        self.declare_parameter('course_adaptive_radius_hold_s', 5.)
        self.declare_parameter('course_recover_enabled', False)
        self.declare_parameter('course_recover_stuck_s', 2.)
        self.declare_parameter('course_recover_back_m', .35)
        self.declare_parameter('course_recover_sweep_deg', 30.)
        self.declare_parameter('course_recover_back_timeout_s', 8.)
        self.declare_parameter('course_center_waypoints', False)
        self.declare_parameter('course_center_max_shift_m', .25)

    def _load_parameters(self):
        super()._load_parameters()
        if self._reset_on_time_jump:
            raise ValueError('course missions require reset_on_time_jump=false; restart only at P0')

    def _reset_core(self):
        super()._reset_core()
        get = lambda key: float(self.get_parameter(key).value)
        config = CourseConfig(width_m=get('course_width_m'),
            terminal_standoff_m=get('course_terminal_standoff_m'),
            goal_tolerance_m=get('course_goal_tolerance_m'),
            mirror_lateral=self.get_parameter('course_mirror_lateral').value,
            require_observed_turn_space=self.get_parameter('course_require_observed_turn_space').value,
            fallback_motion=self.get_parameter('course_fallback_motion').value,
            fallback_lookahead_m=get('course_fallback_lookahead_m'),
            adaptive_radius_enabled=self.get_parameter('course_adaptive_radius_enabled').value,
            reduced_robot_radius_m=get('course_reduced_robot_radius_m'),
            reduced_safety_margin_m=get('course_reduced_safety_margin_m'),
            adaptive_radius_hold_s=get('course_adaptive_radius_hold_s'),
            recover_enabled=self.get_parameter('course_recover_enabled').value,
            recover_stuck_s=get('course_recover_stuck_s'),
            recover_back_m=get('course_recover_back_m'),
            recover_sweep_deg=get('course_recover_sweep_deg'),
            recover_back_timeout_s=get('course_recover_back_timeout_s'),
            center_waypoints=self.get_parameter('course_center_waypoints').value,
            center_max_shift_m=get('course_center_max_shift_m'))
        self._explorer = CourseExplorer(self._explorer.config, course_config=config)


def main(args=None):
    _configure_cpu_affinity_from_environment()
    rclpy.init(args=args)
    node, executor = None, None
    try:
        node = CourseExplorationNode()
        executor = MultiThreadedExecutor(num_threads=3)
        executor.add_node(node)
        while rclpy.ok():
            executor.spin_once(timeout_sec=.05)
            time.sleep(.001)
    except KeyboardInterrupt:
        pass
    finally:
        if executor is not None:
            executor.shutdown(timeout_sec=1.)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
