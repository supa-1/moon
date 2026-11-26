"""Opt-in map/envelope validation with unchanged public intent interfaces."""
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rcl_interfaces.msg import ParameterDescriptor

from .intent_node import IntentNode
from .guarded_intent_core import GuardedIntentEngine
from .motion_guard import MotionGuard


class GuardedIntentNode(IntentNode):
    def __init__(self):
        super().__init__()
        for key, value in dict(guard_radius_m=.28, guard_horizon_s=2.,
            guard_max_map_age_s=1., guard_map_topic='/navi/planner/map').items():
            self.declare_parameter(key, value, ParameterDescriptor(read_only=True))
        get = lambda key: self.get_parameter(key).value
        self.guard = MotionGuard(radius_m=get('guard_radius_m'),
            horizon_s=get('guard_horizon_s'), max_map_age_s=get('guard_max_map_age_s'),
            max_pose_age_s=self.engine.config.max_pose_age_s,
            future_tolerance_s=self.engine.config.future_tolerance_s)
        self.engine = GuardedIntentEngine(self.engine.config, self.guard)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_subscription = self.create_subscription(OccupancyGrid,
            get('guard_map_topic'), self.on_map, qos)

    def on_map(self, message):
        self.guard.ingest(message)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = GuardedIntentNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
