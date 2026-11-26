"""Regression checks for the measured tilted MID-360 installation."""
import math
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/navi_intent_ros'))

from navi_intent_ros.mount_transform import (  # noqa: E402
    DEFAULT_BODY_TO_BASE_XYZ_RPY,
    DEFAULT_MID360_MOUNT,
)


def ry(angle):
    cosine = math.cos(angle)
    sine = math.sin(angle)
    return ((cosine, 0.0, sine), (0.0, 1.0, 0.0), (-sine, 0.0, cosine))


def mat_vec(matrix, vector):
    return tuple(sum(row[i] * vector[i] for i in range(3)) for row in matrix)


class MountTransformTests(unittest.TestCase):
    def test_measured_mount_defaults(self):
        self.assertEqual(DEFAULT_MID360_MOUNT.sensor_forward_m, 0.26)
        self.assertEqual(DEFAULT_MID360_MOUNT.sensor_left_m, 0.0)
        self.assertEqual(DEFAULT_MID360_MOUNT.sensor_up_m, 0.26)
        self.assertEqual(DEFAULT_MID360_MOUNT.sensor_down_tilt_deg, 30.0)

    def test_body_to_base_is_full_inverse_not_negated_offsets(self):
        x, y, z, roll, pitch, yaw = DEFAULT_BODY_TO_BASE_XYZ_RPY
        self.assertAlmostEqual(x, -0.0951666049839541, places=12)
        self.assertAlmostEqual(y, 0.0, places=12)
        self.assertAlmostEqual(z, -0.355166604983954, places=12)
        self.assertAlmostEqual(roll, 0.0, places=12)
        self.assertAlmostEqual(pitch, -math.pi / 6.0, places=12)
        self.assertAlmostEqual(yaw, 0.0, places=12)

        # Compose base_link -> body with body -> base_link.  The resulting
        # translation must be zero; this catches the tempting -0.26/-0.26
        # shortcut that is invalid for a tilted sensor.
        base_to_body_pitch = math.pi / 6.0
        base_to_body_translation = (0.26, 0.0, 0.26)
        rotated_inverse_translation = mat_vec(ry(base_to_body_pitch), (x, y, z))
        composed = tuple(base_to_body_translation[i] + rotated_inverse_translation[i]
                         for i in range(3))
        for value in composed:
            self.assertAlmostEqual(value, 0.0, places=12)
        self.assertAlmostEqual(base_to_body_pitch + pitch, 0.0, places=12)

    def test_all_launch_paths_use_shared_six_axis_mount(self):
        launch_dir = ROOT / 'src/navi_intent_ros/launch'
        for name in ('continuous_navigation.launch.py', 'navigation.launch.py',
                     'course_navigation.launch.py'):
            source = (launch_dir / name).read_text(encoding='utf-8')
            self.assertIn('from navi_intent_ros.mount_transform import launch_default', source)
            for argument in ('mount_x', 'mount_y', 'mount_z', 'mount_roll',
                             'mount_pitch', 'mount_yaw'):
                self.assertIn("DeclareLaunchArgument('%s'" % argument, source)
                self.assertIn("LaunchConfiguration('%s')" % argument, source)


if __name__ == '__main__':
    unittest.main()
