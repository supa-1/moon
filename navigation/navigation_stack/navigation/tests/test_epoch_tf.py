from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/navi_intent_ros'))
from navi_intent_ros.epoch_tf import EpochTransformBuffer


def transform(parent, child, stamp):
    return NS(header=NS(frame_id=parent, stamp=NS(sec=int(stamp), nanosec=0)), child_frame_id=child)


class EpochTfTests(unittest.TestCase):
    def setUp(self):
        self.static, self.dynamic = [], []
        def clear():
            self.static.clear()
            self.dynamic.clear()
        raw = NS(clear=clear,
                 set_transform=lambda value, who: self.dynamic.append(value),
                 set_transform_static=lambda value, who: self.static.append(value))
        self.buffer = EpochTransformBuffer(raw)

    def test_reset_repopulates_static_calibration_without_waiting_for_republication(self):
        calibration = transform('body', 'base_link', 1)
        self.buffer.set_transform_static(calibration, 'fixed')
        self.buffer.set_transform(transform('camera_init', 'body', 100), 'lio')
        self.buffer.reset(101.)
        self.assertEqual(self.static, [calibration])
        self.assertEqual(self.dynamic, [])

    def test_delayed_old_dynamic_callback_cannot_reintroduce_previous_epoch(self):
        self.buffer.reset(101.)
        self.buffer.set_transform(transform('camera_init', 'body', 100), 'lio')
        fresh = transform('camera_init', 'body', 102)
        self.buffer.set_transform(fresh, 'lio')
        self.assertEqual(self.dynamic, [fresh])
        self.assertEqual(self.buffer.rejected_dynamic, 1)

    def test_backwards_clock_new_session_adopts_explicit_lower_epoch(self):
        self.buffer.reset(101.)
        self.buffer.reset(20.)
        fresh = transform('camera_init', 'body', 21)
        self.buffer.set_transform(fresh, 'lio')
        self.assertEqual(self.dynamic, [fresh])

    def test_updated_static_edge_is_repopulated_once_with_latest_calibration(self):
        self.buffer.set_transform_static(transform('body', 'base_link', 1), 'fixed')
        latest = transform('body', 'base_link', 2)
        self.buffer.set_transform_static(latest, 'fixed')
        self.buffer.reset(10.)
        self.assertEqual(self.static, [latest])


if __name__ == '__main__':
    unittest.main()
