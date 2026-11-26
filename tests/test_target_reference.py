from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mission.config import load
from mission.target_reference import TargetReference


def target(region=(290.,170.,320.,200.),class_id=0):
    return SimpleNamespace(bbox_xyxy=region,class_id=class_id,confidence=.67)


class Tests(unittest.TestCase):
    def setUp(self):
        self.matcher=TargetReference(load()['dog_approach'])
        self.reference=dict(target_id=3,frame_number=10,captured_monotonic=100.,class_id=0,
                            bbox_xyxy=[290.,170.,320.,200.])
        self.assertTrue(self.matcher.set_reference(self.reference))

    def test_same_region_retains_logical_reference(self):
        cube=target()
        self.assertIs(self.matcher.select([cube],(400,640),100.1)[0],cube)
        self.assertEqual(self.matcher.reference_id,3)

    def test_close_moderate_box_change_can_reacquire(self):
        cube=target((296.,172.,332.,208.))
        self.assertEqual(self.matcher.select([cube],(400,640),100.3),(cube,'reference_matched'))

    def test_distant_wrong_class_or_large_box_never_matches(self):
        for cube in (target((30.,30.,60.,60.)),target(class_id=1),target((200.,100.,400.,300.))):
            self.assertIsNone(self.matcher.select([cube],(400,640),100.1)[0])

    def test_two_matching_candidates_are_ambiguous(self):
        self.assertEqual(self.matcher.select([target(),target((300.,170.,330.,200.))],(400,640),100.1),
                         (None,'reference_ambiguous'))

    def test_long_gap_and_repeated_capture_are_rejected(self):
        self.assertEqual(self.matcher.select([target()],(400,640),100.),(None,'reference_frame_old'))
        self.assertEqual(self.matcher.select([target()],(400,640),103.),(None,'reference_gap_expired'))

    def test_precision_anchor_does_not_gradually_walk_to_another_object(self):
        original=self.matcher.anchor;self.matcher.fix_anchor()
        self.matcher.select([target((310.,170.,340.,200.))],(400,640),100.1)
        self.assertEqual(self.matcher.anchor,original)
        self.assertIsNone(self.matcher.select([target((355.,170.,385.,200.))],(400,640),100.2)[0])

    def test_stop_stage_updates_anchor_and_same_heartbeat_does_not_reset_it(self):
        self.matcher.select([target((310.,170.,340.,200.))],(400,640),100.1)
        anchor=self.matcher.anchor
        self.matcher.set_reference(dict(self.reference))
        self.assertEqual(self.matcher.anchor,anchor)
        self.matcher.fix_anchor()
        self.assertEqual(self.matcher.select([target((330.,170.,360.,200.))],(400,640),100.2)[1],'reference_matched')

    def test_invalid_reference_is_not_authorized(self):
        self.assertFalse(self.matcher.set_reference(dict(target_id=7)))
        clean=TargetReference(load()['dog_approach'])
        self.assertEqual(clean.select([target()],(400,640),100.1),(None,'reference_invalid'))


if __name__=='__main__':unittest.main()
