"""Exercise all three competition classes through selection and approach gates."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from mission.config import load, master
from mission.approach_flow import ApproachMachine
from mission.approach_config import validate
from mission.night_vision import current_target
import test_night_vision as vision_helpers
from test_approach_flow import candidate, measurement, telemetry


class GrayTargetsTests(unittest.TestCase):
    def test_each_competition_class_stops_the_search(self):
        for class_id in (0, 1, 2):
            with self.subTest(class_id=class_id):
                machine=ApproachMachine(load())
                machine.change('WALK',0.,'test')
                sample=candidate();sample['class_id']=class_id
                self.assertEqual(machine.tick(.1,telemetry(.1),candidate=sample),['zero'])
                self.assertEqual(machine.phase,'SEARCH_STOP')
                self.assertEqual(machine.reference['class_id'],class_id)

    def test_unknown_or_disabled_class_does_not_stop_search(self):
        config=load();config['dog_approach']['target_class_ids']=[2]
        for class_id in (0, 1, 3, None, True, '2'):
            machine=ApproachMachine(config);machine.change('WALK',0.,'test')
            sample=candidate();sample['class_id']=class_id
            self.assertEqual(machine.tick(.1,telemetry(.1),candidate=sample),['forward'])

    def test_receiver_requires_the_class_latched_at_stop(self):
        machine=ApproachMachine(load())
        machine.reference=dict(candidate(),class_id=2)
        sample=measurement(1.)
        self.assertFalse(machine.measurement_valid(sample,1.))
        sample['class_id']=2
        self.assertTrue(machine.measurement_valid(sample,1.))

    def test_precise_depth_ignores_other_class_even_if_more_confident(self):
        helper=vision_helpers.VisionTests();vision,target=helper.make()
        vision.phase='PRECISION';vision.reference=dict(class_id=2)
        target.class_id=2;target.class_name='cube'
        other=SimpleNamespace(confidence=.99,class_id=0,class_name='science_target_1',bbox_xyxy=target.bbox_xyxy)
        vision.detector.detect.return_value=[target,other]
        for sequence in range(1,6):sample=helper.observe(vision,sequence)
        self.assertEqual(sample['class_id'],2)
        self.assertTrue(sample['valid'])

    def test_preview_does_not_average_depths_from_different_classes(self):
        helper=vision_helpers.VisionTests();vision,target=helper.make();vision.phase='PREVIEW_ONLY'
        for sequence in range(1,4):helper.observe(vision,sequence,1000)
        target.class_id=1;target.class_name='science_target_2'
        sample=helper.observe(vision,4,2000)
        self.assertEqual(sample['sample_count'],1)
        self.assertFalse(sample['valid'])
        for sequence in range(5,9):sample=helper.observe(vision,sequence,2000)
        self.assertTrue(sample['valid']);self.assertEqual(sample['depth_m'],2.)

    def test_new_model_is_only_used_by_dog_approach_profile(self):
        settings=master();config=load()
        self.assertTrue(settings.VISION['yolo_checkpoint'].endswith('/models/yolo.pt'))
        actual=json.loads(Path(config['vision_config']).read_text(encoding='utf-8'))
        self.assertEqual(Path(actual['yolo_checkpoint']).name,'science_targets_rgb.pt')
        self.assertIsNone(actual['target_class_id'])

    def test_class_filter_is_not_used_as_tracker_identity(self):
        target=SimpleNamespace(confidence=.8,class_id=2,bbox_xyxy=(1.,1.,30.,30.))
        self.assertIs(current_target([target],(400,640),[0,1,2],.4),target)
        self.assertIsNone(current_target([target],(400,640),[0,1],.4))

    def test_invalid_class_lists_rejected_before_startup(self):
        settings=master()
        for ids in ([],[0,0],[-1],[True],['2']):
            approach=copy.deepcopy(settings.DOG_APPROACH);approach['target_class_ids']=ids
            with self.assertRaises(ValueError):validate(approach,settings.MOTION,settings.DEBUG)


if __name__=='__main__':unittest.main()
