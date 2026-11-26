import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import numpy as np
import test_night_vision as helpers
import test_approach_runtime as runtime_helpers
from mission.approach_flow import ApproachMachine
from mission.preview_web import PreviewWeb
from mission.runtime import Worker
from mission.config import load


class DepthDisplayTests(unittest.TestCase):
    def test_search_depth_is_display_only_and_never_completes_motion_batch(self):
        helper=helpers.VisionTests();vision,_=helper.make()
        vision.settings['show_live_depth']=True;vision.phase='WALK'
        sample=helper.observe(vision,1)
        vision.camera.next_bundle.assert_called_once_with(include_depth=True)
        self.assertEqual(vision.status['center_depth_m'],1.)
        self.assertEqual(vision.status['sample_count'],0)
        self.assertIsNone(sample['depth_m']);self.assertFalse(sample['valid'])

    def test_running_average_is_visible_before_full_batch_but_not_accepted(self):
        helper=helpers.VisionTests();vision,_=helper.make();vision.phase='PRECISION'
        for sequence in range(1,4):sample=helper.observe(vision,sequence)
        self.assertEqual(sample['preview_mean_m'],1.)
        self.assertEqual(sample['sample_count'],3)
        self.assertIsNone(sample['depth_m']);self.assertFalse(sample['valid'])
        machine=ApproachMachine(vision.config);machine.reference={'class_id':0,'frame_number':0}
        self.assertFalse(machine.measurement_valid(sample,100.06))

    def test_each_box_has_its_own_live_center_depth(self):
        helper=helpers.VisionTests();vision,target=helper.make();vision.phase='WALK'
        vision.settings['show_live_depth']=True
        other=SimpleNamespace(class_id=1,class_name='science_target_2',confidence=.7,bbox_xyxy=(10.,10.,30.,30.))
        vision.detector.detect.return_value=[target,other]
        helper.observe(vision,1)
        self.assertEqual([box['depth_m'] for box in vision.status['box_depths']],[1.,2.5])
        self.assertEqual(vision.status['sample_count'],0)

    def off_center(self):
        helper=helpers.VisionTests();vision,target=helper.make();vision.phase='PRECISION'
        target.bbox_xyxy=(10.,10.,50.,50.)
        for sequence in range(1,6):sample=helper.observe(vision,sequence)
        machine=ApproachMachine(vision.config);machine.reference={'class_id':0,'frame_number':0}
        machine.latest_measurement=sample;machine.change('PRECISION',99.,'test')
        return vision,machine

    def test_good_depth_with_off_center_target_reports_the_actual_blocker(self):
        vision,machine=self.off_center()
        diagnostic=machine.progress(100.1,{'pose_fresh':True})['confirmation']
        self.assertTrue(diagnostic['data_accepted']);self.assertFalse(diagnostic['ready_to_approach'])
        self.assertTrue(any('偏离' in text for text in diagnostic['blockers']))
        self.assertEqual(vision.status['depth_m'],2.5)

    def test_freezing_keeps_the_last_measurement_failure_and_numeric_values(self):
        vision,_=self.off_center();vision.phase='FINAL_STOP'
        vision.motion_progress={'outcome':'confirmation_failed','locked_depth_m':None}
        with patch('mission.night_vision.time.sleep'):vision.freeze()
        self.assertEqual(vision.status['reason'],'off_center')
        self.assertEqual(vision.status['depth_m'],2.5)
        self.assertEqual(vision.status['last_live_phase'],'PRECISION')
        self.assertTrue(vision.status['frozen'])

    def test_zero_depth_is_reported_invalid_not_used_as_zero_distance(self):
        helper=helpers.VisionTests();vision,_=helper.make();vision.phase='PRECISION'
        for sequence in range(1,6):sample=helper.observe(vision,sequence,0)
        self.assertEqual(vision.status['center_depth_m'],0.)
        self.assertEqual(vision.status['center_depth_reason'],'center_depth_invalid')
        self.assertEqual(vision.status['invalid_count'],5)
        self.assertIsNone(sample['preview_mean_m']);self.assertIsNone(sample['depth_m'])
        self.assertFalse(sample['valid'])

    def test_overlay_displays_box_depth_and_average_without_modifying_input(self):
        import cv2
        view=PreviewWeb(dict(host='127.0.0.1',port=0,fps=5,jpeg_quality=75))
        image=np.zeros((100,200,3),np.uint8)
        box=(10.,50.,70.,90.)
        target=SimpleNamespace(bbox_xyxy=box,class_name='cube',confidence=.8)
        status=dict(phase='PRECISION',reason='depth_mean_ready',hit_count=25,required_samples=25,
                    selected_bbox=list(box),box_depths=[dict(bbox_xyxy=list(box),depth_m=1.234,reason='center_depth_valid')],
                    depth_m=1.2,preview_mean_m=1.2)
        with patch.object(cv2,'putText',wraps=cv2.putText) as text:view.publish(image,[target],status)
        labels=[args[0][1] for args in text.call_args_list]
        self.assertIn('Z=1.234m',labels)
        self.assertTrue(any('AVG=1.200m' in label for label in labels))
        self.assertFalse(image.any())

    def test_log_throttling_does_not_drop_worker_events(self):
        events=[{'event':'held','observation':{'frozen':True}}]*3
        events += [{'event':'measurement','observation':{'frame_number':n}} for n in range(3)]
        stream=io.StringIO('\n'.join(json.dumps(e) for e in events)+'\n')
        process=SimpleNamespace(stdout=stream)
        def thread(*args,**kwargs):return SimpleNamespace(start=lambda:kwargs['target']())
        output=io.StringIO()
        with contextlib.redirect_stdout(output),patch('mission.runtime.subprocess.Popen',return_value=process),\
             patch('mission.runtime.threading.Thread',side_effect=thread),patch('mission.runtime.time.monotonic',return_value=100.):
            worker=Worker(load(),Path('robot_config_dog.py'),'preview',False)
        self.assertEqual(len(worker.events),6)
        self.assertNotIn('"event": "held"',output.getvalue())
        self.assertEqual(output.getvalue().count('"event": "measurement"'),1)

    def test_failed_confirmation_is_retained_in_saved_diagnostic_report(self):
        _,_,machine,_=runtime_helpers.RuntimeTests().exercise('bad_depth')
        root=Path(__file__).resolve().parents[1]
        report=json.loads((root/'logs/last_depth_diagnostic.json').read_text(encoding='utf-8'))
        self.assertEqual(report['outcome'],'confirmation_failed')
        self.assertFalse(report['last_measurement']['valid'])
        self.assertTrue(report['motion_progress']['confirmation']['blockers'])
        self.assertEqual(machine.outcome,'confirmation_failed')

    def test_expected_worker_shutdown_is_not_presented_as_the_motion_failure(self):
        readers=[]
        process=SimpleNamespace(stdout=io.StringIO(json.dumps({'event':'error','error':'parent lease lost'})+'\n'))
        def thread(*args,**kwargs):return SimpleNamespace(start=lambda:readers.append(kwargs['target']))
        with patch('mission.runtime.subprocess.Popen',return_value=process),patch('mission.runtime.threading.Thread',side_effect=thread):
            worker=Worker(load(),Path('robot_config_dog.py'),'preview',False)
        worker.stopping=True;output=io.StringIO()
        with contextlib.redirect_stdout(output):readers[0]()
        self.assertIn('父连接已关闭',output.getvalue())
        self.assertNotIn('parent lease lost',output.getvalue())
        self.assertEqual(worker.events[0][0]['event'],'error')


if __name__=='__main__':unittest.main()
