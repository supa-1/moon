"""Preview uses recognition frames; none of these tests connects to hardware."""
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'arm/jetson'))
from mission.config import load
from mission.preview_web import PreviewWeb, PAGE
from mission.rgb_vision import RgbVision
from mission.runtime import Worker


class TriggerTests(unittest.TestCase):
    def setUp(self):
        self.config = load()
        self.vision = RgbVision(self.config)
        self.target = SimpleNamespace(confidence=.9, class_id=0, class_name='rubiks_cube',
                                      bbox_xyxy=(2, 2, 12, 12))

    def evaluate(self, seq, age=.1, target_id=1, candidate=True):
        with patch('mission.rgb_vision.time.monotonic', return_value=100):
            return self.vision.evaluate(seq, 100-age, (self.target, target_id) if candidate else None)

    def test_three_fresh_frames_same_target_then_trigger_original_capture(self):
        self.assertEqual(self.evaluate(1)[1], 'collecting')
        self.assertEqual(self.evaluate(2)[1], 'collecting')
        result, reason = self.evaluate(3)
        self.assertEqual(reason, 'trigger_ready')
        self.assertEqual(result['captured_monotonic'], 99.9)
        self.assertEqual(result['frame_number'], 3)

    def test_no_box_and_low_confidence_reset_consecutive_count(self):
        self.evaluate(1)
        self.assertEqual(self.evaluate(2, candidate=False), (None, 'no_candidate'))
        self.assertEqual(self.vision.count, 0)
        self.target.confidence=.64
        self.assertEqual(self.evaluate(3), (None, 'low_confidence'))
        self.target.confidence=.9
        self.assertEqual(self.evaluate(4)[1], 'collecting')
        self.assertEqual(self.vision.count, 1)

    def test_changed_id_restarts_count(self):
        self.evaluate(1); self.evaluate(2)
        self.assertEqual(self.evaluate(3, target_id=2)[1], 'collecting')
        self.assertEqual(self.vision.count, 1)

    def test_stale_future_and_duplicate_frames_never_trigger(self):
        for seq in (1, 2): self.evaluate(seq)
        self.assertEqual(self.evaluate(2)[1], 'duplicate_frame')
        self.assertEqual(self.evaluate(3, age=1)[1], 'stale_frame')
        self.assertEqual(self.evaluate(4, age=-.1)[1], 'stale_frame')
        self.assertEqual(self.vision.count, 0)

    def test_preview_does_not_modify_detector_frame_or_timestamp(self):
        import datetime
        frame=np.zeros((40,60,3), dtype=np.uint8)
        packet=SimpleNamespace(getSequenceNum=lambda:1,
                               getTimestamp=lambda:datetime.timedelta(seconds=10), getCvFrame=lambda:frame)
        self.vision.config['preview_ui']['enabled']=False
        self.vision.view=Mock()
        self.vision.vision_config=SimpleNamespace(frame_timeout_s=2, yolo_confidence=.4)
        self.vision.dai=SimpleNamespace(Clock=SimpleNamespace(now=lambda:datetime.timedelta(seconds=10)))
        self.vision.queue=SimpleNamespace(tryGetAll=lambda:[packet])
        self.vision.detector=SimpleNamespace(detect=lambda incoming:[self.target])
        self.vision.tracker=SimpleNamespace(select=lambda detections,shape:(self.target,1))
        self.vision.count=2;self.vision.previous_id=1
        with patch('mission.rgb_vision.time.monotonic',return_value=100):
            observed=self.vision.observe()
        self.assertEqual(observed['captured_monotonic'],100)
        self.assertIs(self.vision.view.publish.call_args[0][0],frame)
        self.assertEqual(self.vision.view.publish.call_args[0][2]['reason'],'trigger_ready')
        self.assertFalse(frame.any())

    def test_display_disabled_still_detects_target_without_starting_web_server(self):
        import datetime
        frame=np.zeros((40,60,3), dtype=np.uint8)
        packet=SimpleNamespace(getSequenceNum=lambda:1,
                               getTimestamp=lambda:datetime.timedelta(seconds=10), getCvFrame=lambda:frame)
        self.vision.config['preview_ui']={'enabled':False}
        self.vision.vision_config=SimpleNamespace(frame_timeout_s=2, yolo_confidence=.4)
        self.vision.dai=SimpleNamespace(Clock=SimpleNamespace(now=lambda:datetime.timedelta(seconds=10)))
        self.vision.queue=SimpleNamespace(tryGetAll=lambda:[packet])
        self.vision.detector=SimpleNamespace(detect=lambda incoming:[self.target])
        self.vision.tracker=SimpleNamespace(select=lambda detections,shape:(self.target,1))
        self.vision.count=2;self.vision.previous_id=1
        with patch.object(PreviewWeb,'start',side_effect=AssertionError('Display must stay off')),patch('mission.rgb_vision.time.monotonic',return_value=100):
            observation=self.vision.observe()
        self.assertEqual(observation['class_id'],0)
        self.assertEqual(observation['confidence'],.9)
        self.assertIsNone(self.vision.view)


class WebTests(unittest.TestCase):
    def test_read_only_routes_and_jpeg_from_copy(self):
        view=PreviewWeb(dict(host='127.0.0.1',port=0,fps=5,jpeg_quality=75)).start()
        base='http://127.0.0.1:%s'%view.server.server_address[1]
        try:
            page=urlopen(base).read().decode('utf-8')
            self.assertIn('置信度',page)
            self.assertIn("join('\\n')",page)  # Valid JS escapes, not literal newlines inside strings.
            self.assertNotIn('<button',page)
            with self.assertRaises(HTTPError) as error:urlopen(base+'/frame.jpg')
            self.assertEqual(error.exception.code,503)
            frame=np.zeros((60,100,3), dtype=np.uint8)
            detection=SimpleNamespace(bbox_xyxy=(10,10,40,40), confidence=.9, class_name='rubiks_cube')
            status=dict(phase='WALK',reason='trigger_ready',frame_number=10,hit_count=3,
                        required_samples=3,trigger_confidence=.65)
            view.publish(frame,[detection],status)
            self.assertFalse(frame.any())
            self.assertTrue(urlopen(base+'/frame.jpg').read().startswith(b'\xff\xd8'))
            snapshot=json.load(urlopen(base+'/status.json'))
            self.assertEqual(snapshot['frame_number'],10)
            self.assertEqual(snapshot['phase'],'WALK')
            self.assertTrue(snapshot['has_image'])
            with self.assertRaises(HTTPError) as error:urlopen(Request(base+'/stand',data=b'go',method='POST'))
            self.assertEqual(error.exception.code,501)
        finally:view.close()
        self.assertIsNone(view.server)

    def test_refuses_nonlocal_bind(self):
        with self.assertRaises(RuntimeError):
            PreviewWeb(dict(host='0.0.0.0',port=8765)).start()

    def test_heartbeat_phase_is_display_only_and_no_lease_when_stopping(self):
        worker=object.__new__(Worker)
        worker.stopping=False
        worker.process=SimpleNamespace(poll=lambda:None,stdin=io.StringIO())
        with patch('mission.runtime.time.monotonic',return_value=12):worker.heartbeat(True,phase='WALK')
        self.assertEqual(json.loads(worker.process.stdin.getvalue()),dict(lease=True,monotonic_s=12,phase='WALK'))
        before=worker.process.stdin.getvalue()
        worker.stopping=True;worker.heartbeat(True,phase='WALK')
        self.assertEqual(worker.process.stdin.getvalue(),before)

    def test_viewer_never_loads_sdk_or_robot_backend(self):
        import camera_view
        calls=[]
        class FakeWorker:
            def __init__(self,*args):
                calls.append(args)
                self.events=[];self.process=SimpleNamespace(poll=lambda:None)
            def heartbeat(self,allowed,phase=None):
                self.phase=phase
                raise KeyboardInterrupt()
            def close(self):calls.append('closed')
        with patch.object(camera_view,'Worker',FakeWorker),patch.object(camera_view,'load',return_value=load()),patch.dict(sys.modules,bpx_sdk=None):
            with self.assertRaises(KeyboardInterrupt):camera_view.main([])
        self.assertEqual(calls[0][2:4],('preview',False))
        self.assertEqual(calls[-1],'closed')


if __name__ == '__main__':unittest.main()
