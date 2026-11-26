"""Walking detection must accept RGB alone and must not create a stereo node."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch,MagicMock
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'arm/jetson'))
from mission.config import load
from mission.rgb_vision import RgbVision
from arm_vision.detector import YoloDetector


class RgbOnlyTests(unittest.TestCase):
    def test_detector_does_not_require_depth_field(self):
        cfg=SimpleNamespace(yolo_confidence=.4,yolo_image_size=416,target_class_id=0)
        detector=YoloDetector(cfg)
        tensor=lambda array:SimpleNamespace(detach=lambda:SimpleNamespace(cpu=lambda:SimpleNamespace(numpy=lambda:np.array(array))))
        detector.model=SimpleNamespace(predict=lambda **kwargs:[SimpleNamespace(
            names={0:'rubiks_cube'},boxes=SimpleNamespace(xyxy=tensor([[10.,10.,60.,60.]]),
                                                        conf=tensor([.9]),cls=tensor([0])))])
        result=detector.detect(SimpleNamespace(color_bgr=np.zeros((360,640,3),dtype=np.uint8)))
        self.assertEqual(len(result),1)
        self.assertEqual(result[0].class_name,'rubiks_cube')

    def test_preview_pipeline_has_only_rgb_camera_and_output(self):
        created=[]
        camera=MagicMock();output=MagicMock()
        class Pipeline:
            def setCalibrationData(self,calibration):pass
            def create(self,kind):
                created.append(kind)
                return camera if kind=='Camera' else output
        device=MagicMock()
        dai=SimpleNamespace(__version__='2.29.0',Device=lambda:device,Pipeline=Pipeline,
            node=SimpleNamespace(Camera='Camera',XLinkOut='XLinkOut'),
            CameraBoardSocket=SimpleNamespace(CAM_A='A'),
            CameraProperties=SimpleNamespace(WarpMeshSource=SimpleNamespace(CALIBRATION='calibration')))
        with patch.dict(sys.modules,depthai=dai),patch.object(YoloDetector,'start',lambda self:None):
            vision=RgbVision(load()).start()
            self.assertEqual(created,['Camera','XLinkOut'])
            vision.close()


if __name__=='__main__':unittest.main()
