"""Native RGB pixels and RGB/depth coordinates; no hardware is opened."""
from datetime import timedelta
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'arm/jetson'))
from arm_vision.camera import OakDCamera
from arm_vision.config import VisionConfig,load_config
from arm_vision.detector import YoloDetector,TargetTracker
from mission.config import load
from mission.depth_average import center_depth
from mission.night_vision import NightVision
from mission.rgb_approach_camera import RgbApproachCamera,RgbBundle


class OriginalRgbTests(unittest.TestCase):
    def test_native_output_and_depth_retain_same_camera_field(self):
        rgb,left,right,stereo,out_rgb,out_depth=[MagicMock() for _ in range(6)]
        pipeline=MagicMock();pipeline.create.side_effect=[rgb,left,right,stereo,out_rgb,out_depth]
        dai=SimpleNamespace(Pipeline=lambda:pipeline,
            node=SimpleNamespace(Camera='rgb',MonoCamera='mono',StereoDepth='stereo',XLinkOut='out'),
            CameraBoardSocket=SimpleNamespace(CAM_A='A',CAM_B='B',CAM_C='C'),
            CameraProperties=SimpleNamespace(WarpMeshSource=SimpleNamespace(CALIBRATION='mesh',NONE='none')),
            MonoCameraProperties=SimpleNamespace(SensorResolution=SimpleNamespace(THE_720_P='720p')))
        dai.node.StereoDepth=SimpleNamespace(PresetMode=SimpleNamespace(HIGH_DENSITY='dense'))
        camera=OakDCamera(VisionConfig(),rgb_size=(1920,1080));camera.dai=dai
        calibration=object();camera._create_pipeline(calibration,135)
        pipeline.setCalibrationData.assert_called_once_with(calibration)
        rgb.setSize.assert_called_once_with(1920,1080)
        rgb.setVideoSize.assert_called_once_with(1920,1080)
        rgb.setPreviewSize.assert_called_once_with(1920,1080)
        rgb.setMeshSource.assert_called_once_with('mesh')
        rgb.initialControl.setManualFocus.assert_called_once_with(135)
        stereo.setDepthAlign.assert_called_once_with('A')
        stereo.setOutputSize.assert_called_once_with(640,360)
        stereo.setOutputKeepAspectRatio.assert_called_once_with(True)
        rgb.preview.link.assert_called_once_with(out_rgb.input)

    def test_legacy_arm_and_calibration_profile_stay_640x360(self):
        self.assertEqual(OakDCamera(VisionConfig()).rgb_size,(640,360))
        with self.assertRaises(ValueError):OakDCamera(VisionConfig(),rgb_size=(1920,1200))
        with self.assertRaises(ValueError):OakDCamera(VisionConfig(),raw_rgb=True,rgb_size=(1920,1080))
        camera=OakDCamera(VisionConfig(),rgb_size=(1920,1080))
        with self.assertRaisesRegex(RuntimeError,'adapter'):camera.next_bundle()

    def test_camera_rejects_accidentally_downscaled_rgb(self):
        camera=OakDCamera(VisionConfig(),rgb_size=(1920,1080))
        image=np.zeros((1080,1920,3),np.uint8)
        self.assertIs(camera._color_frame(SimpleNamespace(getCvFrame=lambda:image)),image)
        with self.assertRaisesRegex(RuntimeError,'Unexpected RGB size'):
            camera._color_frame(SimpleNamespace(getCvFrame=lambda:image[::3,::3]))

    def test_small_offcenter_box_maps_to_depth_without_resizing_image(self):
        settings=load()['dog_approach'];depth=np.full((360,640),2800,np.uint16)
        depth[120,400]=850
        # A 12x12-pixel target around (1200,360) in the original RGB image.
        value,pixel,reason=center_depth(depth,(1194.,354.,1206.,366.),settings,(1080,1920))
        self.assertEqual((value,pixel,reason),(.85,(400,120),'center_depth_valid'))
        self.assertEqual(center_depth(depth,(1916.,1076.,1920.,1080.),settings,(1080,1920))[1],(639,359))
        self.assertEqual(center_depth(depth,(-12.,0.,-2.,8.),settings,(1080,1920))[2],'center_outside_image')
        self.assertEqual(center_depth(depth,(1.,1.,10.,10.),settings,(1200,1920))[2],'center_geometry_mismatch')

    def test_full_resolution_frame_reaches_yolo_and_center_marker_uses_rgb_coordinates(self):
        config=load();config['preview_ui']={'enabled':False}
        config['dog_approach'].update(depth_batch_size=3,depth_batch_min_valid=1)
        vision=NightVision(config);vision.phase='PRECISION';vision.reference={'class_id':0}
        vision.vision_config=load_config(config['vision_config']);vision.tracker=TargetTracker(vision.vision_config)
        target=SimpleNamespace(confidence=.9,class_id=0,class_name='science_target_1',bbox_xyxy=(1194.,354.,1206.,366.))
        vision.detector=SimpleNamespace(config=vision.vision_config,detect=Mock(return_value=[target]))
        image=np.zeros((1080,1920,3),np.uint8);image[360,1200]=[7,80,203]
        depth=np.full((360,640),2800,np.uint16);depth[120,400]=850
        vision.camera=SimpleNamespace(next_bundle=Mock())
        for seq in range(1,4):
            now=100.+seq*.02
            vision.camera.next_bundle.return_value=RgbBundle(image,depth,seq,now,0.)
            with patch('mission.night_vision.time.monotonic',return_value=now):sample=vision.observe()
        self.assertIs(vision.detector.detect.call_args[0][0].color_bgr,image)
        self.assertEqual(vision.detector.config.yolo_image_size,1920)
        self.assertEqual(sample['depth_m'],.85);self.assertTrue(sample['valid'])
        self.assertEqual(vision.status['center_pixel_xy'],(1200,360))
        self.assertEqual(vision.status['depth_pixel_xy'],(400,120))
        self.assertEqual(vision.status['camera_image_size'],[1920,1080])
        self.assertEqual(vision.status['depth_image_size'],[640,360])
        np.testing.assert_array_equal(image[360,1200],[7,80,203])

    def test_detector_requests_native_scale_rectangular_inference(self):
        detector=YoloDetector(VisionConfig(yolo_image_size=1920,target_class_id=None))
        detector.model=SimpleNamespace(predict=Mock(return_value=[SimpleNamespace(boxes=None)]))
        image=np.zeros((1080,1920,3),np.uint8)
        detector.detect(SimpleNamespace(color_bgr=image))
        args=detector.model.predict.call_args.kwargs
        self.assertIs(args['source'],image);self.assertEqual(args['imgsz'],1920);self.assertTrue(args['rect'])

    def test_adapter_accepts_native_rgb_and_does_not_decode_depth_in_search(self):
        camera=RgbApproachCamera.__new__(RgbApproachCamera)
        camera.rgb_size=(1920,1080);camera.depth_size=(640,360)
        image=np.zeros((1080,1920,3),np.uint8)
        rgb=SimpleNamespace(getSequenceNum=lambda:8,getTimestampDevice=lambda:timedelta(seconds=1.))
        depth=SimpleNamespace(getFrame=Mock(return_value=np.ones((360,640),np.uint16)),
                              getTimestampDevice=lambda:timedelta(seconds=1.))
        camera.camera=SimpleNamespace(_next_pair=lambda:(rgb,depth,99.),_color_frame=lambda p:image)
        search=camera.next_bundle(False);depth.getFrame.assert_not_called();self.assertIsNone(search.depth_mm)
        self.assertEqual(search.color_bgr.shape,(1080,1920,3))
        self.assertEqual(camera.next_bundle().depth_mm.shape,(360,640))
        depth.getFrame.return_value=np.ones((400,640),np.uint16)
        with self.assertRaisesRegex(RuntimeError,'geometry'):camera.next_bundle()


if __name__=='__main__':unittest.main()
