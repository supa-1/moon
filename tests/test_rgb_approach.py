from datetime import timedelta
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,MagicMock,patch
import numpy as np
import simple_cube_yolo as simple
from mission.config import load,master
from mission.approach_config import validate
from mission.night_vision import NightVision
from mission.rgb_approach_camera import RgbApproachCamera,RgbBundle
from arm_vision.config import load_config
from arm_vision.detector import TargetTracker


class RgbApproachTests(unittest.TestCase):
    def test_standalone_rgb_pipeline_creates_no_mono_or_depth_nodes(self):
        created=[];camera=MagicMock();output=MagicMock()
        def create(kind):
            created.append(kind)
            return camera if kind=='rgb' else output
        pipeline=SimpleNamespace(create=create)
        dai=SimpleNamespace(Pipeline=lambda:pipeline,node=SimpleNamespace(Camera='rgb',MonoCamera='mono',XLinkOut='output'),
                            CameraBoardSocket=SimpleNamespace(CAM_A='A',CAM_B='B'))
        simple.create_pipeline(dai,20.,'rgb')
        self.assertEqual(created,['rgb','output'])
        camera.setBoardSocket.assert_called_once_with('A')
        camera.setPreviewSize.assert_called_once_with(1920,1080)
        camera.preview.link.assert_called_once_with(output.input)

    def test_standalone_color_channels_are_preserved(self):
        image=np.zeros((1080,1920,3),np.uint8);image[:,:,0]=20;image[:,:,1]=80;image[:,:,2]=180
        packet=SimpleNamespace(getCvFrame=lambda:image,getFrame=Mock(side_effect=AssertionError('must use RGB pixels')))
        self.assertIs(simple.camera_image(packet,'rgb'),image)
        np.testing.assert_array_equal(image[0,0],[20,80,180])

    def adapter(self):
        camera=RgbApproachCamera.__new__(RgbApproachCamera)
        camera.rgb_size=(640,360);camera.depth_size=(640,360)
        image=np.zeros((360,640,3),np.uint8);image[:,:,2]=200
        rgb=SimpleNamespace(getSequenceNum=lambda:9,getTimestampDevice=lambda:timedelta(seconds=2.01))
        depth=SimpleNamespace(getFrame=Mock(return_value=np.full((360,640),1000,np.uint16)),
                              getTimestampDevice=lambda:timedelta(seconds=2.))
        camera.camera=SimpleNamespace(_next_pair=lambda:(rgb,depth,99.8),_color_frame=lambda p:image)
        return camera,depth

    def test_rgb_search_does_not_decode_depth_or_refresh_capture_timestamp(self):
        camera,depth=self.adapter();bundle=camera.next_bundle(include_depth=False)
        depth.getFrame.assert_not_called()
        self.assertIsNone(bundle.depth_mm);self.assertEqual(bundle.captured,99.8)
        self.assertEqual(bundle.sequence,9);self.assertAlmostEqual(bundle.sync_delta_s,.01)

    def test_rgb_depth_uses_the_same_pixel_geometry(self):
        camera,depth=self.adapter();bundle=camera.next_bundle()
        self.assertEqual(bundle.depth_mm.shape,bundle.color_bgr.shape[:2])
        depth.getFrame.return_value=np.zeros((400,640),np.uint16)
        with self.assertRaisesRegex(RuntimeError,'geometry'):camera.next_bundle()

    def test_rgb_vision_uses_color_input_and_aligned_center_depth(self):
        config=load();config['preview_ui']={'enabled':False}
        config['dog_approach'].update(depth_batch_size=3,depth_batch_min_valid=1)
        vision=NightVision(config);vision.phase='PRECISION';vision.reference={'class_id':2}
        vision.vision_config=load_config(config['vision_config'])
        target=SimpleNamespace(confidence=.8,class_id=2,class_name='cube',bbox_xyxy=(250.,100.,390.,260.))
        vision.detector=SimpleNamespace(config=vision.vision_config,detect=Mock(return_value=[target]))
        vision.tracker=TargetTracker(vision.vision_config)
        image=np.zeros((360,640,3),np.uint8);image[:,:,0]=10;image[:,:,2]=200
        depth=np.full((360,640),2500,np.uint16);depth[180,320]=1200
        vision.camera=SimpleNamespace(next_bundle=Mock())
        for sequence in range(1,4):
            now=100.+sequence*.02
            vision.camera.next_bundle.return_value=RgbBundle(image,depth,sequence,now,0.)
            with patch('mission.night_vision.time.monotonic',return_value=now):sample=vision.observe()
        self.assertIs(vision.detector.detect.call_args[0][0].color_bgr,image)
        self.assertTrue(sample['valid']);self.assertEqual(sample['depth_m'],1.2)
        self.assertEqual(vision.status['camera_source'],'OAK RGB (CAM_A)')
        self.assertEqual(vision.status['center_pixel_xy'],(320,180))

    def test_camera_switch_also_selects_matching_weight(self):
        self.assertEqual(master().DOG_APPROACH['candidate_image_size'],1920)
        self.assertEqual(master().DOG_APPROACH['confirm_image_size'],1920)
        settings=master();settings.DOG_APPROACH['camera_source']='oak_mono_left'
        with patch('mission.config.master',return_value=settings):config=load()
        generated=json.loads(Path(config['vision_config']).read_text(encoding='utf-8'))
        self.assertEqual(Path(generated['yolo_checkpoint']).name,'science_targets_gray.pt')
        config=load()
        generated=json.loads(Path(config['vision_config']).read_text(encoding='utf-8'))
        self.assertEqual(Path(generated['yolo_checkpoint']).name,'science_targets_rgb.pt')

    def test_start_selects_rgb_adapter_without_opening_night_camera(self):
        config=load();vision=NightVision(config)
        with patch('arm_vision.detector.YoloDetector') as detector, \
             patch('mission.rgb_approach_camera.RgbApproachCamera') as camera, \
             patch('mission.night_vision.NightCamera',side_effect=AssertionError('wrong camera')):
            detector.return_value.model.names={0:'science_target_1',1:'science_target_2',2:'cube'}
            vision.start()
            camera.assert_called_once()
            self.assertIs(vision.camera,camera.return_value.start.return_value)

    def test_invalid_profile_or_camera_rejected(self):
        settings=master();settings.DOG_APPROACH['camera_source']='unknown'
        with self.assertRaises(ValueError):validate(settings.DOG_APPROACH,settings.MOTION,settings.DEBUG)
        settings.DOG_APPROACH['camera_source']='oak_rgb';settings.DOG_APPROACH['model_profiles']={}
        with self.assertRaises(ValueError):validate(settings.DOG_APPROACH,settings.MOTION,settings.DEBUG)


if __name__=='__main__':unittest.main()
