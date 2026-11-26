from dataclasses import replace
from enum import Enum
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock,Mock,patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'arm/jetson'))
from mission.config import load
from mission.night_camera import NightCamera,MonoBundle,sample_depth
from mission.night_vision import NightVision
from arm_vision.config import load_config
from arm_vision.detector import TargetTracker


class DepthTests(unittest.TestCase):
    def setUp(self):self.settings=load()['dog_approach'];self.bbox=[10.,10.,90.,90.]
    def test_mm_to_m_valid_uniform_object(self):
        distance,reason,count=sample_depth(np.full((100,100),1200,np.uint16),self.bbox,self.settings)
        self.assertEqual(distance,1.2);self.assertEqual(reason,'depth_valid');self.assertGreater(count,40)
    def test_holes_and_mixed_background_rejected(self):
        holes=np.zeros((100,100),np.uint16)
        mixed=np.full((100,100),700,np.uint16);mixed[:,50:]=2000
        self.assertIsNone(sample_depth(holes,self.bbox,self.settings)[0])
        self.assertEqual(sample_depth(mixed,self.bbox,self.settings)[1],'depth_surface_mixed')
    def test_roi_ignores_bbox_background_edge(self):
        depth=np.full((100,100),2500,np.uint16);depth[30:70,30:70]=800
        self.assertEqual(sample_depth(depth,self.bbox,self.settings)[0],.8)


class VisionTests(unittest.TestCase):
    def make(self):
        config=load();config['preview_ui']={'enabled':False}
        config['dog_approach']['camera_source']='oak_mono_left'
        config['dog_approach']['show_live_depth']=False
        config['dog_approach'].update(depth_batch_size=5,depth_batch_min_valid=3,
                                    candidate_image_size=416,confirm_image_size=640)
        vision=NightVision(config);vision.vision_config=load_config(config['vision_config'])
        vision.tracker=TargetTracker(vision.vision_config)
        target=SimpleNamespace(confidence=.48,class_id=0,class_name='rubiks_cube',bbox_xyxy=(250.,100.,390.,280.))
        vision.detector=SimpleNamespace(config=vision.vision_config,detect=Mock(return_value=[target]))
        vision.camera=SimpleNamespace(next_bundle=Mock(),close=Mock())
        return vision,target
    def bundle(self,seq,now,center_mm=1000):
        depth=np.full((400,640),2500,np.uint16)
        depth[190,320]=center_mm
        return MonoBundle(np.full((400,640),80,np.uint8),depth,seq,now,0.)
    def observe(self,vision,seq,center_mm=1000):
        now=100.+seq*.02;vision.camera.next_bundle.return_value=self.bundle(seq,now,center_mm)
        with patch('mission.night_vision.time.monotonic',return_value=now):return vision.observe()
    def test_gray_is_replicated_to_three_channels_without_resizing(self):
        vision,target=self.make();vision.phase='WALK'
        obs=self.observe(vision,1)
        image=vision.detector.detect.call_args[0][0].color_bgr
        self.assertEqual(image.shape,(400,640,3));self.assertTrue(np.all(image[:,:,0]==image[:,:,1]))
        self.assertEqual(obs['confidence'],.48);self.assertEqual(vision.event_type,'target')
        self.assertIsNone(obs['depth_m']);vision.camera.next_bundle.assert_called_once_with(include_depth=False)
    def test_collects_center_pixels_then_arithmetic_mean(self):
        vision,_=self.make();vision.phase='PRECISION'
        for seq in range(1,6):
            obs=self.observe(vision,seq)
            self.assertEqual(obs['stable'],seq==5)
        self.assertEqual(obs['depth_m'],1.)  # Neighbour pixels are 2.5m; only center is used.
        self.assertEqual(vision.detector.config.yolo_image_size,640)
        self.assertEqual(vision.status['center_pixel_xy'],(320,190))
    def test_freeze_closes_camera_once_and_never_calls_detector_or_capture(self):
        vision,_=self.make();vision.phase='FREEZE_VISION'
        vision.motion_progress={'locked_depth_m':1.,'stop_distance_m':.3}
        with patch('mission.night_vision.time.sleep'):
            for phase in ('FREEZE_VISION','APPROACH','APPROACH_BRAKE','SIT'):
                vision.phase=phase;obs=vision.observe();self.assertTrue(obs['frozen'])
        vision.camera.close.assert_called_once();vision.camera.next_bundle.assert_not_called()
        vision.detector.detect.assert_not_called()
    def test_old_reference_id_and_position_do_not_filter_current_box(self):
        vision,_=self.make();vision.phase='PRECISION'
        vision.reference={'target_id':99,'bbox_xyxy':[1.,1.,10.,10.]}
        for seq in range(1,6):obs=self.observe(vision,seq)
        self.assertTrue(obs['valid']);self.assertEqual(obs['depth_m'],1.)
    def test_changing_ids_do_not_clear_batch_or_block_receiver(self):
        vision,target=self.make();vision.phase='PRECISION'
        vision.reference=dict(target_id=3,frame_number=0,class_id=0,captured_monotonic=99.8)
        for seq,tracking_id in enumerate((7,1,None,99,0),start=1):
            vision.tracker=SimpleNamespace(select=lambda detections,shape,tracking_id=tracking_id:(target,tracking_id))
            obs=self.observe(vision,seq)
        self.assertEqual(obs['target_id'],0);self.assertTrue(obs['stable'])
        from mission.approach_flow import ApproachMachine
        machine=ApproachMachine(vision.config);machine.reference=vision.reference
        self.assertTrue(machine.measurement_valid(obs,100.1,after=100.))
    def test_missing_detection_keeps_samples_without_inventing_a_box(self):
        vision,target=self.make();vision.phase='PRECISION'
        self.observe(vision,1);vision.detector.detect.return_value=[]
        obs=self.observe(vision,2)
        self.assertEqual(obs['sample_count'],1);self.assertFalse(obs['valid'])
        self.assertIsNone(vision.status['selected_bbox']);self.assertIsNone(vision.status['confidence'])
        vision.detector.detect.return_value=[target]
        for seq in range(3,7):obs=self.observe(vision,seq)
        self.assertTrue(obs['stable']);self.assertEqual(obs['sample_count'],5)
    def test_zero_center_is_invalid_even_if_neighbours_have_depth(self):
        vision,_=self.make();vision.phase='PRECISION';obs=self.observe(vision,1,0)
        self.assertFalse(obs['valid']);self.assertEqual(vision.status['invalid_count'],1)
        self.assertEqual(vision.status['center_depth_m'],0.)
    def test_invalid_and_outlier_removed_before_mean(self):
        vision,_=self.make();vision.phase='PRECISION'
        for seq,value in enumerate((1000,1010,0,2700,1020),start=1):obs=self.observe(vision,seq,value)
        self.assertTrue(obs['valid']);self.assertAlmostEqual(obs['depth_m'],1.01)
        self.assertEqual(vision.status['invalid_count'],1);self.assertEqual(vision.status['outlier_count'],1)
        self.assertEqual(vision.status['inlier_count'],3)
    def test_raw_detections_are_drawn_independent_of_selection(self):
        vision,target=self.make();vision.phase='PRECISION';vision.view=Mock()
        other=SimpleNamespace(confidence=.9,class_id=0,class_name='rubiks_cube',bbox_xyxy=(20.,20.,60.,60.))
        vision.detector.detect.return_value=[target,other]
        self.observe(vision,1)
        self.assertEqual(vision.status['candidate_count'],2)
        self.assertEqual(vision.status['confidence'],.9)
        self.assertEqual(vision.view.publish.call_args[0][1],[target,other])


class PipelineTests(unittest.TestCase):
    def test_search_does_not_read_depth_pixels_and_keeps_exposure_timestamp(self):
        import datetime
        settings=load()['dog_approach']
        mono=SimpleNamespace(getSequenceNum=lambda:7,getFrame=lambda:np.zeros((400,640),np.uint8),
            getTimestampDevice=lambda:datetime.timedelta(seconds=9.9),getTimestamp=lambda:datetime.timedelta(seconds=9.9))
        depth=SimpleNamespace(getSequenceNum=lambda:7,getFrame=Mock(side_effect=AssertionError('search must not read depth pixels')),
            getTimestampDevice=mono.getTimestampDevice,getTimestamp=mono.getTimestamp)
        camera=NightCamera(settings);camera.device=object()
        camera.sync=SimpleNamespace(add=lambda *args:None,pop_pair=lambda:(mono,depth))
        camera.q_mono=camera.q_depth=SimpleNamespace(tryGetAll=lambda:[])
        camera.dai=SimpleNamespace(Clock=SimpleNamespace(now=lambda:datetime.timedelta(seconds=10)))
        with patch('mission.night_camera.time.monotonic',return_value=100.):bundle=camera.next_bundle(include_depth=False)
        self.assertIsNone(bundle.depth_mm);depth.getFrame.assert_not_called()
        self.assertAlmostEqual(bundle.captured,99.9)

    def test_only_two_mono_cameras_and_left_rectified_depth_same_geometry(self):
        created=[];cameras=[];outputs=[]
        class Align(Enum):RIGHT=0;RECTIFIED_LEFT=1
        stereo=MagicMock();stereo.initialConfig.get.return_value=SimpleNamespace(algorithmControl=SimpleNamespace(depthAlign=Align.RIGHT))
        class Pipeline:
            def setCalibrationData(self,calibration):pass
            def create(self,kind):
                created.append(kind)
                if kind=='stereo':return stereo
                node=MagicMock()
                (cameras if kind=='mono' else outputs).append(node)
                return node
        dai=SimpleNamespace(Pipeline=Pipeline,node=SimpleNamespace(MonoCamera='mono',StereoDepth=SimpleNamespace(PresetMode=SimpleNamespace(HIGH_DENSITY=1)),XLinkOut='out'),
            MonoCameraProperties=SimpleNamespace(SensorResolution=SimpleNamespace(THE_400_P=400,THE_720_P=720,THE_800_P=800)),
            CameraBoardSocket=SimpleNamespace(CAM_B='B',CAM_C='C'))
        # The fake StereoDepth class token must also carry PresetMode.
        token=dai.node.StereoDepth
        old_create=Pipeline.create
        def create(self,kind):return old_create(self,'stereo' if kind is token else kind)
        Pipeline.create=create
        NightCamera(load()['dog_approach']).create_pipeline(dai,object())
        self.assertEqual(created,['mono','mono','stereo','out','out'])
        cameras[0].setBoardSocket.assert_called_once_with('B');cameras[1].setBoardSocket.assert_called_once_with('C')
        stereo.setDepthAlign.assert_called_once_with(Align.RECTIFIED_LEFT)
        stereo.rectifiedLeft.link.assert_called_once_with(outputs[0].input)
        stereo.depth.link.assert_called_once_with(outputs[1].input)
        stereo.setOutputSize.assert_not_called()


if __name__=='__main__':unittest.main()
