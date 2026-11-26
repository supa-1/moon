"""ID-independent per-frame recognition and center-depth batch averaging."""
from dataclasses import replace
import math
import time
from types import SimpleNamespace
import numpy as np
from .night_camera import NightCamera
from .depth_average import DepthAverage,center_depth
from .rgb_vision import RgbVision
from .messages import say
from .target_classes import allowed_classes


def current_target(detections,shape,class_id,confidence):
    """Stateless choice; prior boxes and tracker IDs never affect selection."""
    classes = (class_id,) if isinstance(class_id, int) else tuple(class_id)
    candidates=[d for d in detections if d.class_id in classes and d.confidence>=confidence]
    if not candidates:return None
    h,w=shape
    return min(candidates,key=lambda d:(-d.confidence,
        math.hypot((d.bbox_xyxy[0]+d.bbox_xyxy[2])/2-w/2,
                   (d.bbox_xyxy[1]+d.bbox_xyxy[3])/2-h/2),tuple(d.bbox_xyxy)))


class NightVision(RgbVision):
    confirm_phases=('PRECISION','PREVIEW_ONLY','PREHEAT_CONFIRM')
    frozen_phases=('FREEZE_VISION','APPROACH','APPROACH_BRAKE','FINAL_STOP','RELEASE','SIT','SETTLE')

    def __init__(self,config):
        super().__init__(config)
        self.settings=config['dog_approach']
        self.camera=None
        self.reference=None  # Mission bookkeeping only; no ID/position gating.
        self.motion_progress=None
        self.event_type='target'
        self.previous_phase=None
        self.average=DepthAverage(self.settings)
        self.status={}
        self.frozen=False
        self.sample_class_id=None

    def start(self):
        from arm_vision.config import load_config
        from arm_vision.detector import YoloDetector,TargetTracker
        self.vision_config=load_config(self.config['vision_config'])
        self.detector=YoloDetector(replace(self.vision_config,
            yolo_confidence=self.settings['candidate_confidence'],yolo_image_size=self.settings['candidate_image_size']),self.config['device'])
        say('目标模型','开始','加载 '+self.vision_config.yolo_checkpoint+'；跟踪ID仅显示，不参与判定')
        self.detector.start()
        names = self.detector.model.names
        missing = [value for value in allowed_classes(self.config) if value not in names]
        if missing:
            raise ValueError('模型中不存在配置的类别：'+str(missing))
        expected = self.settings.get('target_class_names', {})
        if any(names.get(int(key)) != name for key, name in expected.items()):
            raise ValueError('模型类别名称与目标物配置不匹配，请核对权重文件')
        say('目标模型','通过','目标类别：'+str({value:names[value] for value in allowed_classes(self.config)}))
        self.tracker=TargetTracker(self.vision_config)
        if self.settings['camera_source']=='oak_rgb':
            from .rgb_approach_camera import RgbApproachCamera
            self.camera=RgbApproachCamera(self.settings,self.vision_config).start()
        else:
            self.camera=NightCamera(self.settings,self.vision_config.frame_timeout_s).start()
        return self

    def warmup(self):
        for phase in ('PREHEAT','PREHEAT_CONFIRM'):
            self.phase=phase;self.observe()
        self.phase='PREHEAT'

    def reset_trigger(self):
        super().reset_trigger();self.average.clear();self.sample_class_id=None

    def freeze(self):
        if not self.frozen:
            if self.camera:self.camera.close()
            self.frozen=True
            say('相机识别退出','完成','已关闭取图；后续只使用锁定的平均距离和里程计')
        locked=(self.motion_progress or {}).get('locked_depth_m') is not None
        self.status.setdefault('last_live_phase',self.status.get('phase'))
        self.status.setdefault('last_vision_reason',self.status.get('reason'))
        self.status.update(phase=self.phase,reason='depth_locked' if locked else self.status.get('last_vision_reason','camera_frozen_no_lock'),
                           camera_reason='depth_locked' if locked else 'camera_frozen_no_lock',
                           frozen=True,motion_progress=self.motion_progress or {})
        if self.view:self.view.update_state(self.status)
        self.event_type='held';time.sleep(.05)
        return dict(frozen=True)

    def observe(self):
        if self.frozen or self.phase in self.frozen_phases:return self.freeze()
        if self.view is None and self.config.get('preview_ui',{}).get('enabled'):
            from .preview_web import PreviewWeb
            self.view=PreviewWeb(self.config['preview_ui']).start()
        began=time.monotonic()
        confirm=self.phase in self.confirm_phases
        bundle=self.camera.next_bundle(include_depth=confirm or self.settings.get('show_live_depth',False))
        self.processed_frames+=1
        if self.phase!=self.previous_phase:
            self.average.clear();self.sample_class_id=None;self.previous_phase=self.phase
        threshold=self.settings['confirm_confidence' if confirm else 'candidate_confidence']
        size=self.settings['confirm_image_size' if confirm else 'candidate_image_size']
        self.detector.config=replace(self.detector.config,yolo_confidence=threshold,yolo_image_size=size)
        image=bundle.color_bgr if self.settings['camera_source']=='oak_rgb' else np.repeat(bundle.gray[:,:,None],3,axis=2)
        detections=self.detector.detect(SimpleNamespace(color_bgr=image))
        # Tracker output is for display only. The decision uses this frame alone.
        tracked=self.tracker.select(detections,image.shape[:2])
        classes=allowed_classes(self.config)
        if confirm and self.reference is not None and 'class_id' in self.reference:
            reference_class=self.reference['class_id']
            classes=(reference_class,) if reference_class in classes else ()
        target=current_target(detections,image.shape[:2],classes,threshold)
        if target is not None and target.class_id != self.sample_class_id:
            self.average.clear();self.sample_class_id=target.class_id
        target_id=tracked[1] if target is not None and tracked is not None and tracked[0] is target else None
        now=time.monotonic();age=now-bundle.captured
        fresh=bundle.sequence>self.last_sequence and 0<=age<=self.config['trigger_max_age_s']
        self.last_sequence=bundle.sequence
        reason='no_candidate';center_value=None;pixel=None;depth_pixel=None;center_reason=None;center_ok=False
        def image_center(box):
            return (min(image.shape[1]-1,max(0,int(round((box[0]+box[2])/2)))),
                    min(image.shape[0]-1,max(0,int(round((box[1]+box[3])/2)))))
        box_depths=[]
        if bundle.depth_mm is not None:
            for detected in detections[:50]:
                value,point,why=center_depth(bundle.depth_mm,detected.bbox_xyxy,self.settings,source_shape=image.shape[:2])
                box_depths.append(dict(bbox_xyxy=list(detected.bbox_xyxy),class_id=detected.class_id,
                    depth_m=value,center_pixel_xy=image_center(detected.bbox_xyxy) if point is not None else None,
                    depth_pixel_xy=point,reason=why,selected=detected is target))
            if target is not None:
                center_value,depth_pixel,center_reason=center_depth(bundle.depth_mm,target.bbox_xyxy,self.settings,source_shape=image.shape[:2])
                pixel=image_center(target.bbox_xyxy) if depth_pixel is not None else None
        offset=None if target is None else abs((target.bbox_xyxy[0]+target.bbox_xyxy[2])/2-image.shape[1]/2)/(image.shape[1]/2)
        depth_valid_ratio=None
        if bundle.depth_mm is not None:
            depth=bundle.depth_mm
            depth_valid_ratio=float(np.mean(np.isfinite(depth)&(depth>=self.settings['depth_min_m']*1000)&(depth<=self.settings['depth_max_m']*1000)))
        observation=dict(captured_monotonic=bundle.captured,frame_number=bundle.sequence,
            confidence=None if target is None else target.confidence,class_id=None if target is None else target.class_id,
            target_id=target_id,raw_target_id=target_id,bbox_xyxy=None if target is None else list(target.bbox_xyxy),
            class_name=None if target is None else target.class_name,valid=False,stable=False,
            stable_samples=0,depth_m=None,center_ok=False,aggregation='center_inlier_mean')
        self.average.expire(now)
        if not fresh:reason='stale_frame'
        elif target is not None:
            cx=(target.bbox_xyxy[0]+target.bbox_xyxy[2])/2
            center_ok=abs(cx-image.shape[1]/2)/(image.shape[1]/2)<=self.settings['center_tolerance_fraction']
            if not confirm:reason='candidate_stop'
            elif age>self.settings['max_measurement_age_s']:reason='stale_depth'
            else:
                center_value,depth_pixel,center_reason=center_depth(bundle.depth_mm,target.bbox_xyxy,self.settings,source_shape=image.shape[:2])
                pixel=image_center(target.bbox_xyxy) if depth_pixel is not None else None
                self.average.add(center_value,bundle.captured,bundle.sequence,time.monotonic())
                reason='depth_batch_collecting'
        batch=self.average.summary(time.monotonic())
        if confirm and fresh and target is not None and age<=self.settings['max_measurement_age_s']:
            reason=batch['reason']
            if reason=='depth_mean_ready':
                observation.update(valid=True,stable=True,depth_m=batch['mean_m'],
                    captured_monotonic=batch['captured_monotonic'],frame_number=batch['frame_number'])
                if not center_ok:reason='off_center'
        observation.update(stable_samples=batch['inlier_count'],center_ok=center_ok,
            sample_count=batch['sample_count'],sample_span_s=batch['span_s'],reason=reason,
            center_depth_m=center_value,center_depth_reason=center_reason,
            preview_mean_m=batch['preview_mean_m'],preview_inlier_count=batch['preview_inlier_count'],
            preview_outlier_count=batch['preview_outlier_count'],valid_count=batch['valid_count'],invalid_count=batch['invalid_count'])
        self.count=batch['sample_count'] if confirm else int(fresh and target is not None)
        self.status=dict(phase=self.phase,reason=reason,frame_number=bundle.sequence,candidate_count=len(detections),
            confidence=None if target is None else round(target.confidence,4),target_id=target_id,
            class_id=None if target is None else target.class_id,
            class_name=None if target is None else target.class_name,
            target_class_ids=list(allowed_classes(self.config)),model_path=self.vision_config.yolo_checkpoint,
            selected_bbox=None if target is None else list(target.bbox_xyxy),hit_count=self.count,
            required_samples=self.settings['depth_batch_size'] if confirm else 1,
            trigger_confidence=threshold,detector_confidence=threshold,
            max_age_s=self.settings['max_measurement_age_s'] if confirm else self.config['trigger_max_age_s'],
            captured_monotonic=bundle.captured,frame_age_s=round(age,3),processing_s=round(time.monotonic()-began,3),
            depth_m=batch['mean_m'],camera_source='OAK RGB (CAM_A)' if self.settings['camera_source']=='oak_rgb' else 'OAK mono-left',sync_delta_s=bundle.sync_delta_s,frozen=False,
            id_policy='ignored',center_pixel_xy=pixel,center_depth_m=center_value,center_depth_reason=center_reason,
            depth_pixel_xy=depth_pixel,camera_image_size=[image.shape[1],image.shape[0]],
            depth_image_size=None if bundle.depth_mm is None else [bundle.depth_mm.shape[1],bundle.depth_mm.shape[0]],
            inference_image_size=size,
            sample_count=batch['sample_count'],valid_count=batch['valid_count'],invalid_count=batch['invalid_count'],
            outlier_count=batch['outlier_count'],inlier_count=batch['inlier_count'],
            minimum_inliers=self.settings['depth_batch_min_valid'],depth_sampling='bbox_center_pixel' if confirm else 'display_only',
            preview_mean_m=batch['preview_mean_m'],preview_inlier_count=batch['preview_inlier_count'],
            preview_outlier_count=batch['preview_outlier_count'],preview_spread_m=batch['preview_spread_m'],
            batch_required_samples=self.settings['depth_batch_size'],box_depths=box_depths,
            center_ok=center_ok,center_offset_fraction=offset,center_tolerance_fraction=self.settings['center_tolerance_fraction'],
            depth_valid_ratio=depth_valid_ratio,depth_min_m=self.settings['depth_min_m'],depth_max_m=self.settings['depth_max_m'],
            motion_progress=self.motion_progress or {})
        self.report_detection(self.status)
        if self.view:self.view.publish(image,detections,self.status)
        self.event_type='measurement' if confirm else 'target'
        if confirm:return observation
        return observation if fresh and target is not None else None

    def report_detection(self,status):
        from .depth_diagnostics import depth_line
        now=time.monotonic();key=(status['phase'],status['reason'])
        if key!=self.last_diagnostic or now-self.last_diagnostic_at>=1.:
            say('目标深度诊断','反馈',depth_line(status))
            self.last_diagnostic,self.last_diagnostic_at=key,now

    def close(self):
        try:
            if self.camera:self.camera.close()
        finally:
            if self.view:self.view.close();self.view=None
