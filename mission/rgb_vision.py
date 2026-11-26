"""Walking-stage RGB-only detector: no stereo pipeline or depth computation."""
from __future__ import annotations
import time
from types import SimpleNamespace


class RgbVision:
    def __init__(self, config):
        self.config = config
        self.device = None
        self.last_sequence = -1
        self.previous_id = None
        self.count = 0
        self.processed_frames = 0
        self.view = None
        self.phase = 'UNREPORTED'
        self.last_diagnostic = None
        self.last_diagnostic_at = float('-inf')

    def start(self):
        from .messages import say
        say('视觉依赖','开始','导入 DepthAI 和识别模块')
        import depthai as dai
        from arm_vision.config import load_config
        from arm_vision.detector import YoloDetector, TargetTracker
        self.vision_config = load_config(self.config['vision_config'])
        self.detector = YoloDetector(self.vision_config, self.config['device'])
        say('魔方模型','开始','加载权重并选择推理设备')
        self.detector.start()
        say('魔方模型','通过','权重加载完成')
        self.tracker = TargetTracker(self.vision_config)
        if str(dai.__version__).split('.')[0] != '2':
            raise RuntimeError('The supplied camera driver requires DepthAI 2.x')
        self.dai = dai
        say('RGB相机','开始','打开 OAK 设备并启动纯 RGB 管线')
        self.device = dai.Device()
        try:
            calibration = self.device.readCalibration2()
            pipeline = dai.Pipeline()
            pipeline.setCalibrationData(calibration)
            camera = pipeline.create(dai.node.Camera)
            camera.setBoardSocket(dai.CameraBoardSocket.CAM_A)
            camera.setSize(1920, 1080)
            camera.setVideoSize(1920, 1080)
            camera.setPreviewSize(self.vision_config.width, self.vision_config.height)
            camera.setFps(self.vision_config.fps)
            camera.initialControl.setManualFocus(int(calibration.getLensPosition(dai.CameraBoardSocket.CAM_A)))
            camera.setMeshSource(dai.CameraProperties.WarpMeshSource.CALIBRATION)
            output = pipeline.create(dai.node.XLinkOut)
            output.setStreamName('rgb')
            camera.preview.link(output.input)
            self.device.startPipeline(pipeline)
            self.queue = self.device.getOutputQueue('rgb', maxSize=1, blocking=False)
            say('RGB相机','通过','设备和输出队列已建立，随后验证实际图像')
            return self
        except BaseException:
            self.close()
            raise

    def reset_trigger(self):
        self.count=0
        self.previous_id=None
        self.tracker.clear()

    def trace(self, stage, started=None, detail=''):
        if self.config.get('vision_trace',False) or self.processed_frames<=3:
            from .messages import say
            say('视觉定位/'+stage,'开始' if started is None else '完成',
                ('耗时=%.3fs；'%(time.monotonic()-started) if started is not None else '')+detail)

    def observe(self):
        from arm_vision.camera import capture_monotonic
        if self.view is None and self.config.get('preview_ui', {}).get('enabled'):
            from .preview_web import PreviewWeb
            self.view = PreviewWeb(self.config['preview_ui']).start()
        self.processed_frames += 1
        began=time.monotonic()
        self.trace('取图',detail='处理序号=%s'%self.processed_frames)
        deadline = time.monotonic()+self.vision_config.frame_timeout_s
        packet = None
        while time.monotonic() < deadline:
            packets = self.queue.tryGetAll()
            if packets:
                packet = packets[-1]
                break
            time.sleep(.002)
        if packet is None:
            raise TimeoutError('RGB camera stopped producing frames')
        self.trace('取图',began)
        decoded=time.monotonic()
        self.trace('图像解码')
        sequence = int(packet.getSequenceNum())
        captured = capture_monotonic([packet.getTimestamp().total_seconds()],
                                    self.dai.Clock.now().total_seconds(), time.monotonic())
        frame = packet.getCvFrame()
        self.trace('图像解码',decoded,detail='shape=%s；相机序号=%s'%(frame.shape,sequence))
        inferred=time.monotonic()
        self.trace('YOLO推理')
        detections = self.detector.detect(SimpleNamespace(color_bgr=frame))
        self.trace('YOLO推理',inferred,detail='候选框数=%s'%len(detections))
        tracked=time.monotonic()
        self.trace('目标筛选')
        selected = self.tracker.select(detections, frame.shape[:2])
        self.trace('目标筛选',tracked,detail='命中候选=%s；图像年龄=%.3fs；总耗时=%.3fs'%(selected is not None,time.monotonic()-captured,time.monotonic()-began))
        observation, reason = self.evaluate(sequence, captured, selected)
        age = time.monotonic()-captured
        status = dict(phase=self.phase, reason=reason, frame_number=sequence,
                      candidate_count=len(detections),
                      confidence=None if selected is None else round(selected[0].confidence, 4),
                      target_id=None if selected is None else selected[1],
                      selected_bbox=None if selected is None else list(selected[0].bbox_xyxy),
                      hit_count=self.count, required_samples=self.config['trigger_samples'],
                      trigger_confidence=self.config['trigger_confidence'],
                      detector_confidence=self.vision_config.yolo_confidence,
                      max_age_s=self.config['trigger_max_age_s'],
                      captured_monotonic=captured,
                      frame_age_s=round(age, 3), processing_s=round(time.monotonic()-began, 3))
        self.report_detection(status)
        if self.view:
            self.view.publish(frame, detections, status)
        # Preserve the original capture timestamp. The parent checks it again
        # before a target can cause a stop; preview never renews stale frames.
        return observation

    def evaluate(self, sequence, captured, selected):
        """The existing trigger gates, with an explicit display reason."""
        duplicate = sequence <= self.last_sequence
        stale = not 0 <= time.monotonic()-captured <= self.config['trigger_max_age_s']
        if duplicate or stale or selected is None:
            self.count, self.previous_id = 0, None
            self.last_sequence = sequence
            return None, 'duplicate_frame' if duplicate else 'stale_frame' if stale else 'no_candidate'
        self.last_sequence = sequence
        target, target_id = selected
        if target.confidence < self.config['trigger_confidence']:
            self.count = 0
            return None, 'low_confidence'
        self.count = self.count+1 if target_id == self.previous_id else 1
        self.previous_id = target_id
        if self.count < self.config['trigger_samples']:
            return None, 'collecting'
        return dict(captured_monotonic=captured, frame_number=sequence,
                    confidence=target.confidence, class_id=target.class_id,
                    class_name=target.class_name, target_id=target_id,
                    bbox_xyxy=list(target.bbox_xyxy)), 'trigger_ready'

    def report_detection(self, status):
        if not self.config.get('preview_ui', {}).get('enabled'):
            return
        now = time.monotonic()
        key = (status['phase'], status['reason'])
        if key != self.last_diagnostic or now-self.last_diagnostic_at >= 2:
            from .messages import say
            say('魔方识别判定', '反馈',
                '阶段=%s；判定=%s；框=%s；置信度=%s/%s；连续=%s/%s；图像年龄=%ss'%(
                    status['phase'], status['reason'], status['candidate_count'],
                    status['confidence'], status['trigger_confidence'], status['hit_count'],
                    status['required_samples'], status['frame_age_s']))
            self.last_diagnostic, self.last_diagnostic_at = key, now

    def close(self):
        try:
            if self.device:
                self.device.close()
                self.device = None
        finally:
            if self.view:
                self.view.close()
                self.view = None
