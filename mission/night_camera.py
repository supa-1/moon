"""OAK mono-left rectified image and same-view, same-exposure stereo depth.

DepthAI 2.x only. No color camera, host resizing, raw/rectified coordinate mixing,
EEPROM write, or motor command. Night lighting requires IR-capable hardware.
"""
from dataclasses import dataclass
import time
import warnings
from typing import Optional
import numpy as np


@dataclass
class MonoBundle:
    gray: np.ndarray
    depth_mm: Optional[np.ndarray]
    sequence: int
    captured: float
    sync_delta_s: float


class NightCamera:
    def __init__(self, settings, frame_timeout_s=2.):
        self.settings=settings
        self.timeout=frame_timeout_s
        self.device=None

    def create_pipeline(self, dai, calibration):
        cfg=self.settings
        resolution={'400p':dai.MonoCameraProperties.SensorResolution.THE_400_P,
                    '720p':dai.MonoCameraProperties.SensorResolution.THE_720_P,
                    '800p':dai.MonoCameraProperties.SensorResolution.THE_800_P}[cfg['mono_resolution']]
        pipeline=dai.Pipeline();pipeline.setCalibrationData(calibration)
        left=pipeline.create(dai.node.MonoCamera)
        right=pipeline.create(dai.node.MonoCamera)
        for camera,socket in ((left,dai.CameraBoardSocket.CAM_B),(right,dai.CameraBoardSocket.CAM_C)):
            camera.setBoardSocket(socket);camera.setResolution(resolution);camera.setFps(cfg['mono_fps'])
        stereo=pipeline.create(dai.node.StereoDepth)
        stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_DENSITY)
        stereo.setRectification(True)
        stereo.setLeftRightCheck(True)
        stereo.setExtendedDisparity(True)
        stereo.setSubpixel(False)
        stereo.setRectifyEdgeFillColor(0)
        alignment=type(stereo.initialConfig.get().algorithmControl.depthAlign).RECTIFIED_LEFT
        stereo.setDepthAlign(alignment)
        left.out.link(stereo.left);right.out.link(stereo.right)
        # Both outputs retain native mono resolution and rectified-left geometry.
        for name,output in (('mono',stereo.rectifiedLeft),('depth',stereo.depth)):
            xout=pipeline.create(dai.node.XLinkOut)
            xout.setStreamName(name);xout.input.setBlocking(False);xout.input.setQueueSize(2)
            output.link(xout.input)
        return pipeline

    def start(self):
        import depthai as dai
        if str(dai.__version__).split('.')[0]!='2':
            raise RuntimeError('Night camera requires DepthAI 2.x; do not upgrade to 3.x for this release')
        from arm_vision.camera import TimestampSynchronizer
        self.dai=dai
        self.sync=TimestampSynchronizer(self.settings['depth_sync_tolerance_s'],capacity=6)
        self.device=dai.Device()
        try:
            sockets=self.device.getConnectedCameras()
            if dai.CameraBoardSocket.CAM_B not in sockets or dai.CameraBoardSocket.CAM_C not in sockets:
                raise RuntimeError('OAK must expose mono cameras CAM_B and CAM_C')
            calibration=self.device.readCalibration2()
            self.device.startPipeline(self.create_pipeline(dai,calibration))
            self.q_mono=self.device.getOutputQueue('mono',maxSize=4,blocking=False)
            self.q_depth=self.device.getOutputQueue('depth',maxSize=4,blocking=False)
            for method,key in (('setIrLaserDotProjectorIntensity','ir_laser_intensity'),
                               ('setIrFloodLightIntensity','ir_flood_intensity')):
                try:
                    if getattr(self.device,method)(self.settings[key]) is False:
                        raise RuntimeError('IR setting rejected')
                except (AttributeError,RuntimeError) as exc:
                    warnings.warn('IR照明设置不可用，请确认实际照明：'+str(exc))
            return self
        except BaseException:
            self.close();raise

    def next_bundle(self,include_depth=True):
        from arm_vision.camera import capture_monotonic
        if self.device is None:raise RuntimeError('Mono camera is closed')
        deadline=time.monotonic()+self.timeout
        while time.monotonic()<deadline:
            for kind,queue in (('rgb',self.q_mono),('depth',self.q_depth)):
                for packet in queue.tryGetAll():self.sync.add(kind,packet)
            pair=self.sync.pop_pair()
            if pair is not None:
                mono,depth=pair
                if mono.getSequenceNum()!=depth.getSequenceNum():continue
                delta=abs(mono.getTimestampDevice().total_seconds()-depth.getTimestampDevice().total_seconds())
                if delta>self.settings['depth_sync_tolerance_s']:continue
                gray=mono.getFrame()
                # Search only consumes mono pixels. Target depth pixels are read
                # after the parent has confirmed that the dog is stationary.
                depth_mm=depth.getFrame() if include_depth else None
                w,h={'400p':(640,400),'720p':(1280,720),'800p':(1280,800)}[self.settings['mono_resolution']]
                if gray.shape!=(h,w) or gray.dtype!=np.uint8 or (include_depth and
                        (depth_mm.shape!=gray.shape or depth_mm.dtype!=np.uint16)):
                    raise RuntimeError('Mono/depth dimensions or data types differ; refusing unaligned measurements')
                captured=capture_monotonic([p.getTimestamp().total_seconds() for p in pair],
                                           self.dai.Clock.now().total_seconds(),time.monotonic())
                return MonoBundle(gray,depth_mm,int(mono.getSequenceNum()),captured,delta)
            time.sleep(.002)
        raise TimeoutError('No synchronized mono/depth pair; no forward approach allowed')

    def close(self):
        if self.device is not None:
            self.device.close();self.device=None


def sample_depth(depth_mm,bbox,settings):
    """Use the inset target ROI, excluding holes and mixed-depth surfaces."""
    if depth_mm.ndim!=2:return None,'depth_shape_invalid',0
    h,w=depth_mm.shape
    x1,y1,x2,y2=map(float,bbox)
    inset=settings['depth_roi_inset']
    dx=(x2-x1)*inset;dy=(y2-y1)*inset
    x1,x2=max(0,int(np.ceil(x1+dx))),min(w,int(np.floor(x2-dx)))
    y1,y2=max(0,int(np.ceil(y1+dy))),min(h,int(np.floor(y2-dy)))
    if x2<=x1 or y2<=y1:return None,'depth_roi_empty',0
    roi=depth_mm[y1:y2,x1:x2].astype(float)/1000.
    valid=np.isfinite(roi)&(roi>=settings['depth_min_m'])&(roi<=settings['depth_max_m'])
    count=int(valid.sum())
    if count<settings['depth_min_valid_pixels'] or count/roi.size<settings['depth_min_valid_ratio']:
        return None,'depth_pixels_insufficient',count
    values=roi[valid]
    low,high=np.quantile(values,[.1,.9])
    if high-low>settings['depth_roi_spread_m']:return None,'depth_surface_mixed',count
    return float(np.median(values)),'depth_valid',count
