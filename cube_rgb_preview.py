#!/usr/bin/env python3
"""Independent OAK RGB cube preview. No robot SDK, serial, navigation or arm imports."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import time
from cube_vision_config import CONFIG
from cube_preview_ui import Viewer, encode_image

ROOT = Path(__file__).resolve().parent


def paired(rgb_packets, depth_packets, tolerance):
    candidates = [(r.getTimestampDevice().total_seconds(), r, d)
                  for r in rgb_packets for d in depth_packets
                  if abs(r.getTimestampDevice().total_seconds()-d.getTimestampDevice().total_seconds()) <= tolerance]
    if not candidates:
        return None
    _, rgb, depth = max(candidates, key=lambda item: item[0])
    rt, dt = rgb.getTimestampDevice().total_seconds(), depth.getTimestampDevice().total_seconds()
    while rgb_packets and rgb_packets[0].getTimestampDevice().total_seconds() <= rt:
        rgb_packets.popleft()
    while depth_packets and depth_packets[0].getTimestampDevice().total_seconds() <= dt:
        depth_packets.popleft()
    return rgb, depth, abs(rt-dt)


def depth_values(depth, cx, cy, rgb_shape, cfg):
    import numpy as np
    h, w = rgb_shape[:2]
    dh, dw = depth.shape
    if h*dw != w*dh:
        raise RuntimeError('RGB/depth aspect ratios do not match')
    x = min(dw-1, max(0, int(round(cx*dw/w))))
    y = min(dh-1, max(0, int(round(cy*dh/h))))
    r = cfg['mean_radius_px']
    value = float(depth[y,x])/1000.
    center = value if cfg['depth_min_m'] <= value <= cfg['depth_max_m'] else None
    roi = depth[max(0,y-r):min(dh,y+r+1),max(0,x-r):min(dw,x+r+1)].astype(float)/1000.
    valid = roi[np.isfinite(roi) & (roi >= cfg['depth_min_m']) & (roi <= cfg['depth_max_m'])]
    mean = float(valid.mean()) if valid.size else None
    return dict(depth_pixel=[x,y], center_depth_m=center, window_mean_depth_m=mean,
                valid_pixels=int(valid.size), total_pixels=int(roi.size))


def pipeline_for(dai, calibration, cfg):
    p = dai.Pipeline()
    p.setCalibrationData(calibration)
    rgb = p.create(dai.node.Camera)
    rgb.setBoardSocket(dai.CameraBoardSocket.CAM_A)
    rgb.setSize(*cfg['rgb_size']); rgb.setVideoSize(*cfg['rgb_size'])
    rgb.setPreviewSize(*cfg['rgb_size']); rgb.setFps(cfg['fps'])
    rgb.setMeshSource(dai.CameraProperties.WarpMeshSource.CALIBRATION)
    rgb.initialControl.setManualFocus(int(calibration.getLensPosition(dai.CameraBoardSocket.CAM_A)))
    left, right = p.create(dai.node.MonoCamera), p.create(dai.node.MonoCamera)
    for camera, socket in [(left,dai.CameraBoardSocket.CAM_B),(right,dai.CameraBoardSocket.CAM_C)]:
        camera.setBoardSocket(socket)
        camera.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
        camera.setFps(cfg['fps'])
    stereo = p.create(dai.node.StereoDepth)
    stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_DENSITY)
    stereo.setLeftRightCheck(True); stereo.setExtendedDisparity(True); stereo.setSubpixel(False)
    stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
    stereo.setOutputSize(*cfg['depth_size']); stereo.setOutputKeepAspectRatio(True)
    left.out.link(stereo.left); right.out.link(stereo.right)
    for name, stream in [('rgb',rgb.preview),('depth',stereo.depth)]:
        out = p.create(dai.node.XLinkOut); out.setStreamName(name)
        out.input.setBlocking(False); out.input.setQueueSize(2); stream.link(out.input)
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-model', action='store_true', help='load/infer without opening camera')
    parser.add_argument('--model', type=Path)
    args = parser.parse_args()
    cfg = dict(CONFIG)
    model_path = args.model or ROOT/cfg['model']
    if not model_path.is_file():
        raise FileNotFoundError('模型不存在：'+str(model_path))
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    model = YOLO(str(model_path))
    names = list(model.names.values()) if isinstance(model.names,dict) else list(model.names)
    if not names or not all(any(word in str(name).lower() for word in ['cube','rubik','魔方']) for name in names):
        raise RuntimeError('This entry requires cube-only weights; found '+repr(names))
    device_name = ('cuda:0' if torch.cuda.is_available() else 'cpu') if cfg['device']=='auto' else cfg['device']
    print('仅视觉：不连接机械狗、C板、机械臂或导航。', flush=True)
    print('模型：'+str(model_path.resolve())+'\nSHA256：'+hashlib.sha256(model_path.read_bytes()).hexdigest()+'\n类别：'+repr(model.names), flush=True)
    width, height = cfg['rgb_size']
    if args.check_model:
        model.predict(np.zeros((height,width,3),np.uint8),imgsz=cfg['imgsz'],rect=True,
                      conf=cfg['confidence'],device=device_name,verbose=False)
        print('模型检查通过，未打开相机或连接机器人。',flush=True)
        return
    import depthai as dai
    if str(dai.__version__).split('.')[0] != '2':
        raise RuntimeError('使用Jetson现有DepthAI 2.x环境；本入口不升级依赖')
    viewer = Viewer(cfg['port'],dict(model=str(model_path.resolve()),camera='OAK RGB CAM_A',names=model.names,
        imgsz=cfg['imgsz'],conf=cfg['confidence'],frames=0,frames_with_boxes=0,box_count=0,
        best_confidence=None,inference_s=None,image_size=[width,height],detections=[]),cfg['image_format'])
    device = None
    try:
        device = dai.Device()
        device.startPipeline(pipeline_for(dai,device.readCalibration2(),cfg))
        qr, qd = [device.getOutputQueue(name,maxSize=4,blocking=False) for name in ['rgb','depth']]
        rgbs, depths = deque(maxlen=6), deque(maxlen=6)
        frames=hits=0; last_frame=time.monotonic(); last_print=0.
        print('在Jetson浏览器打开：http://127.0.0.1:%s；Ctrl+C退出'%cfg['port'],flush=True)
        while True:
            for queue, packets in [(qr,rgbs),(qd,depths)]:
                for _ in range(16):
                    packet = queue.tryGet()
                    if packet is None: break
                    packets.append(packet)
            pair = paired(rgbs,depths,cfg['sync_tolerance_s'])
            if pair is None:
                if time.monotonic()-last_frame > cfg['frame_timeout_s']:
                    raise TimeoutError('未收到同步RGB/深度帧，请检查OAK连接或相机占用')
                time.sleep(.002); continue
            rp, dp, delta = pair
            image, depth = rp.getCvFrame(), dp.getFrame()
            if image.shape != (height,width,3) or depth.shape != tuple(reversed(cfg['depth_size'])):
                raise RuntimeError('相机输出尺寸不符合配置')
            last_frame=time.monotonic(); started=time.monotonic()
            result=model.predict(image,imgsz=cfg['imgsz'],rect=True,conf=cfg['confidence'],device=device_name,verbose=False)[0]
            elapsed=time.monotonic()-started; canvas=result.plot(); detections=[]
            if result.boxes is not None:
                for box, score, cls in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist(),result.boxes.cls.cpu().tolist()):
                    x1,y1,x2,y2=box; cx,cy=(x1+x2)/2,(y1+y2)/2
                    values=depth_values(depth,cx,cy,image.shape,cfg)
                    center,mean=values['center_depth_m'],values['window_mean_depth_m']
                    label='Z:%s Mean:%s'%('INVALID' if center is None else '%.3fm'%center,'INVALID' if mean is None else '%.3fm'%mean)
                    color=(0,255,0) if mean is not None else (0,0,255)
                    cv2.putText(canvas,label,(max(0,int(x1)),min(height-12,max(40,int(y1)+28))),cv2.FONT_HERSHEY_SIMPLEX,.7,color,2)
                    cv2.drawMarker(canvas,(int(cx),int(cy)),color,cv2.MARKER_CROSS,16,2)
                    detections.append(dict(class_id=int(cls),confidence=float(score),**values))
            frames+=1; hits+=bool(detections)
            scores=[d['confidence'] for d in detections]
            state=dict(frames=frames,frames_with_boxes=int(hits),box_count=len(detections),best_confidence=max(scores) if scores else None,
                inference_s=round(elapsed,3),image_size=[width,height],sync_delta_s=delta,detections=detections)
            viewer.publish(encode_image(canvas,cfg['image_format']),state)
            if time.monotonic()-last_print >= 1:
                print(json.dumps(state,ensure_ascii=False),flush=True);last_print=time.monotonic()
    finally:
        if device is not None: device.close()
        viewer.close()


if __name__ == '__main__':
    try: main()
    except KeyboardInterrupt: print('独立魔方视觉已退出；未连接任何运动控制。',flush=True)
