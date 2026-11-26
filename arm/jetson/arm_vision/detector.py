"""Lazy YOLO inference and target association, independent of SAM2."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .shared_state import Detection

def resolve_device(requested="auto"):
    import torch
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    requested = str(requested)
    if requested.isdigit():
        requested = f"cuda:{requested}"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; verify the JetPack PyTorch installation")
    return requested

class YoloDetector:
    def __init__(self, config, device="auto"):
        self.config, self.device, self.model = config, device, None

    def start(self):
        if not Path(self.config.yolo_checkpoint).is_file():
            raise FileNotFoundError(self.config.yolo_checkpoint)
        from ultralytics import YOLO
        self.device = resolve_device(self.device)
        self.model = YOLO(self.config.yolo_checkpoint)

    def detect(self, frame):
        if self.model is None:
            raise RuntimeError("Detector has not been started")
        result = self.model.predict(
            source=frame.color_bgr, conf=self.config.yolo_confidence,
            imgsz=self.config.yolo_image_size, rect=True, device=self.device, verbose=False,
            classes=None if self.config.target_class_id is None else [self.config.target_class_id],
        )[0]
        if result.boxes is None:
            return []
        boxes = result.boxes.xyxy.detach().cpu().numpy()
        scores = result.boxes.conf.detach().cpu().numpy()
        classes = result.boxes.cls.detach().cpu().numpy()
        h, w = frame.color_bgr.shape[:2]
        detections = []
        for box, score, cls in zip(boxes, scores, classes):
            box = np.clip(box, [0, 0, 0, 0], [w, h, w, h])
            if not np.all(np.isfinite(box)) or not np.isfinite(score):
                continue
            if box[2] - box[0] < 4 or box[3] - box[1] < 4:
                continue
            cls = int(cls)
            detections.append(Detection(tuple(map(float, box)), float(score), cls, str(result.names[cls])))
        return detections

def bbox_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.0

def center(box):
    return np.array([(box[0]+box[2])/2, (box[1]+box[3])/2])

class TargetTracker:
    """Spatial IDs, not re-identification. Missing targets invalidate immediately."""
    def __init__(self, config):
        self.config, self.current, self.target_id, self.next_id = config, None, 0, 1

    def clear(self):
        self.current, self.target_id = None, 0

    def select(self, detections, shape):
        if not detections:
            self.clear()
            return None
        h, w = shape
        matched = []
        if self.current is not None:
            for d in detections:
                iou = bbox_iou(d.bbox_xyxy, self.current.bbox_xyxy)
                dist = np.linalg.norm(center(d.bbox_xyxy)-center(self.current.bbox_xyxy))
                if d.class_id == self.current.class_id and (
                    iou >= self.config.target_match_iou or dist <= self.config.target_match_center_px
                ):
                    matched.append((iou, -dist, d))
        if matched:
            selected = max(matched, key=lambda item: item[:2])[2]
        else:
            selected = min(detections, key=lambda d: (
                np.linalg.norm((center(d.bbox_xyxy)-[w/2, h/2])/[w, h]), -d.confidence))
            self.target_id, self.next_id = self.next_id, self.next_id+1
        self.current = selected
        return selected, self.target_id
