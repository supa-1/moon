"""Optional SAM2: imported/loaded only when explicitly selected."""
from __future__ import annotations
from contextlib import nullcontext
from pathlib import Path
import numpy as np
from .detector import resolve_device

class Sam2Segmenter:
    def __init__(self, config, device="auto"):
        self.config, self.device, self.predictor = config, device, None

    def start(self):
        self.device = resolve_device(self.device)
        if not Path(self.config.sam2_checkpoint).is_file():
            raise FileNotFoundError(self.config.sam2_checkpoint)
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise RuntimeError("Install optional SAM2 in a compatible environment or use segmentation='bbox'") from exc
        model = build_sam2(self.config.sam2_model_config, self.config.sam2_checkpoint,
                          device=self.device, apply_postprocessing=False)
        self.predictor = SAM2ImagePredictor(model)

    def segment(self, frame, detection):
        import torch
        if self.predictor is None:
            raise RuntimeError("SAM2 has not been started")
        ctx = torch.autocast("cuda", dtype=torch.float16) if self.device.startswith("cuda") else nullcontext()
        with torch.inference_mode(), ctx:
            self.predictor.set_image(np.ascontiguousarray(frame.color_bgr[..., ::-1]))
            masks, scores, _ = self.predictor.predict(
                box=np.asarray(detection.bbox_xyxy), multimask_output=False,
                point_coords=None, point_labels=None)
        return np.asarray(masks[0], dtype=bool), float(scores[0])
