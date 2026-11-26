"""Preview / JSON observations. This program never sends arm commands."""
from __future__ import annotations
import argparse
import json
from dataclasses import asdict
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "arm_vision"

from .system import VisionSystem
from .config import load_config
from .camera import OakDCamera

def main(argv=None):
    parser = argparse.ArgumentParser(description="Synchronized OAK RGB-D localization; no motion commands")
    parser.add_argument("--config")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--segmentation", choices=("bbox", "sam2"), default="bbox")
    parser.add_argument("--target-class-id", type=int)
    parser.add_argument("--no-sam2", action="store_true", help="Compatibility alias for --segmentation bbox")
    parser.add_argument("--camera-only", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=0, help="0 runs until Ctrl+C")
    args = parser.parse_args(argv)
    if not args.headless:
        import cv2
        import numpy as np
    vision = None
    camera = None
    count = 0
    try:
        if args.camera_only:
            camera = OakDCamera(load_config(args.config))
            camera.start()
            print(json.dumps({"calibration": camera.calibration_info}, ensure_ascii=False), flush=True)
        else:
            vision = VisionSystem(args.config, args.device, "bbox" if args.no_sam2 else args.segmentation,
                                  args.target_class_id).start()
        while args.frames == 0 or count < args.frames:
            if vision:
                result = vision.observe()
                frame = vision.last_bundle
                record = {"observation": asdict(result) if result else None, "reason": vision.last_reason}
            else:
                try:
                    frame = camera.next_bundle()
                except TimeoutError:
                    print(json.dumps({"reason": "camera_timeout"}), flush=True)
                    continue
                result = None
                record = {"frame_number": frame.frame_number,
                          "age_s": time.monotonic()-frame.captured_monotonic,
                          "sync_delta_ms": 1000*abs(frame.rgb_device_timestamp_s-frame.depth_device_timestamp_s)}
            print(json.dumps(record, ensure_ascii=False), flush=True)
            count += 1
            if not args.headless and frame is not None:
                canvas = frame.color_bgr.copy()
                if result:
                    x1, y1, x2, y2 = map(int, result.bbox_xyxy)
                    cv2.rectangle(canvas, (x1,y1), (x2,y2), (0,255,255), 2)
                    xyz = result.position_m
                    cv2.putText(canvas, f"ID={result.target_id} XYZ={xyz[0]:.3f},{xyz[1]:.3f},{xyz[2]:.3f}m",
                                (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,0), 1)
                depth = np.clip(frame.depth_mm.astype(float)/2000*255, 0, 255).astype(np.uint8)
                depth_vis = cv2.applyColorMap(depth, cv2.COLORMAP_JET)
                depth_vis[frame.depth_mm == 0] = 0
                blended = cv2.addWeighted(canvas, 0.65, depth_vis, 0.35, 0)
                cv2.imshow("RGB + aligned depth: verify object edges", np.hstack((canvas, blended)))
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    except KeyboardInterrupt:
        return 0
    finally:
        if vision:
            vision.close()
        if camera:
            camera.close()
        if not args.headless:
            cv2.destroyAllWindows()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
