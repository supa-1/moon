"""Intrinsic calibration on RAW 640x360 frames; never flashes EEPROM."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "arm_vision.calibration"
from ..camera import OakDCamera, load_calibration
from ..config import VisionConfig, CAMERA_PROFILE

BOARD = (9, 6)
SQUARE_M = 0.025

def find_corners(image):
    import cv2
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, BOARD)
    if not found:
        return None
    return cv2.cornerSubPix(gray, corners, (11,11), (-1,-1),
                          (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001))

def capture(directory, count):
    import cv2
    directory.mkdir(parents=True, exist_ok=True)
    if list(directory.glob("raw_*.png")):
        raise RuntimeError("Output already contains captures; choose a fresh directory")
    camera = OakDCamera(VisionConfig(), raw_rgb=True)
    try:
        camera.start()
        metadata = dict(camera.calibration_info)
        metadata.update(board_size=BOARD, square_size=SQUARE_M)
        (directory/"capture.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        index = 0
        while index < count:
            image = camera.calibration_image()
            if image.shape[:2] != (360, 640):
                raise RuntimeError("Unexpected calibration frame size")
            corners = find_corners(image)
            display = image.copy()
            if corners is not None:
                cv2.drawChessboardCorners(display, BOARD, corners, True)
            cv2.putText(display, f"{index}/{count}: C capture, Q quit", (10,25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 1)
            cv2.imshow("RAW RGB calibration", display)
            key = cv2.waitKey(1) & 0xff
            if key == ord("q"):
                break
            if key == ord("c") and corners is not None:
                cv2.imwrite(str(directory/f"raw_{index:03d}.png"), image)
                index += 1
    finally:
        camera.close()
        cv2.destroyAllWindows()

def compute(directory, output):
    import cv2
    metadata = json.loads((directory/"capture.json").read_text(encoding="utf-8"))
    if metadata["profile"] != CAMERA_PROFILE or metadata["image_space"] != "raw":
        raise ValueError("Capture profile mismatch; do not calibrate rectified images again")
    objects = np.zeros((BOARD[0]*BOARD[1], 3), np.float32)
    objects[:, :2] = np.mgrid[0:BOARD[0], 0:BOARD[1]].T.reshape(-1,2)*SQUARE_M
    object_points, image_points = [], []
    for path in sorted(directory.glob("raw_*.png")):
        image = cv2.imread(str(path))
        if image is None or tuple(image.shape[1::-1]) != (640,360):
            raise ValueError(f"Invalid capture {path}")
        corners = find_corners(image)
        if corners is not None:
            object_points.append(objects.copy())
            image_points.append(corners)
    if len(image_points) < 15:
        raise RuntimeError("At least 15 diverse checkerboard captures are required")
    rms, k, d, rvecs, tvecs = cv2.calibrateCamera(object_points, image_points, (640,360), None, None)
    if not np.isfinite(rms) or rms > 1.0:
        raise RuntimeError(f"Calibration RMS {rms:.3f}px exceeds 1.0px; recapture")
    per_frame_rms = []
    for obj, img, r, t in zip(object_points, image_points, rvecs, tvecs):
        projected = cv2.projectPoints(obj, r, t, k, d)[0]
        per_frame_rms.append(float(np.sqrt(np.mean(np.sum((img-projected)**2, axis=2)))))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, camera_matrix=k, dist_coeffs=d, image_size=(640,360),
             profile=CAMERA_PROFILE, image_space="raw", device_id=metadata["device_id"],
             lens_position=metadata["lens_position"], reprojection_error=rms,
             per_frame_rms=per_frame_rms, image_count=len(image_points),
             board_size=BOARD, square_size=SQUARE_M)
    load_calibration(output, (640,360), metadata["device_id"], metadata["lens_position"])
    print(f"Saved {output}; RMS={rms:.4f}px. Reprojection RMS is NOT metric depth/hand-eye accuracy.")
    print("Set vision.calibration_path explicitly, then verify aligned depth edges and known XYZ distances.")

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("capture", "compute", "validate"), required=True)
    parser.add_argument("--directory", type=Path, default=Path("calibration_new"))
    parser.add_argument("--output", type=Path, default=Path("calibration_new/camera_640x360.npz"))
    parser.add_argument("--count", type=int, default=25)
    args = parser.parse_args(argv)
    if args.mode == "capture":
        capture(args.directory, args.count)
    elif args.mode == "compute":
        compute(args.directory, args.output)
    else:
        k, d = load_calibration(args.output, (640,360))
        print("File/profile validation passed; no hardware accuracy test was performed.")
        print("K=", k, "D=", d)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
