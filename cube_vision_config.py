"""独立魔方视觉参数；本文件不用于机械狗或机械臂控制。"""
from os.path import expanduser

CONFIG = {
    'python': expanduser('~/miniconda3/envs/bpx/bin/python'),
    # 2026-11-17 用户已通过OAK RGB实拍确认的新默认权重。
    'model': 'models/rubik_cube_rgb.pt',
    'rgb_size': (1920, 1080), 'depth_size': (640, 360),
    'imgsz': 1920, 'confidence': 0.7, 'fps': 15.0,
    'device': 'auto', 'port': 8766, 'image_format': 'bmp',
    'sync_tolerance_s': 0.03, 'frame_timeout_s': 15.0,
    'depth_min_m': 0.2, 'depth_max_m': 10.0, 'mean_radius_px': 3,
}
