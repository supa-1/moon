"""仅机械狗+RGB魔方行走测试的唯一参数文件；不用于机械臂或导航。"""
from os.path import expanduser

MODE = 'cube_walk'
CUBE_WALK_TEST = True
PYTHON = expanduser('~/miniconda3/envs/bpx/bin/python')
MODEL = 'models/rubik_cube_rgb.pt'
MODEL_SHA256 = '2bdd9fbf64c182504a51515265ff6a9b7e4fc764203688830e150d58945997e6'
ROBOT = {'ip': '10.21.20.1', 'command_rate_hz': 50, 'connect_timeout_s': 30.,
         'stand_timeout_s': 15., 'sit_timeout_s': 15.}
CAMERA = {'rgb_resolution': '1080p', 'fps': 15, 'imgsz': 1920, 'confidence': .7,
          'frame_timeout_s': 3., 'max_frame_age_s': .75, 'sync_tolerance_s': .02,
          'laser_intensity': 0., 'flood_intensity': 0.}
# SDK 1.0.10的速度单位为m/s；0.3m/s行走10秒名义距离约3米。
SEARCH = {'speed_mps': .3, 'max_forward_s': 10.}
RANGING = {'batch_frames': 25, 'minimum_valid_frames': 12, 'batch_window_s': 10.,
           'confirmation_timeout_s': 20., 'min_depth_m': .2, 'max_depth_m': 3.,
           'center_tolerance_fraction': 1.0, 'max_measurement_age_s': .75}
APPROACH = {'stop_distance_m': .3, 'speed_mps': .3, 'pulse_s': .8,
            'max_travel_m': 2., 'timeout_s': 60., 'stop_tolerance_m': .02,
            'camera_depth_per_forward_meter': 1.}
PREVIEW = {'enabled': True, 'port': 8765, 'image_format': 'bmp', 'fps': 5}
