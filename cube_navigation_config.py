"""导航中持续识别魔方：视觉及靠近参数；导航参数仍在robot_config.py。"""
from os.path import expanduser

MODE = 'cube_walk'
CUBE_WALK_TEST = True
NAVIGATION_SCAN = True
PYTHON = expanduser('~/miniconda3/envs/bpx/bin/python')
MODEL = 'models/rubik_cube_rgb.pt'
MODEL_SHA256 = '2bdd9fbf64c182504a51515265ff6a9b7e4fc764203688830e150d58945997e6'
ROBOT = {'ip': '10.21.20.1', 'command_rate_hz': 50, 'connect_timeout_s': 30.,
         'stand_timeout_s': 15., 'sit_timeout_s': 15.}
CAMERA = {'rgb_resolution': '1080p', 'fps': 15, 'imgsz': 1920, 'confidence': .7,
          'frame_timeout_s': 3., 'max_frame_age_s': .75, 'sync_tolerance_s': .02,
          'laser_intensity': 0., 'flood_intensity': 0.}
# 兼容旧状态机的速度上限；NAVIGATION_SCAN会取消搜索计时，导航速度由导航配置控制。
SEARCH = {'speed_mps': .3, 'max_forward_s': 10.}
RANGING = {'batch_frames': 25, 'minimum_valid_frames': 12, 'batch_window_s': 10.,
           'confirmation_timeout_s': 20., 'min_depth_m': .2, 'max_depth_m': 3.,
           'center_tolerance_fraction': 1., 'max_measurement_age_s': .75}
APPROACH = {'stop_distance_m': .5, 'speed_mps': .3, 'pulse_s': .8,
            'max_travel_m': 2., 'timeout_s': 60., 'stop_tolerance_m': .02,
            'camera_depth_per_forward_meter': 1.}
PREVIEW = {'enabled': True, 'port': 8765, 'image_format': 'bmp', 'fps': 5}
LAUNCH = {'ready_timeout_s': 240., 'poll_s': .05, 'shutdown_timeout_s': 30.}
NAVIGATION_RUNTIME = {'rmw_implementation':'rmw_cyclonedds_cpp'}
SIMULATED_PICKUP = {'lying_wait_s': 5.}
