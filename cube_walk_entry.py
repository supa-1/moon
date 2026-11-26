"""One-shot cube scan, stationary depth averaging, odometry approach and lie down."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from mission.config import ROOT,master,load,absolute


def configuration():
    path=ROOT/'cube_walk_config.py'
    settings=master(path)
    if not getattr(settings,'CUBE_WALK_TEST',False) or settings.MODE!='debug_detect_sit':
        raise RuntimeError('This entry permits only the dog-only cube test')
    a=settings.DOG_APPROACH
    if not a['enabled'] or a['camera_source']!='oak_rgb' or a['target_class_ids']!=[0]:
        raise RuntimeError('Expected RGB cube-only profile')
    model=Path(absolute(settings.MODEL))
    if not model.is_file():raise FileNotFoundError('模型不存在: '+str(model))
    if hashlib.sha256(model.read_bytes()).hexdigest()!=settings.MODEL_SHA256:
        raise RuntimeError('魔方权重不匹配，请更新配套包；不会起立')
    if not 0<settings.SEARCH['max_forward_s']<=10:
        raise ValueError('搜索前走时间必须在0～10秒内')
    return path,settings,load(path)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check','simulate','sdk-check','run'],nargs='?',default='check')
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args(argv)
    if args.command=='run' and not args.execute:parser.error('实际运动需显式使用 run --execute')
    path,settings,config=configuration()
    if args.command=='check':
        print(json.dumps(dict(mode='cube_walk_only',model=absolute(settings.MODEL),model_sha256=settings.MODEL_SHA256,
            confidence=settings.CAMERA['confidence'],camera='OAK RGB CAM_A',image_size=[1920,1080],
            search_speed_mps=settings.SEARCH['speed_mps'],maximum_search_forward_s=settings.SEARCH['max_forward_s'],
            depth_frames=settings.RANGING['batch_frames'],minimum_valid_depth_frames=settings.RANGING['minimum_valid_frames'],
            stop_distance_m=settings.APPROACH['stop_distance_m'],preview='http://127.0.0.1:%s'%settings.PREVIEW['port'],
            arm_connected=False,navigation_started=False,hardware_connected=False),ensure_ascii=False,indent=2))
        return 0
    if args.command=='simulate':
        from mission.simulate import run
        return run(config)
    if args.command=='sdk-check':
        from mission.sdk110 import describe_sdk
        print(json.dumps(describe_sdk(),ensure_ascii=False,indent=2));return 0
    if sys.platform!='linux':raise RuntimeError('实际运动仅在Jetson运行；Win11可check/simulate')
    import fcntl
    with open('/tmp/bpx_integrated_robot_%s.lock'%os.getuid(),'w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('已有机械狗测试程序运行，请先结束旧程序')
        print('仅机械狗+RGB魔方；不连接C板/机械臂/夹爪，不启动雷达或导航。',flush=True)
        print('搜索速度=%sm/s，最多%s秒；识别即停，静止测距后按里程计靠近至约%s米，最后趴下。'%(
            settings.SEARCH['speed_mps'],settings.SEARCH['max_forward_s'],settings.APPROACH['stop_distance_m']),flush=True)
        from mission.debug_runtime import run
        return run(path)


if __name__=='__main__':
    try:raise SystemExit(main())
    except KeyboardInterrupt:print('已请求退出；请以趴下反馈为准。',flush=True);raise SystemExit(130)
