"""View the mission's RGB/YOLO pipeline without connecting to the robot."""
import argparse
from pathlib import Path
import time
from mission.config import ROOT, load
from mission.runtime import Worker


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'robot_config_dog.py')
    args = parser.parse_args(argv)
    config = load(args.config)
    ui = config['preview_ui']
    if not ui.get('enabled'):
        raise RuntimeError('请先在 robot_config.py 中设置 PREVIEW_UI["enabled"] = True')
    print('仅查看相机与目标物识别，不连接机械狗、机械臂或夹爪。', flush=True)
    print('相机启动后，在Jetson本机浏览器打开 http://127.0.0.1:%s' % ui['port'], flush=True)
    print('关闭：在本终端按Ctrl+C。不要同时运行另一个相机程序。', flush=True)
    worker = Worker(config, args.config.resolve(), 'preview', False)
    try:
        while True:
            worker.heartbeat(True, phase='PREVIEW_ONLY')
            while worker.events:
                event, _ = worker.events.popleft()
                if event.get('event') == 'error':
                    raise RuntimeError(str(event.get('error')))
            code = worker.process.poll()
            if code is not None:
                raise RuntimeError('相机进程已退出，退出码：'+str(code))
            time.sleep(.05)
    finally:
        worker.close()


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('已关闭相机预览。', flush=True)
        raise SystemExit(130)
    except Exception as exc:
        print('[相机预览失败]', exc, flush=True)
        raise SystemExit(1)
