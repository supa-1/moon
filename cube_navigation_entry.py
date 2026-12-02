"""Launch current navigation with continuous RGB cube detection, without arm."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from mission.config import ROOT,master,load,absolute,export_navigation

PROFILE=ROOT/'cube_navigation_config.py'


def configuration():
    settings=master(PROFILE)
    if not getattr(settings,'NAVIGATION_SCAN',False):raise ValueError('Expected navigation cube profile')
    model=Path(absolute(settings.MODEL))
    if hashlib.sha256(model.read_bytes()).hexdigest()!=settings.MODEL_SHA256:
        raise RuntimeError('RGB魔方权重校验失败，不启动硬件')
    c=load(PROFILE)
    from mission.approach_config import validate
    validate(c['dog_approach'],c['motion_overrides'],c['debug'],for_motion=True)
    assert c['dog_approach']['search_timeout_s'] is None
    return settings,c


def stop_child(child,timeout):
    if child is None or child.poll() is not None:return
    for sig,wait in ((signal.SIGINT,timeout),(signal.SIGTERM,3),(signal.SIGKILL,3)):
        try:os.killpg(child.pid,sig)
        except ProcessLookupError:return
        try:child.wait(timeout=wait);return
        except subprocess.TimeoutExpired:pass


def effective_rmw_implementation(settings):
    return os.environ.get('RMW_IMPLEMENTATION') or settings.NAVIGATION_RUNTIME['rmw_implementation']


def run(settings):
    from mission.launcher import clean_env
    nav=master();stack=ROOT/'navigation/navigation_stack'
    env=clean_env()
    middleware=effective_rmw_implementation(settings)
    env.update(RMW_IMPLEMENTATION=middleware,
               NAVI_RUNTIME_BUDGET_FILE=str(stack/'profiles/runtime_budget.json'),
               NAVI_FASTLIO_CONFIG=str(stack/'navigation/config/fastlio_hallway.yaml'))
    env.pop('NAVI_PARAMS_FILE',None)
    if nav.STARTUP['build_navigation_if_missing'] and not (stack/'navigation/install/local_setup.bash').is_file():
        subprocess.run(['bash',str(stack/'navigation/build.sh')],cwd=ROOT,env=env,check=True)
    motion=navigator=None
    def cancelled(*_):raise KeyboardInterrupt
    handlers={s:signal.signal(s,cancelled) for s in (signal.SIGINT,signal.SIGTERM)}
    with tempfile.TemporaryDirectory(prefix='bpx_cube_navigation_') as temporary:
        ready=Path(temporary)/'stand_ready.json';seated=Path(temporary)/'sit_complete.json'
        try:
            motion=subprocess.Popen([sys.executable,'-u',str(stack/'motion_only.py'),'--execute',
                '--controller-dir',absolute(nav.PATHS['robot_backend']),
                '--archive-navigation',
                '--feedback-odometry',nav.STARTUP['feedback_odometry'],
                '--stand-ready-file',str(ready),'--shutdown-result-file',str(seated),
                '--cube-config',str(PROFILE)],cwd=ROOT,
                env=dict(os.environ,RMW_IMPLEMENTATION=middleware),start_new_session=True)
            deadline=time.monotonic()+settings.LAUNCH['ready_timeout_s']
            while not ready.is_file():
                if motion.poll() is not None:raise RuntimeError('相机/起立主控退出: '+str(motion.returncode))
                if time.monotonic()>=deadline:raise RuntimeError('等待相机预热和起立超时')
                time.sleep(settings.LAUNCH['poll_s'])
            if json.loads(ready.read_text())['motion_state']!=6:raise RuntimeError('未确认起立状态6')
            navigator=subprocess.Popen(['bash',str(stack/'start_stack.sh'),'mode:='+nav.NAVIGATION['mode'],'debug:=true'],
                cwd=ROOT,env=env,start_new_session=True)
            print('导航已启动，RGB魔方持续扫描，无10秒限制；识别后停止导航运动并靠近至约0.5米。',flush=True)
            while True:
                if motion.poll() is not None:
                    if motion.returncode:raise RuntimeError('运动/视觉主控退出: '+str(motion.returncode))
                    return 0
                if navigator.poll() is not None:
                    if navigator.returncode:raise RuntimeError('导航退出: '+str(navigator.returncode))
                    return 0
                time.sleep(settings.LAUNCH['poll_s'])
        finally:
            for s in handlers:signal.signal(s,signal.SIG_IGN)
            try:
                # Leave localization alive while the single motion owner stops/sits.
                stop_child(motion,settings.LAUNCH['shutdown_timeout_s'])
                confirmed=False
                if seated.is_file():
                    try:confirmed=json.loads(seated.read_text()).get('confirmed_state0') is True
                    except ValueError:pass
                if motion is not None and not confirmed:
                    print('退出趴下未获确认，尝试独立坐下请求；请观察现场。',flush=True)
                    subprocess.run([sys.executable,'-u',str(ROOT/'dog_shutdown.py')],cwd=ROOT,
                                   timeout=nav.SHUTDOWN['fallback_timeout_s'])
            finally:
                stop_child(navigator,settings.LAUNCH['shutdown_timeout_s'])
                for s,h in handlers.items():signal.signal(s,h)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('check','simulate','run'),nargs='?',default='check')
    p.add_argument('--execute',action='store_true');args=p.parse_args(argv)
    settings,c=configuration()
    if args.command=='check':
        export_navigation()
        print(json.dumps(dict(model=absolute(settings.MODEL),confidence=settings.CAMERA['confidence'],
            scan_timeout_s=None,stop_distance_m=settings.APPROACH['stop_distance_m'],
            pulse_s=settings.APPROACH['pulse_s'],center_tolerance=settings.RANGING['center_tolerance_fraction'],
            navigation_mode=master().NAVIGATION['mode'],navigation_base='jetson_navigation_all_source_20261112_224400',
            rmw_implementation=effective_rmw_implementation(settings),
            navigation_profile=str(ROOT/'navigation/navigation_stack/profiles/continuous_explore.yaml'),
            additional_sensor_startup_gate=False,arm_connected=False,hardware_connected=False),ensure_ascii=False,indent=2))
        return 0
    if args.command=='simulate':
        from mission.approach_simulate import run as simulate
        return simulate(c)
    if not args.execute:p.error('实际运动使用 run --execute')
    if sys.platform!='linux':raise RuntimeError('实机仅在Jetson运行')
    import fcntl
    with open('/tmp/bpx_integrated_robot_%s.lock'%os.getuid(),'w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('已有机械狗测试/导航程序运行')
        return run(settings)


if __name__=='__main__':
    try:raise SystemExit(main())
    except KeyboardInterrupt:print('退出清理结束，请确认机械狗已趴下。',flush=True);raise SystemExit(130)
    except Exception as exc:print('总程序停止: '+str(exc),file=sys.stderr,flush=True);raise SystemExit(1)
