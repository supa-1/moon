"""Own only the subprocess groups started for this normal-mode run."""
from __future__ import annotations
import os
from pathlib import Path
import signal
import subprocess
import time
from .config import ROOT, master, load, export_navigation


def clean_env():
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(('CONDA_', 'AMENT_', 'COLCON_', 'ROS_', 'RMW_')) and key not in (
                'ROS_DOMAIN_ID','ROS_LOCALHOST_ONLY','ROS_DISCOVERY_SERVER','RMW_IMPLEMENTATION'):
            env.pop(key,None)
    for key in ('PYTHONPATH','PYTHONHOME','LD_LIBRARY_PATH','LD_PRELOAD','VIRTUAL_ENV','CMAKE_PREFIX_PATH'):
        env.pop(key,None)
    env['PATH'] = '/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin'
    return env


def normal(config_path):
    config = load(config_path)
    settings = master(config_path)
    generated = export_navigation()
    env = clean_env()
    env.update(NAVI_PARAMS_FILE=str(generated/('continuous_'+settings.NAVIGATION['mode']+'.yaml')),
               NAVI_RUNTIME_BUDGET_FILE=str(generated/'runtime_budget.json'),
               NAVI_FASTLIO_CONFIG=str(generated/'fastlio.yaml'))
    stack = ROOT/'navigation/navigation_stack'
    children = []
    def spawn(command,environment):
        process = subprocess.Popen(command,cwd=ROOT,env=environment,start_new_session=True)
        children.append(process)
    try:
        spawn(['bash',str(stack/'start_stack.sh'),'mode:='+settings.NAVIGATION['mode']],env)
        spawn([config['vision_python'],'-u',str(stack/'motion_only.py'),'--execute',
               '--keep-posture-on-exit','--controller-dir',config['robot_backend'],
               '--task-interlock-port',str(config['interlock_port'])],dict(os.environ))
        script = 'source "$1" runtime && exec /usr/bin/python3 "$2" mission --execute --config "$3"'
        spawn(['bash','--noprofile','--norc','-c',script,'bpx-mission',
               str(stack/'navigation/env.sh'),str(ROOT/'run.py'),str(config_path)],env)
        while True:
            for process in children:
                if process.poll() is not None:
                    raise RuntimeError('Normal-mode component exited (code=%s). See preceding log.'%process.returncode)
            time.sleep(.1)
    finally:
        # Stop execution before shutting down sensors/localization. No global killall.
        for process in reversed(children):
            try:os.killpg(process.pid,signal.SIGINT)
            except ProcessLookupError:pass
        deadline = time.monotonic()+8.
        while time.monotonic()<deadline and any(p.poll() is None for p in children):
            time.sleep(.1)
        for process in children:
            if process.poll() is None:
                try:os.killpg(process.pid,signal.SIGTERM)
                except ProcessLookupError:pass
            try:process.wait(timeout=3.)
            except subprocess.TimeoutExpired:
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                process.wait()
