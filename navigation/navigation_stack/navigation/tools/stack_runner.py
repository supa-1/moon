#!/usr/bin/env python3
"""Own one sensor/navigation process group set. Does not start motion control."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def navigation_args(arguments):
    mode = 'explore'
    for arg in arguments:
        if arg.startswith('mode:='):
            mode = arg.split(':=', 1)[1]
        if not ':=' in arg or '\n' in arg or '\x00' in arg:
            raise ValueError('Expected ROS launch arguments such as mode:=explore')
    if mode not in ('explore', 'course'):
        raise ValueError('mode must be explore or course')
    return list(arguments)


def run(root, arguments):
    if os.name != 'posix':
        raise RuntimeError('Run this launcher on the Jetson Linux host')
    children = []
    def spawn(script, args=()):
        process = subprocess.Popen(['bash', str(root/script), *args], cwd=root,
                                   start_new_session=True)
        children.append(process)
        return process
    def check_children():
        for process in children:
            code = process.poll()
            if code is not None:
                raise RuntimeError('Managed child exited (pid=%d, code=%d). Stack stopped; inspect its preceding error.' % (process.pid, code))
    try:
        print('Starting LiDAR, FAST-LIO and navigation. Motion controller is a separate explicit command.', flush=True)
        spawn(Path('navigation/start_lidar.sh'))
        spawn(Path('navigation/start_fastlio.sh'))
        # run_navigation performs the corrected-frame startup barrier. It exits
        # if initialization times out; one failing component stops the group.
        spawn(Path('run_navigation.sh'), arguments)
        while True:
            check_children()
            time.sleep(.2)
    finally:
        # Only groups created by this launcher, never process-name killall.
        for process in reversed(children):
            try: os.killpg(process.pid, signal.SIGINT)
            except ProcessLookupError: pass
        deadline = time.monotonic()+8.
        while time.monotonic() < deadline and any(p.poll() is None for p in children):
            time.sleep(.1)
        for process in reversed(children):
            try: os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError: pass
        for process in children:
            try: process.wait(timeout=3.)
            except subprocess.TimeoutExpired:
                try: os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                process.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('launch_arguments', nargs='*')
    args = parser.parse_args(argv)
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    try:
        run(Path(__file__).resolve().parents[2], navigation_args(args.launch_arguments))
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
