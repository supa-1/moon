#!/usr/bin/env python3
"""Repair the two queue-clearing defects in the exact FAST-LIO source audited on 2026-10-29.

Default is check-only. Does not restart, build, install or communicate with ROS/SDK.
This repairs queue consistency, not general clock-reset/EKF recovery or lidar quality.
"""
import argparse
import hashlib
import os
from pathlib import Path
import stat
import tempfile

EXPECTED_SHA256 = '63fc4d567e3952d4c7a5d08a9d3b15ded6ceb919ae75f463abf25c851c1af1f9'
BEFORE = ('        std::cerr << "lidar loop back, clear buffer" << std::endl;\n'
          '        lidar_buffer.clear();\n')
AFTER = (BEFORE +
         '        // NAVI paired-lidar-queues-v1: keep cloud and acquisition time paired.\n'
         '        time_buffer.clear();\n'
         '        lidar_pushed = false;\n')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def planned_change(raw):
    text = raw.decode('utf-8')
    if text.count(AFTER) == 2:
        original = text.replace(AFTER, BEFORE).encode('utf-8')
        if digest(original) == EXPECTED_SHA256:
            return None
    if digest(raw) != EXPECTED_SHA256:
        raise ValueError('Source hash differs from the received audit. No changes made. '
                         'Send the actual source; do not force this patch.')
    if text.count(BEFORE) != 2:
        raise ValueError('Expected exactly two audited rollback blocks. No changes made.')
    return text.replace(BEFORE, AFTER).encode('utf-8')


def running_mappers(proc_root=Path('/proc')):
    names = {'fastlio_mapping', 'fastlio_mapping_node', 'laser_mapping'}
    found = []
    if not proc_root.is_dir():
        return found
    for directory in proc_root.iterdir():
        if not directory.name.isdigit():
            continue
        try:
            args = (directory / 'cmdline').read_bytes()[:32768].split(b'\0')
            if args and Path(os.fsdecode(args[0])).name in names:
                found.append(int(directory.name))
        except OSError:
            continue
    return found


def patch_file(path, apply=False):
    path = path.expanduser().resolve(strict=True)
    raw = path.read_bytes()
    new = planned_change(raw)
    if new is None:
        return 'ALREADY_APPLIED', path, None
    if not apply:
        return 'CHECK_OK_TWO_BLOCKS', path, None
    pids = running_mappers()
    if pids:
        raise ValueError('Stop the FAST-LIO launch terminal before applying/building. Mapper PIDs: ' + str(pids))
    backup = path.with_name(path.name + '.before_navi_queue_pair_' + EXPECTED_SHA256[:12])
    if backup.exists():
        if backup.read_bytes() != raw:
            raise ValueError('Existing backup does not match; refusing to overwrite it.')
    else:
        with backup.open('xb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    fd, name = tempfile.mkstemp(prefix=path.name + '.navi-', dir=str(path.parent))
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(new)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, stat.S_IMODE(path.stat().st_mode))
        if path.read_bytes() != raw:
            raise ValueError('Source changed during patch; refusing to replace it.')
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return 'APPLIED_REBUILD_REQUIRED', path, backup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path,
        default=Path.home() / 'ws_fastlio/src/FAST_LIO_ROS2/src/laserMapping.cpp')
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    try:
        result, path, backup = patch_file(args.source, args.apply)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.exit(2, str(exc) + '\n')
    print(result)
    print('Source:', path)
    if backup is not None:
        print('Backup:', backup)
    print('Does not repair clock discontinuity in the estimator or certify lidar matching quality.')
    print('No process was stopped/started. No ROS or SDK calls were made.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
