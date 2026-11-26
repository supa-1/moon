#!/usr/bin/env python3
"""Read-only Linux startup snapshot; writes only the requested JSON report."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from urllib.parse import unquote, urlparse

VERSION = 'upstream-runtime-audit-v2'
TEXT_LIMIT = 32768
HASH_LIMIT = 2 * 1024 * 1024
ENV_NAMES = frozenset('ROS_DOMAIN_ID RMW_IMPLEMENTATION AMENT_PREFIX_PATH CMAKE_PREFIX_PATH '
    'COLCON_PREFIX_PATH LD_LIBRARY_PATH PYTHONPATH CONDA_PREFIX FASTRTPS_DEFAULT_PROFILES_FILE '
    'FASTDDS_DEFAULT_PROFILES_FILE SKIP_DEFAULT_XML RMW_FASTRTPS_USE_QOS_FROM_XML '
    'RMW_FASTRTPS_PUBLICATION_MODE CYCLONEDDS_URI OPENBLAS_NUM_THREADS OMP_NUM_THREADS '
    'ROS_LOCALHOST_ONLY MKL_NUM_THREADS BLIS_NUM_THREADS NUMEXPR_NUM_THREADS'.split())
DDS_ENV = ('FASTRTPS_DEFAULT_PROFILES_FILE', 'FASTDDS_DEFAULT_PROFILES_FILE', 'CYCLONEDDS_URI')
DEFAULT_XML = ('DEFAULT_FASTRTPS_PROFILES.xml', 'DEFAULT_FASTDDS_PROFILES.xml')
EXECUTABLES = frozenset(('laser_mapping', 'fastlio_mapping', 'livox_ros_driver2_node', 'rviz2',
    'corridor_controller', 'exploration_node', 'continuous_exploration_node',
    'intent_node', 'intent_output', 'fastlio_mapping_node', 'pointcloud_to_laserscan_node',
    'motion_only.py', 'motion_relay.py', 'debug_recorder_node'))
LAUNCH_FILES = frozenset(('mapping.launch.py', 'msg_MID360_launch.py', 'run_supervised_trial.sh', 'run_continuous.sh'))
ROS_COMMANDS = (
    ('ros2', 'pkg', 'prefix', 'fast_lio'),
    ('ros2', 'pkg', 'prefix', 'livox_ros_driver2'),
    ('ros2', 'node', 'list'),
    ('ros2', 'param', 'dump', '/laser_mapping'),
    ('ros2', 'param', 'dump', '/livox_lidar_publisher'),
    ('ros2', 'topic', 'info', '-v', '/livox/lidar'),
    ('ros2', 'topic', 'info', '-v', '/livox/imu'),
    ('ros2', 'topic', 'info', '-v', '/Odometry'),
    ('ros2', 'topic', 'info', '-v', '/cloud_registered_body'),
    ('ros2', 'topic', 'info', '-v', '/cloud_registered'),
    ('ros2', 'param', 'dump', '/navi_intent_planner'),
    ('ros2', 'param', 'dump', '/navi_intent_output'),
    ('ros2', 'param', 'dump', '/navi_intent_scan'),
    ('ros2', 'topic', 'info', '-v', '/navi/scan'),
    ('timedatectl', 'show', '--property=NTPSynchronized', '--property=NTP', '--property=Timezone'),
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def selected_process(argv, exe=''):
    names = {Path(item).name for item in argv if item and not item.startswith('-')}
    return bool(names & (EXECUTABLES | LAUNCH_FILES) or Path(exe).name in EXECUTABLES)


def filter_environment(raw):
    result = {}
    for item in raw.split(b'\0'):
        key, sep, value = item.partition(b'=')
        name = key.decode('utf-8', 'replace')
        if not sep or name not in ENV_NAMES:
            continue
        text = value.decode('utf-8', 'replace')
        if '<' in text and '>' in text:
            result[name] = {'inline_xml': True, 'sha256': sha256(value), 'bytes': len(value)}
        elif len(value) > TEXT_LIMIT:
            result[name] = {'omitted_large_value': True, 'sha256': sha256(value), 'bytes': len(value)}
        else:
            result[name] = text
    return result


def profile_path(value, cwd):
    """Resolve one local profile reference; never fetch network locations/XML."""
    if not isinstance(value, str) or not value or '<' in value or '>' in value:
        return None
    if value.startswith('file:'):
        url = urlparse(value)
        if url.netloc not in ('', 'localhost'):
            return None
        value = unquote(url.path)
    elif '://' in value or ',' in value:
        return None
    path = Path(value)
    return (path if path.is_absolute() else Path(cwd) / path).resolve()


def file_record(path):
    path = Path(path)
    record = {'path': str(path), 'exists': None}
    try:
        record['exists'] = path.exists()
        if not record['exists']:
            return record
        if not path.is_file():
            record['error'] = 'not a regular file'
            return record
        size = path.stat().st_size
        record['bytes'] = size
        with path.open('rb') as stream:
            data = stream.read(HASH_LIMIT + 1)
        complete = len(data) <= HASH_LIMIT
        data = data[:HASH_LIMIT]
        record['sha256' if complete else 'prefix_sha256'] = sha256(data)
        record['hash_complete'] = complete
        record['text'] = data[:TEXT_LIMIT].decode('utf-8', 'replace')
        record['text_truncated'] = size > TEXT_LIMIT
    except OSError as exc:
        record['error'] = type(exc).__name__ + ': ' + str(exc)
    return record


def read_bounded(path, limit):
    with Path(path).open('rb') as stream:
        return stream.read(limit)


def collect_processes(proc_root=Path('/proc'), uid=None):
    uid = os.getuid() if uid is None else uid
    results = []
    try:
        entries = list(Path(proc_root).iterdir())
    except OSError:
        return results
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            if entry.stat().st_uid != uid:
                continue
            argv = [x.decode('utf-8', 'replace') for x in
                    read_bounded(entry / 'cmdline', TEXT_LIMIT).split(b'\0') if x]
            try:
                exe = os.readlink(entry / 'exe')
            except OSError:
                exe = ''
            if not selected_process(argv, exe):
                continue
            record = {'pid': int(entry.name), 'exe': exe, 'argv': argv}
            for link in ('cwd',):
                try:
                    record[link] = os.readlink(entry / link)
                except OSError as exc:
                    record[link + '_error'] = str(exc)
            try:
                record['environment'] = filter_environment(read_bounded(entry / 'environ', HASH_LIMIT))
            except OSError as exc:
                record['environment_error'] = str(exc)
            try:
                status = read_bounded(entry / 'status', TEXT_LIMIT).decode('utf-8', 'replace')
                record['status'] = dict(line.split(':', 1) for line in status.splitlines()
                    if ':' in line and line.split(':', 1)[0] in ('Name', 'State', 'Threads', 'VmRSS', 'VmSwap'))
                record['status'] = {key: value.strip() for key, value in record['status'].items()}
            except OSError as exc:
                record['status_error'] = str(exc)
            results.append(record)
        except (OSError, ValueError):
            continue  # Process may exit during this non-atomic snapshot.
    return sorted(results, key=lambda item: item['pid'])


def collect_files(home, cwd, processes):
    paths = {Path(home) / 'bpx_corridor/config/fastlio_hallway.yaml',
             Path(home) / 'dog_navi_1027/config/fastlio_mid360_robust.yaml'}
    directories = {Path(home), Path(cwd), Path(home) / 'bpx_corridor_2026-10-03',
                   Path(home) / 'bpx_corridor', Path(home) / 'ws_fastlio',
                   Path(home) / 'ws_livox', Path(home) / 'Downloads'}
    references = []
    for process in processes:
        process_cwd = process.get('cwd')
        if not process_cwd:
            continue
        directories.add(Path(process_cwd))
        argv = process.get('argv', [])
        for i, arg in enumerate(argv[:-1]):
            if arg == '--params-file':
                candidate = profile_path(argv[i + 1], process_cwd)
                if candidate is not None:
                    paths.add(candidate)
        for key in DDS_ENV:
            value = process.get('environment', {}).get(key)
            if value is None:
                continue
            resolved = profile_path(value, process_cwd)
            references.append({'pid': process['pid'], 'variable': key,
                'resolved_path': str(resolved) if resolved is not None else None,
                'note': 'local file reference' if resolved is not None else 'inline XML or unsupported reference; no fetch'})
            if resolved is not None:
                paths.add(resolved)
    for directory in directories:
        paths.update(directory / name for name in DEFAULT_XML)
    return [file_record(path) for path in sorted(paths, key=str)], references


def source_evidence(home):
    cache = Path(home) / 'ws_fastlio/build/fast_lio/CMakeCache.txt'
    result = {'cache_path': str(cache), 'cache_exists': cache.is_file(), 'cmake': {}, 'sources': []}
    if not cache.is_file():
        return result
    try:
        data = read_bounded(cache, HASH_LIMIT)
        for line in data.decode('utf-8', 'replace').splitlines():
            if line.startswith(('CMAKE_HOME_DIRECTORY:', 'CMAKE_BUILD_TYPE:')) and '=' in line:
                key, value = line.split('=', 1)
                result['cmake'][key.split(':')[0]] = value
        source_root = result['cmake'].get('CMAKE_HOME_DIRECTORY')
        if not source_root:
            return result
        needles = ('create_subscription', 'lidar_buffer', 'time_buffer', 'imu_buffer',
                   'lidar_end_time', 'time_sync', 'return_time_buffer', 'spin_some',
                   'spin_once', 'publish_odometry', 'Rate(', 'systime', 'timestamp',
                   'timer_callback', 'create_timer', 'milliseconds', 'get_ros_time',
                   'clear()', 'push_back', 'pop_front', 'loop back')
        for filename in ('laserMapping.cpp', 'laser_mapping.cpp'):
            path = Path(source_root) / 'src' / filename
            if not path.is_file():
                continue
            raw = read_bounded(path, HASH_LIMIT + 1)
            complete = len(raw) <= HASH_LIMIT
            raw = raw[:HASH_LIMIT]
            lines = raw.decode('utf-8', 'replace').splitlines()
            selected = set()
            for i, line in enumerate(lines):
                if any(needle in line for needle in needles):
                    selected.update(range(max(0, i - 8), min(len(lines), i + 9)))
            snippets = '\n'.join('%d: %s' % (i + 1, lines[i]) for i in sorted(selected))
            result['sources'].append({'path': str(path),
                'sha256' if complete else 'prefix_sha256': sha256(raw), 'hash_complete': complete,
                'selected_snippets': snippets[:TEXT_LIMIT], 'snippets_truncated': len(snippets) > TEXT_LIMIT})
    except OSError as exc:
        result['error'] = str(exc)
    return result


def installed_launch_files(commands):
    results = []
    for command in commands:
        argv = command['argv']
        if argv[:3] != ['ros2', 'pkg', 'prefix'] or command.get('returncode') != 0:
            continue
        prefix = command.get('output', '').strip()
        if '\n' in prefix or not Path(prefix).is_absolute():
            continue
        package = argv[3]
        relative = 'launch/mapping.launch.py' if package == 'fast_lio' else 'launch_ROS2/msg_MID360_launch.py'
        results.append(file_record(Path(prefix) / 'share' / package / relative))
    return results


def parse_proc_stat(text):
    """Parse Linux /proc/PID/stat without splitting spaces in the comm field."""
    left, right = text.find('('), text.rfind(')')
    if left < 0 or right <= left:
        raise ValueError('invalid proc stat')
    fields = text[right + 1:].split()  # Starts at field 3 (state).
    return {'pid': int(text[:left].strip()), 'name': text[left + 1:right],
            'state': fields[0], 'cpu_ticks': int(fields[11]) + int(fields[12]),
            'start_ticks': int(fields[19]), 'threads': int(fields[17])}


def proc_cpu_snapshot(proc_root=Path('/proc')):
    result = {}
    try:
        entries = list(Path(proc_root).iterdir())
    except OSError:
        return result
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            row = parse_proc_stat(read_bounded(entry / 'stat', TEXT_LIMIT).decode('utf-8', 'replace'))
            result[row['pid']] = row
        except (OSError, ValueError, IndexError):
            continue
    return result


def cpu_delta(before, after, elapsed, ticks_per_second):
    rows = []
    for pid, latest in after.items():
        previous = before.get(pid)
        if previous is None or previous['start_ticks'] != latest['start_ticks']:
            continue  # New process/PID reuse cannot supply a full-window rate.
        delta = latest['cpu_ticks'] - previous['cpu_ticks']
        if delta < 0 or elapsed <= 0 or ticks_per_second <= 0:
            continue
        rows.append({**latest, 'cpu_percent_of_one_core': round(100 * delta / ticks_per_second / elapsed, 2)})
    rows.sort(key=lambda row: (-row['cpu_percent_of_one_core'], row['pid']))
    return rows[:20]


def sample_process_cpu(duration=2.0):
    if not hasattr(os, 'sysconf') or not Path('/proc/stat').is_file():
        return {'available': False, 'reason': 'Linux /proc required'}
    before = proc_cpu_snapshot()
    start = time.monotonic()
    time.sleep(duration)
    after = proc_cpu_snapshot()
    elapsed = time.monotonic() - start
    return {'available': True, 'window_s': elapsed, 'logical_cpu_count': os.cpu_count(),
            'loadavg': list(os.getloadavg()),
            'top_processes': cpu_delta(before, after, elapsed, os.sysconf('SC_CLK_TCK')),
            'note': '100% = one core; names only, no argv/environment for unrelated processes. '
                    'Load average includes runnable/uninterruptible work, not CPU utilization. '
                    'Processes starting/exiting within the interval are omitted.'}


def collect_livox_sources(home):
    """Bounded source snippets, never import/execute user code or fetch network data."""
    root = Path(home) / 'ws_livox/src/livox_ros_driver2'
    records = []
    # These files cover ROS time construction in common driver2 versions.
    for relative in ('src/lddc.cpp', 'src/lds_lidar.cpp', 'src/comm/comm.cpp',
                     'src/comm/pub_handler.cpp', 'src/comm/pub_handler.h',
                     'src/call_back/lidar_common_callback.cpp', 'src/lds.cpp',
                     'src/comm/ldq.cpp', 'src/livox_ros_driver2.cpp',
                     'msg/CustomMsg.msg', 'msg/CustomPoint.msg', 'package.xml'):
        path = root / relative
        if not path.is_file():
            continue
        record = file_record(path)
        record.pop('text', None)
        try:
            content = read_bounded(path, HASH_LIMIT).decode('utf-8', 'replace')
        except OSError as exc:
            record['error'] = str(exc)
            records.append(record)
            continue
        lines = content.splitlines()
        selected = set()
        for i, line in enumerate(lines):
            if any(token in line.lower() for token in ('timestamp', 'timebase', 'time_base',
                   'time_stamp', 'header.stamp', 'gettime', 'get_time', 'ros::time',
                   'rclcpp::time', 'high_resolution_clock', 'steady_clock', 'system_clock',
                   'raw_packet_queue_', 'queuepop', 'queuepush', 'queue.pop', 'queue.push')):
                selected.update(range(max(0, i-5), min(len(lines), i+6)))
        if path.suffix in ('.msg', '.xml'):
            record['text'] = content[:TEXT_LIMIT]
        else:
            snippets = '\n'.join('%d: %s' % (i+1, lines[i]) for i in sorted(selected))
            record['selected_snippets'] = snippets[:TEXT_LIMIT]
            record['snippets_truncated'] = len(snippets) > TEXT_LIMIT
        records.append(record)
    return records


def recent_timestamp_log_evidence(home):
    """Search only small tails of recent ROS logs; never rotate or modify logs."""
    root = Path(home) / '.ros/log'
    result = {'root': str(root), 'files_checked': [], 'matches': [],
              'note': 'Only tails of up to 20 files in the latest 6 log directories '
                      'plus current flat mapper logs; absence does not rule out an older event.'}
    try:
        entries = list(root.iterdir())
        directories = sorted((p for p in entries if p.is_dir()), key=lambda p: p.stat().st_mtime,
                             reverse=True)[:6]
        candidates = [p for p in entries if p.is_file() and
                      any(name in p.name.lower() for name in ('laser_mapping', 'fastlio'))]
        for directory in directories:
            candidates.extend(p for p in directory.iterdir() if p.is_file() and
                              (p.name == 'launch.log' or
                               any(name in p.name.lower() for name in ('laser_mapping', 'fastlio'))))
        unique = {p.resolve() for p in candidates}
        selected = sorted(unique, key=lambda p: p.stat().st_mtime, reverse=True)[:20]
    except OSError as exc:
        result['error'] = str(exc)
        return result
    needles = ('lidar loop back', 'imu loop back', 'time sync', 'time_diff',
               'timestamp regression', 'timestamp jump', 'time jump', 'buffer overflow',
               'self sync', 'not synced')
    for path in selected:
        try:
            with path.open('rb') as stream:
                start_byte = max(0, path.stat().st_size - 128 * 1024)
                stream.seek(start_byte)
                raw = stream.read(128 * 1024)
            result['files_checked'].append({'path': str(path), 'tail_start_byte': start_byte})
            for line in raw.decode('utf-8', 'replace').splitlines():
                if any(needle in line.lower() for needle in needles):
                    if len(result['matches']) < 80:
                        result['matches'].append({'path': str(path), 'line': line[:1000]})
        except OSError:
            continue
    return result


def run_read_command(argv, timeout=8.0):
    if tuple(argv) not in ROS_COMMANDS:
        raise ValueError('Command is not in the read-only allowlist')
    start = time.monotonic()
    record = {'argv': list(argv), 'timeout_s': timeout}
    chunks = bytearray()
    total = [0]
    try:
        process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT)
    except OSError as exc:
        return dict(record, error=str(exc), duration_s=time.monotonic() - start)

    def drain():
        try:
            while True:
                block = process.stdout.read(4096)
                if not block:
                    break
                total[0] += len(block)
                chunks.extend(block[:max(0, TEXT_LIMIT - len(chunks))])
        except (OSError, ValueError):
            pass

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    try:
        process.wait(timeout=timeout)
        record['timed_out'] = False
    except subprocess.TimeoutExpired:
        record['timed_out'] = True
        process.kill()  # Only this read-only CLI child, never a ROS application.
        process.wait(timeout=2)
    reader.join(timeout=1)
    if not reader.is_alive():
        process.stdout.close()
    record.update(returncode=process.returncode, output=chunks.decode('utf-8', 'replace'),
                  output_truncated=total[0] > TEXT_LIMIT, duration_s=round(time.monotonic() - start, 3))
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(Path.home() / 'navi_upstream_runtime.json'))
    parser.add_argument('--label', default='current')
    parser.add_argument('--skip-ros', action='store_true')
    args = parser.parse_args(argv)
    print('READ ONLY: process/config snapshot with 2-second process CPU sample; no message subscriptions or robot commands.', flush=True)
    processes = collect_processes() if hasattr(os, 'getuid') else []
    cpu_sample = sample_process_cpu(duration=2.0)
    livox_sources = collect_livox_sources(Path.home())
    files, references = collect_files(Path.home(), Path.cwd(), processes)
    report = {'probe_version': VERSION, 'label': args.label,
        'report_time': datetime.now(timezone.utc).isoformat(), 'cwd': str(Path.cwd()),
        'audit_process_environment': filter_environment(b'\0'.join(
            (key + '=' + value).encode('utf-8', 'replace') for key, value in os.environ.items()
            if key in ENV_NAMES)),
        'processes': processes, 'files': files, 'dds_references': references,
        'process_cpu_sample': cpu_sample, 'livox_source_evidence': livox_sources,
        'recent_timestamp_logs': recent_timestamp_log_evidence(Path.home()),
        'ros_commands': [], 'ros_skipped': args.skip_ros, 'fastlio_source_evidence': source_evidence(Path.home()),
        'limitations': ['Non-atomic current-state snapshot; processes can exit or change during collection.',
            'Selected current-user process commands/environment allowlist; CPU sampling reads only PID/name/state/counters for other processes.',
            'Only the requested report is written by this script. ROS CLI may update its own runtime cache.',
            'No source execution, message subscription, configuration changes, motion commands, or restart.',
            'Cannot establish root cause or measure internal queue lengths. Compare with an abnormal-state snapshot.',
            'A profile file existing now does not prove DDS loaded it at process startup.',
            'Package prefixes describe the audit shell. Source/cache files on disk are not proof of the running binary build.',
            'Offline tests passed; ROS/Jetson runtime has not been tested on this Windows development host.',
            'Large files have bounded text and explicit prefix hashes; absent or unreadable files are reported.']}
    if not args.skip_ros:
        for command in ROS_COMMANDS:
            print('Reading: ' + ' '.join(command), flush=True)
            report['ros_commands'].append(run_read_command(command, timeout=8.0))
    report['installed_launch_files'] = installed_launch_files(report['ros_commands'])
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print('Processes: %d; existing configuration files: %d; CLI timeouts: %d' %
          (len(processes), sum(bool(f['exists']) for f in files),
           sum(bool(c.get('timed_out')) for c in report['ros_commands'])))
    print('Report: ' + str(output))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
