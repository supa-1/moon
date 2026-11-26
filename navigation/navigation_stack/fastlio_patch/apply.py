#!/usr/bin/env python3
"""Check/apply the reviewed FAST-LIO patch. Default: read-only verification.

No build, process control, ROS service or SDK call is performed.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import uuid


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def inside(root, relative):
    rel = Path(relative)
    if rel.is_absolute() or '..' in rel.parts:
        raise ValueError('Unsafe manifest path: ' + str(relative))
    path = (root / rel).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Path escapes selected directory: ' + str(path))
    return path


def running_mappers(proc_root=Path('/proc')):
    found = []
    if not proc_root.is_dir():
        return found
    for directory in proc_root.iterdir():
        if not directory.name.isdigit():
            continue
        try:
            args = (directory / 'cmdline').read_bytes()[:32768].split(b'\0')
            if args and Path(os.fsdecode(args[0])).name in {
                    'fastlio_mapping', 'fastlio_mapping_node', 'laser_mapping'}:
                found.append(int(directory.name))
        except OSError:
            continue
    return found


def atomic_write(path, raw, mode=0o644):
    fd, name = tempfile.mkstemp(prefix=path.name + '.navi-', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def apply_patch(source_root, patch_root=None, apply=False, proc_root=Path('/proc')):
    source_root = Path(source_root).expanduser().resolve(strict=True)
    patch_root = (Path(patch_root) if patch_root else Path(__file__).parent).resolve(strict=True)
    manifest = json.loads((patch_root / 'manifest.json').read_text(encoding='utf8'))
    plans = []
    seen = set()
    # Preflight the entire transaction before creating even a backup directory.
    for entry in manifest['files']:
        relative = entry['path']
        target = inside(source_root, relative)
        if target in seen:
            raise ValueError('Duplicate target: ' + relative)
        seen.add(target)
        payload = inside(patch_root, entry['payload']).read_bytes()
        if sha(payload) != entry['patched_sha256']:
            raise ValueError('Patch payload checksum mismatch: ' + relative)
        before = target.read_bytes() if target.exists() else None
        before_sha = sha(before) if before is not None else None
        if before_sha == entry['patched_sha256']:
            continue
        if before_sha not in entry['accepted_sha256']:
            raise ValueError('Unrecognized local source; no files changed: ' + relative +
                             '\nActual SHA256: ' + str(before_sha))
        if not target.parent.is_dir():
            raise ValueError('Missing source directory: ' + str(target.parent))
        mode = stat.S_IMODE(target.stat().st_mode) if before is not None else 0o644
        plans.append((relative, target, before, payload, mode))
    if not plans:
        return {'result': 'ALREADY_APPLIED', 'source_root': str(source_root)}
    if not apply:
        return {'result': 'CHECK_OK', 'source_root': str(source_root),
                'would_change': [p[0] for p in plans]}
    pids = running_mappers(proc_root)
    if pids:
        raise ValueError('Stop FAST-LIO before applying/building. Running mapper PIDs: ' + str(pids))
    backup = source_root / ('.navi_quality_backup_' +
        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8])
    backup.mkdir()
    before_manifest = []
    for relative, target, before, payload, mode in plans:
        if before is not None:
            destination = inside(backup.resolve(), relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open('xb') as stream:
                stream.write(before)
                stream.flush()
                os.fsync(stream.fileno())
        before_manifest.append({'path': relative, 'existed': before is not None,
                                'sha256': sha(before) if before is not None else None,
                                'mode': mode})
    (backup / 'before.json').write_text(json.dumps(before_manifest, indent=2) + '\n',
                                        encoding='utf8', newline='\n')
    changed = []
    try:
        # Check every preimage again, including files already backed up.
        for relative, target, before, payload, mode in plans:
            current = target.read_bytes() if target.exists() else None
            if current != before:
                raise ValueError('Source changed during patch: ' + relative)
        for plan in plans:
            relative, target, before, payload, mode = plan
            if (target.read_bytes() if target.exists() else None) != before:
                raise ValueError('Source changed during patch: ' + relative)
            changed.append(plan)
            atomic_write(target, payload, mode)
    except BaseException as exc:
        rollback_errors = []
        for relative, target, before, payload, mode in reversed(changed):
            try:
                current = target.read_bytes() if target.exists() else None
                if current == before:
                    continue
                if current != payload:
                    raise ValueError('Target modified concurrently; use backup: ' + relative)
                if before is None:
                    target.unlink()
                else:
                    atomic_write(target, before, mode)
            except BaseException as rollback_exc:
                rollback_errors.append(str(rollback_exc))
        if rollback_errors:
            raise RuntimeError('Patch failed; rollback requires review. Backup: ' + str(backup) +
                               '; errors: ' + '; '.join(rollback_errors)) from exc
        raise
    return {'result': 'APPLIED_REBUILD_REQUIRED', 'source_root': str(source_root),
            'changed': [p[0] for p in plans], 'backup': str(backup)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path,
        default=Path.home() / 'ws_fastlio/src/FAST_LIO_ROS2')
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    try:
        result = apply_patch(args.source_root, apply=args.apply)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, str(exc) + '\n')
    print(json.dumps(result, indent=2))
    print('No build, process restart or robot command was executed.')


if __name__ == '__main__':
    main()
