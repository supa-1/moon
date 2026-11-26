#!/usr/bin/env python3
"""Inspect one recorded navigation session; never modifies a live mission."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/navi_intent_ros'))
from navi_intent_core.exploration.progress_archive import read_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--trajectory-csv', type=Path)
    args = parser.parse_args()
    summary = {'session': str(args.session)}
    path = args.session / 'latest.npz'
    if path.exists():
        data = read_checkpoint(path)
        summary.update(checkpoint=data['metadata'], map_shape=list(data['log_odds'].shape),
                       map_resolution_m=float(data['resolution_m']),
                       origin_xy=data['origin_xy'].tolist(),
                       observed_cells=int(np.count_nonzero(data['observed'])))
    rows, malformed = [], 0
    poses = args.session / 'poses.jsonl'
    if poses.exists():
        with poses.open(encoding='utf-8') as handle:
            for line in handle:
                try:
                    rows.append(json.loads(line))
                except (ValueError, TypeError):
                    malformed += 1
    summary.update(pose_records=len(rows), incomplete_or_bad_lines=malformed,
                   latest_pose=rows[-1] if rows else None)
    if args.trajectory_csv:
        with args.trajectory_csv.open('w', newline='', encoding='utf-8-sig') as handle:
            columns = ('stamp_s', 'x', 'y', 'yaw', 'control_active', 'received_wall_s')
            writer = csv.DictWriter(handle, columns, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        summary['trajectory_csv'] = str(args.trajectory_csv)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

