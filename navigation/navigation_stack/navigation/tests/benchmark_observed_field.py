#!/usr/bin/env python3
"""Offline replay of a saved raw map; no ROS, SDK, timestamps or motion writes."""
import argparse
from copy import deepcopy
from dataclasses import fields, replace
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np


def core_dir(root):
    root=root.resolve()
    for candidate in (root,root/'navigation'):
        path=candidate/'src/navi_intent_ros/navi_intent_core/exploration'
        if path.is_dir():return path
    if (root/'occupancy.py').is_file():return root
    raise ValueError('core root must be workspace, navigation, or exploration directory')


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


def read_profile(path):
    """Read only flat scalar ros__parameters; no optional YAML dependency."""
    result, section = {}, None
    for raw in path.read_text('utf8').splitlines():
        line = raw.split('#', 1)[0].rstrip()
        if line and not line.startswith(' ') and line.endswith(':'):
            section = line[:-1]
            result[section] = {}
        elif line.startswith('    ') and ':' in line:
            key, value = line.strip().split(':', 1)
            value = value.strip()
            if value in ('true', 'false'):
                value = value == 'true'
            else:
                try:
                    value = float(value)
                except ValueError:
                    pass
            result[section][key] = value
    return result['navi_intent_planner']


def mission_modules(core, name):
    # Isolate all relative production imports, so the baseline cannot silently
    # use modified inflation/search/mission code. Shared absolute imports are
    # the unchanged Pose2D type and scalar wrap_angle helper only.
    load(name, core / '__init__.py')
    return {part: importlib.import_module(name + '.' + part)
            for part in ('types', 'occupancy', 'continuous_mission', 'turn_return')}


def restore_mission(modules, raw, metadata, poses, profile):
    from navi_intent_core.types import Pose2D
    types = modules['types']
    continuous = modules['continuous_mission']
    cfg = types.ExplorerConfig()
    direct = {f.name: profile[f.name] for f in fields(cfg) if f.name in profile}
    direct.update(planning_window_size_m=None, return_replan_period_s=profile['planning_period_s'])
    h, w = raw['observed'].shape
    resolution = float(raw['resolution_m'])
    map_cfg = replace(cfg.map, resolution_m=resolution, size_x_m=w*resolution,
        size_y_m=h*resolution, miss_log_odds=profile['map_miss_log_odds'])
    planner = {f.name: profile['planner_'+f.name] for f in fields(cfg.planner)
               if 'planner_'+f.name in profile}
    for key in ('waypoint_lookahead_m', 'waypoint_reached_m', 'minimum_waypoint_distance_m'):
        planner[key] = profile[key]
    planner['replan_interval_updates'] = int(round(profile['planning_period_s']*profile['nominal_scan_rate_hz']))
    frontier = {f.name: profile['frontier_'+f.name] for f in fields(cfg.frontier)
                if 'frontier_'+f.name in profile}
    cfg = replace(cfg, **direct, map=map_cfg, frontier=replace(cfg.frontier, **frontier),
        planner=replace(cfg.planner, **planner), traversability=replace(cfg.traversability,
            robot_radius_m=profile['robot_radius_m'], safety_margin_m=profile['safety_margin_m']))
    defaults = continuous.ContinuousConfig()
    options = {f.name: profile['continuous_'+f.name] for f in fields(defaults)
               if 'continuous_'+f.name in profile}
    for key in options:
        if type(getattr(defaults, key)) is int:
            options[key] = int(options[key])
    base = modules['turn_return'].TurnReturnExplorer(cfg)
    base.grid._log_odds = raw['log_odds'].copy()
    base.grid._observed = raw['observed'].copy()
    base.grid.origin_xy = tuple(raw['origin_xy'])
    base.grid.height, base.grid.width = h, w
    base.grid.scan_count = int(raw['scan_count'])
    explorer = continuous.ContinuousExplorer(base, continuous.ContinuousConfig(**options), clock=lambda: 1000.)
    for item in poses:
        explorer._remember_pose(Pose2D(item['x'], item['y'], item['yaw']))
    explorer._remember_pose(Pose2D(*metadata['last_pose_xy_yaw']))
    explorer._home = tuple(metadata['continuous_home_xy'])
    explorer._ledger = deepcopy(metadata['branch_ledger'])
    explorer._selected_id = metadata['selected_branch_id']
    explorer.control_active = metadata['control_active']
    explorer._startup_complete = metadata['startup_complete']
    explorer._startup_valid_scans = metadata['startup_valid_scans']
    explorer._explicit_return = metadata['return_home_requested']
    explorer._auto_return = metadata['continuous_returning_home']
    explorer._entry_gate.released = not metadata['entry_commitment_active']
    explorer._entry_gate.progress_m = metadata['entry_progress_m']
    explorer._time = explorer._clock_previous = 1000.
    explorer._phase_since = explorer._progress_since = explorer._turn_since = 1000.
    explorer._last_refresh = -float('inf')  # force one real refresh per identical trial
    return explorer


def decision_summary(decision, explorer):
    if decision is None:
        return None
    return dict(reason=decision.reason, should_stop=decision.should_stop,
        waypoint_xy=decision.waypoint_xy, path_xy=np.asarray(decision.path_xy).tolist(),
        selected_id=explorer._selected_id, ledger=deepcopy(explorer._ledger))


def mission_benchmark(source, baseline, fixture, raw, metadata, repeats, pose_file=None):
    from navi_intent_core.types import Pose2D
    pose = Pose2D(*metadata['last_pose_xy_yaw'])
    scan_stamp = json.loads(str(raw['metadata_json']))['scan_stamp_s']
    pose_file = pose_file or fixture.parent / 'poses.jsonl'
    if not pose_file.is_file():
        raise ValueError('Full mission replay needs poses.jsonl next to the NPZ, or --poses PATH; '
                         'the NPZ stores the trail count but not the recorded trail.')
    poses = [json.loads(line) for line in pose_file.read_text('utf8').splitlines() if line.strip()]
    poses = [item for item in poses if item['stamp_s'] <= scan_stamp]
    profile_path = source.parents[3] / 'src/navi_intent_ros/config/continuous_explore.yaml'
    profile = read_profile(profile_path)
    modules = [mission_modules(baseline, 'navi_intent_core._field_baseline'),
               mission_modules(source, 'navi_intent_core._field_modified')]
    timings = [{key: [] for key in ('global_layers', 'refresh_ledger', 'choose_pending', 'combined', 'full_update')}
               for _ in range(2)]
    outputs = [None, None]
    full_outputs = [None, None]
    update_stages = [{}, {}]
    evidence_unchanged = [True, True]
    trail_counts = []
    for index in range(repeats):
        for side in ((0, 1) if index % 2 == 0 else (1, 0)):
            ex = restore_mission(modules[side], raw, metadata, poses, profile)
            trail_counts.append(len(ex._actual_trail))
            t0 = time.perf_counter()
            snap, mask, inflated = ex._global_layers()
            t1 = time.perf_counter()
            ex._refresh_ledger(pose, snap, mask, inflated=inflated)
            t2 = time.perf_counter()
            decision = ex._choose_pending(pose, snap, mask)
            t3 = time.perf_counter()
            for key, elapsed in (('global_layers', t1-t0), ('refresh_ledger', t2-t1),
                                 ('choose_pending', t3-t2), ('combined', t3-t0)):
                timings[side][key].append(elapsed)
            outputs[side] = decision_summary(decision, ex)
            # Full update starts from another fresh copy. NaN contributes no
            # rays; no synthetic free cells or fake obstacle evidence is added.
            ex = restore_mission(modules[side], raw, metadata, poses, profile)
            scan = modules[side]['types'].LaserScan2D(np.full(360, np.nan),
                np.deg2rad(np.arange(-180., 180.)), 8., scan_stamp)
            t0 = time.perf_counter()
            decision = ex.update(pose, scan)
            timings[side]['full_update'].append(time.perf_counter()-t0)
            full_outputs[side] = decision_summary(decision, ex)
            for key, value in ex.last_update_timing_s.items():
                update_stages[side].setdefault(key, []).append(value)
            evidence_unchanged[side] &= (np.array_equal(ex.grid._log_odds, raw['log_odds'])
                and np.array_equal(ex.grid._observed, raw['observed'])
                and ex.grid.origin_xy == tuple(raw['origin_xy']))
    def stats(values):
        return dict(min_s=min(values), p50_s=float(np.median(values)), max_s=max(values))
    stage_report = {key: dict(baseline=stats(timings[0][key]), modified=stats(timings[1][key]),
        median_speedup=float(np.median(timings[0][key])/np.median(timings[1][key]))) for key in timings[0]}
    return dict(repeats=repeats, config_source=str(profile_path), pose_source=str(pose_file),
        pose_sha256=hashlib.sha256(pose_file.read_bytes()).hexdigest(), pose_rows=len(poses),
        actual_trail_counts=sorted(set(trail_counts)), expected_recorded_trail_count=metadata['recorded_actual_pose_count'],
        selected_input_branch=metadata['selected_branch_id'], normalized_clock_s=1000.,
        cold_route_cache=True, force_ledger_refresh=True, timings=stage_report,
        full_update_stages=[{key: stats(values) for key, values in stages.items()} for stages in update_stages],
        raw_evidence_unchanged=evidence_unchanged,
        refresh_choose_output_equal=outputs[0] == outputs[1], full_update_output_equal=full_outputs[0] == full_outputs[1],
        selected_outputs=[None if output is None else {key: value for key, value in output.items() if key != 'ledger'}
                          for output in outputs],
        full_selected_outputs=[None if output is None else {key: value for key, value in output.items() if key != 'ledger'}
                               for output in full_outputs],
        limitations=['Snapshot is not a complete serialized planner process; caches/recovery histories absent from the recording are cold.',
            'All-invalid synthetic scan is only a no-new-map-evidence computation probe, not valid live navigation input.',
            'Times are local offline Python execution, not Jetson/ROS worker deadline validation.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--core-root',type=Path,required=True)
    parser.add_argument('--baseline-core-root',type=Path)
    parser.add_argument('--fixture',type=Path,required=True)
    parser.add_argument('--poses',type=Path,help='Recorded poses JSONL; defaults to poses.jsonl next to fixture.')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=7)
    args=parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    source=core_dir(args.core_root);baseline=core_dir(args.baseline_core_root) if args.baseline_core_root else source
    sys.path.insert(0,str(source.parents[1]))
    from navi_intent_core.exploration import occupancy, traversability, planning, frontier
    from navi_intent_core.exploration.types import OccupancyMapConfig, TraversabilityConfig, FrontierConfig, FREE
    old_occ=load('navi_intent_core.exploration._field_old_occ',baseline/'occupancy.py')
    old_trav=load('navi_intent_core.exploration._field_old_trav',baseline/'traversability.py')
    old_plan=load('navi_intent_core.exploration._field_old_plan',baseline/'planning.py')
    old_frontier=load('navi_intent_core.exploration._field_old_frontier',baseline/'frontier.py')
    raw=np.load(args.fixture,allow_pickle=False)
    metadata=json.loads(str(raw['metadata_json']))['mission']
    resolution=float(raw['resolution_m']);height,width=raw['observed'].shape
    cfg=OccupancyMapConfig(resolution_m=resolution,size_x_m=width*resolution,size_y_m=height*resolution)
    def restore(module):
        grid=module.OccupancyGridMap(cfg)
        grid._log_odds=raw['log_odds'].copy();grid._observed=raw['observed'].copy()
        grid.height,grid.width=height,width;grid.origin_xy=tuple(raw['origin_xy'])
        grid.scan_count=int(raw['scan_count']);return grid
    old_grid,new_grid=restore(old_occ),restore(occupancy)
    pose=metadata['last_pose_xy_yaw'][:2]
    points=[pose,metadata['continuous_home_xy']]+[x['target_xy'] for x in metadata['branch_ledger']]
    obstacle=TraversabilityConfig(.25,.01);frontier_config=FrontierConfig(min_cluster_cells=1,information_radius_m=2.)
    def build_old():
        snap=old_grid.snapshot();inflated=old_trav.inflate_occupied(snap,obstacle)
        return snap,(snap.classification==FREE)&~inflated,inflated
    def build_new():
        snap=(new_grid.snapshot_observed(2.,points) if hasattr(new_grid,'snapshot_observed') else new_grid.snapshot())
        inflated=traversability.inflate_occupied(snap,obstacle)
        return snap,(snap.classification==FREE)&~inflated,inflated
    timing=[[],[]];result=[None,None]
    for index in range(args.repeats):
        for item in ((0,1) if index%2==0 else (1,0)):
            started=time.perf_counter();result[item]=(build_old,build_new)[item]()
            timing[item].append(time.perf_counter()-started)
    full,mask_full,inflate_full=result[0];small,mask_small,inflate_small=result[1]
    offset=getattr(small,'source_offset_rc',(0,0));r,c=offset;h,w=small.shape
    start_full=full.world_to_cell(pose);start_small=small.world_to_cell(pose)
    distances_full,parents_full=old_plan.dijkstra_grid(mask_full,start_full,resolution)
    distances_small,parents_small=planning.dijkstra_grid(mask_small,start_small,resolution)
    translated=parents_small.copy();valid=translated[:,:,0]>=0;translated[valid]+=np.asarray(offset)
    clusters_full=old_frontier.extract_frontier_clusters(full,np.isfinite(distances_full),mask_full,frontier_config)
    clusters_small=frontier.extract_frontier_clusters(small,np.isfinite(distances_small),mask_small,frontier_config)
    clusters_equal=len(clusters_full)==len(clusters_small)
    for a,b in zip(clusters_full,clusters_small):
        clusters_equal &= (a.identifier==b.identifier and a.representative_cell==tuple(np.asarray(b.representative_cell)+offset)
            and np.array_equal(a.cells,b.cells+np.asarray(offset)) and a.centroid_xy==b.centroid_xy
            and a.information_gain_cells==b.information_gain_cells and a.span_m==b.span_m)
    targets=[]
    for item in metadata['branch_ledger']:
        a=full.world_to_cell(item['target_xy']);b=small.world_to_cell(item['target_xy'])
        same=(a is None and b is None) or (a is not None and b is not None and a==(b[0]+r,b[1]+c)
            and distances_full[a]==distances_small[b])
        targets.append(dict(id=item['id'],exact_cell_and_distance_equal=bool(same)))
    checks=dict(all_observed_retained=int(np.count_nonzero(full.observed))==int(np.count_nonzero(small.observed)),
        classification_equal=bool(np.array_equal(full.classification[r:r+h,c:c+w],small.classification)),
        global_known_fraction_equal=full.known_fraction==small.known_fraction,
        inflation_equal=bool(np.array_equal(inflate_full[r:r+h,c:c+w],inflate_small)),
        traversability_equal=bool(np.array_equal(mask_full[r:r+h,c:c+w],mask_small)),
        reachable_distances_equal=bool(np.array_equal(distances_full[r:r+h,c:c+w],distances_small)),
        predecessor_tree_equal=bool(np.array_equal(parents_full[r:r+h,c:c+w],translated)),
        frontier_cells_representatives_centroids_and_gain_equal=bool(clusters_equal),
        all_ledger_targets_equal=all(x['exact_cell_and_distance_equal'] for x in targets),
        stored_map_shape_unchanged=new_grid._observed.shape==(height,width))
    def summary(values):return dict(min_s=min(values),p50_s=float(np.median(values)),max_s=max(values))
    report=dict(scope='Offline same-input raw field map comparison; not Jetson or ROS deadline validation.',
        fixture_sha256=hashlib.sha256(args.fixture.read_bytes()).hexdigest(),source_root=str(source),baseline_root=str(baseline),
        full_shape=list(full.shape),work_shape=list(small.shape),source_offset_rc=list(offset),
        observed_cells=int(np.count_nonzero(full.observed)),halo_m=2.,task_count=len(targets),
        layer_timings=dict(baseline=summary(timing[0]),modified=summary(timing[1]),
            median_speedup=float(np.median(timing[0])/np.median(timing[1]))),checks=checks,success=all(checks.values()),targets=targets)
    report['mission_replay'] = mission_benchmark(source, baseline, args.fixture, raw, metadata, args.repeats, args.poses)
    report['success'] &= (all(report['mission_replay']['raw_evidence_unchanged'])
        and report['mission_replay']['refresh_choose_output_equal']
        and report['mission_replay']['full_update_output_equal'])
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf8')
    print(json.dumps({k:v for k,v in report.items() if k!='targets'},ensure_ascii=False,indent=2))
    if not report['success']:raise SystemExit(1)


if __name__=='__main__':main()
