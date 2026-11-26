#!/usr/bin/env python3
"""Read-only offline source comparison; no hardware or ROS timing claim."""
import argparse
from copy import deepcopy
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/navi_intent_ros'))
from navi_intent_core.exploration import Pose2D, planning, occupancy, entry_gate
from navi_intent_core.exploration import continuous_mission as current
from navi_intent_core.exploration.types import (
    ExplorerConfig, OccupancyMapConfig, LaserScan2D, GridMapSnapshot, FREE, OCCUPIED, UNKNOWN)


def fixture(kind):
    cells=np.full((480,480),UNKNOWN,np.int8)
    cells[220:250,160:370]=FREE;cells[160:320,260:285]=FREE
    cells[219,160:370]=OCCUPIED;cells[250,160:370]=OCCUPIED
    if kind=='many_small_frontiers':
        cells[210:270,150:390]=FREE
        for row in range(216,264,9):
            for col in range(156,384,12):cells[row:row+2,col:col+2]=UNKNOWN
    return GridMapSnapshot(np.where(cells==FREE,.1,np.where(cells==OCCUPIED,.9,.5)),
        cells!=UNKNOWN,cells,.05,(-12.,-12.))


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


def compare(before,after,equal,repeats=5):
    # Alternate order to avoid systematically charging warm-up to one version.
    timings=[[],[]]; results=[None,None]
    calls=(before,after)
    for n in range(repeats):
        for index in ((0,1) if n%2==0 else (1,0)):
            start=time.perf_counter();results[index]=calls[index]();timings[index].append(time.perf_counter()-start)
    first,last=map(lambda x:float(np.median(x)),timings)
    return dict(baseline_median_s=first,modified_median_s=last,speedup=first/last,
                exact_equal=bool(equal(*results)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    source=args.baseline_root/'src/navi_intent_ros/navi_intent_core/exploration'
    old_plan=load('navi_intent_core.exploration._quality_plan',source/'planning.py')
    old_occ=load('navi_intent_core.exploration._quality_occ',source/'occupancy.py')
    old_gate=load('navi_intent_core.exploration._quality_gate',source/'entry_gate.py')
    old_cm=load('navi_intent_core.exploration._quality_cm',source/'continuous_mission.py')
    old_cm.dijkstra_grid=old_plan.dijkstra_grid
    old_cm.astar_path=old_plan.astar_path
    rows=[]
    for kind in ('cross_corridor','many_small_frontiers'):
        snap=fixture(kind);pose=Pose2D(0.,0.,0.)
        cfg=ExplorerConfig();cfg=replace(cfg,traversability=replace(cfg.traversability,robot_radius_m=.25,safety_margin_m=.03))
        mask=(snap.classification==FREE)&~current.inflate_occupied(snap,cfg.traversability)
        def run(module):
            base=SimpleNamespace(config=cfg,grid=SimpleNamespace(known_fraction=snap.known_fraction),mission_phase='exploring')
            ex=module.ContinuousExplorer(base);ex._remember_pose(pose)
            ex._refresh_ledger(pose,snap,mask)
            ex._time+=1.1;ex._remember_pose(Pose2D(.1,0.,0.))
            ex._refresh_ledger(Pose2D(.1,0.,0.),snap,mask)
            return deepcopy(ex._ledger)
        result=compare(lambda:run(old_cm),lambda:run(current),lambda a,b:a==b)
        rows.append(dict(fixture=kind,shape=list(snap.shape),refreshes=2,**result))
    snap=fixture('cross_corridor')
    def masks(module):
        gate=module.EntryGate(2.,60.);gate.update(Pose2D(.023,.017,.43))
        return [gate.masks(snap,Pose2D(.02*i,-.01*i,.43)) for i in range(20)]
    gate_report=compare(lambda:masks(old_gate),lambda:masks(entry_gate),
        lambda a,b:all(np.array_equal(x,y) for pair1,pair2 in zip(a,b) for x,y in zip(pair1,pair2)))
    rng=np.random.default_rng(20261029)
    angles=np.linspace(-np.pi,np.pi,720,endpoint=False)
    scans=[]
    for n in range(12):
        ranges=rng.uniform(.03,9.,720);ranges[::19]=np.nan;ranges[::23]=np.inf;ranges[::37]=-np.inf;ranges[::53]=0.
        scans.append((Pose2D(.05*n,-.02*n,.03*n),LaserScan2D(ranges,angles,8.,100.+n*.1)))
    cfg=OccupancyMapConfig(resolution_m=.05,size_x_m=24.,size_y_m=24.)
    def mapping(module,config=cfg):
        grid=module.OccupancyGridMap(config)
        states=[]
        for pose,scan in scans:
            grid.update_scan(pose,scan)
            states.append((grid.origin_xy,grid.log_odds,grid.snapshot().classification,grid.snapshot().observed))
        return states
    def maps_equal(a,b):
        return all(x[0]==y[0] and all(np.array_equal(u,v) for u,v in zip(x[1:],y[1:])) for x,y in zip(a,b))
    map_report=compare(lambda:mapping(old_occ),lambda:mapping(occupancy),maps_equal,3)
    expansion_cfg=replace(cfg,size_x_m=2.,size_y_m=2.)
    expansion_equal=maps_equal(mapping(old_occ,expansion_cfg),mapping(occupancy,expansion_cfg))
    result=dict(scope='Same-host offline source comparison. Workloads are synthetic, not Jetson latency guarantees.',
        branch_ledger=rows,entry_masks_20_frames=gate_report,occupancy_12_scans_720_beams=map_report,
        expanding_map_each_scan_exact_equal=expansion_equal,
        success=all(r['exact_equal'] for r in rows+[gate_report,map_report]) and expansion_equal)
    args.output.write_text(json.dumps(result,indent=2)+'\n','utf8');print(json.dumps(result,indent=2))
    if not result['success']:raise SystemExit(1)


if __name__=='__main__':main()
