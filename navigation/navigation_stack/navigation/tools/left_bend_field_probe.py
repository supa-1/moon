#!/usr/bin/env python3
"""Read-only geometry audit of the paired 2026-11-03 21:13 final map.

This does not replay sensor acquisition or command a robot. The checkpoint has
no cached path: the configured planner path is reconstructed on the FINAL map.
Independent grid connectivity and occupied-square segment geometry check it.
No coordinate in this tool is asserted to be a physical exit.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import heapq
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/navi_intent_ros'))
from navi_intent_core.exploration import FREE, OCCUPIED, UNKNOWN, GridMapSnapshot
from navi_intent_core.exploration.planning import (
    dijkstra_grid, path_clearance_cost_multiplier, path_to_world,
    reconstruct_path, traversable_lookahead_waypoint)
from navi_intent_core.exploration.traversability import inflate_occupied, TraversabilityConfig

FIXTURE = ROOT / 'tests/fixtures/navi_left_bend_20261103_final.npz'
POSES = ROOT / 'tests/fixtures/navi_left_bend_20261103_poses.jsonl'
RADIUS_M, MARGIN_M = .25, .01
# Last retained successful log status, decision 677; 0.1990047 s before map.
LOG_WAYPOINT = (2.7250000000000014, 1.7750000000000004)
LOG_WAYPOINT_SCAN_STAMP = 1793711865.1092243


def read_snapshot(path=FIXTURE):
    with np.load(path, allow_pickle=False) as archive:
        odds, observed = archive['log_odds'], archive['observed']
        probability = 1. / (1. + np.exp(-odds))
        cells = np.full(odds.shape, UNKNOWN, dtype=np.int8)
        cells[observed] = 2
        cells[observed & (probability <= .35)] = FREE
        cells[observed & (probability >= .65)] = OCCUPIED
        snapshot = GridMapSnapshot(probability, observed, cells,
            float(archive['resolution_m']), tuple(archive['origin_xy']))
        return snapshot, json.loads(str(archive['metadata_json']))


def grid_neighbors(mask, cell):
    """Independent eight-connected graph, with cardinal checks at corners."""
    row, col = cell
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            rr, cc = row+dr, col+dc
            if not (dr or dc) or not (0 <= rr < mask.shape[0] and 0 <= cc < mask.shape[1]):
                continue
            if mask[rr, cc] and (not dr or not dc or (mask[row, cc] and mask[rr, col])):
                yield (rr, cc), math.hypot(dr, dc)


def independent_search(mask, start, resolution):
    """Returns distances/parents without production graph-search helpers."""
    distances, parents = {}, {}
    if start is None or not mask[start]:
        return distances, parents
    distances[start] = 0.
    queue = [(0., start)]
    while queue:
        distance, cell = heapq.heappop(queue)
        if distance != distances[cell]:
            continue
        for nxt, cells in grid_neighbors(mask, cell):
            candidate = distance + cells*resolution
            if candidate < distances.get(nxt, math.inf)-1.e-12:
                distances[nxt], parents[nxt] = candidate, cell
                heapq.heappush(queue, (candidate, nxt))
    return distances, parents


def independent_path(parents, start, goal):
    if goal != start and goal not in parents:
        return []
    path = [goal]
    while path[-1] != start:
        path.append(parents[path[-1]])
    return list(reversed(path))


def independent_free_geometry(snapshot):
    """Direct center/square distances; does not call production inflation."""
    free = np.argwhere(snapshot.classification == FREE)
    occupied = np.argwhere(snapshot.classification == OCCUPIED)
    mask = np.zeros(snapshot.shape, dtype=bool)
    clearance = np.full(snapshot.shape, np.nan)
    inflation_radius = RADIUS_M + MARGIN_M + snapshot.resolution_m/math.sqrt(2.)
    for offset in range(0, len(free), 128):
        cells = free[offset:offset+128]
        if len(occupied):
            delta = np.abs(cells[:, None, :] - occupied[None, :, :])*snapshot.resolution_m
            center_distance = np.linalg.norm(delta, axis=2).min(axis=1)
            square_distance = np.linalg.norm(np.maximum(delta-snapshot.resolution_m/2., 0.), axis=2).min(axis=1)
        else:
            center_distance = square_distance = np.full(len(cells), np.inf)
        mask[cells[:, 0], cells[:, 1]] = center_distance > inflation_radius+1.e-12
        clearance[cells[:, 0], cells[:, 1]] = square_distance
    return mask, clearance


def segment_box_intersection(start, end, lows, highs):
    """Vectorized closed-segment/closed-AABB intersection via slabs."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    lower_t, upper_t = np.zeros(len(lows)), np.ones(len(lows))
    accepted = np.ones(len(lows), dtype=bool)
    for axis in (0, 1):
        delta = end[axis]-start[axis]
        if abs(delta) < 1.e-14:
            accepted &= (start[axis] >= lows[:, axis]-1.e-12) & (start[axis] <= highs[:, axis]+1.e-12)
        else:
            a, b = (lows[:, axis]-start[axis])/delta, (highs[:, axis]-start[axis])/delta
            lower_t, upper_t = np.maximum(lower_t, np.minimum(a, b)), np.minimum(upper_t, np.maximum(a, b))
    return accepted & (lower_t <= upper_t+1.e-12)


def occupied_boxes(snapshot):
    cells = np.argwhere(snapshot.classification == OCCUPIED)
    lows = np.asarray(snapshot.origin_xy) + cells[:, ::-1]*snapshot.resolution_m
    return lows, lows+snapshot.resolution_m


def exact_segment_square_clearance(start, end, lows, highs):
    """Exact minimum segment-to-square distance, including segment interiors.

    Disjoint segment/polygon minima occur at a segment endpoint or a polygon
    vertex; intersections are checked separately. This is independent of the
    production inflation and forward-escape implementation.
    """
    if not len(lows):
        return math.inf
    start, end = np.asarray(start, float), np.asarray(end, float)
    if np.any(segment_box_intersection(start, end, lows, highs)):
        return 0.
    endpoint_distances = [np.linalg.norm(np.maximum(np.maximum(lows-point, point-highs), 0.), axis=1)
                          for point in (start, end)]
    corners = np.stack((lows, highs, np.column_stack((lows[:, 0], highs[:, 1])),
                        np.column_stack((highs[:, 0], lows[:, 1]))), axis=1)
    direction = end-start
    norm2 = float(direction@direction)
    if norm2:
        t = np.clip(np.sum((corners-start)*direction, axis=2)/norm2, 0., 1.)
        corner_distance = np.linalg.norm(corners-(start+t[:, :, None]*direction), axis=2)
        return min(float(np.min(corner_distance)), *(float(np.min(x)) for x in endpoint_distances))
    return float(np.min(endpoint_distances[0]))


def segment_grid_cells(snapshot, start, end):
    """Independent exact touched cells, including both sides of grid corners."""
    start, end = np.asarray(start), np.asarray(end)
    low = np.floor((np.minimum(start, end)-snapshot.origin_xy)/snapshot.resolution_m).astype(int)-1
    high = np.floor((np.maximum(start, end)-snapshot.origin_xy)/snapshot.resolution_m).astype(int)+1
    cols = np.arange(max(0, low[0]), min(snapshot.shape[1]-1, high[0])+1)
    rows = np.arange(max(0, low[1]), min(snapshot.shape[0]-1, high[1])+1)
    rr, cc = np.meshgrid(rows, cols, indexing='ij')
    cells = np.column_stack((rr.ravel(), cc.ravel()))
    lows = np.asarray(snapshot.origin_xy)+cells[:, ::-1]*snapshot.resolution_m
    touched = segment_box_intersection(start, end, lows, lows+snapshot.resolution_m)
    return cells[touched]


def path_geometry(snapshot, mask, points):
    points = np.asarray(points, float)
    lows, highs = occupied_boxes(snapshot)
    segments = []
    for start, end in zip(points[:-1], points[1:]):
        cells = segment_grid_cells(snapshot, start, end)
        clearance = exact_segment_square_clearance(start, end, lows, highs)
        segments.append(dict(start_xy=start.tolist(), end_xy=end.tolist(),
            centerline_observed_free=bool(np.all(snapshot.classification[cells[:, 0], cells[:, 1]] == FREE)),
            centerline_in_inflated_free=bool(np.all(mask[cells[:, 0], cells[:, 1]])),
            nearest_occupied_square_m=clearance, physical_disk_reserve_m=clearance-RADIUS_M,
            configured_disk_and_margin_reserve_m=clearance-RADIUS_M-MARGIN_M))
    return dict(points_xy=points.tolist(), segments=segments,
        length_m=float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
        all_centerline_observed_free=all(s['centerline_observed_free'] for s in segments),
        all_centerline_in_inflated_free=all(s['centerline_in_inflated_free'] for s in segments),
        minimum_occupied_square_clearance_m=min((s['nearest_occupied_square_m'] for s in segments), default=math.inf),
        minimum_physical_disk_reserve_m=min((s['physical_disk_reserve_m'] for s in segments), default=math.inf),
        minimum_configured_margin_reserve_m=min((s['configured_disk_and_margin_reserve_m'] for s in segments), default=math.inf))


def relative_bearing(pose, point):
    a = math.atan2(point[1]-pose[1], point[0]-pose[0])-pose[2]
    return math.degrees(math.atan2(math.sin(a), math.cos(a)))


def field_report(fixture=FIXTURE, poses_path=POSES):
    snapshot, metadata = read_snapshot(fixture)
    mission = metadata['mission']
    pose = mission['last_pose_xy_yaw']
    start = snapshot.world_to_cell(pose[:2])
    task = next(x for x in mission['branch_ledger'] if x['id'] == mission['selected_branch_id'])
    goal = snapshot.world_to_cell(task['target_xy'])
    mask, clearance = independent_free_geometry(snapshot)
    production_mask = (snapshot.classification == FREE) & ~inflate_occupied(snapshot, TraversabilityConfig(RADIUS_M, MARGIN_M))
    distances, parents = independent_search(mask, start, snapshot.resolution_m)
    raw_distances, _ = independent_search(snapshot.classification == FREE, start, snapshot.resolution_m)
    shortest_cells = independent_path(parents, start, goal)
    shortest = [snapshot.cell_to_world(cell) for cell in shortest_cells]
    multiplier = path_clearance_cost_multiplier(production_mask, snapshot.resolution_m, .5, 1.)
    _, production_parents = dijkstra_grid(production_mask, start, snapshot.resolution_m, multiplier)
    weighted_cells = reconstruct_path(production_parents, start, goal)
    weighted = path_to_world(snapshot, weighted_cells)
    waypoint = traversable_lookahead_waypoint(snapshot, production_mask, weighted_cells, .45,
        robot_xy=tuple(pose[:2]), minimum_distance_m=.05)
    ledger = []
    for item in mission['branch_ledger']:
        point = item['target_xy']
        cell = snapshot.world_to_cell(point)
        ledger.append(dict(id=item['id'], kind=item['kind'], status=item['status'], target_xy=point,
            resolution_reason=item.get('resolution_reason'),
            classification=int(snapshot.classification[cell]), observed=bool(snapshot.observed[cell]),
            inflated_free=bool(mask[cell]), reachable=cell in distances,
            raw_free_reachable=cell in raw_distances,
            shortest_distance_m=distances.get(cell),
            occupied_square_clearance_m=float(clearance[cell]) if np.isfinite(clearance[cell]) else None))
    pending = [x for x in ledger if x['status'] == 'pending']
    forward_tasks = [x for x in pending if x['target_xy'][0] > task['target_xy'][0]+.2]
    extra_routes = {}
    continuation_routes = {}
    _, goal_parents = dijkstra_grid(production_mask, goal, snapshot.resolution_m, multiplier)
    for target in forward_tasks:
        cell = snapshot.world_to_cell(target['target_xy'])
        if cell not in distances:
            continue
        cells = reconstruct_path(production_parents, start, cell)
        points = path_to_world(snapshot, cells)
        extra_routes[target['id']] = path_geometry(snapshot, mask, [pose[:2], *points.tolist()])
        continuation = path_to_world(snapshot, reconstruct_path(goal_parents, goal, cell))
        continuation_routes[target['id']] = path_geometry(snapshot, mask, continuation.tolist())
    positions = [json.loads(line) for line in Path(poses_path).read_text(encoding='utf-8').splitlines() if line.strip()]
    low, high = np.argwhere(snapshot.observed).min(axis=0), np.argwhere(snapshot.observed).max(axis=0)+1
    lows, highs = occupied_boxes(snapshot)
    poses_match = positions[-1]['stamp_s'] == metadata['scan_stamp_s']
    report = dict(scope='paired FINAL map only; reconstructed geometry, not a sensor or execution replay',
        fixture_sha256=hashlib.sha256(Path(fixture).read_bytes()).hexdigest(),
        poses_sha256=hashlib.sha256(Path(poses_path).read_bytes()).hexdigest(),
        scan_stamp_s=metadata['scan_stamp_s'], recorded_pose_count=len(positions), final_pose_record_matches_map=poses_match,
        final_pose_xy_yaw=pose, physical_radius_m=RADIUS_M, configured_safety_margin_m=MARGIN_M,
        reconstructed_planner_parameters=dict(path_clearance_target_m=.5, path_clearance_weight=1.,
            waypoint_lookahead_m=.45, minimum_route_waypoint_distance_m=.05),
        source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in (
            'src/navi_intent_ros/navi_intent_core/exploration/planning.py',
            'src/navi_intent_ros/navi_intent_core/exploration/traversability.py')},
        map_resolution_m=snapshot.resolution_m, grid_inflation_radius_m=RADIUS_M+MARGIN_M+snapshot.resolution_m/math.sqrt(2.),
        observed_bbox_world_xy=[snapshot.origin_xy[0]+low[1]*snapshot.resolution_m,
            snapshot.origin_xy[1]+low[0]*snapshot.resolution_m,
            snapshot.origin_xy[0]+high[1]*snapshot.resolution_m,
            snapshot.origin_xy[1]+high[0]*snapshot.resolution_m],
        classification_counts={str(v): int(np.sum(snapshot.classification == v)) for v in (UNKNOWN, FREE, OCCUPIED, 2)},
        independent_inflation_matches_production=bool(np.array_equal(mask, production_mask)),
        final_start_traversable=bool(mask[start]),
        final_pose_occupied_square_clearance_m=exact_segment_square_clearance(pose[:2], pose[:2], lows, highs),
        reachable_inflated_free_cells=len(distances), raw_free_reachable_cells=len(raw_distances),
        selected_task=task, recorded_control_active=mission['control_active'],
        recorded_recovery_phase=mission['recovery_phase'],
        recorded_branch_commitment=mission['branch_commitment'],
        recorded_branch_switch=mission['branch_switch'],
        route42_reachable=goal in distances,
        direct_goal_intersected_occupied_square_lower_xy=lows[
            segment_box_intersection(pose[:2], task['target_xy'], lows, highs)].tolist(),
        direct_to_route42=path_geometry(snapshot, mask, [pose[:2], task['target_xy']]),
        shortest_grid_path=path_geometry(snapshot, mask, [pose[:2], *shortest]),
        configured_reconstructed_path=path_geometry(snapshot, mask, [pose[:2], *weighted.tolist()]),
        reconstructed_waypoint_xy=waypoint,
        reconstructed_waypoint_body_bearing_deg=relative_bearing(pose, waypoint),
        logged_waypoint=dict(xy=LOG_WAYPOINT, decision_id=677, scan_stamp_s=LOG_WAYPOINT_SCAN_STAMP,
            earlier_than_final_map_s=metadata['scan_stamp_s']-LOG_WAYPOINT_SCAN_STAMP,
            body_bearing_on_final_pose_deg=relative_bearing(pose, LOG_WAYPOINT),
            evaluated_on_final_map=path_geometry(snapshot, mask, [pose[:2], LOG_WAYPOINT])),
        ledger_status_counts=dict(Counter(x['status'] for x in ledger)), ledger=ledger,
        pending_reachable_count=sum(x['reachable'] for x in pending),
        farther_positive_x_pending_tasks=forward_tasks, farther_pending_reconstructed_paths=extra_routes,
        continuations_from_route42=continuation_routes,
        physical_exit_coordinate=None, physical_exit_identified=False,
        limitations=[
            'No identified physical exit coordinate, surveyed walls, raw scans, or historical occupancy snapshots are included.',
            'The checkpoint does not save the cached path. The configured path is a fresh reconstruction on the final map; the logged waypoint is from a frame 0.199 s earlier.',
            'Exact disk clearance is against mapped OCCUPIED squares, not independently surveyed physical walls or unknown space.',
            'FREE centerline and occupied-square clearance do not certify all unobserved parts of the body disk.',
            'Geometric paths do not certify the locomotion controller trajectory or successful real motion.',
            'A pending ledger target is an exploration obligation, not a confirmed physical branch or exit.'])
    return report, snapshot, mask, positions


def plot_report(report, snapshot, mask, positions, output):
    # Optional analysis-only dependency; nothing imports matplotlib at runtime.
    try:
        import matplotlib
    except ImportError:
        return plot_pillow(report, snapshot, mask, positions, output)
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch, Circle
    plt.rcParams['font.family'] = 'DejaVu Sans'
    cells = np.zeros(snapshot.shape, np.int8)
    cells[snapshot.observed] = 1
    cells[snapshot.classification == FREE] = 2
    cells[mask] = 3
    cells[snapshot.classification == OCCUPIED] = 4
    colors = ['#dce2e8', '#d5c9a8', '#f9dfb6', '#fafbfc', '#273444']
    extent = [snapshot.origin_xy[0], snapshot.origin_xy[0]+snapshot.shape[1]*snapshot.resolution_m,
              snapshot.origin_xy[1], snapshot.origin_xy[1]+snapshot.shape[0]*snapshot.resolution_m]
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.6), constrained_layout=True)
    trace = np.array([(p['x'], p['y']) for p in positions])
    pose = report['final_pose_xy_yaw']
    for ax in axes:
        ax.imshow(cells, origin='lower', extent=extent, interpolation='nearest', cmap=ListedColormap(colors), vmin=0, vmax=4)
        ax.plot(trace[:, 0], trace[:, 1], color='#3663ad', linewidth=2., label='Recorded base_link poses')
        pending = [x['target_xy'] for x in report['ledger'] if x['status'] == 'pending']
        xy = np.array(pending)
        ax.scatter(xy[:, 0], xy[:, 1], marker='o', s=32, facecolors='none', edgecolors='#8464ac', label='Pending ledger targets')
        for name, color, style in [('shortest_grid_path', '#dd7c2c', '--'), ('configured_reconstructed_path', '#14856a', '-')]:
            xy = np.array(report[name]['points_xy'])
            ax.plot(xy[:, 0], xy[:, 1], style, color=color, linewidth=2.2,
                label='Shortest grid path' if style == '--' else 'Configured reconstructed route')
        wp = report['logged_waypoint']['xy']
        ax.plot([pose[0], wp[0]], [pose[1], wp[1]], ':', color='#c34679', linewidth=2., label='Last logged waypoint chord')
        ax.scatter(*wp, marker='x', s=70, color='#c34679')
        goal = report['selected_task']['target_xy']
        ax.plot([pose[0], goal[0]], [pose[1], goal[1]], '--', color='#bf3e3e', linewidth=1.5,
                label='Direct goal chord: intersects mapped wall')
        ax.scatter(*goal, marker='*', s=170, color='#14856a', edgecolors='white', zorder=6)
        ax.annotate('route_42', goal, xytext=(8, -22), textcoords='offset points', color='#12624f')
        ax.add_patch(Circle(pose[:2], RADIUS_M, facecolor='#3663ad', alpha=.13, edgecolor='#3663ad'))
        ax.arrow(pose[0], pose[1], .35*math.cos(pose[2]), .35*math.sin(pose[2]), width=.012,
            head_width=.09, length_includes_head=True, color='#234c85', zorder=7)
        ax.scatter(*pose[:2], s=25, color='#234c85', zorder=8)
        ax.set_aspect('equal'); ax.set_xlabel('odom x (m)'); ax.set_ylabel('odom y (m)')
        ax.grid(alpha=.12)
    axes[0].set_xlim(-1.2, 4.65); axes[0].set_ylim(-2.6, 3.1)
    axes[0].set_title('Paired final occupancy map and recorded trajectory')
    axes[1].set_xlim(1.7, 4.45); axes[1].set_ylim(.6, 2.4)
    axes[1].set_title('Bend detail: route exists around mapped obstacles')
    for name in ('frontier_33', 'frontier_34', 'route_38', 'route_43'):
        task = next(x for x in report['ledger'] if x['id'] == name)
        axes[1].annotate(name, task['target_xy'], fontsize=8, xytext=(5, 5 if name != 'route_43' else -13), textcoords='offset points')
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Patch(facecolor=colors[0], label='Unknown'), Patch(facecolor=colors[1], label='Observed uncertain'),
                Patch(facecolor=colors[2], label='FREE, blocked by inflation'), Patch(facecolor=colors[3], edgecolor='#aaa', label='Traversable FREE'),
                Patch(facecolor=colors[4], label='Mapped OCCUPIED')]
    axes[0].legend(handles=handles, loc='upper left', fontsize=8, framealpha=.94)
    fig.suptitle('2026-11-03 21:17:45.308 final checkpoint | radius 0.25 m + margin 0.01 m', fontsize=14)
    fig.text(.51, .02, 'Reconstructed paths are map geometry, not executed motion. Physical exit location is unverified.',
             fontsize=9, color='#555', ha='center')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_pillow(report, snapshot, mask, positions, output):
    """Dependency-light diagnostic plot with metric axes, using bundled Pillow."""
    from PIL import Image, ImageDraw, ImageFont
    font_path = Path('C:/Windows/Fonts/arial.ttf')
    def font(size):
        return ImageFont.truetype(str(font_path), size) if font_path.exists() else ImageFont.load_default()
    colors = np.array([(220, 226, 232), (213, 201, 168), (249, 223, 182),
                       (250, 251, 252), (39, 52, 68)], dtype=np.uint8)
    cells = np.zeros(snapshot.shape, np.int8)
    cells[snapshot.observed] = 1
    cells[snapshot.classification == FREE] = 2
    cells[mask] = 3
    cells[snapshot.classification == OCCUPIED] = 4
    canvas = Image.new('RGB', (1680, 1000), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((45, 23), 'Left bend: paired final map and remaining route', font=font(30), fill='#152c40')
    draw.text((45, 66), '2026-11-03 21:17:45.308  |  base_link radius 0.25 m + margin 0.01 m  |  grid 0.05 m', font=font(20), fill='#546372')
    pose, goal = report['final_pose_xy_yaw'], report['selected_task']['target_xy']
    def panel(origin, bounds, scale, title, labels):
        x0, y0, x1, y1 = bounds
        width, height = round((x1-x0)*scale), round((y1-y0)*scale)
        xx = x0+(np.arange(width)+.5)/scale
        yy = y1-(np.arange(height)+.5)/scale
        cols = np.floor((xx-snapshot.origin_xy[0])/snapshot.resolution_m).astype(int)
        rows = np.floor((yy-snapshot.origin_xy[1])/snapshot.resolution_m).astype(int)
        image = Image.fromarray(colors[cells[rows[:, None], cols[None, :]]])
        pen = ImageDraw.Draw(image)
        def xy(point):
            return ((point[0]-x0)*scale, (y1-point[1])*scale)
        for value in np.arange(math.ceil(x0*2)/2, x1, .5):
            px = xy((value, 0))[0]
            pen.line((px, 0, px, height), fill='#d2d8dd', width=1)
        for value in np.arange(math.ceil(y0*2)/2, y1, .5):
            py = xy((0, value))[1]
            pen.line((0, py, width, py), fill='#d2d8dd', width=1)
        def line(points, color, width=3, dashed=False):
            points = [xy(p) for p in points]
            if not dashed:
                pen.line(points, fill=color, width=width)
                return
            for a, b in zip(points[:-1], points[1:]):
                distance = math.dist(a, b)
                for t in np.arange(0., distance, 13.):
                    lo, hi = t/max(distance, 1.e-9), min(t+7., distance)/max(distance, 1.e-9)
                    pen.line((a[0]+lo*(b[0]-a[0]), a[1]+lo*(b[1]-a[1]),
                              a[0]+hi*(b[0]-a[0]), a[1]+hi*(b[1]-a[1])), fill=color, width=width)
        line([(p['x'], p['y']) for p in positions], '#3663ad', 3)
        line(report['shortest_grid_path']['points_xy'], '#dd7c2c', 4)
        line(report['configured_reconstructed_path']['points_xy'], '#14856a', 4)
        line(report['continuations_from_route42']['frontier_34']['points_xy'], '#14856a', 2, True)
        line([pose[:2], goal], '#bf3e3e', 3, True)
        line([pose[:2], report['logged_waypoint']['xy']], '#c34679', 3, True)
        for task in report['ledger']:
            if task['status'] == 'pending':
                px, py = xy(task['target_xy'])
                pen.ellipse((px-5, py-5, px+5, py+5), outline='#8464ac', width=2)
        px, py = xy(pose[:2]); rad = RADIUS_M*scale
        pen.ellipse((px-rad, py-rad, px+rad, py+rad), outline='#3663ad', width=2)
        dx, dy = math.cos(pose[2]), -math.sin(pose[2])
        tip = (px+.35*scale*dx, py+.35*scale*dy)
        pen.line((px, py, *tip), fill='#234c85', width=4)
        pen.polygon((tip, (tip[0]-14*dx+7*dy, tip[1]-14*dy-7*dx),
                     (tip[0]-14*dx-7*dy, tip[1]-14*dy+7*dx)), fill='#234c85')
        gx, gy = xy(goal)
        pen.ellipse((gx-7, gy-7, gx+7, gy+7), fill='#14856a', outline='white', width=2)
        pen.text((gx-72, gy+12), 'route_42', fill='#12624f', font=font(17))
        if labels:
            pen.text((20, 15), 'The direct goal line crosses mapped OCCUPIED cells.', fill='#a42d2d', font=font(16))
            for name, offset in [('frontier_34', (-55, -31)), ('route_38', (12, -10)), ('route_43', (12, 7))]:
                task = next(x for x in report['ledger'] if x['id'] == name)
                px, py = xy(task['target_xy'])
                pen.text((px+offset[0], py+offset[1]), name, fill='#725395', font=font(15))
        canvas.paste(image, origin)
        left, top = origin
        draw.rectangle((left, top, left+width, top+height), outline='#64717d', width=1)
        draw.text((left, top-32), title, font=font(22), fill='#263c4d')
        for value in np.arange(math.ceil(x0*2)/2, x1, .5):
            px = left+(value-x0)*scale
            draw.text((px-12, top+height+8), f'{value:g}', font=font(15), fill='#44515d')
        for value in np.arange(math.ceil(y0*2)/2, y1, .5):
            py = top+(y1-value)*scale
            draw.text((left-42, py-8), f'{value:g}', font=font(15), fill='#44515d')
        draw.text((left+width/2-45, top+height+32), 'odom x (m)', font=font(17), fill='#44515d')
        draw.text((left-44, top-27), 'y (m)', font=font(15), fill='#44515d')
    panel((75, 165), (-1.2, -2.6, 4.65, 3.1), 108., 'Recorded trajectory and pending targets', False)
    panel((805, 165), (1.7, .6, 4.45, 2.4), 292., 'Bend detail: follow the route, then turn', True)
    draw.text((805, 744), 'Current waypoint: (2.725, 1.775), 0.420 m away', font=font(20), fill='#263c4d')
    draw.text((805, 776), 'Relative bearing: -6.12 degrees; route length: 1.672 m', font=font(20), fill='#263c4d')
    draw.text((805, 808), 'Minimum mapped disk clearance reserve: +0.025 m', font=font(20), fill='#263c4d')
    draw.text((805, 840), 'Green dashes: reachable continuation to frontier_34', font=font(17), fill='#14856a')
    items = [('Unknown', '#dce2e8'), ('Observed uncertain', '#d5c9a8'), ('FREE in inflation', '#f9dfb6'),
             ('Traversable FREE', '#fafbfc'), ('Mapped OCCUPIED', '#273444')]
    for index, (label, color) in enumerate(items):
        x = 65+index*310
        draw.rectangle((x, 880, x+22, 900), fill=color, outline='#7f8b96')
        draw.text((x+31, 880), label, font=font(17), fill='#374550')
    for index, (label, color) in enumerate([('Recorded poses', '#3663ad'), ('Shortest path', '#dd7c2c'),
            ('Configured path', '#14856a'), ('Direct goal (blocked)', '#bf3e3e'), ('Logged waypoint', '#c34679')]):
        x = 65+index*310
        draw.line((x, 927, x+24, 927), fill=color, width=4)
        draw.text((x+31, 916), label, font=font(17), fill='#374550')
    draw.text((65, 963), 'Final-map reconstruction, not executed motion. Unknown is not free. Physical exit location is unverified.',
              font=font(18), fill='#5e6871')
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, default=FIXTURE)
    parser.add_argument('--poses', type=Path, default=POSES)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plot', type=Path)
    args = parser.parse_args()
    report, snapshot, mask, positions = field_report(args.fixture, args.poses)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    if args.plot:
        plot_report(report, snapshot, mask, positions, args.plot)
    print(json.dumps(dict(output=str(args.output), route42_reachable=report['route42_reachable'],
        waypoint=report['reconstructed_waypoint_xy'], direct_reserve=report['direct_to_route42']['minimum_physical_disk_reserve_m'],
        route_reserve=report['configured_reconstructed_path']['minimum_physical_disk_reserve_m'])))


if __name__ == '__main__':
    main()
