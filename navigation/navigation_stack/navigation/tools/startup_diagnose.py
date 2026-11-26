#!/usr/bin/env python3
"""Read-only entrance diagnosis: scan coverage, TF, map, parameters and status.

No point-cloud subscription, SDK import, parameter writes or motion publishers.
ROS imports are inside main so the geometry/statistics can be tested offline.
"""
from collections import Counter
import argparse
import json
import math
from pathlib import Path
import time


def stamp_seconds(stamp):
    return int(stamp.sec) + int(stamp.nanosec) * 1.e-9


def yaw_of(q):
    return math.atan2(2. * (q.w*q.z + q.x*q.y),
                      1. - 2. * (q.y*q.y + q.z*q.z))


def scan_summary(message, now_s):
    sectors = {'front': [], 'left': [], 'right': [], 'rear': []}
    total = Counter()
    valid_limits = (math.isfinite(message.range_min)
                    and math.isfinite(message.range_max)
                    and 0. <= message.range_min < message.range_max)
    for index, raw in enumerate(message.ranges):
        value = float(raw)
        angle = message.angle_min + index*message.angle_increment
        angle = math.atan2(math.sin(angle), math.cos(angle))
        name = ('front' if abs(angle) <= math.pi/4. else
                'rear' if abs(angle) >= 3.*math.pi/4. else
                'left' if angle > 0 else 'right')
        if math.isfinite(value) and valid_limits and message.range_min <= value <= message.range_max and value > 0:
            kind = 'finite_observed'
        elif math.isinf(value) and value > 0:
            kind = 'positive_inf_empty_bin'
        else:
            kind = 'invalid_or_below_minimum'
        total[kind] += 1
        sectors[name].append((kind, value))
    summaries = {}
    for name, samples in sectors.items():
        measured = sorted(value for kind, value in samples if kind == 'finite_observed')
        summaries[name] = dict(bins=len(samples), finite_observed=len(measured),
            finite_fraction=(len(measured)/len(samples) if samples else None),
            minimum_m=(measured[0] if measured else None),
            median_m=(measured[len(measured)//2] if measured else None))
    return dict(frame=message.header.frame_id, header_stamp_s=stamp_seconds(message.header.stamp),
        header_age_s=now_s-stamp_seconds(message.header.stamp), bins=len(message.ranges),
        range_min_m=message.range_min, range_max_m=message.range_max,
        counts=dict(total), sectors=summaries,
        interpretation='With unobserved_bins_are_unknown=true, +inf empty bins contribute no free ray.')


def map_summary(message, pose_xy_yaw, radius_m=.5):
    width, height = int(message.info.width), int(message.info.height)
    resolution = float(message.info.resolution)
    if width <= 0 or height <= 0 or resolution <= 0 or len(message.data) != width*height:
        raise ValueError('invalid OccupancyGrid dimensions')
    ox, oy = message.info.origin.position.x, message.info.origin.position.y
    origin_yaw = yaw_of(message.info.origin.orientation)
    co, so = math.cos(origin_yaw), math.sin(origin_yaw)
    px, py, yaw = map(float, pose_xy_yaw)
    dx, dy = px-ox, py-oy
    local_x, local_y = co*dx+so*dy, -so*dx+co*dy
    center_col, center_row = math.floor(local_x/resolution), math.floor(local_y/resolution)
    center_value = (int(message.data[center_row*width+center_col])
                    if 0 <= center_col < width and 0 <= center_row < height else None)
    span = int(math.ceil(radius_m/resolution))+1
    counts = Counter(unknown=0, free_0_to_35=0, uncertain_36_to_64=0, occupied_65_to_100=0)
    examples = []
    cy, sy = math.cos(yaw), math.sin(yaw)
    for row in range(max(0, center_row-span), min(height, center_row+span+1)):
        for col in range(max(0, center_col-span), min(width, center_col+span+1)):
            lx, ly = (col+.5)*resolution, (row+.5)*resolution
            wx, wy = ox+co*lx-so*ly, oy+so*lx+co*ly
            dx, dy = wx-px, wy-py
            distance = math.hypot(dx, dy)
            if distance > radius_m:
                continue
            value = int(message.data[row*width+col])
            kind = ('unknown' if value < 0 else 'free_0_to_35' if value <= 35 else
                    'uncertain_36_to_64' if value < 65 else 'occupied_65_to_100')
            counts[kind] += 1
            if kind != 'free_0_to_35':
                examples.append(dict(kind=kind, value=value, distance_m=distance,
                                     body_xy_m=[cy*dx+sy*dy, -sy*dx+cy*dy]))
    examples.sort(key=lambda item: item['distance_m'])
    return dict(frame=message.header.frame_id, header_stamp_s=stamp_seconds(message.header.stamp),
        resolution_m=resolution, width=width, height=height, center_cell_value=center_value,
        pose_xy_yaw=list(pose_xy_yaw), sample_radius_m=radius_m,
        nearby_counts=dict(counts), closest_nonfree_cells=examples[:12],
        interpretation='Published rounded raw-map values only; course geometry and footprint inflation are not reproduced.')


def parameter_value(value):
    names = {1: 'bool_value', 2: 'integer_value', 3: 'double_value', 4: 'string_value',
             5: 'byte_array_value', 6: 'bool_array_value', 7: 'integer_array_value',
             8: 'double_array_value', 9: 'string_array_value'}
    attribute = names.get(int(value.type))
    if attribute is None:
        return None
    result = getattr(value, attribute)
    return list(result) if int(value.type) >= 5 else result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=10.)
    parser.add_argument('--output', type=Path, default=Path.home()/'navi_startup_diagnosis.json')
    args = parser.parse_args()
    if not math.isfinite(args.duration) or not 2. <= args.duration <= 120.:
        parser.error('--duration must be between 2 and 120 seconds')
    import rclpy
    from rclpy.node import Node
    from rclpy.time import Time
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import LaserScan
    from nav_msgs.msg import OccupancyGrid
    from std_msgs.msg import String
    from rcl_interfaces.srv import GetParameters
    from tf2_ros import Buffer, TransformListener

    rclpy.init()
    node = Node('navi_startup_readonly_diagnosis')
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    tf_buffer = Buffer()
    tf_listener = TransformListener(tf_buffer, node)
    latest, counts, last_receive, maximum_gap = {}, Counter(), {}, {}
    reasons = Counter()
    failures = []
    parameters = {}
    queries = []
    topics = {'scan': '/navi/scan', 'map': '/navi/planner/map',
              'planner': '/navi/planner/status', 'intent': '/navi/intent'}

    def callback(label):
        def receive(message):
            now = time.monotonic()
            if label in last_receive:
                maximum_gap[label] = max(maximum_gap.get(label, 0.), now-last_receive[label])
            last_receive[label] = now
            counts[label] += 1
            if label in ('planner', 'intent'):
                try:
                    latest[label] = json.loads(message.data)
                    if label == 'planner':
                        reasons[str(latest[label].get('reason'))] += 1
                except (ValueError, AttributeError) as exc:
                    if len(failures) < 20:
                        failures.append(label+': '+str(exc))
            else:
                latest[label] = message
        return receive

    subscriptions = [node.create_subscription(kind, topics[label], callback(label), qos)
                     for label, kind in [('scan', LaserScan), ('map', OccupancyGrid),
                                         ('planner', String), ('intent', String)]]
    critical = {
        '/navi_intent_scan': ['target_frame', 'min_height', 'max_height', 'range_min',
                             'range_max', 'angle_increment', 'transform_tolerance'],
        '/navi_intent_planner': ['global_frame', 'base_frame', 'continuous_task_mode',
            'unobserved_bins_are_unknown', 'min_scan_range_m', 'max_scan_range_m',
            'robot_radius_m', 'safety_margin_m', 'course_mirror_lateral', 'course_width_m',
            'course_fallback_motion', 'continuous_startup_min_scans',
            'continuous_startup_min_valid_beams', 'continuous_startup_forward_min_m',
            'continuous_startup_entry_standoff_m', 'continuous_route_coverage_radius_m',
            'continuous_completion_confirm_s'],
        '/navi_intent_output': ['global_frame', 'base_frame', 'max_speed_mps',
            'max_yaw_rate_rps', 'max_plan_age_s', 'max_pose_age_s']}
    for remote, names in critical.items():
        client = node.create_client(GetParameters, remote+'/get_parameters')
        queries.append(dict(node=remote, names=names, client=client, future=None, complete=False))
    print('READ ONLY: collecting /navi scan, raw map, TF and status; no commands or point clouds.')
    began = time.monotonic()
    try:
        while rclpy.ok() and time.monotonic()-began < args.duration:
            rclpy.spin_once(node, timeout_sec=.05)
            for query in queries:
                if query['complete']:
                    continue
                if query['future'] is None:
                    if query['client'].service_is_ready():
                        query['future'] = query['client'].call_async(
                            GetParameters.Request(names=query['names']))
                elif query['future'].done():
                    query['complete'] = True
                    try:
                        response = query['future'].result()
                        parameters[query['node']] = dict(zip(query['names'],
                            (parameter_value(value) for value in response.values)))
                    except Exception as exc:
                        parameters[query['node']] = {'error': str(exc)}
        finished = time.monotonic()
        now_s = node.get_clock().now().nanoseconds*1.e-9
        report = dict(probe_version='entrance-readonly-v1', duration_s=finished-began,
            parameters=parameters, planner=latest.get('planner'), intent=latest.get('intent'),
            reason_counts=dict(reasons), streams={}, errors=failures,
            limitations=['No motion, SDK imports, parameter changes or point-cloud subscription.',
                'Observer samples are not an atomic planner snapshot; TF is requested at the latest observed scan stamp.',
                'Empty projected bins do not prove open space. Raw map probabilities are rounded to integer values.',
                'No hardware readiness verdict; offline helpers tested, ROS runtime requires validation on Jetson.'])
        for label, topic in topics.items():
            report['streams'][label] = dict(topic=topic, received=counts[label],
                publishers=node.count_publishers(topic), maximum_callback_gap_s=maximum_gap.get(label),
                last_receipt_age_s=(finished-last_receive[label] if label in last_receive else None))
        for query in queries:
            if query['node'] not in parameters:
                parameters[query['node']] = {'error': 'GetParameters did not respond during observation'}
        if 'scan' in latest:
            report['scan'] = scan_summary(latest['scan'], now_s)
            source = latest['scan'].header.frame_id.lstrip('/')
            target = (latest['map'].header.frame_id.lstrip('/') if 'map' in latest else
                      parameters.get('/navi_intent_planner', {}).get('global_frame', 'odom'))
            try:
                transform = tf_buffer.lookup_transform(target, source,
                    Time.from_msg(latest['scan'].header.stamp))
                translation, rotation = transform.transform.translation, transform.transform.rotation
                pose = (translation.x, translation.y, yaw_of(rotation))
                report['tf_at_scan'] = dict(available=True, target=target, source=source,
                    stamp_s=stamp_seconds(transform.header.stamp), pose_xy_yaw=list(pose))
                if 'map' in latest:
                    report['map_near_robot'] = map_summary(latest['map'], pose)
            except Exception as exc:
                report['tf_at_scan'] = dict(available=False, target=target, source=source, error=str(exc))
        args.output.expanduser().parent.mkdir(parents=True, exist_ok=True)
        args.output.expanduser().write_text(json.dumps(report, ensure_ascii=False,
            indent=2, allow_nan=False)+'\n', encoding='utf-8')
        print('Planner:', (report.get('planner') or {}).get('reason', 'not received'))
        if 'scan' in report:
            print('Front scan:', json.dumps(report['scan']['sectors']['front']))
        print('Report:', args.output.expanduser())
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
