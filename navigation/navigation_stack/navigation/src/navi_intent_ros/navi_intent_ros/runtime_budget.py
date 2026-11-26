"""One timing budget translated to explicit ROS parameters for both nodes."""
import json
import math
from pathlib import Path

DEFAULTS = dict(schema='navi-runtime-budget-v1', input_max_age_s=.50,
    input_reception_timeout_s=.50, pose_max_age_s=.50, plan_max_age_s=.80, route_max_age_s=15.,
    recovery_frames=3, future_tolerance_s=.05, tf_lookup_timeout_s=.05,
    status_heartbeat_s=.10, map_publish_period_s=.50, path_publish_period_s=.50)


def read_budget(path):
    value = json.loads(Path(path).read_text(encoding='utf8'))
    if not isinstance(value, dict) or set(value) != set(DEFAULTS) or value['schema'] != DEFAULTS['schema']:
        raise ValueError('Runtime budget schema/keys do not match navi-runtime-budget-v1')
    if type(value['recovery_frames']) is not int or not 1 <= value['recovery_frames'] <= 100:
        raise ValueError('recovery_frames must be an integer in [1, 100]')
    for key in set(DEFAULTS)-{'schema', 'recovery_frames'}:
        x = value[key]
        maximum = 120. if key == 'route_max_age_s' else 10.
        if type(x) not in (int, float) or not math.isfinite(x) or not 0 < x <= maximum:
            raise ValueError('Invalid finite positive budget: ' + key)
    if value['plan_max_age_s'] < value['input_max_age_s']:
        raise ValueError('Plan source-age budget must cover accepted input age')
    if value['route_max_age_s'] < value['plan_max_age_s']:
        raise ValueError('Cached global route budget must cover local plan budget')
    if value['status_heartbeat_s'] >= min(value['input_reception_timeout_s'], value['plan_max_age_s']):
        raise ValueError('Heartbeat period must be shorter than reception/plan deadlines')
    return value


def node_overrides(value):
    common = dict(lio_quality_required=True,
        lio_quality_reception_timeout_s=value['input_reception_timeout_s'],
        lio_quality_max_age_s=value['input_max_age_s'],
        lio_quality_future_tolerance_s=value['future_tolerance_s'],
        lio_quality_recovery_frames=value['recovery_frames'])
    planner = dict(common, worker_max_input_age_s=value['input_max_age_s'],
        worker_max_result_age_s=value['plan_max_age_s'],
        tf_timeout_s=value['tf_lookup_timeout_s'], status_heartbeat_s=value['status_heartbeat_s'],
        map_publish_period_s=value['map_publish_period_s'], path_publish_period_s=value['path_publish_period_s'])
    intent = dict(common, max_plan_age_s=value['plan_max_age_s'], max_pose_age_s=value['pose_max_age_s'],
        max_route_age_s=value['route_max_age_s'],
        scan_guard_reception_timeout_s=value['input_reception_timeout_s'],
        scan_guard_max_age_s=value['input_max_age_s'],
        scan_guard_future_tolerance_s=value['future_tolerance_s'],
        scan_guard_recovery_frames=value['recovery_frames'], future_tolerance_s=value['future_tolerance_s'])
    return planner, intent
