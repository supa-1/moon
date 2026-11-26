"""Independent stage diagnostics; never added to the frozen intent envelope."""
import math


def safe_json(value):
    if isinstance(value, dict):
        return {str(key): safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def build_health(engine, quality, scan, now, monotonic_now, base_record,
                 final_record, extra_blockers=(), runtime_status=None, runtime_received_at=None):
    decision = engine.decision or {}
    blockers = []
    def add(stage, reason):
        if reason:
            blockers.append(dict(stage=stage, reason=reason))
    if not base_record['valid']:
        add('intent', base_record['reason'])
    add('localization', quality['reason'])
    add('scan', scan['reason'])
    for stage, reason in extra_blockers:
        add(stage, reason)
    def age(stamp, clock=now):
        try:
            return clock-stamp if type(stamp) in (int, float) and math.isfinite(stamp) else None
        except OverflowError:
            return None
    processing = decision.get('planner_processing')
    if not isinstance(processing, dict):
        processing = None
    def matches_decision(value):
        return (isinstance(value, dict) and type(decision.get('decision_id')) is int
                and isinstance(decision.get('navigation_session_id'), str)
                and age(decision.get('scan_stamp_s')) is not None
                and all(value.get(key) == decision.get(key) for key in
                        ('decision_id', 'navigation_session_id', 'scan_stamp_s')))
    completed = (runtime_status.get('last_completed_scan')
                 if isinstance(runtime_status, dict) else None)
    stage_stamps = {key: decision.get(key) for key in (
        'scan_stamp_s', 'global_plan_stamp_s', 'revalidation_stamp_s',
        'revalidation_pose_stamp_s', 'map_fused_stamp_s', 'decision_stamp_s',
        'status_stamp_s', 'worker_started_stamp_s', 'worker_completed_stamp_s')}
    return safe_json(dict(
        schema='navi-health-v1', stamp_s=now, sequence=final_record['sequence'],
        valid=final_record['valid'], reason=final_record['reason'], blockers=blockers,
        localization=quality, scan=scan,
        navigation_session_id=decision.get('navigation_session_id'),
        localization_session_id=decision.get('localization_session_id'),
        session_acknowledged=decision.get('session_acknowledged') is True,
        decision_id=decision.get('decision_id'),
        ignored_planner_replays=engine.ignored_planner_replays,
        planner_message_receipt_age_s=age(engine.last_message_received_at, monotonic_now),
        planner_decision_receipt_age_s=age(engine.received_at, monotonic_now),
        planner_good_receipt_age_s=age(engine.last_good_received_at, monotonic_now),
        planner_good_source_age_s=age(engine.last_good_source_stamp_s),
        pose_age_s=base_record['pose_age_s'],
        stage_stamps_s=stage_stamps,
        stage_ages_s={key.removesuffix('_stamp_s') + '_age_s': age(stamp)
                      for key, stamp in stage_stamps.items()},
        planner_state=decision.get('state'), planner_reason=decision.get('reason'),
        # This snapshot came with the exact accepted planner decision. It must
        # not be replaced by an independently arriving runtime heartbeat.
        planner_processing=processing,
        planner_processing_matches_decision=matches_decision(processing),
        planner_processing_source_age_s=age(processing.get('scan_stamp_s')) if processing else None,
        planner_runtime=runtime_status,
        planner_runtime_completed_matches_decision=matches_decision(completed),
        planner_runtime_matches_session=(isinstance(runtime_status, dict)
            and runtime_status.get('navigation_session_id') == decision.get('navigation_session_id')
            and runtime_status.get('localization_session_id') == decision.get('localization_session_id')),
        planner_runtime_receipt_age_s=age(runtime_received_at, monotonic_now),
        planner_timing=dict(update_wall_s=decision.get('update_wall_s'),
                            update_timing_s=decision.get('update_timing_s', {}),
                            scan_age_at_callback_s=decision.get('scan_age_at_callback_s'),
                            scan_age_at_worker_start_s=decision.get('scan_age_at_worker_start_s'),
                            scan_age_at_status_s=decision.get('scan_age_at_status_s'))))
