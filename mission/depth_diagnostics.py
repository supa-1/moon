"""Read-only diagnostics. These values never authorize robot movement."""
from datetime import datetime,timezone
import math
from pathlib import Path
from .target_classes import accepts_class


def finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def confirmation_diagnostics(machine,now,telemetry=None):
    sample=machine.latest_measurement
    settings=machine.approach
    blockers=[]
    result=dict(data_accepted=False,ready_to_approach=False,blockers=blockers,
                measurement_age_s=None,remaining_s=max(0.,settings['confirm_timeout_s']-(now-machine.since)))
    if not isinstance(sample,dict):
        blockers.append('尚未收到停车后的测距结果')
        return result
    reference=machine.reference or {}
    captured=sample.get('captured_monotonic')
    if sample.get('valid') is not True or sample.get('stable') is not True:
        blockers.append('有效深度批次尚未通过：'+str(sample.get('reason','未报告')))
    if finite(captured):
        age=now-captured;result['measurement_age_s']=round(age,3)
        if not 0<=age<=settings['max_measurement_age_s']:
            blockers.append('测距结果年龄%.3fs超出允许%.3fs'%(age,settings['max_measurement_age_s']))
        if captured<=machine.since:blockers.append('测距数据早于本次停车精识阶段')
    else:blockers.append('测距时间戳缺失或无效')
    frame=sample.get('frame_number');old_frame=reference.get('frame_number')
    if type(frame) is not int or type(old_frame) is not int or frame<=old_frame:
        blockers.append('测距帧号没有晚于停车目标帧')
    if not accepts_class(machine.config,sample.get('class_id')) or sample.get('class_id')!=reference.get('class_id',machine.config['class_id']):
        blockers.append('测距类别与停车目标不一致或不在允许列表')
    confidence=sample.get('confidence')
    if not finite(confidence) or not settings['confirm_confidence']<=confidence<=1:
        blockers.append('当前识别置信度未达到精识阈值')
    distance=sample.get('depth_m')
    if not finite(distance) or not settings['depth_min_m']<=distance<=settings['depth_max_m']:
        blockers.append('尚无范围内的最终平均深度')
    count=sample.get('sample_count')
    if type(count) is not int or count<settings['depth_batch_size']:
        blockers.append('采样不足：%s/%s'%(count,settings['depth_batch_size']))
    kept=sample.get('stable_samples')
    if type(kept) is not int or kept<settings['depth_batch_min_valid']:
        blockers.append('剔除无效或异常值后，有效深度不足')
    span=sample.get('sample_span_s')
    if not finite(span) or not 0<=span<=settings['depth_batch_window_s']:
        blockers.append('尚无完整批次或采样时间跨度超限')
    if sample.get('aggregation')!='center_inlier_mean':blockers.append('深度统计方式不匹配')
    if sample.get('center_ok') is not True:blockers.append('目标中心偏离允许的直行区域')
    if telemetry is not None and telemetry.get('pose_fresh') is not True:
        blockers.append('机械狗里程计不新鲜，保持停车')
    try:result['data_accepted']=bool(machine.measurement_valid(sample,now,after=machine.since))
    except (KeyError,TypeError,ValueError):result['data_accepted']=False
    result['ready_to_approach']=result['data_accepted'] and sample.get('center_ok') is True and not blockers
    result['vision_reason']=sample.get('reason')
    return result


def depth_line(status):
    def meters(value):return '无' if not finite(value) else '%.3fm'%value
    return ('阶段=%s；当前中心=%s(%s)；暂算均值=%s；最终均值=%s；采集=%s/%s；有效=%s；无效=%s；'
            '离群=%s；保留=%s；居中=%s；判定=%s'%(
        status.get('phase'),meters(status.get('center_depth_m')),status.get('center_depth_reason'),
        meters(status.get('preview_mean_m')),meters(status.get('depth_m')),status.get('sample_count'),
        status.get('batch_required_samples',status.get('required_samples')),status.get('valid_count'),
        status.get('invalid_count'),status.get('preview_outlier_count',status.get('outlier_count')),
        status.get('preview_inlier_count',status.get('inlier_count')),status.get('center_ok'),status.get('reason')))


def save_report(config,machine,telemetry,now):
    from .config import ROOT,atomic_json
    path=Path(config['dog_approach'].get('depth_diagnostic_file','logs/last_depth_diagnostic.json'))
    if not path.is_absolute():path=ROOT/path
    report=dict(created_utc=datetime.now(timezone.utc).isoformat(),phase=machine.phase,outcome=machine.outcome,
                controller_reason=machine.reason,motion_progress=machine.progress(now,telemetry),
                last_measurement=machine.latest_measurement,reference=machine.reference,
                note='诊断记录不授权运动；暂算平均值不用于前进距离')
    atomic_json(path,report)
    return path
