#!/usr/bin/env python3
"""Read encoder feedback and archive a static pose. Never establishes motion ownership."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'arm/jetson'))
from bpx_bridge.client import RobotClient,RobotError

DEFAULTS=dict(sample_count=3,sample_interval_s=.25,max_count_spread=10,watch_interval_s=.5,
              feedback_counts_per_motor_degree=[None]*4,feedback_scale_verified=[False]*4,
              output_dir='pose_captures')
NAMES=('底座 J1','肩轴 J2','肘轴 J3','腕轴 J4')


class IdleStateError(RobotError):
    def __init__(self,status,before_query):
        self.status,self.before_query=status,before_query
        super().__init__('只能在健康的 STANDBY/DISARMED 读取；当前 %s / %s。不会自动复位或解除故障。'%
                         (status.state,status.fault))


def failure_hint(error):
    if isinstance(error,IdleStateError):
        lead=('状态预检未通过，本次尚未发送编码器查询。' if error.before_query else
              '查询后的状态检查未通过，已停止采样，不保存本组数据。')
        return lead+' Ctrl+C 只退出主机程序，不能清除板端故障。记录手摆姿态时先不要复位，原固件复位后会执行旧初始化并改变姿态。'
    if any(code in str(error) for code in ('FEEDBACK_TIMEOUT','CAN_REPLY_TIMEOUT')):
        return '板端报告反馈超时；需核对实际 CAN 回包的总线、ID 和格式，不能据此认定角度值为零。'
    return '请保留这条实际错误及板端状态；未确认收到四轴有效反馈前，不使用采样数据制作初始化动作。'


def settings():
    import robot_config as cfg
    result=dict(DEFAULTS,**getattr(cfg,'ANGLE_READOUT',{}))
    if type(result['sample_count']) is not int or result['sample_count']<2:
        raise ValueError('sample_count 至少为 2')
    for key in ('sample_interval_s','watch_interval_s'):
        if type(result[key]) not in (int,float) or not math.isfinite(result[key]) or result[key]<=0:
            raise ValueError('无效读取间隔：'+key)
    if type(result['max_count_spread']) is not int or result['max_count_spread']<0:
        raise ValueError('max_count_spread 必须是非负整数')
    if len(result['feedback_counts_per_motor_degree'])!=4 or len(result['feedback_scale_verified'])!=4:
        raise ValueError('四轴反馈标定配置必须有四项')
    return result,cfg.PATHS['arm_port'],cfg.FIRMWARE


def idle(client,before_query=True):
    status=client.status()
    if status.state not in ('STANDBY','DISARMED') or status.fault!='NONE':
        raise IdleStateError(status,before_query)
    return status


def read_once(client,options,firmware):
    before=idle(client)
    began=time.monotonic()
    records=client.read_encoders()
    after=idle(client,before_query=False)
    if before.state!=after.state:
        raise RobotError('采样期间板端状态改变，拒绝记录')
    if len(records)!=4 or {r['axis'] for r in records}!={0,1,2,3}:
        raise RobotError('未取得四个不同关节的完整反馈')
    axes=[]
    for r in sorted(records,key=lambda r:r['axis']):
        axis=r['axis']
        if r['bus']!=firmware['can_buses'][axis] or r['can_id']!=firmware['can_ids'][axis]:
            raise RobotError('关节总线/ID 与配置不一致：'+NAMES[axis])
        raw=bytes.fromhex(r['raw_hex'])
        width={'SIGNED56':7,'SIGNED32':4}.get(r['format'])
        offset=firmware['encoder_offset']
        if width is None or len(raw)!=8 or raw[0]!=0x92 or not 1<=offset<=8-width:
            raise RobotError('未知编码器反馈格式')
        if int.from_bytes(raw[offset:offset+width],'little',signed=True)!=r['position_counts']:
            raise RobotError('原始帧与板端解码值不一致；请核对格式/字节偏移')
        scale=options['feedback_counts_per_motor_degree'][axis]
        verified=options['feedback_scale_verified'][axis]
        angle=None
        if verified is True:
            if type(scale) not in (int,float) or not math.isfinite(scale) or scale<=0:
                raise ValueError('已确认的反馈比例必须是正有限数')
            angle=r['position_counts']/scale
        axes.append(dict(r,name=NAMES[axis],encoder_angle_deg=angle,
                         angle_scale_verified=verified is True,joint_angle_deg=None))
    return dict(captured_at=datetime.now().astimezone().isoformat(),
                read_duration_s=time.monotonic()-began,status=asdict(after),axes=axes)


def capture(client,options,firmware,sleep=time.sleep):
    samples=[]
    for index in range(options['sample_count']):
        if index:sleep(options['sample_interval_s'])
        samples.append(read_once(client,options,firmware))
    spreads=[max(s['axes'][i]['position_counts'] for s in samples)-
             min(s['axes'][i]['position_counts'] for s in samples) for i in range(4)]
    if max(spreads)>options['max_count_spread']:
        raise RobotError('姿态读数尚不稳定，各轴原始计数变化范围=%s；未保存。'%spreads)
    return dict(schema='bpx-arm-pose-readback-v1',ready_for_initialization=False,
                note='原始示教采样；尚未验证关节零位、减速比、耦合、回位轨迹和上电重复性，不得直接重放。',
                simultaneous=False,stable_count_spread=spreads,settings=options,samples=samples)


def show(sample):
    print('\n采样时间：'+sample['captured_at'],flush=True)
    for r in sample['axes']:
        angle='未标定' if r['encoder_angle_deg'] is None else '%.4f°（编码器角，非关节绝对角）'%r['encoder_angle_deg']
        print('%s | CAN%d / 0x%03X | 原始计数=%d | 角度=%s | 原始帧=%s'%
              (r['name'],r['bus'],r['can_id'],r['position_counts'],angle,r['raw_hex']),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch',action='store_true',help='持续显示，不保存、不驱动电机')
    parser.add_argument('--status',action='store_true',help='只显示板端状态，不查询编码器')
    parser.add_argument('--output',type=Path,help='稳定采样保存位置；已存在文件不会覆盖')
    args=parser.parse_args()
    if args.watch and args.output:parser.error('--watch 与 --output 不能一起使用')
    if args.status and (args.watch or args.output):parser.error('--status 请单独使用')
    options,port,firmware=settings()
    print('只发送状态/编码器查询；不 ARM、不运动、不松力、不复位。C板自身启动/故障处理仍由原固件执行。',flush=True)
    try:
        with RobotClient(port) as client:
            if args.status:
                print(json.dumps(asdict(client.status()),ensure_ascii=False,indent=2),flush=True)
                print('本次只读取状态，没有发送编码器查询。',flush=True)
                return 0
            if args.watch:
                while True:
                    show(read_once(client,options,firmware))
                    time.sleep(options['watch_interval_s'])
            else:
                record=capture(client,options,firmware)
                show(record['samples'][-1])
                path=args.output or ROOT/options['output_dir']/('pose_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json')
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('x',encoding='utf-8') as stream:
                    json.dump(record,stream,ensure_ascii=False,indent=2,allow_nan=False)
                print('已保存原始姿态记录：'+str(path.resolve()),flush=True)
                print('此文件不会更改初始化动作，也不代表已完成姿态回放标定。',flush=True)
        return 0
    except KeyboardInterrupt:
        print('已停止读取。');return 130
    except (RobotError,OSError,ValueError) as exc:
        print('读取失败：'+str(exc),file=sys.stderr)
        print(failure_hint(exc),file=sys.stderr)
        return 1


if __name__=='__main__':raise SystemExit(main())
