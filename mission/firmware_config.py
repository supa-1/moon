"""Prepare C configuration only. Never resets, flashes or accesses the board."""
from __future__ import annotations
import json
import re
import hashlib
from pathlib import Path
from .config import ROOT, atomic_json


def apply(config):
    for key in ('can_buses','can_ids','counts_per_degree','directions','joint_min_deg','joint_max_deg'):
        if len(config[key]) != 4:
            raise ValueError('Expected four axes: '+key)
    def floats(values):
        return '{'+', '.join(str(float(v))+'f' for v in values)+'}'
    def integers(values):
        return '{'+', '.join(str(int(v)) for v in values)+'}'
    if config['control_mode'] not in ('ARM_CONTROL_ORIGINAL','ARM_CONTROL_FEEDBACK'):
        raise ValueError('Invalid firmware control mode')
    if config['encoder_format'] not in ('ARM_ENCODER_SIGNED56','ARM_ENCODER_SIGNED32'):
        raise ValueError('Invalid encoder format')
    header = '''#ifndef ARM_BOARD_CONFIG_H
#define ARM_BOARD_CONFIG_H
#include "arm_controller.h"
/* Generated from robot_config.py by run.py apply-firmware. Rebuild and flash separately. */
'''
    for macro,key in (('ARM_PROTOCOL_CONFIRMED','protocol_confirmed'),('ARM_CONTROL_MODE','control_mode'),
                      ('ARM_ENCODER_FORMAT','encoder_format'),('ARM_ENCODER_OFFSET','encoder_offset'),
                      ('ARM_STOP_OPCODE','stop_opcode')):
        header += '#define %s %s\n'%(macro,config[key])
    header += 'static const ArmConfig ARM_BOARD_CONFIG = {\n'
    header += ' ARM_PROTOCOL_CONFIRMED, ARM_CONTROL_MODE, ARM_ENCODER_FORMAT, ARM_ENCODER_OFFSET, ARM_STOP_OPCODE,\n'
    header += ' '+', '.join((integers(config['can_buses']),integers(config['can_ids']),
                              floats(config['counts_per_degree']),integers(config['directions']),
                              floats(config['joint_min_deg']),floats(config['joint_max_deg'])))+',\n'
    header += ' '+', '.join(str(float(config[k]))+'f' for k in ('max_speed_deg_s','max_increment_deg','arrival_tolerance_deg'))+',\n'
    header += ' '+', '.join(str(int(config[k])) for k in ('heartbeat_timeout_ms','encoder_timeout_ms','arrival_timeout_ms','encoder_query_interval_ms'))+'\n};\n#endif\n'
    folder = ROOT/'arm/firmware/Core/Inc'
    protocol = (folder/'arm_protocol.h').read_text(encoding='utf-8')
    for axis in ('Y','Z'):
        pattern = r'(?m)^#define ARM_TARGET_%s_OFFSET_MM .*$'%axis
        protocol,count = re.subn(pattern,'#define ARM_TARGET_%s_OFFSET_MM %sf'%(axis,float(config['camera_'+axis.lower()+'_offset_mm'])),protocol)
        if count != 1:
            raise RuntimeError('Cannot locate firmware camera offset '+axis)
    (folder/'arm_board_config.h').write_text(header,encoding='utf-8')
    (folder/'arm_protocol.h').write_text(protocol,encoding='utf-8')
    atomic_json(ROOT/'.generated/firmware_parameters_pending.json',config)
    print('Prepared C source. The supplied HEX and STM32 are unchanged. Rebuild in Keil and flash the matching result.')


def source_hashes():
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT/'arm/firmware/Core').rglob('*')) if p.suffix in ('.c','.h')}


def record_build(config,hex_path):
    hex_path=Path(hex_path).resolve()
    pending=ROOT/'.generated/firmware_parameters_pending.json'
    if not pending.exists() or json.loads(pending.read_text(encoding='utf-8')) != config:
        raise RuntimeError('Run apply-firmware with the current parameters before recording a new build')
    if hex_path.stat().st_mtime < pending.stat().st_mtime:
        raise RuntimeError('HEX predates the prepared parameters; rebuild it first')
    count=0
    for line in hex_path.read_text(encoding='ascii').splitlines():
        if not line.startswith(':'):
            raise ValueError('Invalid Intel HEX line')
        data=bytes.fromhex(line[1:])
        if len(data)!=data[0]+5 or sum(data)%256:
            raise ValueError('Intel HEX length/checksum failed')
        if data[3]==0:count+=data[0]
    if not count:raise ValueError('HEX contains no data')
    atomic_json(ROOT/'.generated/firmware_build_record.json',dict(
        parameters=config,source_sha256=source_hashes(),hex_path=str(hex_path),
        hex_sha256=hashlib.sha256(hex_path.read_bytes()).hexdigest(),physical_flash_verified=False))
    print('Recorded source/HEX hashes. This does not flash or verify STM32; use only after deploying the matching HEX.')
