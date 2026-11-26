"""本次用户确认的 A6 原始报文；数值不是已标定的关节角度。"""
IDENTITY = 'BPX_A6_DIRECTION_20261117'
BAUDRATE = 115200
FIRMWARE = {
    'axis_buses': [2, 1, 1, 1],
    'axis_command_ids': [0x141, 0x141, 0x142, 0x143],
    'prefixes': ['A600F401', 'A601F401', 'A600F401', 'A601F401'],
    'values_decimal': [1090078, 32824, 1239390, 299025],
    'axis_order': [1, 2, 3, 0],
    'initial_wait_ms': 5000,
    # 沿用旧启动间隔；这些等待不代表反馈到位。
    'wait_after_ms': [0, 3000, 1500, 1500],
    'heartbeat_timeout_ms': 1500,
    'auto_start': False,
    'can_bitrate': 1000000,
    'rearm_policy': 'state_only_preserve_hold_v2',
    'can_health_policy': 'active_esr_flags_not_nonzero_counters',
    'park_prefixes': ['A601F401', 'A600F401', 'A601F401', 'A600F401'],
    'park_values_decimal': [1060078, 1161271, 1136959, 354817],
    'park_axis_order': [0, 3, 2, 1],
    'park_wait_after_ms': [1500, 1500, 3000, 0],
}


def payloads():
    return [bytes.fromhex(prefix) + value.to_bytes(4, 'little')
            for prefix, value in zip(FIRMWARE['prefixes'], FIRMWARE['values_decimal'])]

def park_payloads():
    return [bytes.fromhex(prefix) + value.to_bytes(4, 'little')
            for prefix, value in zip(FIRMWARE['park_prefixes'], FIRMWARE['park_values_decimal'])]
