import hashlib
import json
from pathlib import Path
from init_config import FIRMWARE as C, IDENTITY, payloads, park_payloads

ROOT = Path(__file__).resolve().parent


def fingerprint():
    return hashlib.sha256(json.dumps(C, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:16]


def main():
    assert C['auto_start'] is False and C['can_bitrate'] == 1000000
    assert C['axis_order'] == [1, 2, 3, 0]
    assert len(C['values_decimal']) == len(C['prefixes']) == len(C['axis_buses']) == len(C['axis_command_ids']) == 4
    assert all(type(v) is int and 0 <= v <= 0xffffffff for v in C['values_decimal'])
    assert len(set(zip(C['axis_buses'], C['axis_command_ids']))) == 4
    assert all(b in (1, 2) for b in C['axis_buses'])
    assert all(0 <= i <= 0x7ff for i in C['axis_command_ids'])
    assert C['prefixes'] == ['A600F401', 'A601F401', 'A600F401', 'A601F401']
    assert len(C['wait_after_ms']) == 4 and all(0 <= t <= 10000 for t in C['wait_after_ms'])
    assert 1000 <= C['heartbeat_timeout_ms'] <= 3000
    frames = payloads()
    assert C['park_axis_order'] == list(reversed(C['axis_order']))
    assert len(C['park_prefixes']) == 4
    assert all(bytes.fromhex(p)[0] == 0xa6 and bytes.fromhex(p)[1] in (0,1) and bytes.fromhex(p)[2:] == bytes.fromhex('F401') for p in C['park_prefixes'])
    text = '#ifndef DIAG_CONFIG_H\n#define DIAG_CONFIG_H\n'
    text += f'#define DIAG_IDENTITY "{IDENTITY}"\n#define DIAG_CONFIG_HASH "{fingerprint()}"\n#define DIAG_CAN_PRESCALER 3\n'
    for key, macro in [('axis_buses', 'BUSES'), ('axis_command_ids', 'IDS'), ('axis_order', 'ORDER'), ('wait_after_ms', 'WAITS')]:
        text += '#define INIT_' + macro + ' {' + ','.join(str(v) for v in C[key]) + '}\n'
    text += '#define INIT_FRAMES {' + ','.join('{' + ','.join(f'0x{v:02x}' for v in frame) + '}' for frame in frames) + '}\n'
    text += '#define PARK_FRAMES {' + ','.join('{' + ','.join(f'0x{v:02x}' for v in frame) + '}' for frame in park_payloads()) + '}\n'
    text += '#define PARK_ORDER {' + ','.join(map(str,C['park_axis_order'])) + '}\n'
    text += '#define PARK_WAITS {' + ','.join(map(str,C['park_wait_after_ms'])) + '}\n'
    text += f'#define INIT_INITIAL_WAIT_MS {C["initial_wait_ms"]}u\n'
    text += f'#define INIT_HEARTBEAT_TIMEOUT_MS {C["heartbeat_timeout_ms"]}u\n#endif\n'
    (ROOT / 'firmware/Core/Inc/diag_config.h').write_text(text, encoding='utf-8')
    print('Config', fingerprint())


if __name__ == '__main__':
    main()
