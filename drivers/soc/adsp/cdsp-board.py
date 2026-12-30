# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Resolve the CDSP regions from the same physical ownership map as sensors."""
import json


def header(config):
    board = config['cdsp']
    if board['live_verified'] is not False:
        raise ValueError('CDSP live DT, proxy votes and modem images require verification')
    if board['power_domains'] != ['cx', 'mxc', 'nsp']:
        raise ValueError('unexpected CDSP proxy domains')
    ranges = sorted((base, base + size, name) for name, base, size in config['sensors']['reserved'])
    by_name = {}
    end = 0
    for base, limit, name in ranges:
        if name in by_name or base < end or limit <= base or limit > 1 << 64:
            raise ValueError(f'invalid or overlapping reservation {name}')
        by_name[name] = base, limit - base
        end = limit
    lines = ['// SPDX-License-Identifier: BSD-2-Clause-Patent', '#pragma once']
    for key, expected in [('image', 'cdsp'), ('dtb', 'q6-cdsp-dtb'), ('shared', 'global-sync')]:
        if board[key] != expected:
            raise ValueError(f'invalid CDSP {key}')
        base, size = by_name[expected]
        if not base or (base | size) & 4095:
            raise ValueError(f'unaligned CDSP {key}')
        lines += [f'#define ERHAI_CDSP_{key.upper()}_BASE {base:#x}ULL',
                  f'#define ERHAI_CDSP_{key.upper()}_SIZE {size:#x}ULL']
    for key, value in board.items():
        if type(value) is int:
            if not 0 <= value <= 65535:
                raise ValueError(key)
            lines.append(f'#define ERHAI_CDSP_{key.upper()} {value}u')
    lines += [f'#define ERHAI_CDSP_CHANNEL {json.dumps(board["channel"])}',
              f'#define ERHAI_CDSP_VERIFIED {int(board["live_verified"])}']
    return '\n'.join(lines) + '\n'
