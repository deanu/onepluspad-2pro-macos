#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Cross-build and sign usr/local/bin/erhai-npu-smoke for macOS arm64e."""
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    work = Path(sys.argv[1])
    sdk = os.environ['SDK']
    cc = os.environ['CC']
    ld = os.environ['LD']
    signer = os.environ['SIGNER']

    out_dir = work / 'install/usr/local/bin'
    out_dir.mkdir(parents=True, exist_ok=True)
    binary = out_dir / 'erhai-npu-smoke'

    srcs = ('libcdsprpc.c', 'erhai-npu-smoke.c')
    objs = []
    for src in srcs:
        obj = work / ('erhai-npu-smoke-' + Path(src).stem + '.o')
        subprocess.run([
            cc, '-target', 'arm64e-apple-macos14.0', '-isysroot', sdk,
            '-std=c11', '-D_DARWIN_C_SOURCE', '-Wall', '-Wextra', '-Werror', '-O2',
            '-I', HERE, '-c', HERE / src, '-o', obj,
        ], check=True)
        objs.append(obj)

    subprocess.run([
        ld, '-arch', 'arm64e', '-platform_version', 'macos', '14.0', '26.1',
        '-syslibroot', sdk, '-o', binary, *objs,
        '-framework', 'CoreFoundation', '-framework', 'IOKit', '-lSystem',
    ], check=True)
    subprocess.run([
        signer, 'sign', '--config-file', '/dev/null',
        '--binary-identifier', 'org.erhai.npu-smoke', binary,
    ], check=True)
    binary.chmod(0o755)


if __name__ == '__main__':
    main()
