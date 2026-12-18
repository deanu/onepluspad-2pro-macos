#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run the compiled kernel selection policy alongside boot packing checks."""
import subprocess
import tempfile
import json
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def boot_arg_value(line: str, name: str):
    """Mirror PE_parse_boot_arg_str semantics for a single-space-separated line."""
    for word in line.split():
        if word == name:
            return "1"
        if word.startswith(name + "="):
            return word[len(name) + 1:]
    return None


CASES = [
    ("", "nmm5", False, "no args: turnip default"),
    ("sm8750-gpu=2", "nmm5", False, "unrelated args: turnip default"),
    ("native-gpu-backend=turnip", "nmm5", False, "explicit turnip"),
    ("native-gpu-backend=native", "nmm5", True, "native, unrestricted"),
    ("native-gpu-backend=native agx-nmv2=nmm5", "nmm5", True, "whitelisted client"),
    ("native-gpu-backend=native agx-nmv2=nmm5", "WindowServer", False, "non-whitelisted client"),
    ("native-gpu-backend=native agx-nmv2=nmm5,nmgb", "nmgb", True, "second whitelist entry"),
    ("native-gpu-backend=native agx-nmv2= nmm5 , nmgb ", "nmgb", True, "spaces around entries"),
    ("native-gpu-backend=native agx-nmv2=nmm", "nmm5", False, "exact match, not prefix"),
    ("native-gpu-backend=native agx-nmv2=nmm5x", "nmm5", False, "exact match, not substring"),
    ("native-gpu-backend=hybrid", "nmm5", False, "missing list"),
    ("native-gpu-backend=hybrid agx-nmv2=", "nmm5", False, "empty list"),
    ("native-gpu-backend=native agx-nmv2=", "nmm5", False, "legacy empty"),
    ("native-gpu-backend=hybrid agx-nmv2=nmm5,foo", "nmm5", True, "hybrid match"),
    ("native-gpu-backend=hybrid agx-nmv2=nmm5,", "nmm5", False, "empty last"),
    ("native-gpu-backend=hybrid agx-nmv2=nmm5,WindowServer", "WindowServer", False, "desktop"),
    ("native-gpu-backend=hybrid agx-nmv2=nmm5," + "x,"*125 + "a", "nmm5", False, "truncated"),
    ("native-gpu-backend=invalid agx-nmv2=nmm5", "nmm5", False, "unknown mode"),
    ("native-gpu-backend=native", "WindowServer", True, "explicit global"),
]


def main():
    header = ROOT / "drivers/soc/gpu/Sm8750Gpu/native-metal/BackendSelector.h"
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "policy.cpp"
        binary = Path(d) / "policy"
        lines = [f'#include "{header}"', 'int main() {']
        for i, (line, process, expected, _) in enumerate(CASES):
            mode = boot_arg_value(line, "native-gpu-backend") or ""
            names = boot_arg_value(line, "agx-nmv2")
            if 'agx-nmv2=' in line:
                names = line.split('agx-nmv2=', 1)[1]
            args = [json.dumps(mode), 'nullptr' if names is None else json.dumps(names), json.dumps(process)]
            lines.append(f'if (sm8750SelectNative({", ".join(args)}) != {str(expected).lower()}) return {i+1};')
        src.write_text("\n".join(lines + ["}"]))
        subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(binary)], check=True)
        rc = subprocess.run([str(binary)]).returncode
        if rc:
            print("FAIL selector case", rc, CASES[rc-1] if 0 < rc <= len(CASES) else "")
            return 1
    build = (ROOT / "tools/build").read_text()
    if "native-gpu-backend=native" not in build or "native-gpu-backend=turnip" in build:
        print("FAIL  tools/build does not pin native-gpu-backend=native")
        return 1
    if "exec-env=WindowServer:NATIVE_METAL_FORCE_SYSMEM=1" in build:
        print("FAIL  tools/build still forces WindowServer sysmem")
        return 1
    print("PASS  tools/build pins the native default without sysmem override")

    # Both tokens must survive the head/tail split so the legacy
    # kern.bootargs fallback can read them.
    spec = importlib.util.spec_from_file_location(
        "boot_build_kc", ROOT / "tools/boot-build-kc.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    line = ("-v sheng-smp=1 native-gpu-backend=native agx-nmv2=nmm5 sm8750-gpu=2 "
            "rootauth=0 sm8750-usb=2 sm8750-wifi=8 sm8750-rotate=3 sm8750-bt=1 "
            "offline-apfs-load=1 native-ufs-root=1 union-hide-lower=1 "
            "sm8750-usb-shell=1 data-persist=2 " + "sm8750-gpu-trace=1 k27-deny-exec=/a,/b,/c " * 30)
    head, tail = mod.split_boot_args(line)
    head = head.decode() if isinstance(head, bytes) else (head or "")
    tail = tail.decode() if isinstance(tail, bytes) else (tail or "")
    for token in ("native-gpu-backend=native", "agx-nmv2=nmm5"):
        if token not in head:
            print(f"FAIL  {token} did not stay in the CommandLine head")
            return 1
    print(f"PASS  both tokens in CommandLine head ({len(head)} B, cap {mod.COMMAND_LINE_HEAD_CAP})")

    # The kernel helper must be wired into all three copyProperty overloads.
    src = (ROOT / "drivers/soc/gpu/Sm8750Gpu/board/Sm8750Gpu.cpp").read_text()
    if src.count("backendProperty(") < 4:
        print("FAIL  backendProperty not wired into all copyProperty overloads")
        return 1
    print("PASS  backendProperty wired into all copyProperty overloads")

    print(f"TEST GPU_BACKEND_SWITCH: PASS ({len(CASES)} cases + 3 build checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
