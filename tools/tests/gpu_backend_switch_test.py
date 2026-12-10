#!/usr/bin/env python3
"""Test the boot-arg parsing and process whitelist logic of the native-gpu-backend
switch (phase 0.2, docs/NATIVE-METAL-ROADMAP.md).

The kernel side is C++ in PianoA830.cpp; this mirrors its two pure functions so
the boot-line split and the agx-nmv2 matching can be tested without an XNU tree.
It also checks the actual tools/build default and boot-build-kc prefix table.
"""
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


def wants_native(line: str, process: str) -> bool:
    """Mirror gpuBackend() + gpuBackendWantsNative() exactly."""
    if boot_arg_value(line, "native-gpu-backend") != "native":
        return False
    names = boot_arg_value(line, "agx-nmv2")
    if not names:
        return True
    if not process:
        return False
    for item in names.split(","):
        item = item.strip()
        if item == process:
            return True
    return False


CASES = [
    ("", "nmm5", False, "no args: turnip default"),
    ("piano-gpu=2", "nmm5", False, "unrelated args: turnip default"),
    ("native-gpu-backend=turnip", "nmm5", False, "explicit turnip"),
    ("native-gpu-backend=native", "nmm5", True, "native, unrestricted"),
    ("native-gpu-backend=native agx-nmv2=nmm5", "nmm5", True, "whitelisted client"),
    ("native-gpu-backend=native agx-nmv2=nmm5", "WindowServer", False, "non-whitelisted client"),
    ("native-gpu-backend=native agx-nmv2=nmm5,nmgb", "nmgb", True, "second whitelist entry"),
    ("native-gpu-backend=native agx-nmv2= nmm5 , nmgb ", "nmgb", True, "spaces around entries"),
    ("native-gpu-backend=native agx-nmv2=nmm", "nmm5", False, "exact match, not prefix"),
    ("native-gpu-backend=native agx-nmv2=nmm5x", "nmm5", False, "exact match, not substring"),
]


def main():
    for line, process, expected, label in CASES:
        got = wants_native(line, process)
        print(f"{'PASS' if got == expected else 'FAIL'}  {label}: got={got} want={expected}")
        if got != expected:
            return 1

    # tools/build must pin the default explicitly.
    build = (ROOT / "tools/build").read_text()
    if "native-gpu-backend=turnip" not in build:
        print("FAIL  tools/build does not pin native-gpu-backend=turnip")
        return 1
    print("PASS  tools/build pins the turnip default")

    # Both tokens must survive the head/tail split so the legacy
    # kern.bootargs fallback can read them.
    spec = importlib.util.spec_from_file_location(
        "boot_build_kc", ROOT / "tools/boot-build-kc.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    line = ("-v sheng-smp=1 native-gpu-backend=turnip agx-nmv2=nmm5 piano-gpu=2 "
            "rootauth=0 piano-usb=2 piano-wifi=8 piano-rotate=3 sm8750-bt=1 "
            "offline-apfs-load=1 native-ufs-root=1 union-hide-lower=1 "
            "piano-usb-shell=1 data-persist=2 " + "piano-gpu-trace=1 k27-deny-exec=/a,/b,/c " * 30)
    head, tail = mod.split_boot_args(line)
    head = head.decode() if isinstance(head, bytes) else (head or "")
    tail = tail.decode() if isinstance(tail, bytes) else (tail or "")
    for token in ("native-gpu-backend=turnip", "agx-nmv2=nmm5"):
        if token not in head:
            print(f"FAIL  {token} did not stay in the CommandLine head")
            return 1
    print(f"PASS  both tokens in CommandLine head ({len(head)} B, cap {mod.COMMAND_LINE_HEAD_CAP})")

    # The kernel helper must be wired into all three copyProperty overloads.
    src = (ROOT / "drivers/soc/gpu/PianoA830/board/PianoA830.cpp").read_text()
    if src.count("backendProperty(") < 4:
        print("FAIL  backendProperty not wired into all copyProperty overloads")
        return 1
    print("PASS  backendProperty wired into all copyProperty overloads")

    print(f"TEST GPU_BACKEND_SWITCH: PASS ({len(CASES)} cases + 3 build checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
