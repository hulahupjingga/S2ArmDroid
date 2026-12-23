#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 S2Arm contributors
"""整份驱动缓存的局中取数、Stop 追写和 close 竞态，无需 Vulkan 驱动。"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
INCLUDES = ("android/tests/vkhost", "android/tests/hostvk", "android/native/nvn", "android/native/direct",
            "android/native", "graphics/nvn/gfx/nvn", "graphics/nvn/gfx/nvn/include", "graphics/nvn/gfx/tex",
            "graphics/nvn/replay", "runtime/include")


# 只变异临时副本。必须命中行为断言，编译失败、崩溃或超时均不算负对照。
MUTATIONS = (
    ("if (captured == 0) __atomic_fetch_add(&g_plcw_same, 1, __ATOMIC_RELAXED);",
     "if (captured == 0) g_plcw_failed = 1;", "same size only advances throttle"),
    ("if (captured != 1) {", "if (captured != 1) { __atomic_fetch_and(&g_plcw_busy, ~PLCW_FLUSH, __ATOMIC_ACQ_REL);",
     "Stop during size shortcut"),
    ("plc_capture_locked(job, job->midrun)", "plc_capture_locked(job, 1)", "Stop rewrites same-size tail"),
    ("if (!plcw_live_locked(job)) continue;", "", "stale writer never touches new cache"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--san", choices=("thread", "address,undefined"))
    args = parser.parse_args()
    headers = subprocess.check_output([
        "bash", "-c", '. android/tools/ndk_toolchain.sh; ndk=$(s2a_ndk_resolve) && '
        'tag=$(s2a_ndk_prebuilt_tag "$ndk") && printf "%s" "$ndk/toolchains/llvm/prebuilt/$tag/sysroot/usr/include"'],
        cwd=ROOT, text=True)
    flags = [os.environ.get("CC", "cc"), "-std=c11", "-D_DEFAULT_SOURCE", "-O1", "-g", "-pthread",
             "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter", "-fno-omit-frame-pointer",
             "-ffunction-sections", "-fdata-sections", "-DS2A_ANDROID_VK_BACKEND_NVN_VK=1",
             *("-I" + d for d in INCLUDES), "-idirafter", headers,
             "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"]
    if args.san:
        flags.extend(["-fsanitize=" + args.san, "-fno-sanitize-recover=all"])

    def run(mutant=None, expected=None):
        with tempfile.TemporaryDirectory(prefix="plcw_") as tmp:
            binary = Path(tmp) / "test"
            if mutant is not None:
                (Path(tmp) / "backend_vulkan.c").write_text(mutant)
            subprocess.run([flags[0], "-I" + tmp, *flags[1:], "android/tests/nvk_pipe_cache_async_test.c",
                            "android/native/nvn/nvn_vk_driver_cache.c", "runtime/src/s2a_sha256.c", "-lm", "-o", binary],
                           cwd=ROOT, check=True)
            result = subprocess.run([binary, tmp], timeout=20, cwd=ROOT, text=True, stdout=subprocess.PIPE)
            if expected is None:
                print(result.stdout, end="", flush=True)
                result.check_returncode()
            elif result.returncode != 1 or "FAIL: " + expected not in result.stdout.splitlines():
                raise SystemExit(f"expected {expected}, rc={result.returncode}\n{result.stdout}")
            else:
                print("命中断言", expected, flush=True)

    run()
    if not args.san:
        src = (ROOT / "android/native/nvn/backend_vulkan.c").read_text()
        print("【负对照开始】", flush=True)
        for old, new, expected in MUTATIONS:
            if src.count(old) != 1:
                raise SystemExit(f"变异锚点不唯一: {old}")
            run(src.replace(old, new), expected)
        print("【负对照结束】", flush=True)


if __name__ == "__main__":
    main()
