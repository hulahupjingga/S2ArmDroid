#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 S2Arm contributors
"""会进驱动着色器编译器的宿主线程必须经 nvk_driver_thread_create 开 8 MiB 栈（读源码核，含负对照）。

驱动编译器在 vkCreate*Pipelines 里当场编着色器，递归多深由驱动决定，安卓缺省线程栈（bionic 约 1 MiB）不够：
12-14 录制 / 按需 / 预热 / 预编四条线程在 Adreno 830 上栈用穿（b8ff85d36）；12-20 推演取库线程 nvk-peek-fetch
又漏了一条（取到程序后在本线程建管线，libllvm-qgl.so 同帧递归 512 帧，SEGV_ACCERR）。逐条补线程挡不住下一条，
所以这里按类核：android/native 下每个 pthread_create 调用点要么在下面的「不进驱动编译器」名单里写明理由，
要么改用 nvk_driver_thread_create。新加线程不登记就红，逼着当场判一次。
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
NATIVE = ROOT / "android" / "native"

# 必须经 nvk_driver_thread_create 起的线程入口（文件 : 入口）。
DRIVER = {
    "nvn/nvn_vk_dq.inc:dq_recorder_main": "录制线程：首遇管线当场建",
    "nvn/nvn_vk_pipe_demand.c:dem_main": "按需建管线",
    "nvn/nvn_warm.c:warm_main": "预热建管线",
    "nvn/backend_vulkan_pre.inc:pre_worker": "按清单预建管线",
    "nvn/backend_vulkan.c:bcdec_prewarm_main": "预建 BC 解码计算管线",
    "gfx_plat/nvk_gpl_warm.inc:gpl_warm_worker_main": "GPL 分段预热",
    "gfx_plat/nvk_shader.c:peek_fetch_main": "推演取库：取到程序后在本线程建图形 / 计算管线（rp_peek.inc pk_fetch_done / pk_cs_done）",
    "nvn/backend_vulkan_pipe_probe.inc:pipe_probe_main": "编译并发探针主线程：热身编译管线并派生测量工人",
    "nvn/backend_vulkan_pipe_probe.inc:pipe_probe_worker": "编译并发探针工人：实测 vkCreateGraphicsPipelines 吞吐",
}

# 不进驱动编译器的线程（文件 : 入口 → 理由）。
PLAIN = {
    "bridge.cpp:run_game": "跑运行时入口；游戏代码在 runtime.c enter_guest 的 8 MiB 线程上",
    "bridge.cpp:stop_game": "收局",
    "capacity_affinity.cpp:sample_roles": "采样线程角色",
    "capacity_affinity.cpp:start": "__wrap_pthread_create 原样转交调用方的入口与属性",
    "capacity_affinity.cpp:child_entry": "__wrap_pthread_create 原样转交调用方的属性",
    "capacity_affinity.cpp:wide_call_worker": "亲和性探测",
    "direct/compile_worker.c:worker_main": "SPIR-V 编译工人，自带 64 MiB 栈属性",
    "direct/program_cache.c:pcache_writer": "程序缓存落盘",
    "gfx_plat/direct_diag.c:writer": "诊断落盘",
    "gfx_plat/plat_nvn.c:prof_report": "剖面读数",
    "gfx_plat/provider_nvk.c:device_idle_worker": "收尾：解绑编译器、等设备空闲",
    "gpu_turbo.c:gpu_turbo_main": "调频",
    "guest_signal.c:probe_main": "信号探测",
    "host_ui_android.c:selftest_waiter": "自检等待",
    "logpull.c:logpull_main": "日志服务",
    "nvn/backend_vulkan.c:plcw_main": "管线缓存数据写盘（vkGetPipelineCacheData，不编译）",
    "nvn/backend_vulkan.c:plcd_main": "管线缓存数据合并写盘（不编译）",
    "nvn/backend_vulkan.c:worker_main": "栅栏完成线程",
    "nvn/backend_vulkan.c:ma_tick_main": "显存账本节拍",
    "nvn/backend_vulkan_texsub_async.inc:texsub_worker": "贴图上传",
    "nvn/nvn_vk_stage_watchdog.inc:stage_observe": "阶段看门狗",
    "nvn/nvn_vsync_android.c:beat_main": "垂直同步节拍",
    "nvn/nvn_warm.c:warm_saver_main": "预热清单落盘",
    "phone_feedback.c:sensor_thread": "六轴传感器",
    "plat_android.c:s2a_log_worker": "日志",
    "runtime/platform/lifecycle_android.c:shutdown_vm_low": "收局",
    "runtime/platform/lifecycle_android.c:shutdown_watchdog": "收局看门狗",
    "runtime/platform/lifecycle_android.c:shutdown_watchdog_mark": "收局看门狗打点",
    "runtime/platform/lifecycle_android.c:shutdown_progress": "收局进度",
    "runtime/platform/lifecycle_android.c:term_worker": "收局",
    "runtime/platform/vawin_android.inc:va_watch": "地址窗口监视",
    "runtime/runtime.c:enter_guest": "游戏主线程，自带 8 MiB 栈属性",
    "selftest.c:guest_main": "自检",
    "stderr_logcat.c:pump": "stderr 转 logcat",
    "tsd.c:peer_main": "线程私有数据探测",
}

SRC_EXT = {".c", ".cc", ".cpp", ".inc", ".h"}
CALL = re.compile(r"\b(?:__real_)?pthread_create\s*\(")
DRV_CALL = re.compile(r"\bnvk_driver_thread_create\s*\(")


def sources(texts=None):
    if texts is not None:
        return texts
    out = {}
    for f in sorted(NATIVE.rglob("*")):
        if f.suffix not in SRC_EXT or not f.is_file():
            continue
        rel = f.relative_to(NATIVE).as_posix()
        if any(p == "tests" or p.endswith("-tests") for p in f.relative_to(NATIVE).parts[:-1]):
            continue   # 宿主单测自己起的线程不进驱动
        if rel == "nvn/nvn_vk_thread.h":
            continue   # 辅助函数本身
        out[rel] = f.read_text(encoding="utf-8", errors="replace")
    return out


def nth_arg(text, pos, n):
    depth, args, cur = 1, [], ""
    for ch in text[pos:pos + 400]:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                args.append(cur)
                break
        if ch == "," and depth == 1:
            args.append(cur)
            cur = ""
            continue
        cur += ch
    return args[n].strip() if len(args) > n else None


def check(texts=None):
    reds = []
    seen_drv = set()
    for rel, s in sources(texts).items():
        for m in CALL.finditer(s):
            before = s[max(0, m.start() - 24):m.start()]
            if re.search(r"\bint\s+$", before):
                continue   # 声明 / 定义（__real_ / __wrap_），不是调用点
            entry = nth_arg(s, m.end(), 2)
            line = s.count("\n", 0, m.start()) + 1
            key = f"{rel}:{entry}"
            if key in DRIVER:
                reds.append(f"{rel}:{line} {entry} 会进驱动编译器，却用 pthread_create（缺省栈）；改 nvk_driver_thread_create")
            elif key not in PLAIN:
                reds.append(f"{rel}:{line} 新线程 {entry} 未登记：会进驱动编译器就改 nvk_driver_thread_create 并登记 DRIVER，否则登记 PLAIN 写理由")
        for m in DRV_CALL.finditer(s):
            entry = nth_arg(s, m.end(), 1)
            if entry:
                seen_drv.add(f"{rel}:{entry}")
    for key, why in DRIVER.items():
        if key not in seen_drv:
            reds.append(f"{key}（{why}）没经 nvk_driver_thread_create 起")
    return reds


def main():
    reds = check()
    for r in reds:
        print("【红】" + r)
    real = sources()

    print("【负对照开始】")
    # 负对照 1：把推演取库线程退回 12-20 之前的写法，必须红
    shader = real["gfx_plat/nvk_shader.c"]
    good = "nvk_driver_thread_create(&t, peek_fetch_main, NULL, 1)"
    assert good in shader, "nvk_shader.c 里没找到推演取库线程的起法"
    bad = dict(real)
    bad["gfx_plat/nvk_shader.c"] = shader.replace(good, "pthread_create(&t, NULL, peek_fetch_main, NULL)")
    neg1 = check(bad)
    ok1 = any("peek_fetch_main" in r for r in neg1)
    print(("负对照 1（推演取库退回缺省栈）：红 " if ok1 else "【红】负对照 1 没红：") + str(len(neg1)) + " 条")

    # 负对照 2：新加一条未登记的线程，必须红
    bad2 = dict(real)
    bad2["nvn/new_thread.c"] = "static void *fresh_main(void *a) { return a; }\nvoid go(void) { pthread_t t; pthread_create(&t, NULL, fresh_main, NULL); }\n"
    neg2 = check(bad2)
    ok2 = any("fresh_main" in r for r in neg2)
    print(("负对照 2（未登记新线程）：红 " if ok2 else "【红】负对照 2 没红：") + str(len(neg2)) + " 条")

    print("【负对照结束】")
    n_calls = sum(len(CALL.findall(s)) for s in real.values())
    print(f"扫 {len(real)} 个源文件、pthread_create 出现 {n_calls} 处；DRIVER {len(DRIVER)} 条、PLAIN {len(PLAIN)} 条")
    if reds or not ok1 or not ok2:
        return 1
    print("驱动编译器线程栈：全绿")
    return 0


if __name__ == "__main__":
    sys.exit(main())
