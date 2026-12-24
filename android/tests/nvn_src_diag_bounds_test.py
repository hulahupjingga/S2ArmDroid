#!/usr/bin/env python3
"""回归：hle_nvn.c src_diag 读控制段必须按 nctl 边界守卫（不得对 Switch 2 短控制段越界读 +0x700）。

直接从 graphics/nvn/gfx/nvn/hle_nvn.c 抽取真实的 src_diag 函数体，在宿主编成带保护页（PROT_NONE）
的 C 探针，验证：
  1. Switch 2 短控制段（0xd8 / 0xe0 字节，紧贴 PROT_NONE 保护页）在 CS（stage=5）与 VS（stage=0）
     下均不会越界触发 SIGSEGV，且前缀日志照常打印、不打 0x700..0x760；
  2. Switch 1 长控制段（0x760 字节）下照常打印 source cs/gfx control(0x700..0x760)；
  3. nctl < 4、ctl == NULL 或高地址非法指针均不解引用；
  4. hle_nvn.c 所有 src_diag 调用点均传入 9 个实参（含 nctl）。
"""
from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
HLE = ROOT / "graphics/nvn/gfx/nvn/hle_nvn.c"


def extract_src_diag(source: str) -> str:
    m = re.search(r"static\s+_Atomic\s+int\s+g_src_diag_budget\s*=\s*\d+;", source)
    if not m:
        raise AssertionError("未找到 g_src_diag_budget 定义")
    start = m.start()
    fn = re.search(r"static\s+void\s+src_diag\s*\(", source[start:])
    if not fn:
        raise AssertionError("未找到 src_diag 定义")
    brace = source.index("{", start + fn.start())
    depth = 0
    end = brace
    for i in range(brace, len(source)):
        c = source[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if depth != 0:
        raise AssertionError("src_diag 花括号不匹配")
    return source[start:end]


def check_callsites(source: str) -> None:
    calls = re.findall(r'\bsrc_diag\s*\(\s*"[^"]+"\s*,([^;]+)\);', source)
    if len(calls) < 2:
        raise AssertionError(f"期望至少 2 处 src_diag 调用点，实际 {len(calls)}")
    for idx, args in enumerate(calls):
        # 统计顶层逗号数（不进入圆括号内部）：除首参 when 外还应有 8 个实参（7 个逗号，共 9 个实参含 nctl）
        depth = 0
        commas = 0
        for ch in args:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "," and depth == 0:
                commas += 1
        n_total = 1 + (commas + 1)
        if n_total != 9:
            raise AssertionError(f"第 {idx + 1} 处 src_diag 调用实参数={n_total}（期望 9 含 nctl）：{args!r}")


HARNESS_HEAD = r"""
#define _GNU_SOURCE
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static char g_log_buf[16384];
static size_t g_log_len;

#define LOG(fmt, ...) do { \
    int _n = snprintf(g_log_buf + g_log_len, sizeof(g_log_buf) - g_log_len, fmt "\n", ##__VA_ARGS__); \
    if (_n > 0) { \
        size_t _add = (size_t)_n; \
        if (g_log_len + _add >= sizeof(g_log_buf)) g_log_len = sizeof(g_log_buf) - 1; \
        else g_log_len += _add; \
    } \
} while (0)

static int nvn_be_addr(uint64_t addr, uint32_t size, void **mb, uint64_t *mo) {
    (void)size;
    if (!addr) return 0;
    if (mb) *mb = (void *)(uintptr_t)addr;
    if (mo) *mo = 0;
    return 1;
}
"""

HARNESS_MAIN = r"""
static void *alloc_guarded(size_t n, uint8_t fill, void **base_out, size_t *map_sz_out) {
    long ps = sysconf(_SC_PAGESIZE);
    size_t page = (ps > 0) ? (size_t)ps : 4096;
    size_t pages = (n + page - 1) / page;
    if (pages == 0) pages = 1;
    size_t total = (pages + 1) * page;
    uint8_t *base = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (base == MAP_FAILED) abort();
    if (mprotect(base + pages * page, page, PROT_NONE) != 0) abort();
    uint8_t *ptr = base + pages * page - n;
    memset(ptr, fill, n);
    *base_out = base;
    *map_sz_out = total;
    return ptr;
}

int main(void) {
    uint8_t code[0x200];
    memset(code, 0x42, sizeof code);
    uint8_t key[8] = {1, 2, 3, 4, 5, 6, 7, 8};

    /* 1. Switch 2 NVN2 短控制段（0xe0 / 0xd8）紧贴 PROT_NONE 保护页：CS + VS 均不得越界崩 */
    void *b1 = NULL, *b2 = NULL; size_t s1 = 0, s2 = 0;
    uint8_t *ctl_cs = alloc_guarded(0xe0, 0xAA, &b1, &s1);
    uint8_t *ctl_vs = alloc_guarded(0xd8, 0xBB, &b2, &s2);
    uint32_t magic = 0x98761234u;
    memcpy(ctl_cs, &magic, 4);
    memcpy(ctl_vs, &magic, 4);

    g_log_len = 0; g_log_buf[0] = 0;
    src_diag("bind", 5, 5, key, code, sizeof code, ctl_cs, 0xe0, 1);
    if (!strstr(g_log_buf, "source cs prefix(0x100):")) { fprintf(stderr, "FAIL: missing cs prefix\n"); return 1; }
    if (strstr(g_log_buf, "source cs control(0x700..0x760):")) { fprintf(stderr, "FAIL: unexpected cs 0x700 dump for nctl=0xe0\n"); return 2; }
    if (!strstr(g_log_buf, "cmagic=0x98761234")) { fprintf(stderr, "FAIL: missing cs cmagic\n"); return 3; }

    g_log_len = 0; g_log_buf[0] = 0;
    src_diag("setshaders", 0, 0, key, code, sizeof code, ctl_vs, 0xd8, 1);
    if (!strstr(g_log_buf, "source gfx prefix(0x30..0xa0):")) { fprintf(stderr, "FAIL: missing gfx prefix\n"); return 4; }
    if (strstr(g_log_buf, "source gfx control(0x700..0x760):")) { fprintf(stderr, "FAIL: unexpected gfx 0x700 dump for nctl=0xd8\n"); return 5; }
    if (!strstr(g_log_buf, "cmagic=0x98761234")) { fprintf(stderr, "FAIL: missing gfx cmagic\n"); return 6; }

    /* 2. 边界：nctl < 4 / NULL / 高地址假指针不得解引用 */
    void *b3 = NULL; size_t s3 = 0;
    uint8_t *ctl_tiny = alloc_guarded(2, 0xCC, &b3, &s3);
    g_log_len = 0; g_log_buf[0] = 0;
    src_diag("bind", 5, 5, key, code, sizeof code, ctl_tiny, 2, 1);
    if (!strstr(g_log_buf, "cmagic=0x00000000")) { fprintf(stderr, "FAIL: tiny nctl should yield cmagic=0\n"); return 7; }
    src_diag("bind", 5, 5, key, code, sizeof code, NULL, 0x800, 1);
    src_diag("bind", 5, 5, key, code, sizeof code, (const void *)(uintptr_t)0x0001000000000000ull, 0x800, 1);

    munmap(b1, s1);
    munmap(b2, s2);
    munmap(b3, s3);
    return 0;
}
"""

HARNESS_75C_MAIN = r"""
static void *alloc_guarded(size_t n, uint8_t fill, void **base_out, size_t *map_sz_out) {
    long ps = sysconf(_SC_PAGESIZE);
    size_t page = (ps > 0) ? (size_t)ps : 4096;
    size_t pages = (n + page - 1) / page;
    if (pages == 0) pages = 1;
    size_t total = (pages + 1) * page;
    uint8_t *base = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (base == MAP_FAILED) abort();
    if (mprotect(base + pages * page, page, PROT_NONE) != 0) abort();
    uint8_t *ptr = base + pages * page - n;
    memset(ptr, fill, n);
    *base_out = base;
    *map_sz_out = total;
    return ptr;
}

int main(void) {
    uint8_t code[0x200]; memset(code, 0x42, sizeof code);
    uint8_t key[8] = {1};
    uint32_t magic = 0x98761234u;
    void *b1 = NULL, *b2 = NULL; size_t s1 = 0, s2 = 0;
    uint8_t *ctl_cs = alloc_guarded(0x75c, 0xDD, &b1, &s1);
    uint8_t *ctl_vs = alloc_guarded(0x75c, 0xEE, &b2, &s2);
    memcpy(ctl_cs, &magic, 4); memcpy(ctl_vs, &magic, 4);
    g_log_len = 0; g_log_buf[0] = 0;
    src_diag("setshaders", 5, 5, key, code, sizeof code, ctl_cs, 0x75c, 1);
    if (strstr(g_log_buf, "source cs control(0x700..0x760):")) return 21;
    g_log_len = 0; g_log_buf[0] = 0;
    src_diag("setshaders", 0, 0, key, code, sizeof code, ctl_vs, 0x75c, 1);
    if (strstr(g_log_buf, "source gfx control(0x700..0x760):")) return 22;
    munmap(b1, s1); munmap(b2, s2);
    return 0;
}
"""

HARNESS_NVN1_MAIN = r"""
int main(void) {
    uint8_t code[0x200]; memset(code, 0x55, sizeof code);
    uint8_t ctl[0x760]; memset(ctl, 0, sizeof ctl);
    uint32_t m = 0x11223344u, w700 = 0xdeadbeefu;
    memcpy(ctl, &m, 4);
    memcpy(ctl + 0x700, &w700, 4);
    uint8_t key[8] = {9};

    g_log_len = 0; g_log_buf[0] = 0;
    src_diag("bind", 5, 5, key, code, sizeof code, ctl, sizeof ctl, 1);
    if (!strstr(g_log_buf, "source cs control(0x700..0x760): deadbeef")) {
        fprintf(stderr, "FAIL: NVN1 nctl=0x760 should dump cs control(0x700..0x760)\n%s\n", g_log_buf);
        return 11;
    }
    g_log_len = 0; g_log_buf[0] = 0;
    src_diag("setshaders", 0, 0, key, code, sizeof code, ctl, sizeof ctl, 1);
    if (!strstr(g_log_buf, "source gfx control(0x700..0x760): deadbeef")) {
        fprintf(stderr, "FAIL: NVN1 nctl=0x760 should dump gfx control(0x700..0x760)\n%s\n", g_log_buf);
        return 12;
    }
    return 0;
}
"""


def run_probe(fn_src: str, main_src: str, extra_flags: list[str]) -> None:
    with tempfile.TemporaryDirectory(prefix="s2a_src_diag_") as td:
        cpath = pathlib.Path(td) / "probe.c"
        bpath = pathlib.Path(td) / "probe"
        cpath.write_text(HARNESS_HEAD + "\n" + fn_src + "\n" + main_src, encoding="utf-8")
        cc = os.environ.get("CC", "cc")
        cmd = [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", *extra_flags, str(cpath), "-o", str(bpath)]
        subprocess.run(cmd, check=True)
        subprocess.run([str(bpath)], check=True)


def main() -> int:
    source = HLE.read_text(encoding="utf-8")
    check_callsites(source)
    fn_src = extract_src_diag(source)
    run_probe(fn_src, HARNESS_MAIN, [])
    run_probe(fn_src, HARNESS_75C_MAIN, [])
    run_probe(fn_src, HARNESS_NVN1_MAIN, [])
    run_probe(fn_src, HARNESS_MAIN, ["-fsanitize=address,undefined"])
    run_probe(fn_src, HARNESS_75C_MAIN, ["-fsanitize=address,undefined"])
    print("nvn_src_diag_bounds_test: PASS (guard-page NVN2 0xe0/0xd8 + 0x75c + NVN1 0x760 + ASan/UBSan + callsites)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
