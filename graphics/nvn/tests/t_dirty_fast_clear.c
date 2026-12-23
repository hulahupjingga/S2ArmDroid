// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// Step 2D8-C 宿主单测：真实 nvn_dirty.c + 真实 rp_buf.c 联合验证
//   1) nvn_dirty_protect_armed()：新页加保护返 1、已保护页零 mprotect 返 1、部分已锁段只保护缺口返 1、
//      并发 PG_BUSY 竞态必返 0、mprotect 失败必返 0 并标不可靠、未跟踪地址必返 0；
//   2) rp_buf.c resolve_log()：nvk_dirty_fast_clear=1 且 all_armed=1 走 64 页整字掩码批量清
//      m->stale[w] + stale_sum（零次逐页 nvn_dirty_page_armed），非 64 页对齐首尾字掩码精确保留相邻旧位；
//   3) nvk_dirty_fast_clear=0 开关精确退回逐页路径；
//   4) 并发未落锁（all_armed=0）精确退回逐页核对并推 ep_bump()、保留未落锁页旧位下次重传；
//   5) 长帧写保护诊断行 rp_hitch_mp_line() 与 nvn_dirty_mp_stats() 增量精确一致。
#define S2A_DIRTY_FAST_CLEAR_TEST 1
#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1   // 本文件之后包含 rp_buf.c（rp_cpu_peek.h 用 process_vm_readv）：须在第一个系统头之前定义
#endif
#include "nvn_dirty.h"
#include "rp_exec.h"
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

// ---- 供真实 nvn_dirty.c 使用的宿主钩子 ----
static int (*g_dirty_fault_hook)(void *, int, void *);
static void (*g_dirty_prep_hook)(void *, size_t);
void dm_fault_hook_register(int (*fn)(void *addr, int is_write, void *uc)) { g_dirty_fault_hook = fn; }
void dm_guest_write_prep_register(void (*fn)(void *addr, size_t len)) { g_dirty_prep_hook = fn; }
void dm_log(const char *fmt, ...) { (void)fmt; }
extern int (*nvn_dirty_mp_hook)(void *addr, size_t len, int prot);
extern void nvn_dirty_reset_session(void);

// ---- 供 rp_buf.c 使用的最小后端/回放替身（零语义跳过，直写校验字节等价）----
struct nvn_gpu_buf_s {
    uint8_t *mem;
    uint64_t size;
};

static int g_flag_fast_clear = 1;
static int g_flag_dirtylog = 1;
static uint64_t g_sub_ser = 1;
static uint64_t g_page_armed_calls = 0;
static uint64_t g_protect_armed_calls = 0;
static int g_force_protect_armed_zero = 0;
static uint8_t *g_prep_after_arm;
static uint8_t *g_cur_pool_mem = NULL;
static uint64_t g_cur_pool_size = 0;

int nvn_plat_flag(const char *name, int def) {
    if (!strcmp(name, "nvk_dirty_fast_clear")) return g_flag_fast_clear;
    if (!strcmp(name, "nvk_buf_dirtylog")) return g_flag_dirtylog;
    if (!strcmp(name, "nvk_mirror_no_direct")) return 0;
    if (!strcmp(name, "nvk_land_merge")) return 1;
    if (!strcmp(name, "nvk_land_noresync")) return 1;
    if (!strcmp(name, "nvk_res_tm")) return 0;
    if (!strcmp(name, "nvk_gwp_seq")) return 1;
    return def;
}
void nvn_plat_log(int level, const char *cls, const char *text) { (void)level; (void)cls; (void)text; }
uint64_t nvn_unimpl(const char *cat, const char *what, const void *p) { (void)cat; (void)what; (void)p; return 0; }
int rp_pool_find(uint64_t a, uint64_t n, const uint8_t **mem, uint64_t *size) {
    if (!g_cur_pool_mem || a < (uint64_t)(uintptr_t)g_cur_pool_mem) return 0;
    const uint64_t off = a - (uint64_t)(uintptr_t)g_cur_pool_mem;
    if (off > g_cur_pool_size || n > g_cur_pool_size - off) return 0;
    if (mem) *mem = g_cur_pool_mem;
    if (size) *size = g_cur_pool_size;
    return 1;
}
uint64_t rp_sub_serial(void) { return g_sub_ser; }
uint64_t rp_sub_fence(void) { return g_sub_ser; }
int rp_fence_done(uint64_t f) { (void)f; return 1; }
nvn_gpu_cmd rp_xfer_cmd(uint64_t *last_sub) { (void)last_sub; return NULL; }
void rp_perf_add(int id, uint64_t v) { (void)id; (void)v; }
int rp_hot_own(void) { return 1; }
int rp_clear_buf_consume(uint64_t a, uint64_t n) { (void)a; (void)n; return 0; }

void nvn_gpu_caps_get(nvn_gpu_caps *out) { memset(out, 0, sizeof *out); }   // rp_buf.c mirror_make 建镜像失败时读上限报原因（#3009 起该路径可达）
nvn_gpu_rc nvn_gpu_buf_create(uint64_t bytes, int mem, const void *init, nvn_gpu_buf *out, nvn_gpu_err *err) {
    (void)mem; (void)err;
    struct nvn_gpu_buf_s *b = calloc(1, sizeof *b);
    b->mem = calloc(1, (size_t)bytes);
    b->size = bytes;
    if (init) memcpy(b->mem, init, (size_t)bytes);
    *out = b;
    return (nvn_gpu_rc){NVN_GPU_OK};
}
void nvn_gpu_buf_release(nvn_gpu_buf b, nvn_gpu_retired_fn retired, void *user) {
    if (retired) retired(user);
    if (!b) return;
    free(b->mem);
    free(b);
}
uint8_t *nvn_gpu_buf_cpu(nvn_gpu_buf b) { return b ? b->mem : NULL; }
void nvn_gpu_buf_write(nvn_gpu_cmd c, nvn_gpu_buf b, uint64_t off, const void *src, uint64_t bytes) {
    (void)c;
    if (b && src && off + bytes <= b->size) memcpy(b->mem + off, src, (size_t)bytes);
}

// 统计 rp_buf.c 对 nvn_dirty_page_armed 与 nvn_dirty_protect_armed 的真实调用
static int wrap_dirty_page_armed(const void *span, const void *addr);
int wrap_dirty_protect_armed(const void *addr, size_t len) __attribute__((weak));

#define nvn_dirty_page_armed wrap_dirty_page_armed
#define nvn_dirty_protect_armed wrap_dirty_protect_armed
#include "rp_buf.c"
#undef nvn_dirty_page_armed
#undef nvn_dirty_protect_armed
static int wrap_dirty_page_armed(const void *span, const void *addr) {
    g_page_armed_calls++;
    return nvn_dirty_page_armed(span, addr);
}
int wrap_dirty_protect_armed(const void *addr, size_t len) {
    g_protect_armed_calls++;
    int r = nvn_dirty_protect_armed(addr, len);
    if (r && addr == g_prep_after_arm) {
        // 写线程刚解除保护并推进页代号，实际存储等第一轮拷贝读完再做。
        g_dirty_prep_hook(g_prep_after_arm, 1);
        g_prep_after_arm = NULL;
    }
    return g_force_protect_armed_zero ? 0 : r;
}
uint64_t rp_pool_mirror_epoch(const uint8_t *mem, uint64_t size) { (void)mem; (void)size; return 1; }
int rp_pass_is_open(void) { return 0; }

static unsigned g_pass = 0, g_fail = 0;
static void check(int cond, const char *msg) {
    if (cond) {
        g_pass++;
    } else {
        g_fail++;
        printf("【红】%s\n", msg);
    }
}

static void sleep_ms(int ms) {
    struct timespec ts = {0, (long)ms * 1000000L};
    nanosleep(&ts, NULL);
}

// ---- 并发 PG_BUSY 竞态钩子 ----
static uint8_t *g_race_mem = NULL;
static size_t g_race_pg = 0;
static _Atomic int g_race_park = 0, g_race_parked = 0, g_race_release = 0;
static _Atomic int g_mp_hook_calls = 0;
static _Atomic int g_mp_fail_next = 0;

static int test_mp_hook(void *addr, size_t len, int prot) {
    atomic_fetch_add(&g_mp_hook_calls, 1);
    if (atomic_exchange(&g_mp_fail_next, 0)) {
        errno = ENOMEM;
        return -1;
    }
    if (prot == PROT_READ && g_race_mem && (uint8_t *)addr == g_race_mem + 2 * g_race_pg &&
        len == g_race_pg && atomic_load(&g_race_park)) {
        atomic_store(&g_race_parked, 1);
        while (!atomic_load(&g_race_release)) sleep_ms(1);
    }
    return 0;
}

static void *t_hold_busy(void *unused) {
    (void)unused;
    (void)nvn_dirty_protect_armed(g_race_mem + 2 * g_race_pg, g_race_pg);
    return NULL;
}

// 1. nvn_dirty_protect_armed 直接测试：新页/已锁/部分已锁/并发 PG_BUSY/未跟踪/失败
static void test_dirty_protect_armed_core(void) {
    const size_t pg = nvn_dirty_page_size();
    g_race_pg = pg;
    const size_t np = 64;
    uint8_t *m = mmap(NULL, np * pg, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    check(m != MAP_FAILED, "mmap 64 页成功");

    nvn_dirty_reset_session();
    nvn_dirty_set_chunk_pages(0);
    nvn_dirty_log_configure(1);
    nvn_dirty_add_range(m, np * pg);
    nvn_dirty_mp_hook = test_mp_hook;

    // 1a. 未跟踪地址必须返回 0
    uint8_t stack_buf[64] = {0};
    check(nvn_dirty_protect_armed(stack_buf, sizeof stack_buf) == 0, "未跟踪地址 protect_armed 返回 0");

    // 1b. 全新 PG_NONE 区间：1 次 mprotect，返回 1
    atomic_store(&g_mp_hook_calls, 0);
    int r1 = nvn_dirty_protect_armed(m, 32 * pg);
    check(r1 == 1, "首次保护 0..31 返回 1");
    check(atomic_load(&g_mp_hook_calls) == 1, "首次保护 0..31 仅 1 次 mprotect");

    // 1c. 再次保护已 PG_PROT 区间：0 次 mprotect，仍返回 1
    atomic_store(&g_mp_hook_calls, 0);
    int r2 = nvn_dirty_protect_armed(m, 32 * pg);
    check(r2 == 1, "已保护 0..31 再次 protect_armed 返回 1");
    check(atomic_load(&g_mp_hook_calls) == 0, "已保护 0..31 不触发任何 mprotect");

    // 1d. 部分已锁区间 [0..63]（0..31 已 PROT，32..63 为 NONE）：仅对 32..63 发 1 次 mprotect，返回 1
    atomic_store(&g_mp_hook_calls, 0);
    int r3 = nvn_dirty_protect_armed(m, 64 * pg);
    check(r3 == 1, "部分已锁区间 0..63 返回 1");
    check(atomic_load(&g_mp_hook_calls) == 1, "部分已锁区间仅对未保护缺口发 1 次 mprotect");
    const void *sp = nvn_dirty_span(m, np * pg);
    check(sp && nvn_dirty_page_armed(sp, m + 63 * pg) == 1, "末页已落锁 PG_PROT");

    // 1e. 并发 PG_BUSY 竞态：先把第 2 页解保护到 PG_NONE，线程 T2 把第 2 页停在 PG_BUSY，
    //     主线程对 [0..7] 调 nvn_dirty_protect_armed → 必须返回 0！
    g_dirty_prep_hook(m + 2 * pg, pg);
    g_race_mem = m;
    atomic_store(&g_race_park, 1);
    atomic_store(&g_race_parked, 0);
    atomic_store(&g_race_release, 0);
    pthread_t th;
    check(pthread_create(&th, NULL, t_hold_busy, NULL) == 0, "创建 PG_BUSY 竞态线程");
    while (!atomic_load(&g_race_parked)) sleep_ms(1);

    int r_busy = nvn_dirty_protect_armed(m, 8 * pg);
    check(r_busy == 0, "并发 PG_BUSY 竞态期间 protect_armed 必须返回 0");

    atomic_store(&g_race_release, 1);
    pthread_join(th, NULL);
    atomic_store(&g_race_park, 0);
    g_race_mem = NULL;
    // 竞态结束后再次调用：全部已 PG_PROT，必须返回 1
    check(nvn_dirty_protect_armed(m, 8 * pg) == 1, "PG_BUSY 释放后 protect_armed 恢复返回 1");

    nvn_dirty_mp_hook = NULL;
    nvn_dirty_remove_range(m);
    nvn_dirty_reset_session();
    munmap(m, np * pg);
}

// 1f. 不可逆 mprotect 失败测试（设置全局 g_track_unreliable=1，放最后执行）
static void test_dirty_protect_armed_mprotect_fail(void) {
    const size_t pg = nvn_dirty_page_size();
    const size_t np = 16;
    uint8_t *m = mmap(NULL, np * pg, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    check(m != MAP_FAILED, "mmap 16 页测 mprotect 失败成功");
    nvn_dirty_reset_session();
    nvn_dirty_set_chunk_pages(0);
    nvn_dirty_add_range(m, np * pg);
    nvn_dirty_mp_hook = test_mp_hook;
    atomic_store(&g_mp_fail_next, 1);
    int r_fail = nvn_dirty_protect_armed(m, 4 * pg);
    check(r_fail == 0, "mprotect 失败时 protect_armed 必须返回 0");
    check(nvn_dirty_tracking_unreliable() == 1, "mprotect 失败后必须标跟踪不可靠");
    nvn_dirty_mp_hook = NULL;
    nvn_dirty_remove_range(m);
    nvn_dirty_reset_session();
    munmap(m, np * pg);
}

// 2. rp_buf.c resolve_log() 整字快清 + stale_sum 一致性 + 开关=0 回退 + all_armed=0 回退
static void test_rp_buf_fast_clear_and_fallback(void) {
    const size_t pg = nvn_dirty_page_size();
    const size_t np = 260; // 跨越 4 个 64 页字 + 末字 4 页（words = 5）
    uint8_t *pool = mmap(NULL, np * pg, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    check(pool != MAP_FAILED, "mmap 260 页池成功");
    for (size_t i = 0; i < np; i++) memset(pool + i * pg, (int)(0x20 + (i & 0x7f)), pg);

    // 2a. nvk_dirty_fast_clear=1：非 64 页对齐首尾字 + 整中间字批量清零 + 保留范围外旧位
    rp_buf_reset();
    nvn_dirty_reset_session();
    nvn_dirty_set_chunk_pages(0);
    check(nvn_dirty_log_configure(1) == 1, "开启脏页追加日志");
    nvn_dirty_add_range(pool, np * pg);
    nvn_dirty_mp_hook = test_mp_hook;
    g_cur_pool_mem = pool;
    g_cur_pool_size = (uint64_t)np * pg;
    g_flag_fast_clear = 1;
    g_force_protect_armed_zero = 0;
    g_sub_ser = 10;

    // 首次解析建镜像（全部 260 页初始 stale=1）；先解析 [3..130]：
    //   字 0：位 0..2 留在外，位 3..63 清零 → stale[0] == 0x7，stale_sum[0] bit 0 仍为 1
    //   字 1：位 64..127 全清 → stale[1] == 0，stale_sum[0] bit 1 必须清为 0！
    //   字 2：位 128..130 清零，位 131..191 仍为 1 → stale[2] == ~0x7ull，stale_sum[0] bit 2 仍为 1
    g_page_armed_calls = 0;
    g_protect_armed_calls = 0;
    nvn_gpu_buf buf = NULL;
    uint64_t off = 0;
    check(rp_buf_resolve(NULL, (uintptr_t)(pool + 3 * pg), 128 * pg, &buf, &off) == 1, "fast_clear=1 解析 [3..130] 成功");
    check(g_protect_armed_calls > 0, "fast_clear=1 调用了 nvn_dirty_protect_armed");
    check(g_page_armed_calls == 0, "fast_clear=1 all_armed=1 时逐页 nvn_dirty_page_armed 调用 == 0");

    uint64_t k = (uint64_t)(uintptr_t)pool;
    struct shadow *s = nvn_hm_get(&g_shadow, &k);
    check(s != NULL && s->m[0].path == MP_LOG && s->m[0].stale != NULL, "池镜像已走日志路径");
    if (!s || !s->m[0].stale) return;
    struct mirror *m = &s->m[0];
    check(m->stale[0] == 0x7ull, "字 0 非对齐首掩码精确保留位 0..2（stale[0]==0x7）");
    check((m->stale_sum[0] & (1ull << 0)) != 0, "字 0 仍有旧位时 stale_sum bit 0 保持 1");
    check(m->stale[1] == 0ull, "字 1 整字 64..127 全部清零");
    check((m->stale_sum[0] & (1ull << 1)) == 0, "字 1 清零后 stale_sum bit 1 精确清零");
    check(m->stale[2] == ~0x7ull, "字 2 非对齐尾掩码精确清位 128..130 且保留 131..191");
    check((m->stale_sum[0] & (1ull << 2)) != 0, "字 2 仍有旧位时 stale_sum bit 2 保持 1");
    check(m->stale[3] == ~0ull && m->stale[4] == 0xfull, "字 3/4 未触及页保持原旧位");
    // 字节级镜像等价校验
    check(memcmp(buf->mem + 3 * pg, pool + 3 * pg, 128 * pg) == 0, "fast_clear=1 镜像字节与池完全一致");

    // 再解析 [0..2]：把字 0 剩余位 0..2 清空 → stale[0]==0 且 stale_sum bit 0 必须变 0
    g_page_armed_calls = 0;
    check(rp_buf_resolve(NULL, (uintptr_t)pool, 3 * pg, &buf, &off) == 1, "解析 [0..2] 清空字 0");
    check(g_page_armed_calls == 0, "解析 [0..2] 同样 0 次逐页 nvn_dirty_page_armed");
    check(m->stale[0] == 0ull && (m->stale_sum[0] & 1ull) == 0, "字 0 清空后 stale_sum bit 0 精确清零");

    // 2b. nvk_dirty_fast_clear=0 开关必须精确回退逐页核对路径（调用 nvn_dirty_page_armed）
    g_flag_fast_clear = 0;
    rp_buf_dirty_fast_clear_reset_for_test();
    g_page_armed_calls = 0;
    g_protect_armed_calls = 0;
    check(rp_buf_resolve(NULL, (uintptr_t)(pool + 192 * pg), 68 * pg, &buf, &off) == 1, "fast_clear=0 解析 [192..259] 成功");
    check(g_protect_armed_calls == 0, "fast_clear=0 不走 nvn_dirty_protect_armed");
    check(g_page_armed_calls == 68, "fast_clear=0 精确回退逐页 nvn_dirty_page_armed（68 次）");
    check(m->stale[3] == 0ull && m->stale[4] == 0ull, "fast_clear=0 清空字 3/4");
    check((m->stale_sum[0] & ((1ull << 3) | (1ull << 4))) == 0, "fast_clear=0 精确更新 stale_sum");
    check(memcmp(buf->mem + 192 * pg, pool + 192 * pg, 68 * pg) == 0, "fast_clear=0 镜像字节等价");

    // 2c. all_armed=0 回退：先解保护页 135 使之写后保持未落锁，再强迫 protect_armed 返回 0 →
    //     必须走逐页回退、已落锁页清位、未落锁页留旧且推进 rp_buf_epoch()
    g_flag_fast_clear = 1;
    rp_buf_dirty_fast_clear_reset_for_test();
    g_force_protect_armed_zero = 1;
    // 在 hook 中让页 135 的 mprotect 失败前先测试普通 all_armed=0 路径（页实际都落锁，但走逐页回退）
    g_page_armed_calls = 0;
    check(rp_buf_resolve(NULL, (uintptr_t)(pool + 131 * pg), 10 * pg, &buf, &off) == 1, "all_armed=0 逐页回退解析成功");
    check(g_page_armed_calls == 10, "all_armed=0 时回退逐页 nvn_dirty_page_armed（10 次）");

    // 真未落锁页场景：对页 145 注入 mprotect 失败 → protect_armed 返回 0，page_armed 返回 0，
    // 必须保留 stale 位 145 且推进 rp_buf_epoch()！
    g_force_protect_armed_zero = 0;
    const uint64_t ep0 = rp_buf_epoch();
    atomic_store(&g_mp_fail_next, 1);
    check(rp_buf_resolve(NULL, (uintptr_t)(pool + 145 * pg), pg, &buf, &off) == 1, "mprotect 失败时仍完成本次同步");
    check((m->stale[145 >> 6] >> (145 & 63) & 1) == 1, "未落锁页 145 必须保留 stale=1 不清位");
    check(rp_buf_epoch() > ep0, "未落锁页 145 必须推进 rp_buf_epoch()");

    nvn_dirty_mp_hook = NULL;
    rp_buf_reset();
    nvn_dirty_remove_range(pool);
    nvn_dirty_reset_session();
    munmap(pool, np * pg);
}

// 关日志，直接检验逐页代号能否识别保护完成、镜像取样之间开始的写，避免追加日志替它补传。
static void test_write_after_protect(void) {
    const size_t pg = nvn_dirty_page_size();
    uint8_t *pool = mmap(NULL, pg, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    check(pool != MAP_FAILED, "mmap 保护后写入测试页成功");
    if (pool == MAP_FAILED) return;
    rp_buf_reset();
    nvn_dirty_reset_session();
    nvn_dirty_set_chunk_pages(0);
    nvn_dirty_add_range(pool, pg);
    g_cur_pool_mem = pool;
    g_cur_pool_size = pg;
    g_flag_dirtylog = 0;
    g_flag_fast_clear = 1;
    rp_buf_dirty_fast_clear_reset_for_test();
    g_sub_ser++;
    g_page_armed_calls = 0;
    pool[0] = 0xa1;
    g_prep_after_arm = pool;
    const uint64_t before = nvn_dirty_now();
    nvn_gpu_buf buf = NULL;
    uint64_t off = 0;
    check(rp_buf_resolve(NULL, (uintptr_t)pool, pg, &buf, &off) && buf && buf->mem[0] == 0xa1,
          "写前准备与实际存储之间，镜像先读到 A");
    check(!g_prep_after_arm && nvn_dirty_now() > before && !g_page_armed_calls,
          "整段保护成功后写代号已推进且未逐页复核");
    if (!g_prep_after_arm) {
        pool[0] = 0xb2;
        g_sub_ser++;
        check(rp_buf_resolve(NULL, (uintptr_t)pool, pg, &buf, &off) && buf && buf->mem[0] == 0xb2,
              "保护后开始的写不能被同步代号吞掉，第二轮镜像必须读到 B");
    }
    g_prep_after_arm = NULL;
    g_flag_dirtylog = 1;
    rp_buf_reset();
    nvn_dirty_remove_range(pool);
    nvn_dirty_reset_session();
    munmap(pool, pg);
}

// 3. 长帧写保护诊断行 rp_hitch_mp_line + nvn_dirty_mp_stats 增量校验
static void test_hitch_mp_line(void) {
    char line[160];
    int n = rp_hitch_mp_line(line, sizeof line, 312ull, 4096ull, 5430000ull);
    check(n > 0 && (size_t)n < sizeof line, "rp_hitch_mp_line 返回有效长度");
    check(strcmp(line, "长帧写保护：mp_n=312 mp_pg=4096 mp_ms=5.43") == 0, "rp_hitch_mp_line 格式精确匹配");

    const size_t pg = nvn_dirty_page_size();
    uint8_t *m = mmap(NULL, 4 * pg, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    check(m != MAP_FAILED, "mmap 4 页测 mp_stats 成功");
    nvn_dirty_reset_session();
    nvn_dirty_set_chunk_pages(0);
    nvn_dirty_add_range(m, 4 * pg);
    uint64_t c0 = 0, p0 = 0, ns0 = 0, c1 = 0, p1 = 0, ns1 = 0;
    nvn_dirty_mp_stats(&c0, &p0, &ns0);
    check(nvn_dirty_protect_armed(m, 4 * pg) == 1, "mp_stats 真实 mprotect 成功");
    nvn_dirty_mp_stats(&c1, &p1, &ns1);
    check(c1 == c0 + 1 && p1 == p0 + 4, "nvn_dirty_mp_stats 精确记录 +1 次 / +4 页");
    nvn_dirty_remove_range(m);
    nvn_dirty_reset_session();
    munmap(m, 4 * pg);
}

int main(void) {
    test_dirty_protect_armed_core();
    test_hitch_mp_line();
    test_write_after_protect();
    test_rp_buf_fast_clear_and_fallback();
    test_dirty_protect_armed_mprotect_fail();
    printf("%s t_dirty_fast_clear：%u 项绿、%u 项红\n", g_fail ? "✗" : "✓", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
