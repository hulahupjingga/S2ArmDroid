// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors

// 测生产 rp_buf.c 的 resolve_log() 跨 64 页字合并连续脏区间：
//   1. 跨多 64 页字（200 页 = 4 字）合并计数 == 1（mprotect / mirror_upload / cold_host_write 各 1 次），镜像字节等价；
//   2. 间隔干净页（字内与跨汇总字）正确分段，绝不桥接、不保护、不覆盖干净页；
//   3. 首尾非 64 页对齐裁剪精确（区间外脏页保持旧状态，后续解析仅补传外侧页）；
//   4. 跨字合并段内某页未落保护（nvn_dirty_page_armed==0）留旧并推进 rp_buf_epoch()；
//   5. 跨字合并段内 GPU 写覆盖页跳过同步且按 k>>6 精确查 stale（抓「误查 run_hi>>6 单字」变异）；
//   6. 超过单次合并上限（5000 页 > RP_BUF_LOG_RUN_MAX_PAGES=4096）正确按上限分段且字节等价；
//   7. 脏页追加日志分两段报出跨字相邻页时，仍合并成 1 次同步。
#ifndef BUF_COALESCE_SOURCE
#define BUF_COALESCE_SOURCE "rp_buf.c"
#endif
#define S2A_GPU_LAND_TEST 1
#include BUF_COALESCE_SOURCE

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    PAGE = 4096,
    POOL_PAGES = 5200,
    POOL_BYTES = POOL_PAGES * PAGE,
    MAX_RUNS = 256,
    MAX_EVENTS = 32,
};

struct span_rec { uint64_t off, len; };

static uint8_t *g_pool;
static size_t g_pool_bytes;
static uint64_t g_dirty_clock = 1;
static uint64_t g_sub_ser = 1;
static uint64_t g_sub_f = 1;

static struct span_rec g_prot[MAX_RUNS];
static unsigned g_nprot;
static struct span_rec g_upload[MAX_RUNS];
static unsigned g_nupload;
static struct span_rec g_cold[MAX_RUNS];
static unsigned g_ncold;

static int64_t g_unarmed_page = -1;
static int g_fast_arm;
static int g_no_upload, g_check_landing, g_compat_m2;
static uint64_t g_armed_calls;
static uint64_t g_armed_checked_page_hit;
static int64_t g_armed_watch_page = -1;

static struct span_rec g_log_ev[MAX_EVENTS];
static unsigned g_nlog_ev;

static unsigned g_pass, g_fail;

static void check(int ok, const char *why) {
    if (ok) { g_pass++; return; }
    g_fail++;
    fprintf(stderr, "【红】%s\n", why);
    printf("【红】%s\n", why);
}

static void reset_rec(void) {
    g_nprot = 0;
    g_nupload = 0;
    g_ncold = 0;
    g_armed_calls = 0;
    g_armed_checked_page_hit = 0;
}

static void queue_log_pages(uint64_t p0, uint64_t p1) {
    check(g_nlog_ev < MAX_EVENTS, "日志事件槽充足");
    g_log_ev[g_nlog_ev++] = (struct span_rec){p0 * PAGE, (p1 - p0 + 1) * PAGE};
}

static void fill_page_pattern(uint64_t p, uint8_t tag) {
    uint8_t *dst = g_pool + p * PAGE;
    for (size_t i = 0; i < PAGE; i++) dst[i] = (uint8_t)((p * 131u + i * 17u + tag) & 0xffu);
}

static int verify_mirror_page(const uint8_t *mirror, uint64_t p) {
    return memcmp(mirror + p * PAGE, g_pool + p * PAGE, PAGE) == 0;
}

// ---- 最小宿主替身 ----
size_t nvn_dirty_page_size(void) { return PAGE; }
const void *nvn_dirty_span(const void *addr, size_t len) {
    const uintptr_t base = (uintptr_t)g_pool;
    const uintptr_t a = (uintptr_t)addr;
    if (!g_pool || a < base || a - base >= g_pool_bytes || len > g_pool_bytes - (a - base)) return NULL;
    return (const void *)1;
}
int nvn_dirty_tracked(const void *addr, size_t len) { return nvn_dirty_span(addr, len) != NULL; }
int nvn_dirty_log_open(const void *span, uint64_t *id, uint64_t *cur) {
    (void)span;
    *id = 1;
    *cur = 0;
    return 1;
}
int nvn_dirty_log_read(const void *span, uint64_t id, uint64_t *cur,
                       void (*fn)(void *user, uintptr_t a, uintptr_t b), void *user) {
    (void)span; (void)id;
    for (unsigned i = 0; i < g_nlog_ev; i++) {
        const uintptr_t a = (uintptr_t)g_pool + (uintptr_t)g_log_ev[i].off;
        fn(user, a, a + (uintptr_t)g_log_ev[i].len);
        (*cur)++;
    }
    g_nlog_ev = 0;
    return 1;
}
void nvn_dirty_protect(const void *addr, size_t len) {
    if (g_nprot < MAX_RUNS) {
        g_prot[g_nprot++] = (struct span_rec){(uint64_t)((uintptr_t)addr - (uintptr_t)g_pool), len};
    }
}
int nvn_dirty_protect_armed(const void *addr, size_t len) {
    nvn_dirty_protect(addr, len);
    const int64_t first = ((const uint8_t *)addr - g_pool) / PAGE;
    return g_fast_arm && (g_unarmed_page < first || g_unarmed_page >= first + (int64_t)(len / PAGE));
}
int nvn_dirty_page_armed(const void *span, const void *addr) {
    (void)span;
    const int64_t pg = (int64_t)(((uintptr_t)addr - (uintptr_t)g_pool) / PAGE);
    g_armed_calls++;
    if (pg == g_armed_watch_page) g_armed_checked_page_hit++;
    return pg != g_unarmed_page;
}
uint64_t nvn_dirty_now(void) { return ++g_dirty_clock; }
uint64_t nvn_dirty_mapping_generation(void) { return 1; }
int nvn_dirty_tracking_unreliable(void) { return 0; }
long nvn_dirty_page_gens(const void *span, const void *addr, size_t len, uint64_t *gens, size_t n) {
    (void)span; (void)addr; (void)len; (void)gens; (void)n;
    return -1;
}
int nvn_dirty_since(const void *addr, size_t len, uint64_t stamp) {
    (void)addr; (void)len; (void)stamp;
    return 0;
}
long nvn_dirty_written_pages(const void *span, const void *addr, size_t len, uint64_t stamp,
                             uint64_t *bits, size_t nbits) {
    (void)span; (void)addr; (void)len; (void)stamp; (void)bits; (void)nbits;
    return 0;
}
int nvn_plat_flag(const char *name, int dflt) {
    if (!strcmp(name, "nvk_buf_dirtylog")) return 1;
    if (!strcmp(name, "nvk_land_noresync")) return 1;
    if (!strcmp(name, "nvk_mirror_no_direct")) return 0;
    if (!strcmp(name, "nvk_gwp_seq")) return 0;
    if (!strcmp(name, "nvk_mirror2_max_mb")) return g_compat_m2 ? 0 : dflt;
    return dflt;
}
void nvn_plat_log(int level, const char *cls, const char *msg) {
    (void)cls;
    if (level == NVN_PLAT_LOG_RED) check(0, msg);
}
uint64_t nvn_unimpl(const char *cls, const char *name, const void *site) {
    (void)cls; (void)site;
    check(0, name);
    return 0;
}
void rp_perf_add(int index, uint64_t value) { (void)index; (void)value; }
uint64_t rp_sub_serial(void) { return g_sub_ser; }
uint64_t rp_sub_fence(void) { return g_sub_f; }
int rp_fence_done(uint64_t f) { (void)f; return 1; }
int rp_pass_is_open(void) { return 0; }
uint64_t rp_pool_mirror_epoch(const uint8_t *mem, uint64_t size) { (void)mem; (void)size; return 1; }
nvn_gpu_cmd rp_xfer_cmd(uint64_t *last) { (void)last; return g_no_upload ? NULL : (nvn_gpu_cmd)(uintptr_t)0x1; }
int rp_pool_find(uint64_t addr, uint64_t len, const uint8_t **mem, uint64_t *size) {
    const uintptr_t base = (uintptr_t)g_pool;
    if (!g_pool || !len || addr < base || addr - base >= g_pool_bytes || len > g_pool_bytes - (addr - base)) return 0;
    if (mem) *mem = g_pool;
    if (size) *size = g_pool_bytes;
    return 1;
}
nvn_gpu_rc nvn_gpu_buf_create(uint64_t bytes, int mem, const void *init, nvn_gpu_buf *out, nvn_gpu_err *err) {
    (void)mem; (void)err;
    uint8_t *p = calloc(1, (size_t)bytes);
    if (!p) return (nvn_gpu_rc){NVN_GPU_E_OOM};
    if (init) memcpy(p, init, (size_t)bytes);
    *out = (nvn_gpu_buf)p;
    return (nvn_gpu_rc){NVN_GPU_OK};
}
void nvn_gpu_buf_release(nvn_gpu_buf buf, nvn_gpu_retired_fn retired, void *user) {
    (void)retired; (void)user;
    free(buf);
}
uint8_t *nvn_gpu_buf_cpu(nvn_gpu_buf buf) { return (uint8_t *)buf; }
void nvn_gpu_caps_get(nvn_gpu_caps *caps) { memset(caps, 0, sizeof *caps); }
void nvn_gpu_copy_buf(nvn_gpu_cmd cmd, nvn_gpu_buf src, uint64_t soff, nvn_gpu_buf dst, uint64_t doff, uint64_t bytes) {   // 跨对象拷贝（rp_buf.c xo_scan）：本夹具不设别名，走不到；照宿主内存拷
    (void)cmd;
    memmove((uint8_t *)dst + doff, (const uint8_t *)src + soff, (size_t)bytes);
}
void nvn_gpu_buf_write(nvn_gpu_cmd cmd, nvn_gpu_buf dst, uint64_t off, const void *src, uint64_t bytes) {
    (void)cmd;
    memcpy((uint8_t *)dst + off, src, (size_t)bytes);
}
void nvn_gpu_buf_mirror_track(nvn_gpu_buf b, nvn_gpu_mirror_snapshot_fn snapshot, const void *user) {
    (void)b; (void)snapshot; (void)user;
}
int nvn_gpu_buf_mirror_upload(nvn_gpu_buf b, uint64_t off, const void *src, uint64_t bytes) {
    if (g_no_upload) return 0;
    memcpy((uint8_t *)b + off, src, (size_t)bytes);
    if (g_nupload < MAX_RUNS) g_upload[g_nupload++] = (struct span_rec){off, bytes};
    return 1;
}
void nvn_vk_cold_mirror_track(nvn_gpu_buf b) { (void)b; }
void nvn_vk_cold_mirror_host_write(nvn_gpu_buf b, uint64_t off, uint64_t bytes) {
    (void)b;
    if (g_ncold < MAX_RUNS) g_cold[g_ncold++] = (struct span_rec){off, bytes};
}

static void reset_session(size_t npages) {
    rp_buf_reset();
    free(g_pool);
    g_pool_bytes = npages * PAGE;
    check(posix_memalign((void **)&g_pool, PAGE, g_pool_bytes) == 0, "页对齐分配测试池");
    memset(g_pool, 0, g_pool_bytes);
    for (size_t p = 0; p < npages; p++) fill_page_pattern(p, 1);
    g_unarmed_page = -1;
    g_fast_arm = 0;
    g_armed_watch_page = -1;
    g_nlog_ev = 0;
    g_sub_ser++;
    g_sub_f++;
    reset_rec();
}

// 用例 1：跨 4 个 64 页字（200 页连续脏）合并成 1 次同步
static void test_cross_word_coalesce(void) {
    reset_session(256);
    nvn_gpu_buf buf = NULL; uint64_t off = 0;
    check(rp_buf_resolve(NULL, (uintptr_t)g_pool, 200u * PAGE, &buf, &off), "跨 4 字首次解析成功");
    check(buf != NULL && off == 0, "跨 4 字镜像与偏移正确");
    check(g_nprot == 1, "跨 4 字 200 页合并后 mprotect 计数 == 1");
    check(g_nupload == 1, "跨 4 字 200 页合并后 mirror_upload 计数 == 1");
    check(g_ncold == 1, "跨 4 字 200 页合并后 cold_host_write 计数 == 1");
    check(g_prot[0].off == 0 && g_prot[0].len == 200u * PAGE, "跨 4 字同步范围精确覆盖 [0, 200*PAGE)");
    int eq = 1;
    for (uint64_t p = 0; p < 200; p++) if (!verify_mirror_page((const uint8_t *)buf, p)) { eq = 0; break; }
    check(eq, "跨 4 字合并后 200 页镜像字节全部等价");
    // 再次解析同一区间：应全部干净、0 次同步
    reset_rec();
    check(rp_buf_resolve(NULL, (uintptr_t)g_pool, 200u * PAGE, &buf, &off), "跨 4 字二次解析成功");
    check(g_nprot == 0 && g_nupload == 0, "跨 4 字清旧位后二次解析走 0 同步快路");
}

// 用例 2：间隔干净页正确分段（字内间隔 + 跨 4096 页汇总跳过），绝不桥接干净页
static void test_clean_gap_splits(void) {
    reset_session(4400);
    nvn_gpu_buf buf = NULL; uint64_t off = 0;
    // 先把全池同步干净
    check(rp_buf_resolve(NULL, (uintptr_t)g_pool, 4400u * PAGE, &buf, &off), "预清池成功");
    // 往干净间隙页 71 的镜像里埋哨兵值，若误桥接同步会被覆写
    uint8_t *mirror = (uint8_t *)buf;
    mirror[71u * PAGE + 13] ^= 0x5Au;
    const uint8_t sentinel = mirror[71u * PAGE + 13];
    // 脏页：[10..70]、干净页 71、脏页 [72..140]，再隔 >64 个全干净字后脏页 [4250..4320]
    for (uint64_t p = 10; p <= 70; p++) fill_page_pattern(p, 2);
    for (uint64_t p = 72; p <= 140; p++) fill_page_pattern(p, 2);
    for (uint64_t p = 4250; p <= 4320; p++) fill_page_pattern(p, 2);
    queue_log_pages(10, 70);
    queue_log_pages(72, 140);
    queue_log_pages(4250, 4320);
    reset_rec();
    g_sub_ser++;
    check(rp_buf_resolve(NULL, (uintptr_t)g_pool, 4400u * PAGE, &buf, &off), "带间隙解析成功");
    check(g_nprot == 3 && g_nupload == 3, "两处间隙将 3 段跨字脏区间精确分成 3 次同步");
    check(g_prot[0].off == 10u * PAGE && g_prot[0].len == 61u * PAGE, "间隙第 1 段精确为 [10..70]");
    check(g_prot[1].off == 72u * PAGE && g_prot[1].len == 69u * PAGE, "间隙第 2 段精确为 [72..140]");
    check(g_prot[2].off == 4250u * PAGE && g_prot[2].len == 71u * PAGE, "汇总跳过后第 3 段精确为 [4250..4320]");
    check(mirror[71u * PAGE + 13] == sentinel, "干净间隙页 71 未被桥接同步覆写");
    check(verify_mirror_page(mirror, 10) && verify_mirror_page(mirror, 70) &&
          verify_mirror_page(mirror, 72) && verify_mirror_page(mirror, 140) &&
          verify_mirror_page(mirror, 4250) && verify_mirror_page(mirror, 4320),
          "间隙三段镜像字节全部更新");
}

// 用例 3：首尾非 64 页对齐裁剪精确（区间外脏页保持旧）
static void test_partial_word_boundaries(void) {
    reset_session(256);
    nvn_gpu_buf buf = NULL; uint64_t off = 0;
    // 只解析 [17..145]（跨字 0/1/2，首尾都不齐 64）
    check(rp_buf_resolve(NULL, (uintptr_t)(g_pool + 17u * PAGE), (145u - 17u + 1u) * PAGE, &buf, &off),
          "非对齐子区间解析成功");
    check(g_nprot == 1 && g_nupload == 1, "非对齐跨 3 字子区间合并成 1 次同步");
    check(g_prot[0].off == 17u * PAGE && g_prot[0].len == 129u * PAGE, "非对齐裁剪精确为 [17..145]");
    // 再解析整池 [0..255]：只应补传外侧两段 [0..16] 和 [146..255]
    reset_rec();
    g_sub_ser++;
    check(rp_buf_resolve(NULL, (uintptr_t)g_pool, 256u * PAGE, &buf, &off), "全池补传解析成功");
    check(g_nprot == 2, "外侧剩余两段补传精确为 2 次同步");
    check(g_prot[0].off == 0 && g_prot[0].len == 17u * PAGE, "左侧补传精确为 [0..16]");
    check(g_prot[1].off == 146u * PAGE && g_prot[1].len == 110u * PAGE, "右侧补传精确为 [146..255]");
}

// 用例 4：跨字合并段内某页未落保护（nvn_dirty_page_armed==0）留旧并推进 epoch
static void test_unarmed_page_in_coalesced_run(void) {
    reset_session(200);
    g_unarmed_page = 65;   // 落在第 1 个字，不在首字也不在尾字
    const uint64_t ep0 = rp_buf_epoch();
    nvn_gpu_buf buf = NULL; uint64_t off = 0;
    check(rp_buf_resolve(NULL, (uintptr_t)g_pool, 200u * PAGE, &buf, &off), "含未布防页的跨字解析成功");
    check(g_nprot == 1, "含未布防页的 200 页仍合并成 1 次同步");
    check(rp_buf_epoch() > ep0, "未布防页触发 ep_bump()");
    // 下一轮恢复布防并重解析：只应重传页 65 这 1 页
    g_unarmed_page = -1;
    reset_rec();
    g_sub_ser++;
    check(rp_buf_resolve(NULL, (uintptr_t)g_pool, 200u * PAGE, &buf, &off), "未布防页下一轮重解析成功");
    check(g_nprot == 1 && g_prot[0].off == 65u * PAGE && g_prot[0].len == PAGE,
          "未布防页 65 留旧且下一轮仅重传单页 65");
}

// 用例 5：跨字合并段内 GPU 写覆盖页跳过同步，且按 k>>6 查旧位（抓错查 run_hi>>6 单字的变异）
static void test_gpu_covered_page_in_coalesced_run(void) {
    reset_session(192);
    // 先登记 GPU 写覆盖精确页 64（字 1 的 bit 0）；页 128（字 2 的 bit 0）仍脏且不在 GPU 写内
    uint64_t key = 0;
    const uint64_t gw_id = rp_buf_gpu_write_note((uintptr_t)(g_pool + 64u * PAGE), PAGE, &key);
    check(gw_id != 0, "登记页 64 GPU 写成功");
    g_armed_watch_page = 64;
    g_unarmed_page = 64;   // 若 resolve_log_flush_run 误用 run_hi>>6 看到页 128 的 bit 0 为 1，就会误查页 64 并触发 ep_bump！
    const uint64_t ep0 = rp_buf_epoch();
    nvn_gpu_buf buf = NULL; uint64_t off = 0;
    check(rp_buf_resolve(NULL, (uintptr_t)g_pool, 160u * PAGE, &buf, &off), "含 GPU 覆盖页的跨字解析成功");
    // sync_run 把 [0..159] 按页 64 切成 [0..63] 和 [65..159] 两段 CPU 同步，跳过页 64
    check(g_nprot == 2, "GPU 覆盖页 64 跳过保护，拆成 [0..63] 与 [65..159] 两段");
    check(g_prot[0].off == 0 && g_prot[0].len == 64u * PAGE, "GPU 覆盖页前段为 [0..63]");
    check(g_prot[1].off == 65u * PAGE && g_prot[1].len == 95u * PAGE, "GPU 覆盖页后段为 [65..159]");
    check(g_armed_checked_page_hit == 0 && rp_buf_epoch() == ep0,
          "按 k>>6 精确查 stale：已被 sync_run 清旧的 GPU 覆盖页 64 不再查 armed/ep_bump");
    rp_buf_gpu_write_land(key, gw_id, 1);
}

// 页 64 由 GPU 整页覆盖，两侧分别走整段保护和逐页核验。交换两侧，已证子段都不能跟着重传。
static void test_mixed_armed_runs(void) {
    for (int page = 63; page <= 65; page += 2) {
        reset_session(67);
        g_fast_arm = 1;
        g_unarmed_page = page;
        uint64_t key = 0, off = 0;
        const uint64_t id = rp_buf_gpu_write_note((uintptr_t)(g_pool + 64 * PAGE), PAGE, &key);
        check(id != 0, "混合分段登记页 64 GPU 写成功");
        nvn_gpu_buf buf = NULL;
        const uintptr_t start = (uintptr_t)(g_pool + 62 * PAGE);
        check(rp_buf_resolve(NULL, start, 5 * PAGE, &buf, &off), "混合分段首次解析成功");
        check(g_nprot == 2 && g_nupload == 2 && g_armed_calls == 2 &&
              g_upload[0].off == 62 * PAGE && g_upload[0].len == 2 * PAGE &&
              g_upload[1].off == 65 * PAGE && g_upload[1].len == 2 * PAGE,
              "页 64 两侧各上传两页，仅含未布防页的一侧逐页核验");
        fill_page_pattern(page, 7);   // 未布防页的写没有日志
        g_unarmed_page = -1;
        reset_rec();
        g_sub_ser++;
        check(rp_buf_resolve(NULL, start, 5 * PAGE, &buf, &off), "混合分段再次解析成功");
        printf("mixed unarmed=%d protects=%u uploads=%u first=%llu+%llu\n", page, g_nprot, g_nupload,
               (unsigned long long)(g_upload[0].off / PAGE), (unsigned long long)(g_upload[0].len / PAGE));
        check(g_nprot == 1 && g_nupload == 1 && g_upload[0].off == (uint64_t)page * PAGE &&
              g_upload[0].len == PAGE && verify_mirror_page((const uint8_t *)buf, page),
              "混合分段只重传未布防页，不重传整段已布防的另一侧");
        rp_buf_gpu_write_land(key, id, 1);
    }
}

void rp_test_pool_gone(void) {}
void rp_test_land_copy(void *dst, const void *src, size_t len) {
    if (g_check_landing == 1) {
        g_check_landing = 0;
        nvn_gpu_buf buf = NULL, buf2 = NULL;
        const uint64_t runs0 = g_sync_runs;
        check(rp_buf_resolve(NULL, (uintptr_t)g_pool, PAGE, &buf, NULL), "部分页写回期间首次解析成功");
        check(g_sync_runs == runs0 + 1, "部分页写回期间首次解析同步一次");
        check(rp_buf_resolve(NULL, (uintptr_t)g_pool, PAGE, &buf2, NULL), "部分页写回期间重复解析成功");
        check(g_sync_runs == runs0 + 1 && buf2 == buf, "部分页写回窗口内重复解析不再重复同步");
        check(!g_nupload && buf && ((uint8_t *)buf)[0] == g_pool[0] && ((uint8_t *)buf)[32] == 0,
              "写回期间只录入相邻 CPU 字节，不直写或覆盖 GPU 区间");
    } else if (g_check_landing == 2) {
        g_check_landing = 0;
        nvn_gpu_buf buf1 = NULL;
        // 兼容档（nvk_mirror2_max_mb=0）下切到另一份镜像 m[1]，在写回窗口内解析同页非重叠区 [0,16) 并清旧位
        check(rp_buf_resolve(NULL, (uintptr_t)g_pool, 16, &buf1, NULL), "兼容档写回期间另一份镜像解析成功");
        check(buf1 && ((uint8_t *)buf1)[32] == 0, "兼容档写回期间另一份镜像尚无落地 GPU 字节");
    }
    memcpy(dst, src, len);
}

static void test_incomplete_upload(void) {
    // 1) 默认档：写回窗口内连续解析两次，只同步一次（不因 landing 重复置旧）
    g_compat_m2 = 0;
    reset_session(1);
    g_fast_arm = 1;
    g_check_landing = 1;
    uint64_t key = 0;
    uint64_t id = rp_buf_gpu_write_note((uintptr_t)(g_pool + 32), 16, &key);
    const uint8_t staged[16] = {0xab};
    rp_buf_gpu_write_land_from(key, id, 1, staged);
    check(id && !g_check_landing && g_pool[32] == 0xab, "写回钩子命中且 GPU 字节落地");
    nvn_gpu_buf buf = NULL;
    g_sub_ser++;
    check(rp_buf_resolve(NULL, (uintptr_t)g_pool, PAGE, &buf, NULL) && g_nupload == 1 &&
          verify_mirror_page((const uint8_t *)buf, 0), "写回完成后整页补传并核对字节");

    // 2) 兼容档（nvk_mirror2_max_mb=0）：m[0] 写回完成必须作废已追踪池的另一份镜像 m[1]
    g_compat_m2 = 1;
    reset_session(1);
    g_fast_arm = 1;
    nvn_gpu_buf buf0 = NULL, buf1 = NULL;
    check(rp_buf_resolve(NULL, (uintptr_t)g_pool, PAGE, &buf0, NULL), "兼容档 m[0] 初次解析成功");
    rp_buf_frame_flip();
    check(rp_buf_resolve(NULL, (uintptr_t)g_pool, PAGE, &buf1, NULL) && buf1 != buf0, "兼容档 m[1] 独立建出");
    ((uint8_t *)buf1)[32] = 0;
    rp_buf_frame_flip(); // 回到 m[0]
    g_pool[0] ^= 0x55;
    queue_log_pages(0, 0);
    reset_rec();
    id = rp_buf_gpu_write_note((uintptr_t)(g_pool + 32), 16, &key);
    rp_buf_frame_flip(); // 切到 m[1]，在写回窗口内解析 [0,16) 使 m[1] 同步清旧位
    g_check_landing = 2;
    rp_buf_gpu_write_land_from(key, id, 1, staged);
    check(id && !g_check_landing && g_pool[32] == 0xab, "兼容档写回钩子命中且 GPU 字节落地");
    reset_rec();
    g_sub_ser++;
    check(rp_buf_resolve(NULL, (uintptr_t)g_pool, PAGE, &buf, NULL) && buf == buf1 && g_nupload == 1 &&
          ((uint8_t *)buf)[32] == 0xab && verify_mirror_page((const uint8_t *)buf, 0),
          "写回完成后另一份镜像作废补传并看到落地 GPU 字节");
    g_compat_m2 = 0;

    reset_session(1);
    g_fast_arm = g_no_upload = 1;
    check(rp_buf_resolve(NULL, (uintptr_t)g_pool, PAGE, &buf, NULL) && !g_nupload &&
          !verify_mirror_page((const uint8_t *)buf, 0), "直写与录拷贝均不可用时未上传");
    g_no_upload = 0;
    g_sub_ser++;
    check(rp_buf_resolve(NULL, (uintptr_t)g_pool, PAGE, &buf, NULL) && g_nupload == 1 &&
          verify_mirror_page((const uint8_t *)buf, 0), "未实际上传的整段应留旧补传");
}

// 用例 6：单次合并上限（RP_BUF_LOG_RUN_MAX_PAGES = 4096）切分与非对齐起点上限切分
static void test_run_cap_split(void) {
    reset_session(5000);
    nvn_gpu_buf buf = NULL; uint64_t off = 0;
    check(rp_buf_resolve(NULL, (uintptr_t)g_pool, 5000u * PAGE, &buf, &off), "5000 页整池解析成功");
    check(g_nprot == 2 && g_nupload == 2, "5000 页按上限 4096 精确拆成 2 段");
    check(g_prot[0].off == 0 && g_prot[0].len == 4096u * PAGE, "上限切分第 1 段为 [0..4095]");
    check(g_prot[1].off == 4096u * PAGE && g_prot[1].len == 904u * PAGE, "上限切分第 2 段为 [4096..4999]");
    int eq = 1;
    for (uint64_t p = 0; p < 5000; p += 137) if (!verify_mirror_page((const uint8_t *)buf, p)) { eq = 0; break; }
    check(eq && verify_mirror_page((const uint8_t *)buf, 4095) &&
          verify_mirror_page((const uint8_t *)buf, 4096) && verify_mirror_page((const uint8_t *)buf, 4999),
          "上限切分后边界与抽样页字节全部等价");

    // 非对齐起点 [37..4999]（4963 页）：拆成 [37..4132]（4096 页）+ [4133..4999]（867 页）
    for (uint64_t p = 37; p < 5000; p++) fill_page_pattern(p, 5);
    queue_log_pages(37, 4999);
    reset_rec();
    g_sub_ser++;
    check(rp_buf_resolve(NULL, (uintptr_t)(g_pool + 37u * PAGE), 4963u * PAGE, &buf, &off),
          "非对齐 4963 页解析成功");
    check(g_nprot == 2, "非对齐 4963 页按上限精确拆成 2 段");
    check(g_prot[0].off == 37u * PAGE && g_prot[0].len == 4096u * PAGE, "非对齐上限第 1 段精确为 4096 页");
    check(g_prot[1].off == 4133u * PAGE && g_prot[1].len == 867u * PAGE, "非对齐上限第 2 段精确为 867 页");
    check(verify_mirror_page((const uint8_t *)buf, 4132) && verify_mirror_page((const uint8_t *)buf, 4133),
          "非对齐上限切分边界页字节等价");
}

// 用例 7：脏页追加日志拆两笔报出相邻跨字页 [60..63] + [64..70]，仍合并成 1 次同步
static void test_log_adjacent_events_coalesce(void) {
    reset_session(128);
    nvn_gpu_buf buf = NULL; uint64_t off = 0;
    check(rp_buf_resolve(NULL, (uintptr_t)g_pool, 128u * PAGE, &buf, &off), "预清 128 页成功");
    for (uint64_t p = 60; p <= 70; p++) fill_page_pattern(p, 9);
    queue_log_pages(60, 63);
    queue_log_pages(64, 70);
    reset_rec();
    g_sub_ser++;
    check(rp_buf_resolve(NULL, (uintptr_t)g_pool, 128u * PAGE, &buf, &off), "两笔跨字相邻日志事件解析成功");
    check(g_nprot == 1 && g_nupload == 1, "两笔跨字相邻日志事件合并成 1 次同步");
    check(g_prot[0].off == 60u * PAGE && g_prot[0].len == 11u * PAGE, "相邻日志事件合并范围精确为 [60..70]");
    check(verify_mirror_page((const uint8_t *)buf, 63) && verify_mirror_page((const uint8_t *)buf, 64),
          "相邻日志事件跨字边界字节等价");
}

int main(void) {
    test_cross_word_coalesce();
    test_clean_gap_splits();
    test_partial_word_boundaries();
    test_unarmed_page_in_coalesced_run();
    test_gpu_covered_page_in_coalesced_run();
    test_mixed_armed_runs();
    test_incomplete_upload();
    test_run_cap_split();
    test_log_adjacent_events_coalesce();
    rp_buf_reset();
    free(g_pool);
    printf("%s t_buf_log_coalesce：%u 项绿、%u 项红\n", g_fail ? "✗" : "✓", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
