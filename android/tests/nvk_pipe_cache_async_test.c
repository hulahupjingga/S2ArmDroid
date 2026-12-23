// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// 真后端 + 真缓存文件层。只有驱动是桩；在查大小、拷数据和写文件入口分别停住写者。
#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
#include <pthread.h>
#include <time.h>
// 被链接器裁掉的 Linux 队列代码只需声明。
typedef pthread_mutex_t pthread_spinlock_t;
extern int pthread_spin_init(pthread_spinlock_t *, int);
extern int pthread_spin_lock(pthread_spinlock_t *);
extern int pthread_spin_unlock(pthread_spinlock_t *);
extern int pthread_condattr_setclock(pthread_condattr_t *, clockid_t);
extern int pthread_getcpuclockid(pthread_t, clockid_t *);
#endif
#include "nvn_vk_driver_cache.h"
static int held_write(const char *, const uint8_t[16], const void *, size_t, int, char *, size_t);
#define nvk_driver_cache_write held_write
#include "backend_vulkan.c"
#undef nvk_driver_cache_write

static int failures;
#define CHECK(test, msg) do { if (!(test)) { puts("FAIL: " msg); failures++; } } while (0)
enum { QUERY = 1, COPY, WRITE };
static atomic_int hold, entered, destroyed, after_destroy, caller_gets, queries, copies;
static pthread_t caller;
static size_t bytes = 96;
static unsigned char tail = 1;
static int slow = 1, fail_get;

static void pause_at(int point) {
    if (atomic_load(&hold) != point) return;
    atomic_store(&entered, point);
    while (atomic_load(&hold)) plc_pause();
}

static void wait_at(int point) {
    while (atomic_load(&entered) != point) {
        if (!__atomic_load_n(&g_plcw_busy, __ATOMIC_ACQUIRE)) {
            fprintf(stderr, "writer exited before checkpoint %d\n", point);
            exit(1);
        }
        plc_pause();
    }
    atomic_store(&entered, 0);
}

static int held_write(const char *dir, const uint8_t uuid[16], const void *data, size_t size,
                      int partial, char *why, size_t n) {
    pause_at(WRITE);
    return nvk_driver_cache_write(dir, uuid, data, size, partial, why, n);
}

int nvn_plat_flag(const char *key, int def) {
    if (!strcmp(key, "nvk_plc_new")) return 1;
    if (!strcmp(key, "nvk_plc_first_ms")) return 0;
    if (!strcmp(key, "nvk_plc_every_ms")) return 60000;
    return def;
}
void nvn_plat_log(int level, const char *cls, const char *text) {}
void nvk_shader_driver_cache_saved(uint64_t epoch, uint64_t gen, const uint8_t prev[32],
                                   const uint8_t digest[32], int continued) {}

VkResult vkCreatePipelineCache(VkDevice d, const VkPipelineCacheCreateInfo *ci,
                               const VkAllocationCallbacks *a, VkPipelineCache *pc) {
    *pc = (VkPipelineCache)(uintptr_t)1;
    return VK_SUCCESS;
}
VkResult vkMergePipelineCaches(VkDevice d, VkPipelineCache pc, uint32_t n, const VkPipelineCache *src) {
    abort();   // 整份路径不合并增量段
}
void vkDestroyPipelineCache(VkDevice d, VkPipelineCache pc, const VkAllocationCallbacks *a) {
    atomic_fetch_add(&destroyed, 1);
}
VkResult vkGetPipelineCacheData(VkDevice d, VkPipelineCache pc, size_t *size, void *data) {
    if (pthread_equal(caller, pthread_self())) atomic_fetch_add(&caller_gets, 1);
    atomic_fetch_add(data ? &copies : &queries, 1);
    pause_at(data ? COPY : QUERY);
    if (atomic_load(&destroyed) || !pc) atomic_fetch_add(&after_destroy, 1);
    if (data) {
        if (slow) nanosleep(&(struct timespec){0, 50000000}, NULL);
        if (fail_get || *size < bytes) return VK_ERROR_INITIALIZATION_FAILED;
        memset(data, tail, bytes);
    }
    *size = bytes;
    return VK_SUCCESS;
}

static void idle(void) {
    while (__atomic_load_n(&g_plcw_busy, __ATOMIC_ACQUIRE)) plc_pause();
    // 写者先清 busy 再解锁，等它交还锁后下一次 trylock 才能确定地派发。
    pthread_mutex_lock(&g_plc_mu);
    pthread_mutex_unlock(&g_plc_mu);
}

static int saved(uint64_t generation) {
    struct nvk_driver_cache_status st;
    void *buf = NULL;
    size_t n = 0;
    char why[128];
    int ok = nvn_gpu_vk_pipe_cache_status(&st, 0) && !st.saving && st.committed == generation &&
             st.saved_bytes == bytes && nvk_driver_cache_blob_complete(&st) &&
             nvk_driver_cache_read(g_plc_dir, st.uuid, &buf, &n, NULL, why, sizeof why) == 0 &&
             n == bytes && ((unsigned char *)buf)[n - 1] == tail &&
             nvk_driver_cache_matches(g_plc_dir, st.uuid, n, st.saved_digest);
    free(buf);
    return ok;
}

static void slow_capture(void) {
    uint64_t sf[NVN_SF_N];
    uint64_t t = now_ns();
    plc_created();
    uint64_t created_ns = now_ns() - t;
    idle();
    CHECK(saved(1), "created saved the first blob");
    bytes++;
    plc_created();
    CHECK(!__atomic_load_n(&g_plcw_busy, __ATOMIC_ACQUIRE) && copies == 1, "every_ms throttles created");
    t = now_ns();
    int kicked = nvn_gpu_vk_pipe_cache_kick();
    uint64_t kick_ns = now_ns() - t;
    idle();
    nvn_vk_slowframe_counters(sf);
    printf("plc_created %.3f ms, kick %.3f ms, caller gets %d, capture %.3f ms\n",
           created_ns / 1e6, kick_ns / 1e6, atomic_load(&caller_gets), sf[NVN_SF_PLC_GET_NS] / 1e6);
    CHECK(created_ns < 5000000, "plc_created < 5 ms");
    CHECK(kick_ns < 5000000, "kick < 5 ms");
    CHECK(!caller_gets && queries == 2 && copies == 2, "both size and data off caller");
    CHECK(kicked && saved(2) && !nvn_gpu_vk_pipe_cache_kick(), "kick saves once");
    CHECK(sf[NVN_SF_PLC_GET_NS] >= 80000000 && sf[NVN_SF_PLC_SAVES] == 2 &&
          !sf[NVN_SF_PLC_BUSY] && g_plcw_ok == 2, "slowframe includes background capture and writes");
    slow = 0;
}

static void run_races(void) {
    // 同尺寸只推进节流。强制在写者拿锁前发 Stop，已派发的任务必须取到同尺寸的新内容。
    tail++;
    plc_created();
    CHECK(nvn_gpu_vk_pipe_cache_kick(), "dispatch size check");
    idle();
    CHECK(g_plcw_same == 1 && !g_plcw_failed && !g_plcw_fail && g_plcw_started == 2 &&
          g_plc_committed == 2 && queries == 3 && copies == 2 && !nvn_gpu_vk_pipe_cache_kick(),
          "same size only advances throttle");
    plc_created();
    pthread_mutex_lock(&g_plc_mu);
    CHECK(plcw_start_locked(1), "dispatch while holding cache lock");
    uint64_t sf[NVN_SF_N];
    nvn_vk_slowframe_counters(sf);
    CHECK(sf[NVN_SF_PLC_BUSY] && sf[NVN_SF_PLC_SAVES] == 2 && queries == 3, "busy before capture");
    CHECK(plcw_request_flush(), "Stop before first capture");
    pthread_mutex_unlock(&g_plc_mu);
    idle();
    CHECK(saved(4), "pending Stop bypasses size shortcut");

    // 截止已到，Stop 不会再轮询或另派写者。持锁查大小途中到达的 FLUSH 不能被捷径清掉。
    tail++;
    plc_created();
    hold = QUERY;
    CHECK(nvn_gpu_vk_pipe_cache_kick(), "dispatch query");
    wait_at(QUERY);
    nvn_gpu_vk_pipe_cache_flush(0);
    hold = 0;
    idle();
    CHECK(saved(5) && g_plcw_same == 2 && !g_plcw_failed, "Stop during size shortcut");

    // 写盘在锁外。写旧代际时再建一条，Stop 追写须比较真实内容，不能按同尺寸跳过。
    bytes++;
    plc_created();
    hold = WRITE;
    CHECK(nvn_gpu_vk_pipe_cache_kick(), "dispatch write");
    wait_at(WRITE);
    struct nvk_driver_cache_status st;
    CHECK(nvn_gpu_vk_pipe_cache_status(&st, 0) && st.saving && st.committed == 5, "busy while writing");
    tail++;
    plc_created();
    CHECK(!nvn_gpu_vk_pipe_cache_kick(), "single writer");
    nvn_gpu_vk_pipe_cache_flush(0);
    CHECK(__atomic_load_n(&g_plcw_busy, __ATOMIC_ACQUIRE) == (PLCW_BUSY | PLCW_FLUSH), "Stop promotes writer");
    hold = 0;
    idle();
    CHECK(saved(7) && g_plcw_ok == 6 && g_plcw_started == 6, "Stop rewrites same-size tail");

    // 取数失败不计写失败。close 到期时不能销毁正在取数的缓存，放行后重试才销毁。
    bytes++;
    fail_get = 1;
    plc_created();
    CHECK(nvn_gpu_vk_pipe_cache_kick(), "dispatch failed capture");
    idle();
    CHECK(g_plcw_failed && !g_plcw_fail && g_plcw_started == 6 && g_plc_committed == 7, "capture failure only");
    fail_get = 0;
    bytes--;
    tail++;
    plc_created();
    hold = COPY;
    CHECK(nvn_gpu_vk_pipe_cache_kick(), "dispatch retry");
    wait_at(COPY);
    uint64_t deadline = now_ns() + 5000000;
    CHECK(!plc_close(deadline) && now_ns() >= deadline && !destroyed, "close preserves in-flight cache");
    hold = 0;
    idle();
    CHECK(saved(9) && !g_plcw_failed, "failed capture retried despite same size");

    // 模拟写者第一次拿锁前已切会话。旧写者不得触碰新缓存，也不能污染新会话的失败状态。
    const int before = atomic_load(&queries);
    pthread_mutex_lock(&g_plc_mu);
    CHECK(plcw_start_locked(1), "dispatch stale writer");
    g_plc_epoch++;
    pthread_mutex_unlock(&g_plc_mu);
    idle();
    CHECK(queries == before && !g_plcw_failed, "stale writer never touches new cache");
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    caller = pthread_self();
    struct s2a_vk_device dev = {0};
    g.dev = &dev;
    g_open = 1;
    pthread_cond_init(&g_cv, NULL);
    plc_open(argv[1]);
    slow_capture();
    if (!caller_gets) run_races();   // 旧版会在调用线程自己等闸，先报告耗时红测
    CHECK(plc_close(now_ns() + 5000000000ull) && destroyed == 1 && !after_destroy, "destroy once after capture");
    idle();
    pthread_cond_destroy(&g_cv);
    printf("plc async: %d failures\n", failures);
    return failures != 0;
}
