// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// GPL warm: 并行成对数据源（programs-v6 + TSV 对）GPL PRE + FS 子库预热
//     （仅 use_gpl && stage_sets && dynrender && gpl_eds && debug.s2a.nvk_gpl_warm!=0）。
//
// 数据源（严格成对，零单阶段合成，零盲扫）：
//   1) 优先级 1：programs-v6（本地跨局清单或随包 2-file 种子）经 nvk_prog_warm_build 发布
//      stage_mask == VS|FS（stages=3）程序后，直接把已加载的 (sh[VS], sh[FS], clip_neg1)
//      经 retain 引用计数 + 按阶段 sh->content[32] 去重推入后台并行队列（零二次解析/合成，
//      精确复用记录的 clip_neg1 / lp_zremap，不等待 gpl_pre_seen）；
//   2) 优先级 2：若安装包带 shader_pairs.tsv / pso_manifest.tsv / pso_late.tsv，在 programs-v6
//      入队封口后继续走 stages=3（zremap = !dcc + vsdepth_ 回退）并按 sh->content[32] 去重；
//   3) 0-file 冷局（既无 programs-v6 也无 TSV）：启动时跳过并打 skip_reason=no_pairs，绝不盲扫。
//   4) 包内规范配方（nvk_gfx_canon_warm.inc 的计划，nvn_warm 清单做完后交过来，nvk_gpl_warm_canon）：
//      不支持 GPL 的设备上整池只建它（不读标记 / TSV、不设驱动缓存预算，完成与落盘归配方自己）；
//      用池子的路数 / nice / 停局收齐，不走下面的「前台首遇让路」与「效率降路」（那两条给 GPL 子库调，配方照用会饿死，
//      见 gpl_warm_build_canon）；让路靠 nvk_gfx_warm_build 自己的 300 毫秒规矩，取哪一份由配方自己的取份锁定。读数见 nvn_warm.h 头注。
//
// 调度、预算与防重热：
//   · 独立后台线程池与 nvn_warm 主循环并发运行，绝不阻塞清单/配方预热；
//   · Warm-2 命中 lp_warm_marker（eds-v3 缓存域）直接 skip_reason=marker（wall_ms≈0）；
//     若驱动缓存起局即超预算则直接 skip_reason=budget_prev（免每局重跑）；
//   · 核心上限按频点聚类（全大核/同频取 ncpu，big.LITTLE 剔除 min_f 小核群），cap=clamp(big-1,1,4)，
//     缺省 workers=3、nice=5、前台首遇让路 + 相对效率 <0.65 逐级降档，降到单路才冷却 10/20/40 秒各重探一次；
//   · 每插 200 个子库核查驱动缓存 live_bytes，超 75% NVK_DRIVER_CACHE_MAX（48 MiB）即 stop_reason=blob_budget；
//   · Stop / 停局唤醒并 join 全部后台线程，释放队列中尚未消费的着色器引用。

#include "nvn/nvn_vk_pipe_demand.h"
#include "nvn/nvn_vk_thread.h"
#include "../../../runtime/include/s2a_mono_wait.h"   // 单调钟等待（同目录其它文件同一写法，独立编译的单测不带 runtime/include）
#include <sched.h>
#include <sys/resource.h>

static inline int gpl_warm_shader_content(nvn_gpu_shader sh, uint8_t out[32]) {
    int (*const fn)(nvn_gpu_shader, uint8_t[32]) = &nvn_gpu_vk_shader_content;
    return fn ? fn(sh, out) : 0;
}

struct gpl_warm_shader_item {
    nvn_gpu_shader sh[2];
    uint8_t part_mask;
    uint8_t clip_neg1;
};

struct gpl_warm_tsv_item {
    uint8_t key[2][8];
};

struct gpl_warm_state {
    struct s2a_libpack *lp;
    struct s2a_direct_compile_context pc;
    struct nvk_driver_cache_status before;
    char mark_dir[512];
    uint8_t mark[32];
    uint64_t generation;
    int complete;
    int flush_requested;

    int dcc;
    int cap_w;
    int workers_max;
    int workers_spawned;
    int workers_done;
    pthread_t workers[4];
    int (*stopping)(void *);
    void *user;
    uint64_t start_ns;
    uint64_t base_rss_kb;
    size_t blob_budget_bytes;
    uint64_t budget_check_stride;

    pthread_mutex_t q_mu;
    pthread_cond_t q_cv;
    struct gpl_warm_shader_item *prog_items;
    size_t prog_head, prog_count, prog_cap;
    struct gpl_warm_tsv_item *tsv_items;
    size_t tsv_head, tsv_count, tsv_cap;
    nvn_hmap seen_vs_content;
    nvn_hmap seen_fs_content;
    int sealed;
    // 规范配方（来源 4）：canon_head 在 q_mu 下取；canon_done = 已建完的份数（nvk_gpl_warm_canon_poll 读）
    struct nvk_gfx_warm_plan *canon;
    size_t canon_head, canon_count;
    _Atomic size_t canon_done;

    _Atomic int stop_req;
    _Atomic int budget_stop;
    _Atomic int budget_check_due;
    _Atomic uint64_t budget_check_ns;
    _Atomic int summary_logged;
    _Atomic uint64_t last_prog_ns;
    _Atomic size_t last_blob_bytes;

    _Atomic size_t prog_pairs, tsv_pairs;
    _Atomic size_t uniq_pre, uniq_fs;
    _Atomic size_t built_pre, built_fs;
    _Atomic uint64_t compiled_libs;
    _Atomic size_t done_items;
    _Atomic size_t skip_dedup, skip_items;
    _Atomic size_t padded_pairs;

    // eff_mu 保护并发门和采样窗口。每次切档或开始重校都换代，只有降到单路才进入退避。
    int eff_limit, eff_active, eff_cooling;
    unsigned eff_epoch, eff_reprobes;
    uint64_t eff_throttled_ns, eff_conc_seq;
    double eff_throttled_conc;   // 冷却期摘要保留末次判档读数，不复用旧窗口
    uint64_t eff_solo_samples, eff_solo_cpu_ns, eff_solo_wall_ns;
    uint64_t eff_conc_samples, eff_conc_cpu_ns, eff_conc_wall_ns;
    pthread_mutex_t eff_mu;
    pthread_cond_t eff_cv;
};

static pthread_mutex_t g_gplw_mu = PTHREAD_MUTEX_INITIALIZER;
static struct gpl_warm_state *g_gplw;
// 发布点可能持有程序表锁。只读原子开关，入队时再在锁内核对封口和停局。
static _Atomic int g_gplw_accepting;

static int nvk_gpl_warm_retain_pair(nvn_gpu_shader vs, nvn_gpu_shader fs) {
    if (!atomic_load_explicit(&g_gplw_accepting, memory_order_acquire)) return 0;
    void (*retain)(nvn_gpu_shader) = nvn_gpu_vk_shader_retain;
    if (!vs || !fs || !retain) return 0;
    retain(vs);
    retain(fs);
    return 1;
}

static uint64_t gpl_warm_clock_ns(clockid_t clk) {
    struct timespec ts;
    if (clock_gettime(clk, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static uint64_t gpl_warm_read_rss_kb(void) {
#ifdef __linux__
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f) return 0;
    unsigned long size = 0, resident = 0;
    const int ok = fscanf(f, "%lu %lu", &size, &resident) == 2;
    fclose(f);
    if (!ok) return 0;
    long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0) ps = 4096;
    return (uint64_t)resident * ((uint64_t)ps / 1024ull);
#else
    return 0;
#endif
}

static void gpl_warm_thread_name(const char *name) {
#ifdef __APPLE__
    pthread_setname_np(name);
#elif defined(__ANDROID__) || (defined(__linux__) && defined(_GNU_SOURCE))
    pthread_setname_np(pthread_self(), name);
#else
    (void)name;   // 严格 POSIX 宿主没有非标准线程命名接口。
#endif
}

int nvk_gpl_warm_cap_from_freqs(const unsigned long *freqs, int ncpu) {
    return nvk_gpl_warm_cap_from_freqs_impl(freqs, ncpu);
}

static int gpl_warm_big_core_cap(void) {
    long nproc = sysconf(_SC_NPROCESSORS_ONLN);
    int cap = nproc > 1 ? (int)(nproc - 1) : 1;
#ifdef __linux__
    unsigned long freqs[64] = {0};
    int ncpu = 0;
    for (int i = 0; i < 64; ++i) {
        char path[96];
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        unsigned long v = 0;
        if (fscanf(f, "%lu", &v) == 1 && v > 0) freqs[ncpu++] = v;
        fclose(f);
    }
    if (ncpu > 0) return nvk_gpl_warm_cap_from_freqs(freqs, ncpu);
#endif
    if (cap < 1) cap = 1;
    if (cap > 4) cap = 4;
    return cap;
}

static int gpl_warm_stopping(const struct gpl_warm_state *p) {
    return atomic_load_explicit(&p->stop_req, memory_order_acquire) ||
           shader_stopped() ||
           (p->stopping && p->stopping(p->user));
}

static int gpl_warm_halting(const struct gpl_warm_state *p) {
    return gpl_warm_stopping(p) || atomic_load_explicit(&p->budget_stop, memory_order_acquire);
}

static int gpl_warm_tsv_push(struct gpl_warm_state *p, const uint8_t key[2][8]) {
    if (p->tsv_count == p->tsv_cap) {
        const size_t cap = p->tsv_cap ? p->tsv_cap * 2 : 256;
        struct gpl_warm_tsv_item *next = realloc(p->tsv_items, cap * sizeof *next);
        if (!next) return 0;
        p->tsv_items = next;
        p->tsv_cap = cap;
    }
    struct gpl_warm_tsv_item *it = &p->tsv_items[p->tsv_count++];
    memcpy(it->key[0], key[0], 8);
    memcpy(it->key[1], key[1], 8);
    return 1;
}

static void gpl_warm_read_tsv(struct gpl_warm_state *p, int fd, int manifest,
                              nvn_hmap *seen_pairs, nvn_hmap *seen_vs, nvn_hmap *seen_fs) {
    if (fd < 0) return;
    const size_t limit = manifest ? (128u << 20) : (16u << 20);
    struct stat st;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size > (off_t)limit) { close(fd); return; }
    FILE *f = fdopen(fd, "r");
    if (!f) { close(fd); return; }
    char *row = NULL;
    size_t cap = 0, consumed = 0;
    ssize_t len;
    while (!gpl_warm_stopping(p) && (len = getline(&row, &cap, f)) >= 0) {
        consumed += (size_t)len;
        if (consumed > limit) break;
        while (len && (row[len - 1] == '\r' || row[len - 1] == '\n' ||
                       (!manifest && (row[len - 1] == ' ' || row[len - 1] == '\t')))) --len;
        uint8_t key[2][8];
        if (!manifest) {
            if (canon_pair_row(row, (size_t)len, key) <= 0) continue;
        } else {
            struct canon_recipe_hint hint;
            const enum canon_row r = canon_recipe_row(row, (size_t)len, key, &hint);
            if (r == CANON_ROW_IGNORE || r == CANON_ROW_MALFORMED || r == CANON_ROW_VS_ONLY) continue;
        }
        if (nvn_hm_get(seen_pairs, key)) continue;
        nvn_hm_put(seen_pairs, key, (void *)1);
        atomic_fetch_add_explicit(&p->tsv_pairs, 1, memory_order_relaxed);
        const int new_vs = !nvn_hm_get(seen_vs, key[0]);
        const int new_fs = !nvn_hm_get(seen_fs, key[1]);
        if (!new_vs && !new_fs) {
            atomic_fetch_add_explicit(&p->skip_dedup, 1, memory_order_relaxed);
            continue;
        }
        if (new_vs) nvn_hm_put(seen_vs, key[0], (void *)1);
        if (new_fs) nvn_hm_put(seen_fs, key[1], (void *)1);
        if (!gpl_warm_tsv_push(p, key)) break;
    }
    free(row);
    fclose(f);
}

enum { GPL_WARM_MAX_REPROBES = 3 };

// 仅在拿到编译名额时检查（持 eff_mu）。冷却期照常单路干活，不另起定时器，也不因长时间空队列错过重探。
static void gpl_warm_eff_maybe_reprobe(struct gpl_warm_state *p) {
    if (p->eff_limit != 1 || !p->eff_cooling || p->eff_reprobes >= GPL_WARM_MAX_REPROBES) return;
    const uint64_t now = now_ns();
    const uint64_t cooldown = 10000000000ull << p->eff_reprobes;
    if (now < p->eff_throttled_ns || now - p->eff_throttled_ns < cooldown ||
        nvn_vk_pipe_demand_pending() != 0) return;
    p->eff_cooling = 0;
    ++p->eff_reprobes;
    ++p->eff_epoch;
    p->eff_solo_samples = p->eff_solo_cpu_ns = p->eff_solo_wall_ns = 0;
    p->eff_conc_samples = p->eff_conc_cpu_ns = p->eff_conc_wall_ns = 0;
}

// 归还名额、入账、判档在同一临界区。旧代和冷却期编译只记产量，不参与效率判定。
static void gpl_warm_eff_maybe_throttle(struct gpl_warm_state *p, unsigned epoch, int concurrent,
                                        uint64_t dc, uint64_t dw) {
    if (epoch != p->eff_epoch || p->eff_cooling) return;
    if (p->eff_limit == 1) {
        if (concurrent) return;
        p->eff_solo_cpu_ns += dc;
        p->eff_solo_wall_ns += dw;
        if (++p->eff_solo_samples == 4 && p->workers_max > 1) {
            p->eff_limit = p->workers_max;
            ++p->eff_epoch;
            if (p->eff_reprobes) {
                char msg[128];
                snprintf(msg, sizeof msg, "nvk gpl warm re-probing workers 1 -> %d (attempt %u/%d)",
                         p->workers_max, p->eff_reprobes, GPL_WARM_MAX_REPROBES);
                nvn_plat_log(NVN_PLAT_LOG_INFO, "warm", msg);
            }
            pthread_cond_broadcast(&p->eff_cv);
        }
        return;
    }

    // 同轮各档共用四个单路样本，每档只累计实际重叠的编译，满 12 个后持续比较。
    if (!concurrent) return;
    p->eff_conc_cpu_ns += dc;
    p->eff_conc_wall_ns += dw;
    if (++p->eff_conc_samples < 12) return;
    const uint64_t conc_c = p->eff_conc_cpu_ns, conc_w = p->eff_conc_wall_ns;
    const uint64_t solo_c = p->eff_solo_cpu_ns, solo_w = p->eff_solo_wall_ns;
    if (!conc_w || !solo_w || !solo_c) return;
    // eff_conc / eff_solo < 0.65 -> (conc_c * solo_w) * 100 < (solo_c * conc_w) * 65
    if ((__uint128_t)conc_c * solo_w * 100u < (__uint128_t)solo_c * conc_w * 65u) {
        const int prev = p->eff_limit, next = prev - 1;
        p->eff_limit = next;
        ++p->eff_epoch;
        p->eff_conc_samples = p->eff_conc_cpu_ns = p->eff_conc_wall_ns = 0;
        char msg[192];
        const double ec = (double)conc_c / (double)conc_w;
        const double es = (double)solo_c / (double)solo_w;
        if (next == 1) {
            p->eff_cooling = 1;
            p->eff_throttled_ns = now_ns();
            p->eff_throttled_conc = ec;
        }
        snprintf(msg, sizeof msg,
                 "nvk gpl warm auto-throttled workers %d -> %d (eff=%.2f/%.2f ratio=%.6f threshold=0.65)",
                 prev, next, ec, es, ec / es);
        nvn_plat_log(NVN_PLAT_LOG_INFO, "warm", msg);
    }
}

static void gpl_warm_maybe_log_progress(struct gpl_warm_state *p) {
    const uint64_t now = now_ns();
    uint64_t prev = atomic_load_explicit(&p->last_prog_ns, memory_order_relaxed);
    if (now <= prev || now - prev < 1000000000ull) return;
    if (!atomic_compare_exchange_strong_explicit(&p->last_prog_ns, &prev, now,
                                                 memory_order_relaxed, memory_order_relaxed))
        return;
    pthread_mutex_lock(&p->q_mu);
    const size_t total = p->prog_count + p->tsv_count + p->canon_count;
    pthread_mutex_unlock(&p->q_mu);
    const size_t done = atomic_load_explicit(&p->done_items, memory_order_relaxed);
    const size_t bp = atomic_load_explicit(&p->built_pre, memory_order_relaxed);
    const size_t bf = atomic_load_explicit(&p->built_fs, memory_order_relaxed);
    const size_t sk = atomic_load_explicit(&p->skip_dedup, memory_order_relaxed) +
                      atomic_load_explicit(&p->skip_items, memory_order_relaxed);
    const size_t blob_b = atomic_load_explicit(&p->last_blob_bytes, memory_order_relaxed);
    const uint64_t rss_now = gpl_warm_read_rss_kb();
    const int64_t rss_d_kb = (rss_now && p->base_rss_kb) ? ((int64_t)rss_now - (int64_t)p->base_rss_kb) : 0;
    char msg[256];
    snprintf(msg, sizeof msg,
             "nvk gpl warm prog t=%.1fs done=%zu/%zu built=%zu/%zu skip=%zu blob_mb=%.1f rss_d=%.1f",
             (double)(now - p->start_ns) / 1e9,
             done, total, bp, bf, sk,
             (double)blob_b / (1024.0 * 1024.0),
             (double)rss_d_kb / 1024.0);
    nvn_plat_log(NVN_PLAT_LOG_INFO, "warm", msg);
}

static void gpl_warm_compile_pair(struct gpl_warm_state *p, nvn_gpu_shader sh_vs, nvn_gpu_shader sh_fs,
                                  uint8_t part_mask, uint8_t clip_neg1) {
    if (!part_mask || !sh_vs || !sh_fs || gpl_warm_halting(p)) return;
    nvn_gpu_pipe_desc desc;
    memset(&desc, 0, sizeof desc);
    desc.prim = NVN_DRAW_PRIMITIVE_TRIANGLES;
    desc.poly.mode = NVN_POLYGON_MODE_FILL;
    desc.clip_neg1 = clip_neg1 ? 1u : 0u;
    desc.st[NVN_GPU_SH_VS].sh = sh_vs;
    desc.st[NVN_GPU_SH_FS].sh = sh_fs;

    // 旧代仍占名额。3 -> 2 时若还剩两路在途，须等一路归还才能放行；
    // 新旧重叠时总数仍不超过 2，只有新代的编译能计入两路窗口。
    pthread_mutex_lock(&p->eff_mu);
    while (!gpl_warm_halting(p) && p->eff_active >= p->eff_limit) {
        struct timespec dl = s2a_mono_after_ns(5000000ull);   // 单调钟截止（s2a_mono_wait.h）：墙钟跳变不提前醒 / 不拉长
        (void)s2a_cond_wait_mono(&p->eff_cv, &p->eff_mu, &dl);
    }
    if (gpl_warm_halting(p)) {
        pthread_mutex_unlock(&p->eff_mu);
        return;
    }
    gpl_warm_eff_maybe_reprobe(p);
    const unsigned epoch = p->eff_epoch;
    const uint64_t cseq0 = p->eff_conc_seq;
    if (++p->eff_active >= 2) ++p->eff_conc_seq;   // 自己与别人重叠，或稍后另一路进入，序号都会改变
    pthread_mutex_unlock(&p->eff_mu);

    const uint64_t w0 = gpl_warm_clock_ns(CLOCK_MONOTONIC);
    const uint64_t c0 = gpl_warm_clock_ns(CLOCK_THREAD_CPUTIME_ID);
    uint8_t hit[2] = {0, 0};
    const long demand_before = nvn_vk_pipe_demand_pending();
    const nvn_gpu_rc r = nvn_gpu_vk_gpl_warm_parts(&desc, part_mask, hit, NULL);
    const long demand_after = nvn_vk_pipe_demand_pending();
    const uint64_t c1 = gpl_warm_clock_ns(CLOCK_THREAD_CPUTIME_ID);
    const uint64_t w1 = gpl_warm_clock_ns(CLOCK_MONOTONIC);

    uint64_t compiled_now = 0;
    if (nvn_gpu_ok(r)) {
        if ((part_mask & NVN_GPU_GPL_WARM_PRE) && !hit[0]) {
            atomic_fetch_add_explicit(&p->built_pre, 1, memory_order_relaxed);
            compiled_now++;
        }
        if ((part_mask & NVN_GPU_GPL_WARM_FS) && !hit[1]) {
            atomic_fetch_add_explicit(&p->built_fs, 1, memory_order_relaxed);
            compiled_now++;
        }
    } else if (r.code != NVN_GPU_E_STOPPED) {
        atomic_fetch_add_explicit(&p->skip_items, 1, memory_order_relaxed);
    }

    pthread_mutex_lock(&p->eff_mu);
    --p->eff_active;
    // 首遇可能在取活后才排队，或编译返回时已经让完路。任一端有排队都只记产量，不算效率。
    if (compiled_now && !demand_before && !demand_after && w1 > w0 && w1 - w0 >= 200000ull && c1 >= c0)
        gpl_warm_eff_maybe_throttle(p, epoch, p->eff_conc_seq != cseq0, c1 - c0, w1 - w0);
    pthread_cond_signal(&p->eff_cv);
    pthread_mutex_unlock(&p->eff_mu);

    if (compiled_now) {
        // 驱动缓存硬预算闸：每 200 次新建子库置检查标志，仅在前台无首遇管线排队时才调
        // vkGetPipelineCacheData（避免与前台争抢驱动缓存锁），并累计 budget_check_ns 供摘要审计。
        const uint64_t prev_libs = atomic_fetch_add_explicit(&p->compiled_libs, compiled_now, memory_order_relaxed);
        const uint64_t new_libs = prev_libs + compiled_now;
        const uint64_t stride = p->budget_check_stride ? p->budget_check_stride : 200u;
        if ((prev_libs / stride) != (new_libs / stride))
            atomic_store_explicit(&p->budget_check_due, 1, memory_order_release);
        if (atomic_load_explicit(&p->budget_check_due, memory_order_acquire) &&
            nvn_vk_pipe_demand_pending() == 0 &&
            atomic_exchange_explicit(&p->budget_check_due, 0, memory_order_acq_rel) == 1) {
            struct nvk_driver_cache_status st = {0};
            const uint64_t bc0 = now_ns();
            const int ok = nvn_gpu_vk_pipe_cache_status(&st, 1);
            atomic_fetch_add_explicit(&p->budget_check_ns, now_ns() - bc0, memory_order_relaxed);
            if (ok) {
                atomic_store_explicit(&p->last_blob_bytes, st.live_bytes, memory_order_relaxed);
                if (st.live_bytes > p->blob_budget_bytes) {
                    if (!atomic_exchange_explicit(&p->budget_stop, 1, memory_order_acq_rel)) {
                        atomic_store_explicit(&g_gplw_accepting, 0, memory_order_release);
                        pthread_mutex_lock(&p->q_mu);
                        pthread_cond_broadcast(&p->q_cv);
                        pthread_mutex_unlock(&p->q_mu);
                        pthread_mutex_lock(&p->eff_mu);
                        pthread_cond_broadcast(&p->eff_cv);
                        pthread_mutex_unlock(&p->eff_mu);
                    }
                }
            }
        }
    }
}

static void gpl_warm_build_tsv_item(struct gpl_warm_state *p, const struct gpl_warm_tsv_item *it) {
    if (!p->lp || gpl_warm_halting(p)) return;
    struct s2a_libpack_gfx gfx = {
        .topology = "Triangles",
        .profile_json = p->pc.profile_json,
        .profile_bytes = p->pc.profile_bytes,
        .storage_alignment = p->pc.storage_buffer_offset_alignment,
        .speculative = 1,
        .zremap = !p->dcc,
        .static_c0_reads = atomic_load_explicit(&g_libpack_c0_reads, memory_order_relaxed) != 0,
    };
    uint8_t keys[6][8] = {{0}};
    memcpy(keys[0], it->key[0], 8);
    memcpy(keys[1], it->key[1], 8);
    uint8_t *bytes = NULL;
    size_t size = 0;
    char why[192] = "";
    int got = s2a_libpack_program_v1(p->lp, keys, 3u, &gfx, p->pc.direct_abi, p->pc.profile_hash,
                                     p->pc.translator_closure, &bytes, &size, why, sizeof why);
    // 无 DCC 时 zremap=1 遇到 vsdepth_ 拒收则回退 zremap=0 重取
    if (got == S2A_LIBPACK_REJECT && gfx.zremap && strstr(why, "vsdepth_") && !gpl_warm_halting(p)) {
        gfx.zremap = 0;
        why[0] = 0;
        got = s2a_libpack_program_v1(p->lp, keys, 3u, &gfx, p->pc.direct_abi, p->pc.profile_hash,
                                     p->pc.translator_closure, &bytes, &size, why, sizeof why);
    }
    if (got != S2A_LIBPACK_HIT || !bytes || gpl_warm_halting(p)) {
        free(bytes);
        atomic_fetch_add_explicit(&p->skip_items, 1, memory_order_relaxed);
        return;
    }

    struct s2a_source_entry_view views[RP_PROG_STAGES];
    memset(views, 0, sizeof views);
    views[0].key = it->key[0];
    views[1].key = it->key[1];
    struct lp_build_options opt = {
        .c0_bound = nvn_plat_flag("nvk_c0_bound", 1) != 0,
        .fu_reflection = atomic_load_explicit(&g_fu_reflection, memory_order_relaxed),
        .gpl_warm = 1,
    };
    const uint8_t unpublished[32] = {0};
    struct entry *e = build_graphics(bytes, size, views, 3u, unpublished, LP_BUILD_WARM, &opt);
    free(bytes);
    if (!e || e->failed || !e->prog.sh[0] || !e->prog.sh[1] || gpl_warm_halting(p)) {
        if (e) entry_free(e);
        atomic_fetch_add_explicit(&p->skip_items, 1, memory_order_relaxed);
        return;
    }
    if (e->link_padded) atomic_fetch_add_explicit(&p->padded_pairs, 1, memory_order_relaxed);

    // 按阶段 sh->content[32] 去重，跳过已被 programs-v6 或前序 TSV 覆盖的子库
    uint8_t c_vs[32] = {0}, c_fs[32] = {0};
    const int have_vs = gpl_warm_shader_content(e->prog.sh[0], c_vs);
    const int have_fs = gpl_warm_shader_content(e->prog.sh[1], c_fs);
    uint8_t mask = 0;
    pthread_mutex_lock(&p->q_mu);
    if (have_vs && !nvn_hm_get(&p->seen_vs_content, c_vs)) {
        nvn_hm_put(&p->seen_vs_content, c_vs, (void *)1);
        atomic_fetch_add_explicit(&p->uniq_pre, 1, memory_order_relaxed);
        mask |= NVN_GPU_GPL_WARM_PRE;
    }
    if (have_fs && !nvn_hm_get(&p->seen_fs_content, c_fs)) {
        nvn_hm_put(&p->seen_fs_content, c_fs, (void *)1);
        atomic_fetch_add_explicit(&p->uniq_fs, 1, memory_order_relaxed);
        mask |= NVN_GPU_GPL_WARM_FS;
    }
    pthread_mutex_unlock(&p->q_mu);
    if (!mask) {
        atomic_fetch_add_explicit(&p->skip_dedup, 1, memory_order_relaxed);
        entry_free(e);
        return;
    }
    int clip_neg1 = 0;
    (void)nvn_gpu_vk_gpl_pre_seen(&clip_neg1);
    gpl_warm_compile_pair(p, e->prog.sh[0], e->prog.sh[1], mask, (uint8_t)(clip_neg1 ? 1u : 0u));
    entry_free(e);
}

// 规范配方不进 eff_limit 并发门、不采效率样本：让路只靠配方自己的规矩（nvk_gfx_warm_build：绘制路径在建或刚建完不到 300 毫秒不开新的一条）。
//   池子的「效率低降到 1 路」与「首遇排队就整体等」是给 GPL 子库调的：规范配方照用时开局 0.1 秒就降到 1 路，
//   打起来首遇一直在排队又整体停住（20 分钟建 827/5355，首遇慢 213 次），配方没建、首遇更多、更建不了
static void gpl_warm_build_canon(struct gpl_warm_state *p, size_t index) {
    if (gpl_warm_halting(p)) return;
    nvk_gfx_warm_build(p->canon, index);
    atomic_fetch_add_explicit(&p->canon_done, 1, memory_order_release);
}

static void gpl_warm_log_summary(struct gpl_warm_state *p, const char *skip_override) {
    if (atomic_exchange_explicit(&p->summary_logged, 1, memory_order_acq_rel)) return;
    uint64_t ins[2] = {0, 0}, hit[2] = {0, 0};
    nvn_gpu_vk_gpl_warm_stats(ins, hit);
    const uint64_t self_ev = nvn_gpu_vk_gpl_warm_self_evict();
    const size_t pp = atomic_load_explicit(&p->prog_pairs, memory_order_relaxed);
    const size_t tp = atomic_load_explicit(&p->tsv_pairs, memory_order_relaxed);
    const size_t pairs = pp + tp;
    const char *src_tag = (pp && tp) ? "programs_v6+tsv" : pp ? "programs_v6" : tp ? "tsv_pairs" : p->canon_count ? "canon" : "none";
    const char *skip_reason = skip_override ? skip_override : (pairs == 0 && !p->canon_count ? "no_pairs" : "none");
    const char *stop_reason = atomic_load_explicit(&p->budget_stop, memory_order_acquire) ? "blob_budget"
                              : gpl_warm_stopping(p) ? "stop" : "done";

    pthread_mutex_lock(&p->eff_mu);
    const int workers_eff = p->eff_limit;
    const uint64_t conc_c = p->eff_conc_cpu_ns, conc_w = p->eff_conc_wall_ns;
    const uint64_t solo_c = p->eff_solo_cpu_ns, solo_w = p->eff_solo_wall_ns;
    const double eff_c = p->eff_cooling ? p->eff_throttled_conc : (conc_w ? (double)conc_c / (double)conc_w : 0.0);
    pthread_mutex_unlock(&p->eff_mu);
    const double eff_s = solo_w ? (double)solo_c / (double)solo_w : 0.0;
    const size_t blob_b = atomic_load_explicit(&p->last_blob_bytes, memory_order_relaxed);
    const double bc_ms = (double)atomic_load_explicit(&p->budget_check_ns, memory_order_relaxed) / 1e6;
    const uint64_t rss_now = gpl_warm_read_rss_kb();
    const int64_t rss_d_kb = (rss_now && p->base_rss_kb) ? ((int64_t)rss_now - (int64_t)p->base_rss_kb) : 0;
    const double wall_ms = (double)(now_ns() - p->start_ns) / 1e6;

    char msg[704];
    snprintf(msg, sizeof msg,
             "nvk gpl warm: src=%s pairs=%zu uniq_pre=%zu uniq_fs=%zu built_pre=%zu built_fs=%zu "
             "skip=%zu padded_pairs=%zu wall_ms=%.1f cap=%d workers_eff=%d eff=%.2f/%.2f "
             "blob_mb=%.1f budget_check_ms=%.1f rss_d=%.1f skip_reason=%s stop_reason=%s "
             "warm_hit_pre=%llu warm_hit_fs=%llu warm_self_evict=%llu canon=%zu/%zu",
             src_tag, pairs,
             atomic_load_explicit(&p->uniq_pre, memory_order_relaxed),
             atomic_load_explicit(&p->uniq_fs, memory_order_relaxed),
             atomic_load_explicit(&p->built_pre, memory_order_relaxed),
             atomic_load_explicit(&p->built_fs, memory_order_relaxed),
             atomic_load_explicit(&p->skip_dedup, memory_order_relaxed) +
                 atomic_load_explicit(&p->skip_items, memory_order_relaxed),
             atomic_load_explicit(&p->padded_pairs, memory_order_relaxed),
             wall_ms, p->cap_w, workers_eff, eff_c, eff_s,
             (double)blob_b / (1024.0 * 1024.0),
             bc_ms,
             (double)rss_d_kb / 1024.0,
             skip_reason, stop_reason,
             (unsigned long long)hit[0], (unsigned long long)hit[1],
             (unsigned long long)self_ev,
             atomic_load_explicit(&p->canon_done, memory_order_acquire), p->canon_count);
    nvn_plat_log(NVN_PLAT_LOG_INFO, "warm", msg);
    fprintf(stderr, "[s2a] %s\n", msg);
}

static void gpl_warm_on_all_workers_done(struct gpl_warm_state *p) {
    if (gpl_warm_stopping(p) || (!atomic_load(&p->prog_pairs) && !atomic_load(&p->tsv_pairs))) {
        gpl_warm_log_summary(p, NULL);
        return;
    }
    struct nvk_driver_cache_status after = {0};
    const uint64_t bc0 = now_ns();
    const int measured = nvn_gpu_vk_pipe_cache_status(&after, 1);
    atomic_fetch_add_explicit(&p->budget_check_ns, now_ns() - bc0, memory_order_relaxed);
    if (measured) atomic_store_explicit(&p->last_blob_bytes, after.live_bytes, memory_order_relaxed);
    // 只要本轮有真实成对输入且未被停局打断（含全命中 built_tot==0 及达到 blob_budget 终态），均标记可写 Warm-2 标记，
    // 防止 Warm-1 写标失败后 Warm-2 永不写标或 budget_stop 每局重跑 200 条。
    const size_t pairs = atomic_load_explicit(&p->prog_pairs, memory_order_relaxed) +
                         atomic_load_explicit(&p->tsv_pairs, memory_order_relaxed);
    const int stop_interrupted = gpl_warm_stopping(p);
    if (!stop_interrupted && pairs > 0 && measured &&
        after.epoch == p->before.epoch && after.created &&
        after.live_bytes <= NVK_DRIVER_CACHE_MAX && !after.partial) {
        pthread_mutex_lock(&g_gplw_mu);
        if (g_gplw == p) {
            p->generation = after.created;
            p->complete = 1;
        }
        pthread_mutex_unlock(&g_gplw_mu);
    }
    gpl_warm_log_summary(p, NULL);
}

static void *gpl_warm_worker_main(void *arg) {
    struct gpl_warm_state *p = arg;
    setpriority(PRIO_PROCESS, 0, 5);
    gpl_warm_thread_name("nvk-gpl-warm");
    for (;;) {
        if (gpl_warm_halting(p)) break;
        // 首遇排队时整体等：只对 GPL 子库（只跑规范配方的池不等，见 gpl_warm_build_canon）
        while (!gpl_warm_halting(p) && !p->canon && nvn_vk_pipe_demand_pending() > 0) {
            sched_yield();
            nanosleep(&(const struct timespec){.tv_nsec = 5000000L}, NULL);
        }
        if (gpl_warm_halting(p)) break;

        int have_kind = 0; // 1 = prog_q, 2 = tsv_q, 3 = 规范配方
        size_t canon_idx = 0;
        struct gpl_warm_shader_item sh_it;
        struct gpl_warm_tsv_item tsv_it;
        memset(&sh_it, 0, sizeof sh_it);
        memset(&tsv_it, 0, sizeof tsv_it);

        pthread_mutex_lock(&p->q_mu);
        for (;;) {
            if (gpl_warm_halting(p)) break;
            if (p->prog_head < p->prog_count) {
                sh_it = p->prog_items[p->prog_head++];
                have_kind = 1;
                break;
            }
            if (p->canon_head < p->canon_count) {
                canon_idx = p->canon_head++;
                have_kind = 3;
                break;
            }
            if (p->sealed && p->tsv_head < p->tsv_count) {
                tsv_it = p->tsv_items[p->tsv_head++];
                have_kind = 2;
                break;
            }
            if (p->sealed) break;
            struct timespec dl = s2a_mono_after_ns(20000000ull);   // 单调钟截止（s2a_mono_wait.h）：墙钟跳变不提前醒 / 不拉长
            (void)s2a_cond_wait_mono(&p->q_cv, &p->q_mu, &dl);
        }
        pthread_mutex_unlock(&p->q_mu);
        if (!have_kind) break;

        if (have_kind == 1) {
            // prog_items 入队成功时已占 1 个 shader_enter() 槽位，消费/停局排空释放后配对 shader_leave()。
            if (!gpl_warm_halting(p))
                gpl_warm_compile_pair(p, sh_it.sh[0], sh_it.sh[1], sh_it.part_mask, sh_it.clip_neg1);
            if (sh_it.sh[0]) nvn_gpu_shader_release(sh_it.sh[0]);
            if (sh_it.sh[1]) nvn_gpu_shader_release(sh_it.sh[1]);
            shader_leave();
        } else if (have_kind == 3) {
            gpl_warm_build_canon(p, canon_idx);   // 配方自己进出 shader_enter（nvk_gfx_warm_build）
        } else {
            if (shader_enter()) break;
            gpl_warm_build_tsv_item(p, &tsv_it);
            shader_leave();
        }
        atomic_fetch_add_explicit(&p->done_items, 1, memory_order_relaxed);
        gpl_warm_maybe_log_progress(p);
    }

    // 在 eff_mu 下读写 workers_done / workers_spawned（start 在 eff_mu 下完成全部 pthread_create），
    // 确保即刻停局时零竞态，且最后退出的工作线程在 pthread_join 完成前唯一调用 gpl_warm_on_all_workers_done。
    pthread_mutex_lock(&p->eff_mu);
    const int last_worker = (++p->workers_done == p->workers_spawned);
    pthread_mutex_unlock(&p->eff_mu);
    if (last_worker) {
        gpl_warm_on_all_workers_done(p);
    }
    return NULL;
}

static void nvk_gpl_warm_enqueue_retained(nvn_gpu_shader sh_vs, nvn_gpu_shader sh_fs, int clip_neg1, int padded) {
    if (!sh_vs || !sh_fs || !atomic_load_explicit(&g_gplw_accepting, memory_order_acquire)) {
        if (sh_vs) nvn_gpu_shader_release(sh_vs);
        if (sh_fs) nvn_gpu_shader_release(sh_fs);
        return;
    }
    uint8_t c_vs[32] = {0}, c_fs[32] = {0};
    const int have_vs = gpl_warm_shader_content(sh_vs, c_vs);
    const int have_fs = gpl_warm_shader_content(sh_fs, c_fs);
    int pushed = 0;

    pthread_mutex_lock(&g_gplw_mu);
    struct gpl_warm_state *p = g_gplw;
    if (p && !gpl_warm_halting(p)) {
        pthread_mutex_lock(&p->q_mu);
        if (!p->sealed) {
            atomic_fetch_add_explicit(&p->prog_pairs, 1, memory_order_relaxed);
            if (padded) atomic_fetch_add_explicit(&p->padded_pairs, 1, memory_order_relaxed);
            uint8_t mask = 0;
            if (have_vs && !nvn_hm_get(&p->seen_vs_content, c_vs)) {
                nvn_hm_put(&p->seen_vs_content, c_vs, (void *)1);
                atomic_fetch_add_explicit(&p->uniq_pre, 1, memory_order_relaxed);
                mask |= NVN_GPU_GPL_WARM_PRE;
            }
            if (have_fs && !nvn_hm_get(&p->seen_fs_content, c_fs)) {
                nvn_hm_put(&p->seen_fs_content, c_fs, (void *)1);
                atomic_fetch_add_explicit(&p->uniq_fs, 1, memory_order_relaxed);
                mask |= NVN_GPU_GPL_WARM_FS;
            }
            if (!mask) {
                atomic_fetch_add_explicit(&p->skip_dedup, 1, memory_order_relaxed);
            } else {
                if (p->prog_count == p->prog_cap) {
                    const size_t cap = p->prog_cap ? p->prog_cap * 2 : 256;
                    struct gpl_warm_shader_item *next = realloc(p->prog_items, cap * sizeof *next);
                    if (next) { p->prog_items = next; p->prog_cap = cap; }
                }
                if (p->prog_count < p->prog_cap && shader_enter() == 0) {
                    p->prog_items[p->prog_count++] = (struct gpl_warm_shader_item){
                        .sh = {sh_vs, sh_fs},
                        .part_mask = mask,
                        .clip_neg1 = clip_neg1 ? 1u : 0u,
                    };
                    pushed = 1;
                    pthread_cond_signal(&p->q_cv);
                }
            }
        }
        pthread_mutex_unlock(&p->q_mu);
    }
    pthread_mutex_unlock(&g_gplw_mu);

    if (!pushed) {
        nvn_gpu_shader_release(sh_vs);
        nvn_gpu_shader_release(sh_fs);
    }
}

// 建池状态（不起线程）：路数 = min(debug.s2a.nvk_gpl_warm_workers 缺省 3, 大核数 − 1, 4)，先 1 路校准再放开
static struct gpl_warm_state *gpl_warm_alloc(int (*stopping)(void *), void *user) {
    struct gpl_warm_state *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    p->start_ns = now_ns();
    atomic_store_explicit(&p->last_prog_ns, p->start_ns, memory_order_relaxed);
    p->base_rss_kb = gpl_warm_read_rss_kb();
    p->stopping = stopping;
    p->user = user;
    p->dcc = depth_clip_cap();
    p->cap_w = gpl_warm_big_core_cap();
    int want_w = nvn_plat_flag("nvk_gpl_warm_workers", 3);
    if (want_w < 1) want_w = 1;
    if (want_w > p->cap_w) want_w = p->cap_w;
    p->workers_max = want_w;
    p->eff_limit = 1; // 前 4 次校准 solo 基线后再放开到 workers_max

    const int budget_kb = nvn_plat_flag("nvk_gpl_warm_blob_budget_kb", 0);
    p->blob_budget_bytes = budget_kb > 0 ? ((size_t)budget_kb * 1024u) : ((NVK_DRIVER_CACHE_MAX * 3u) / 4u);
    p->budget_check_stride = (budget_kb > 0 && budget_kb < 4096) ? 10u : 200u;

    pthread_mutex_init(&p->q_mu, NULL);
    pthread_cond_init(&p->q_cv, NULL);
    pthread_mutex_init(&p->eff_mu, NULL);
    pthread_cond_init(&p->eff_cv, NULL);
    nvn_hm_init(&p->seen_vs_content, 32);
    nvn_hm_init(&p->seen_fs_content, 32);
    return p;
}

static void gpl_warm_free(struct gpl_warm_state *p) {
    s2a_libpack_close(p->lp);
    free(p->prog_items);
    free(p->tsv_items);
    free(p->seen_vs_content.slots);
    free(p->seen_fs_content.slots);
    pthread_cond_destroy(&p->eff_cv);
    pthread_mutex_destroy(&p->eff_mu);
    pthread_cond_destroy(&p->q_cv);
    pthread_mutex_destroy(&p->q_mu);
    free(p);
}

// 挂上全局、起工作线程；accepting = 1 时开始收 GPL 成对着色器。返回 0 = 已有池 / 停局 / 一路都没起来（p 归调用方释放）
static int gpl_warm_launch(struct gpl_warm_state *p, int accepting) {
    pthread_mutex_lock(&g_gplw_mu);
    if (g_gplw || gpl_warm_stopping(p)) {
        pthread_mutex_unlock(&g_gplw_mu);
        return 0;
    }
    g_gplw = p;
    const int target_w = p->workers_max < 4 ? p->workers_max : 4;
    pthread_mutex_lock(&p->eff_mu);
    for (int i = 0; i < target_w; ++i) {
        if (nvk_driver_thread_create(&p->workers[p->workers_spawned], gpl_warm_worker_main, p, 0) == 0)
            p->workers_spawned++;
    }
    pthread_mutex_unlock(&p->eff_mu);
    if (!p->workers_spawned) {
        g_gplw = NULL;
        pthread_mutex_unlock(&g_gplw_mu);
        return 0;
    }
    if (accepting) atomic_store_explicit(&g_gplw_accepting, 1, memory_order_release);
    pthread_mutex_unlock(&g_gplw_mu);
    return 1;
}

int nvk_gpl_warm_start(int have_programs, int (*stopping)(void *), void *user) {
    if (!nvn_plat_flag("nvk_gpl_warm", 1) || nvn_plat_flag("no_libpack", 0)) return 0;
    if (!nvn_gpu_vk_gpl_warm_supported() || shader_enter()) return 0;

    pthread_mutex_lock(&g_gplw_mu);
    if (g_gplw) { pthread_mutex_unlock(&g_gplw_mu); shader_leave(); return 1; }
    pthread_mutex_unlock(&g_gplw_mu);

    struct gpl_warm_state *p = gpl_warm_alloc(stopping, user);
    if (!p) { shader_leave(); return 0; }

    const char *root = getenv("S2A_SHADER_REVISION_ROOT");
    const int have_pc = s2a_direct_provider_compile_context(&p->pc) == 0 && p->pc.profile_hash && p->pc.translator_closure;
    const int have_cache = nvn_gpu_vk_pipe_cache_status(&p->before, 0);
    if (have_cache) atomic_store_explicit(&p->last_blob_bytes, p->before.loaded_bytes, memory_order_relaxed);

    // Warm-2 命中 lp_warm_marker（eds-v3 缓存域）直接跳过，wall_ms ≈ 0
    if (root && root[0] && have_pc && have_cache) {
        lp_warm_marker(p->mark_dir, p->mark, root, "libpack-gpl-warm", "nvk-gpl-warm-v1", &p->before, &p->pc);
        if (p->mark_dir[0] && lp_warm_mark_hit(p->mark_dir, p->mark, &p->before)) {
            p->eff_limit = 0;
            gpl_warm_log_summary(p, "marker");
            goto abort_clean;
        }
    }
    // 兜底：measure=0 仅填 loaded_bytes（不调 vkGetPipelineCacheData）；起局已载入缓存超 75% 预算即直接跳过
    if (have_cache && p->before.loaded_bytes > p->blob_budget_bytes) {
        p->eff_limit = 0;
        gpl_warm_log_summary(p, "budget_prev");
        goto abort_clean;
    }

    // 预载可选 TSV 对来源（不盲扫 lib.pack 单阶段）
    if (root && root[0] && have_pc && !gpl_warm_stopping(p)) {
        char dir[1200];
        if (s2a_libpack_open_root(&p->lp, root, dir, sizeof dir, NULL, 0) == S2A_LIBPACK_ROOT_OPEN) {
            nvn_hmap seen_pairs, seen_vs, seen_fs;
            nvn_hm_init(&seen_pairs, 16);
            nvn_hm_init(&seen_vs, 8);
            nvn_hm_init(&seen_fs, 8);
            gpl_warm_read_tsv(p, canon_pairs_open(root, "shader_pairs.tsv", 1), 0, &seen_pairs, &seen_vs, &seen_fs);
            gpl_warm_read_tsv(p, canon_pairs_open(root, "pso_manifest.tsv", 1), 1, &seen_pairs, &seen_vs, &seen_fs);
            gpl_warm_read_tsv(p, canon_pairs_open(root, "pso_late.tsv", 1),     1, &seen_pairs, &seen_vs, &seen_fs);
            free(seen_pairs.slots);
            free(seen_vs.slots);
            free(seen_fs.slots);
            if (!p->tsv_count) { s2a_libpack_close(p->lp); p->lp = NULL; }
        }
    }

    // 清单按开局快照冻结。没有程序和 TSV 对时，连等待封口的线程也不需要。
    if (!have_programs && !p->tsv_count) {
        p->eff_limit = 0;
        gpl_warm_log_summary(p, "no_pairs");
        goto abort_clean;
    }

    if (!gpl_warm_launch(p, 1)) goto abort_clean;
    shader_leave();
    return 1;

abort_clean:
    gpl_warm_free(p);
    shader_leave();
    return 0;
}

int nvk_gpl_warm_canon(struct nvk_gfx_warm_plan *plan, size_t count, int (*stopping)(void *), void *user) {
    if (!plan || !count || shader_enter()) return 0;
    struct gpl_warm_state *p = gpl_warm_alloc(stopping, user);
    if (!p) { shader_leave(); return 0; }
    p->canon = plan;
    p->canon_count = count;
    // 路数取大核上限（不用 GPL 缺省 3）：配方原先预热线程自己也算一路，并池后预热线程只等，少一路就是少一路（12-18 真机 3 路比 4 路首遇慢 48 比 26）
    p->workers_max = p->cap_w;
    p->sealed = 1;   // 没有边跑边送的 GPL 成对来源：取完配方就收工
    if (!gpl_warm_launch(p, 0)) {
        // 已有池只会是 GPL 池（GPL 设备上配方计划为空，见 nvn_gpu_vk_gfx_warm_supported），到这里是缺陷，响亮报
        nvn_plat_log(NVN_PLAT_LOG_RED, "warm", "nvk warm：包内配方没交进并行预热池（已有池 / 停局 / 工作线程起不来），本局不预建配方");
        gpl_warm_free(p);
        shader_leave();
        return 0;
    }
    char msg[192];
    snprintf(msg, sizeof msg, "nvk warm：包内配方 %zu 份交并行预热池，%d 路建（上限 %d，nice 5，绘制路径在建或刚建完 300 毫秒内不开新的一份）",
             count, p->workers_spawned, p->cap_w);
    nvn_plat_log(NVN_PLAT_LOG_INFO, "warm", msg);
    shader_leave();
    return 1;
}

int nvk_gpl_warm_canon_poll(size_t *done) {
    pthread_mutex_lock(&g_gplw_mu);
    struct gpl_warm_state *p = g_gplw;
    int idle = -1;
    if (p) {
        *done = atomic_load_explicit(&p->canon_done, memory_order_acquire);
        pthread_mutex_lock(&p->eff_mu);
        idle = p->workers_done == p->workers_spawned;
        pthread_mutex_unlock(&p->eff_mu);
    }
    pthread_mutex_unlock(&g_gplw_mu);
    return idle;
}

void nvk_gpl_warm_seal(void) {
    pthread_mutex_lock(&g_gplw_mu);
    struct gpl_warm_state *p = g_gplw;
    if (p) {
        atomic_store_explicit(&g_gplw_accepting, 0, memory_order_release);
        pthread_mutex_lock(&p->q_mu);
        p->sealed = 1;
        pthread_cond_broadcast(&p->q_cv);
        pthread_mutex_unlock(&p->q_mu);
    }
    pthread_mutex_unlock(&g_gplw_mu);
}

void nvk_gpl_warm_persist(void) {
    pthread_mutex_lock(&g_gplw_mu);
    struct gpl_warm_state *p = g_gplw;
    if (!p || !p->complete || !p->mark_dir[0] || gpl_warm_stopping(p)) {
        pthread_mutex_unlock(&g_gplw_mu);
        return;
    }
    const int do_flush = !p->flush_requested;
    p->flush_requested = 1;
    char dir[512];
    uint8_t mark[32];
    snprintf(dir, sizeof dir, "%s", p->mark_dir);
    memcpy(mark, p->mark, sizeof mark);
    const uint64_t epoch = p->before.epoch;
    const uint64_t generation = p->generation;
    pthread_mutex_unlock(&g_gplw_mu);

    if (do_flush) nvn_gpu_vk_pipe_cache_flush(now_ns() + 250000000ull);
    const int stored = lp_warm_mark_store(dir, mark, epoch, generation);
    if (!stored) return;
    pthread_mutex_lock(&g_gplw_mu);
    if (g_gplw == p) p->mark_dir[0] = 0;
    pthread_mutex_unlock(&g_gplw_mu);
    nvn_plat_log(stored > 0 ? NVN_PLAT_LOG_INFO : NVN_PLAT_LOG_WARN, "warm",
                 stored > 0 ? "nvk gpl warm: marker=stored" : "nvk gpl warm: marker=store_failed");
}

void nvk_gpl_warm_stop(void) {
    pthread_mutex_lock(&g_gplw_mu);
    struct gpl_warm_state *p = g_gplw;
    atomic_store_explicit(&g_gplw_accepting, 0, memory_order_release);
    g_gplw = NULL;
    if (p) atomic_store_explicit(&p->stop_req, 1, memory_order_release);
    pthread_mutex_unlock(&g_gplw_mu);
    if (!p) return;

    pthread_mutex_lock(&p->q_mu);
    p->sealed = 1;
    pthread_cond_broadcast(&p->q_cv);
    pthread_mutex_unlock(&p->q_mu);
    pthread_mutex_lock(&p->eff_mu);
    pthread_cond_broadcast(&p->eff_cv);
    pthread_mutex_unlock(&p->eff_mu);

    for (int i = 0; i < p->workers_spawned; ++i)
        pthread_join(p->workers[i], NULL);

    // 释放队列中所有尚未被消费的 retained shader，并逐条配对 shader_leave()（零泄漏 / 零 UAF / inflight 归零）
    for (size_t i = p->prog_head; i < p->prog_count; ++i) {
        if (p->prog_items[i].sh[0]) nvn_gpu_shader_release(p->prog_items[i].sh[0]);
        if (p->prog_items[i].sh[1]) nvn_gpu_shader_release(p->prog_items[i].sh[1]);
        shader_leave();
    }
    gpl_warm_log_summary(p, NULL);
    gpl_warm_free(p);
}
