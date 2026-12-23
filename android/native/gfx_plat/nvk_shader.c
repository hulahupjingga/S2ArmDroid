// 着色器来源（graphics/nvn/replay/rp_shader.h 的实现）：回放状态 → 编译事实 → 内容身份 →
//   包内离线库 / 跨局缓存 / 现场编译（C# 翻译器）→ 解析成每阶段 SPIR-V + 绑定表 → 后端着色器。
// 事实与身份的口径沿用保留零件 nvn/nvn_vk_compile_facts.c（它的入参是旧回放器的绘制快照，这里直接从 rp_S 填同一组事实）。
// 三段式：提交线程只捕获「不可变输入快照」（读 rp_S 填事实 / 算内容身份 / pin 住源引用）；工作函数只吃快照
// （离线库 → 跨局缓存 → 现场编译 → parse + 建后端着色器），同一身份在途只有一份；最后在锁里校验会话未停 /
// 代际未变才发布到 g_progs。预热带（nvn/nvn_warm.c）按跨会话清单在后台重建热点程序，真实 draw 直接命中；
// 缓存未命中时由提交线程生成请求；启用需求编译后，worker 只执行不可变请求并返回字节。
// 线程：后台线程不读 rp_S、不编码命令、不提交；nvn_gpu_shader_load 的契约明确允许 [后台]（预取）。
#include "../../../runtime/include/s2a_mono_wait.h"
#if defined(__linux__)
#include <sys/prctl.h>
#endif
#include "rp_shader.h"
#include "rp_state.h"
#include "rp_res.h"
#include "rp_exec.h"
#include "rp_rscale.h"   // 内部分辨率：片元贴图的归一化采样证明（rp_prog.rs_norm）只在开关开着时做
#include "nvn_unimpl.h"
#include "nvn_plat.h"
#include "nvn_longframe.h"
#include "nvn_refl.h"
#include "nvn_fmt_info.h"
#include "nvn_hmap.h"
#include "lp_miss_tally.h"   // 没取到的程序逐键记全，分时窗口成批打出（逐条即时打印仍限量）
#include "direct/compile_request.h"
#include "direct/control.h"
#include "direct/input_identity.h"
#include "direct/source_store.h"
#include "direct/texture_facts.h"
#include "spirv_sampler_use.h"
#include "spirv_layer_out.h"
#include "direct/offline_library.h"
#include "direct/libpack_vk.h"
#include "../../../graphics/nvn/gfx/nvn/dmsh_chain.h"   // b-<DMSH_CHAIN>-vk：出包预编库目录名（同 nvn_vk_draw.c）
#include "direct/program_cache.h"
#include "../../../runtime/src/s2a_sha256.h"
#include "direct/spirv_vs_link_pad.h"
#include "direct/spirv_storage.h"   // s2a_spirv_declares_cap（#1340 Int16 按程序拒收）
#include "direct/jv.h"
#include "s2a_direct_host.h"
#include "nvn/nvn_vk_program_result.h"
#include "nvn/nvn_vk_warp_lanes.h"
#include "nvn/nvn_vk_thread.h"   // 推演取库线程会进驱动编译器（取到后在本线程建图形 / 计算管线），显式开大栈
#include "nvn/nvn_vk_compute_request.h"
#include "nvn/nvn_vk_warm_options.h"
#include "nvn/nvn_vk_pipe_warm.h"   // 管线建累计（rp_shader_tally_window）
#include "nvn/nvn_vk_gfx_warm.h"
#include "nvn/nvn_vk_driver_cache.h"
#include "direct/installed_seed.h"
#include "nvk_gfx_canon_io.h"
#include "nvk_lp_dynset.h"
#include "nvn/nvn_vk_cold_asset.h"
#include "nvn/nvn_vk_cold_guard.h"
#include "nvn/nvn_vk_prog_warm.h"   // 跨会话程序清单（note / stats；build 与 quiesce 在本文件实现）
#include "tensor_rules.h"   // 张量核超分网络的识别（rp_shader_cs_tensor；两端共用）
#include <pthread.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>
#include <errno.h>
#ifdef S2A_ANDROID_DEBUG_ENV
#include <fcntl.h>
#include <sys/file.h>
#endif

// One atomic linearizes session stop with shader admission. The low bits
// retain every active resolver until it has finished using the session, not
// merely until the managed compiler returns.
#define NVK_SHADER_STOP_BIT (1u << 31)
static _Atomic unsigned g_shader_admission;
static _Atomic int g_fu_reflection;
static _Atomic int g_prog_warm_fast = 1, g_prog_canon_key = 1;
static _Atomic int g_libpack_fout_adapt, g_libpack_c0_reads, g_libpack_prepare_reuse;
static _Atomic int g_lp_prep_v2, g_lp_prep_diag;

enum lp_diag_key {
    LP_ALIAS_FG_EMPTY, LP_ALIAS_EMPTY, LP_FG_REQUEST, LP_FG_UNSUPPORTED, LP_FG_HIT,
    LP_FG_PARSE, LP_FG_LOAD, LP_FG_ADMITTED, LP_FG_OUTPUT_REJECT, LP_FG_NUMERIC_REJECT, LP_FG_BUILD_REJECT,
    LP_WARM_HIT, LP_WARM_PARSE, LP_WARM_LOAD, LP_WARM_ADMITTED, LP_WARM_REJECT,
    LP_CLONE_NO_MEMO, LP_CLONE_NO_PREP, LP_CLONE_SCOPE, LP_CLONE_SOURCE, LP_CLONE_C1,
    LP_CLONE_FACT, LP_CLONE_CLASS, LP_CLONE_OOM, LP_CLONE_HIT,
    LP_PUB_NO_REV, LP_PUB_FIXED, LP_PUB_COLD, LP_PUB_FACT, LP_PUB_C1, LP_PUB_SCOPE,
    LP_PUB_CAP, LP_PUB_OOM, LP_PUB_OK, LP_PUB_PEAK_BYTES, LP_DIAG_COUNT
};
static _Atomic uint64_t g_lp_diag[LP_DIAG_COUNT];
static _Atomic int g_lp_diag_reported;

static void lp_diag_add(enum lp_diag_key key) {
    if (atomic_load_explicit(&g_lp_prep_diag, memory_order_relaxed))
        atomic_fetch_add_explicit(&g_lp_diag[key], 1, memory_order_relaxed);
}

static void lp_diag_end(unsigned inflight) {
    if (!atomic_load_explicit(&g_lp_prep_diag, memory_order_relaxed)
        || atomic_exchange_explicit(&g_lp_diag_reported, 1, memory_order_relaxed)) return;
    static const char *const names[LP_DIAG_COUNT] = {
        "alias_fg_empty", "alias_empty", "fg_request", "fg_prep_ineligible", "fg_lib",
        "fg_parse", "fg_load", "fg_admitted", "fg_output_reject", "fg_numeric_reject", "fg_build_reject",
        "warm_gfx_lib", "warm_gfx_parse", "warm_gfx_load", "warm_gfx_admitted", "warm_gfx_reject",
        "clone_no_memo", "clone_no_prep", "clone_scope", "clone_source", "clone_c1",
        "clone_fact", "clone_class", "clone_oom", "clone_hit",
        "pub_no_revision", "pub_fixed_reject", "pub_cold", "pub_fact", "pub_c1", "pub_scope",
        "pub_cap", "pub_oom", "pub_ok", "pub_peak_bytes",
    };
    char line[2048];
    size_t used = (size_t)snprintf(line, sizeof line, "nvk_lp_prep v2=%d inflight=%u",
        atomic_load_explicit(&g_lp_prep_v2, memory_order_relaxed), inflight);
    for (unsigned i = 0; i < LP_DIAG_COUNT && used < sizeof line; i++) {
        uint64_t n = atomic_load_explicit(&g_lp_diag[i], memory_order_relaxed);
        used += (size_t)snprintf(line + used, sizeof line - used, " %s=%llu", names[i], (unsigned long long)n);
    }
    nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", line);
}
static uint64_t now_ns(void);
enum {
    GPD_EPOCH, GPD_FIRST, GPD_EVICTED, GPD_PUBLISHED, GPD_CLONE,
    GPD_FACTS, GPD_ID, GPD_LOCK, GPD_NOTE, GPD_NOTE_FAST, GPD_CANON, GPD_CANON_PROBE, GPD_N
};
struct prog_epoch_diag { uint64_t v[GPD_N]; };
static pthread_mutex_t g_prog_diag_mu = PTHREAD_MUTEX_INITIALIZER;
static struct prog_epoch_diag g_prog_diag_frame;
static nvn_hmap g_prog_diag_seen = {.klen = sizeof(uint64_t)};
static int g_prog_hitch = -1;
enum { PROG_DIAG_SEEN_LIMIT = 65536, PROG_DIAG_SEEN = 1, PROG_DIAG_EVICTED = 2 };

static inline uint64_t prog_diag_start(const struct prog_epoch_diag *d) { return d ? now_ns() : 0; }
static inline void prog_diag_end(struct prog_epoch_diag *d, unsigned bucket, uint64_t t) {
    if (d) d->v[bucket] += now_ns() - t;
}
static void prog_diag_add(const struct prog_epoch_diag *d) {
    pthread_mutex_lock(&g_prog_diag_mu);
    for (unsigned i = 0; i < GPD_N; i++) g_prog_diag_frame.v[i] += d->v[i];
    pthread_mutex_unlock(&g_prog_diag_mu);
}

void nvk_prog_epoch_hitch_take(char *line, size_t n) {
    pthread_mutex_lock(&g_prog_diag_mu);
    const struct prog_epoch_diag d = g_prog_diag_frame;
    g_prog_diag_frame = (struct prog_epoch_diag){0};
    pthread_mutex_unlock(&g_prog_diag_mu);
    if (line && n)
        snprintf(line, n, "长帧程序细分：epoch续用 %llu 首键 %llu 桶逐出 %llu 发布命中 %llu clone %llu"
                 " note快 %llu 规范发布 %llu/%llu facts %.2f id %.2f 锁等 %.2f note %.2f 毫秒",
                 (unsigned long long)d.v[GPD_EPOCH], (unsigned long long)d.v[GPD_FIRST], (unsigned long long)d.v[GPD_EVICTED],
                 (unsigned long long)d.v[GPD_PUBLISHED], (unsigned long long)d.v[GPD_CLONE],
                 (unsigned long long)d.v[GPD_NOTE_FAST],
                 (unsigned long long)d.v[GPD_CANON], (unsigned long long)d.v[GPD_CANON_PROBE],
                 d.v[GPD_FACTS] / 1e6, d.v[GPD_ID] / 1e6, d.v[GPD_LOCK] / 1e6, d.v[GPD_NOTE] / 1e6);
}

#if NVN_LONGFRAME_DIAG
#include "nvk_longframe.inc"
#endif
void nvk_shader_stop(void) {
    unsigned prior = atomic_fetch_or_explicit(&g_shader_admission, NVK_SHADER_STOP_BIT, memory_order_acq_rel);
    if (!(prior & ~NVK_SHADER_STOP_BIT)) lp_diag_end(0);
}
unsigned nvk_shader_inflight(void) {
    unsigned state = atomic_load_explicit(&g_shader_admission, memory_order_acquire);
    if (state == NVK_SHADER_STOP_BIT) lp_diag_end(0);
    return state & ~NVK_SHADER_STOP_BIT;
}
// 会话级在途 / 静默 / 代际清场（定义在下面的状态变量之后：open 在文件前面，用前向声明）。
static void shader_session_state_reset(void);
int nvk_shader_open(void) {
    unsigned expected = NVK_SHADER_STOP_BIT;
    if (atomic_compare_exchange_strong_explicit(&g_shader_admission, &expected, 0, memory_order_acq_rel, memory_order_acquire)) {
        shader_session_state_reset();   // 在途 / 静默位 / 代际清场
    } else if (expected != 0) return -1;
    atomic_store_explicit(&g_prog_canon_key, nvn_plat_flag("nvk_prog_canon_key", 1) != 0, memory_order_relaxed);
    atomic_store_explicit(&g_prog_warm_fast, nvn_plat_flag("nvk_prog_warm_fast", 1) != 0, memory_order_relaxed);
    atomic_store_explicit(&g_fu_reflection, nvn_plat_flag("nvk_fu_reflect_safe", 1) == 1, memory_order_relaxed);
    atomic_store_explicit(&g_libpack_fout_adapt, nvn_plat_flag("nvk_libpack_fout_adapt", 1), memory_order_relaxed);
    atomic_store_explicit(&g_libpack_c0_reads, nvn_plat_flag("nvk_libpack_c0_reads", 1), memory_order_relaxed);
    // 缺省开。调试属性可在重开会话时关闭，供同包对照和排障。
    atomic_store_explicit(&g_libpack_prepare_reuse, nvn_plat_flag("nvk_libpack_prepared_reuse", 1), memory_order_relaxed);
    atomic_store_explicit(&g_lp_prep_v2, nvn_plat_flag("nvk_lp_prep_v2", 1) != 0, memory_order_relaxed);
    for (unsigned i = 0; i < LP_DIAG_COUNT; i++) atomic_store_explicit(&g_lp_diag[i], 0, memory_order_relaxed);
    atomic_store_explicit(&g_lp_diag_reported, 0, memory_order_relaxed);
    atomic_store_explicit(&g_lp_prep_diag, nvn_plat_flag("nvk_lp_prep_diag", 0) != 0, memory_order_relaxed);
    return 0;
}
static int shader_enter(void) {
    unsigned s = atomic_load_explicit(&g_shader_admission, memory_order_acquire);
    for (;;) {
        if ((s & NVK_SHADER_STOP_BIT) || (s & ~NVK_SHADER_STOP_BIT) == NVK_SHADER_STOP_BIT - 1) return -1;
        if (atomic_compare_exchange_weak_explicit(&g_shader_admission, &s, s + 1, memory_order_acq_rel, memory_order_acquire)) return 0;
    }
}
static void shader_leave(void) { atomic_fetch_sub_explicit(&g_shader_admission, 1, memory_order_release); }
// The successful compare/exchange is the compile-admission linearization point.
// Stop after that point sees the resolver in flight and retains its resources.
// 两个阶段共用的本机翻译执行入口。失败、重试也占一次；Stop 拒绝入场不计。
static _Atomic uint64_t g_live_translations;
uint64_t nvk_shader_live_translations(void) { return atomic_load_explicit(&g_live_translations, memory_order_relaxed); }

static int shader_compile_admit(void) {
    unsigned s = atomic_load_explicit(&g_shader_admission, memory_order_acquire);
    for (;;) {
        if (s & NVK_SHADER_STOP_BIT) return 0;
        if (atomic_compare_exchange_weak_explicit(&g_shader_admission, &s, s, memory_order_acq_rel, memory_order_acquire)) {
            atomic_fetch_add_explicit(&g_live_translations, 1, memory_order_relaxed);
            return 1;
        }
    }
}

struct warm_rep_key { void *sh[RP_PROG_STAGES]; struct nvk_warm_draw draw; };
struct lp_prepared;
// 事实复用的探查键（nvk_shader_fact_cache.h 头注释）：编译器探查过的贴图事实位置。p 指向会话级只增区，条目按值拷也安全。
#define FACT_PROBE_HARD 4096   // 探查记录按程序真实需要动态长度存；这是防异常的硬顶（远超实测，超了打红计数、整程序不进复用），不是容量（12-12）
struct fact_probe { uint32_t handle; int32_t cb; uint8_t st; };   // cb 可为打包值（用户常量缓冲里的分离句柄，如 0x11000F）
struct fact_probes { uint16_t n; uint8_t on; const struct fact_probe *p; };
struct entry { struct rp_prog prog; struct nvk_prog_note_proof note_proof; struct nvk_warm_draw draw; struct lp_prepared *prepared; int failed; uint8_t transient_fail; int warm; int warm_hit; uint8_t nowindow_seed; uint8_t nowindow_reused; uint8_t numeric_checked; uint8_t link_padded; struct s2a_frag_outputs outputs; uint8_t outputs_unknown; uint8_t fact_ok; uint32_t fact_mask[4]; struct fact_probes fact_probes; uint8_t res_ok; uint8_t res_key[32]; uint8_t seen; };   // res_key：这份程序的结果合并比对键（结果摘要 / 负载长度 / 阶段数 / c1 的 SHA-256，见 alias_key_hash；结果合并 #1355）；seen：rp_shader_reset 按「同一 entry 只释放一次」去重时的临时标记   // fact_*：结果字节里读出的「编译器实际读了哪些绑定事实」（nvk_shader_fact_cache.h），work_run 里算好，发布后由提交线程入表   // warm：预热带发布；warm_hit：已被真实 draw 采用过一次（验收计数口径）
// 只要绑定反射（rp_shader_reflect_compute，张量核超分网络顶替）：置位期间 build_compute 只解析绑定、不装着色器，resolve_compute_slow 只取在手的结果字节（离线库 / 跨局缓存 / 出包预编库）、
//   不现编、不发布进 g_progs（同 iOS nvn_mtl.m t_refl_only）。出包预编库按 reflect_only 取（libpack_fetch）：只要绑定表，不核存储窗口变体 / 能力 / 共享内存这些执行闸。只在提交线程上置位
static _Thread_local int t_cs_refl;
static nvn_hmap g_refl = {.klen = 32};    // 只要反射取到的计算程序（rp_shader_reflect_compute）：内容身份 → struct entry *（只有绑定、sh 为空）。只提交线程读写，rp_shader_reset 放
static nvn_hmap g_progs = {.klen = 32};   // 内容身份（SHA-256）→ struct entry *。结果合并后，同一份结果的多个身份指向同一个 entry（拥有者只有一个，见 rp_shader_reset）
// 暖发布索引：64 位摘要只定位，原文逐字节复核。所有权随本局 g_progs，碰撞保留各项。
struct canon_pub {
    const struct nvk_prog_canon_input *input;
    struct canon_pub *next;
    struct entry *entry;
    struct nvk_prog_note_proof alias_proof;
};
static nvn_hmap g_canon_pub = {.klen = sizeof(uint64_t)};
static _Atomic unsigned g_canon_pub_n;
// 结果合并（#1355）：比对键（见 alias_key_hash：缓存文件头里的结果摘要 + 负载长度 + 阶段数 + c1）→ struct entry *（只借用；g_progs_mu 下读写；整表随 rp_shader_reset 清）。
// 同一份编译结果的不同身份共用一个 entry（一份着色器句柄，管线缓存按句柄比，所以管线也合并）。缺省打开；debug.s2a.nvk_alias=0 关闭（只有调试包读，出包版恒走缺省）。
static nvn_hmap g_res_tab = {.klen = 32};
static _Atomic int g_res_ready;   // g_progs_mu 下发布真正入表的首项与 reset；查表仍须持锁。
static _Atomic uint64_t g_n_alias_fg, g_n_alias_bg, g_n_alias_probe, g_n_alias_nores, g_n_alias_nofile, g_n_alias_badfile;   // 合并（前台 / 预热带）/ 读头次数 / 头好但没有比对键一致的常驻程序 / 没有缓存文件 / 缓存文件坏
static int alias_on(void) { static int v = -1; if (v < 0) v = nvn_plat_flag("nvk_alias", 1) ? 1 : 0; return v; }
// 事实复用放宽（nvk_shader_fact_cache.h 头注释）：完整组合表后面允许带高槽直连事实、认请求开关 requiresLinkedVaryingInterface 这个依赖来源。
// 缺省启用。只有完整组合表、已识别的依赖与反射证明成立时才复用，其他请求继续按完整身份查找。
// debug.s2a.nvk_fact_wide=1 / 0 在调试包里强制开 / 关（出包版恒走缺省）；关 = 原来的两道闸。g_n_fact：事实复用命中的新身份数（「程序累计」读数）。
#define NVK_FACT_WIDE_DEFAULT 1
static _Atomic uint64_t g_n_fact;
// 事实复用登记出包预编库程序（nvk_shader_fact_cache.h fact_cache_mask_lib）：缺省开；nvk_fact_lib=0 退回「每个身份各一份程序条目」。
//   库件克隆（lp_prepared）共用着色器句柄与管线，但每个新身份仍各建一个程序条目：室外一局同一组库件裂成约 3 万个身份
static int fact_lib_on(void) {
    static _Atomic int on = -1;   // 只有提交线程问，原子只为与其它开关写法一致
    int v = atomic_load_explicit(&on, memory_order_relaxed);
    if (v < 0) { v = nvn_plat_flag("nvk_fact_lib", 1) != 0; atomic_store_explicit(&on, v, memory_order_relaxed); }
    return v;
}
static int fact_wide(void) { static int v = -1; if (v < 0) v = nvn_plat_flag("nvk_fact_wide", NVK_FACT_WIDE_DEFAULT) ? 1 : 0; return v; }
// g_progs 与「同身份在途」表共用一把锁：nvn_hm 不是线程安全的，而预热带（[后台]）与提交线程都会查找/发布。
// 锁只覆盖表结构与 entry 标志；parse、建后端着色器、编译都在锁外（否则预热带持锁建对象会挡住回放线程）。
static pthread_mutex_t g_progs_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_progs_cv = PTHREAD_COND_INITIALIZER;
static _Atomic uint64_t g_progs_epoch;   // rp_shader_reset / 下一次 open 推进：换代前开始的后台结果一律不得发布
static int g_warm_quiesced;      // 预热收拢后（本局）后台不得再发布：收尾路径不再依赖线程是否真的退出了
// 同身份在途：谁先认领谁做，另一个等结果（提交线程超 2 秒打一行红但继续等，契约同 iOS pso_pend_take）。
enum { INFLIGHT_MAX = 128 };
struct inflight_ent { uint8_t identity[32]; uint8_t used, bg; };
static struct inflight_ent g_inflight[INFLIGHT_MAX];
static unsigned g_inflight_n, g_inflight_bg;   // bg：预热带认领、尚未结束的构建数（quiesce 等它）

// ---------- 程序借用（rp_shader.h 的借用合同）----------
// 谁用：后台消费者（管线预热，以后预取）拿到 rp_prog* 之后，整段使用期间必须持有借用。
// 谁等：预热静默（nvk_shader_warm_quiesce）与收尾（rp_shader_reset）。代际 / 停局位只能决定
//       「迟到的结果要不要安装」，不能证明对象还活着——所以释放 entry 之前必须等借用归零。
// 表：身份 → 未归还次数，定长 256 格线性查（借用次数与「同时在建管线的条数」同量级）。满了如实
// 返回 -1 并计数，不静默降级成裸指针（那正是这条合同要防的东西）。
// 锁：只在 g_progs_mu 下读写——与「发布 / 查找 / 静默 / 收尾」同一把锁，借用与 reset 因此有唯一先后。
enum { BORROW_SLOTS = 256 };
struct borrow_ent { uint8_t identity[32]; unsigned n; };   // n == 0 = 空槽（identity 内容不作数）
static struct borrow_ent g_borrow[BORROW_SLOTS];
static unsigned g_borrowed;         // 当前未归还数（= 所有槽 n 之和）
static unsigned g_borrow_peak;      // 上次成功收尾以来的峰值（读数）
static uint64_t g_borrow_rejected;  // 借不到的次数：停局 / 参数错 / 借用表满（读数）
static uint64_t g_borrow_unmatched; // 没有对应借用的归还（调用方 bug，读数）
static uint64_t g_retained_progs;   // 收尾时借用未归零、改成泄漏到进程结束的程序记录总数（读数）
static int g_borrow_full_said, g_borrow_unmatched_said;   // 这两类异常只报一次红（计数照常累加）
// 借用读数快照（锁内取；借用表与计数器只在 g_progs_mu 下改）。
struct borrow_snap { unsigned borrowed, peak; uint64_t rejected, unmatched, retained; };
static void borrow_snap_take(struct borrow_snap *s) {
    pthread_mutex_lock(&g_progs_mu);
    s->borrowed = g_borrowed; s->peak = g_borrow_peak;
    s->rejected = g_borrow_rejected; s->unmatched = g_borrow_unmatched; s->retained = g_retained_progs;
    pthread_mutex_unlock(&g_progs_mu);
}
// 一行读数：「借用 N（峰值 M）/ 拒绝 k」。正常收尾用 INFO（借用为 0 也打一行，证明判据真的看过借用），
// 收尾被拒绝时用 RED——未静默状态留在读数里，不只看一次性告警。
static void borrow_log(int level, const char *phase, const struct borrow_snap *s) {
    char b[256];
    size_t off = (size_t)snprintf(b, sizeof b, "程序借用读数 phase=%s 借用 %u（峰值 %u）/ 拒绝 %llu",
                                  phase, s->borrowed, s->peak, (unsigned long long)s->rejected);
    if (off < sizeof b && s->unmatched)
        off += (size_t)snprintf(b + off, sizeof b - off, " 无主归还 %llu", (unsigned long long)s->unmatched);
    if (off < sizeof b && s->retained)
        off += (size_t)snprintf(b + off, sizeof b - off, " 收尾保留 %llu 份（泄漏到进程结束）", (unsigned long long)s->retained);
    nvn_plat_log(level, "shader", b);
}
static struct { uint64_t session, generation; uint8_t sha[32]; int ok; } g_profile;
// 后台也会读/加：跨局缓存 / 离线库命中数（日志与统计用）。
static _Atomic uint64_t g_n_offline, g_n_cache, g_n_compiled, g_n_failed;
uint64_t rp_shader_compiled_programs(void) { return atomic_load_explicit(&g_n_compiled, memory_order_relaxed); }
static _Atomic uint64_t g_live_ns;   // 现场编译（live_compile）墙钟合计，图形与计算两处；长帧行「现编毫秒」的程序那份
uint64_t rp_shader_compile_ns(void) { return atomic_load_explicit(&g_live_ns, memory_order_relaxed); }
// 会话级在途 / 静默 / 代际清场（nvk_shader_open 用它；定义放在状态变量之后）。
static void shader_session_state_reset(void) {
    pthread_mutex_lock(&g_progs_mu);
    g_progs_epoch++;
    g_warm_quiesced = 0;
    memset(g_inflight, 0, sizeof g_inflight);
    g_inflight_n = g_inflight_bg = 0;
    pthread_mutex_unlock(&g_progs_mu);
}
static int g_texpool_logged, g_texpool_last_over_limit, g_texpool_diag;
static uint64_t g_pool_programs, g_pool_attempts, g_pool_compiled, g_pool_rejected, g_pool_unsupported;
static uint64_t g_pool_request_rejected, g_pool_request_facts, g_pool_request_other;
static struct { char name[80]; uint64_t count; } g_pool_reasons[64];
static unsigned g_pool_reason_count;
// 编译被拒时的上下文日志（#999，只加日志）的行数预算：每个会话两类各最多 REJECT_LINES_MAX 行（拒收只在编译时偶发，不在热路径上；预算只防失控）。
// 超出预算的只计数不打行；g_*_total 是两类各自被拒的总条数（含没打出来的），截断时在拒绝原因读数里补一行「已截断，共 N 条」（pool_reject_lines）。
enum { REJECT_LINES_MAX = 128 };
static unsigned g_reject_lines, g_img_reject_lines, g_reject_total, g_img_reject_total;

static void sha256(const void *p, size_t n, uint8_t out[32]) { s2a_sha256 c; s2a_sha256_init(&c); s2a_sha256_update(&c, p, n); s2a_sha256_final(&c, out); }
static void red1(const char *name, const char *why) { if (nvn_unimpl("shader", name, NULL) == 1) nvn_plat_log(NVN_PLAT_LOG_RED, "shader", why); }
// 后端拒装着色器时记哪一项（#1340）：设备没 shaderInt16、模块又声明了 Int16 的，具名 int16_not_supported（只拒这个程序，不整局停）；其余照旧。
static void red_load(nvn_gpu_rc rc, const nvn_gpu_shader_src *src, const char *fallback, const char *why) {
    red1(rc.code == NVN_GPU_E_UNSUPPORTED && s2a_spirv_declares_cap(src->blob, src->bytes, 22) == 1 ? "int16_not_supported" : fallback, why);
}
// 不需要 _GNU_SOURCE 的 strdup：快照要活过后台线程，profile 原文 / closure / profileHash 必须各存一份。
static char *dup_str(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s) + 1;
    char *d = (char *)malloc(n);
    if (d) memcpy(d, s, n);
    return d;
}

// ---- 来源缓存（g_progs）与同身份在途 ----
static int shader_stopped(void) { return (atomic_load_explicit(&g_shader_admission, memory_order_acquire) & NVK_SHADER_STOP_BIT) != 0; }
static uint64_t mono_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t)ts.tv_sec * 1000ull + (uint64_t)ts.tv_nsec / 1000000ull; }
// 准备产物持有阶段与 C1。每个完整身份的 entry 保留自己的状态，借用者和备忘各持一个引用。
struct lp_prepared {
    _Atomic unsigned refs;
    struct rp_prog prog;
    struct s2a_frag_outputs outputs;
    uint8_t outputs_unknown;
    uint8_t source_key[32];
    uint8_t num_class[2][RP_PROG_ENT_MAX];   // 采样数值类（lp_sampled_num_class），v2 按绑定表下标、关时按组合槽号
    uint64_t epoch, session, generation;
    size_t bytes;
};

// rp_mesh 引用原地保存的布局和元数据。入口对象只在所有阶段成功后发布。
struct mesh_owner {
    struct rp_mesh rp;
    struct s2a_libpack_mesh pack;
    struct entry *task, *mesh;
};
static void mesh_free(const struct rp_mesh *mesh);
static void vac_free(const struct rp_vac *v);
static void prog_release(struct rp_prog *p) {
    for (int st = 0; st < RP_PROG_STAGES; st++)
        if (p->sh[st]) nvn_gpu_shader_release(p->sh[st]);
    if (p->cold) {
        nvn_gpu_shader_release(p->cold->fragment);
        free((void *)p->cold);
    }
    vac_free(p->vac); p->vac = NULL;
    mesh_free(p->mesh); p->mesh = NULL;
    for (int st = 0; st < RP_PROG_STAGES; st++) free((void *)p->c1[st]);
    free(p->tess);
}

static void lp_prepared_release(struct lp_prepared *p) {
    if (p && atomic_fetch_sub_explicit(&p->refs, 1, memory_order_acq_rel) == 1) {
        prog_release(&p->prog);
        free(p);
    }
}

// 释放一个 entry。调用方之后不得再持有该指针。
static void entry_free(struct entry *e) {
    if (!e) return;
    if (e->prepared) lp_prepared_release(e->prepared);
    else prog_release(&e->prog);
    free(e);
}
static void mesh_free(const struct rp_mesh *mesh) {
    if (!mesh) return;
    struct mesh_owner *owner = (struct mesh_owner *)mesh;
    entry_free(owner->task);
    entry_free(owner->mesh);
    s2a_libpack_mesh_free(&owner->pack);
    free(owner);
}
// 程序对象拷一份阶段 st 的 c1 常量段（整段；不足 0x100 的不算捕获，同 source_store / 预热清单的判据）。
// 只截前 0x100 字节时，读到后段的着色器全读 0（八方旅人调色 LUT 读到第 2304 字节 → LUT 全 0 → 场景整幅黑）。
static void prog_c1_take(struct rp_prog *p, int st, const uint8_t *c1, uint32_t bytes) {
    if (!c1 || bytes < 0x100 || p->c1[st]) return;
    uint8_t *x = calloc(1, ((size_t)bytes + 15u) & ~(size_t)15u);   // 存储补齐到 16 字节：回放核心按 16 字节补齐整段绑定（rp_draw NVN_RB_C1），补齐部分是 0
    if (!x) return;
    memcpy(x, c1, bytes); p->c1[st] = x; p->c1_len[st] = bytes; p->c1_ok |= (uint8_t)(1u << st);
    if (bytes > 0x100) {   // 读数：超过 0x100 的 c1（修前后段读 0 的那类）本局出现了几份，前 4 份各打一行
        static _Atomic uint32_t said; uint32_t k = atomic_fetch_add(&said, 1);
        if (k < 4) { char m[96]; snprintf(m, sizeof m, "c1 常量段整段 %u 字节（阶段 %d，本局第 %u 份超过 256 字节）", (unsigned)bytes, st, (unsigned)k + 1); nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", m); }
    }
}
// 预热记录带上阶段 st 的 c1 整段（指针只在 nvk_prog_warm_note 调用期间读，清单自己存一份只读副本）。
//   不足 0x100（没捕获）不记，同 build 的判据。返回 1 = 记上。
static int rec_c1_put(struct nvk_prog_rec *rec, int st, const uint8_t *c1, uint32_t bytes) {
    if (!c1 || bytes < NVK_PROG_REC_C1_MIN || bytes > NVK_PROG_REC_C1_MAX) return 0;
    rec->c1[st] = c1; rec->c1_len[st] = bytes; rec->c1_ok |= (uint8_t)(1u << st);
    return 1;
}
static struct entry *progs_get_locked(const uint8_t identity[32]) { return (struct entry *)nvn_hm_get(&g_progs, identity); }
// 锁内取已发布项；预建对象第一次被真实 draw 采用时置 warm_hit 并回报。
// 验收口径：draw_hits = 有多少份「预建程序」被真实 draw 采用过，**每份只计一次**（不是每笔绘制——
// 一份程序被画几千笔会把读数放大成百万级，失去意义）。*failed/*adopted 只在对应指针非空时写。
static struct entry *progs_get_adopted_locked(const uint8_t identity[32], int *failed, int *adopted) {
    struct entry *e = progs_get_locked(identity);
    if (failed) *failed = e && e->failed;
    if (adopted) *adopted = 0;
    if (e && !e->failed && e->warm && !e->warm_hit) { e->warm_hit = 1; if (adopted) *adopted = 1; }
    return e;
}
static void note_warm_adoption(const struct entry *e, const uint8_t identity[32]) {
    nvk_prog_warm_stat_draw_hit();
    if (e->nowindow_seed) {
        char msg[96];
        snprintf(msg, sizeof msg, "非窗口种子程序首绘采用 %02x%02x%02x%02x", identity[0], identity[1], identity[2], identity[3]);
        nvn_plat_log(NVN_PLAT_LOG_INFO, "warm", msg);
    }
}
static struct inflight_ent *inflight_find_locked(const uint8_t identity[32]) {
    for (unsigned i = 0; i < INFLIGHT_MAX; i++) if (g_inflight[i].used && !memcmp(g_inflight[i].identity, identity, 32)) return &g_inflight[i];
    return NULL;
}
// 认领：1 = 认领成功（由本线程做）；0 = 已在途；-1 = 表满 / 停局 / 预热已静默。
static int inflight_claim_locked(const uint8_t identity[32], int bg) {
    if (inflight_find_locked(identity)) return 0;
    if (shader_stopped() || (bg && g_warm_quiesced)) return -1;
    for (unsigned i = 0; i < INFLIGHT_MAX; i++) {
        if (g_inflight[i].used) continue;
        memset(&g_inflight[i], 0, sizeof g_inflight[i]);
        memcpy(g_inflight[i].identity, identity, 32);
        g_inflight[i].used = 1; g_inflight[i].bg = (uint8_t)(bg ? 1 : 0);
        g_inflight_n++; if (bg) g_inflight_bg++;
        return 1;
    }
    return -1;
}
static void inflight_done_locked(const uint8_t identity[32]) {
    struct inflight_ent *f = inflight_find_locked(identity);
    if (!f) return;
    if (f->bg && g_inflight_bg) g_inflight_bg--;
    if (g_inflight_n) g_inflight_n--;
    f->used = 0;
    pthread_cond_broadcast(&g_progs_cv);
}
enum { PEEK_FETCH_Q = 1024, PEEK_SUB_MAX = 128, PEEK_NOTIFY_Q = 1024 };
struct peek_sub { uint8_t used; uint8_t identity[32]; uint64_t epoch; void (*done)(void *, const struct rp_prog *); void *ctx; };
struct peek_queued_ent { uint8_t identity[32]; uint64_t epoch; };
static struct peek_sub g_peek_subs[PEEK_SUB_MAX];               // 受 g_progs_mu 保护：同程序多 PSO 订阅者
static struct peek_queued_ent g_pf_queued[PEEK_FETCH_Q];        // 受 g_progs_mu 保护：已入 g_pf_q 待取的图形程序身份
// 同一把 g_progs_mu。只走已占用的槽，队空时只看 16 个字；环绕、撤销和换代均允许留洞。
_Static_assert(PEEK_FETCH_Q % 64 == 0, "whole occupancy words");
static uint64_t g_pf_used[PEEK_FETCH_Q / 64];
static int pf_queued_find_locked(const uint8_t identity[32], uint64_t epoch) {
    for (int w = 0; w < PEEK_FETCH_Q / 64; w++) {
        for (uint64_t bits = g_pf_used[w]; bits; bits &= bits - 1) {
            const int i = w * 64 + __builtin_ctzll(bits);
            if (g_pf_queued[i].epoch == epoch && !memcmp(g_pf_queued[i].identity, identity, 32)) return i;
        }
    }
    return -1;
}
static int pf_queued_add_locked(const uint8_t identity[32], uint64_t epoch) {
    for (int w = 0; w < PEEK_FETCH_Q / 64; w++) {
        const uint64_t avail = ~g_pf_used[w];
        if (!avail) continue;
        const int bit = __builtin_ctzll(avail), i = w * 64 + bit;
        g_pf_used[w] |= UINT64_C(1) << bit;
        memcpy(g_pf_queued[i].identity, identity, 32); g_pf_queued[i].epoch = epoch;
        return i;
    }
    return -1;
}
static void pf_queued_drop_locked(int i, const uint8_t identity[32], uint64_t epoch) {
    if (i >= 0 && i < PEEK_FETCH_Q && g_pf_queued[i].epoch == epoch && !memcmp(g_pf_queued[i].identity, identity, 32))
        g_pf_used[i / 64] &= ~(UINT64_C(1) << (i % 64));
}
static int peek_sub_add_locked(const uint8_t identity[32], uint64_t epoch, void (*done)(void *, const struct rp_prog *), void *ctx) {
    for (int i = 0; i < PEEK_SUB_MAX; i++) {
        if (g_peek_subs[i].used) continue;
        g_peek_subs[i].used = 1; memcpy(g_peek_subs[i].identity, identity, 32);
        g_peek_subs[i].epoch = epoch; g_peek_subs[i].done = done; g_peek_subs[i].ctx = ctx;
        return 0;
    }
    return -1;
}
static int peek_subs_detach_locked(const uint8_t identity[32], struct peek_sub *out, int cap) {
    int n = 0;
    for (int i = 0; i < PEEK_SUB_MAX; i++) {
        if (!g_peek_subs[i].used || memcmp(g_peek_subs[i].identity, identity, 32)) continue;
        if (n < cap) out[n++] = g_peek_subs[i];
        g_peek_subs[i].used = 0;
    }
    return n;
}
static int peek_subs_detach_all_locked(struct peek_sub *out, int cap) {
    int n = 0;
    for (int i = 0; i < PEEK_SUB_MAX; i++) {
        if (!g_peek_subs[i].used) continue;
        if (n < cap) out[n++] = g_peek_subs[i];
        g_peek_subs[i].used = 0;
    }
    return n;
}
static void peek_subs_dispatch(const struct peek_sub *subs, int n, int ok, uint64_t cur_epoch);
void rp_peek_on_shader_miss(void) __attribute__((weak));   // rp_peek.inc：前台现编前提前触发推演；隔离宿主用例不链它
void rp_lf_prog_add(uint64_t ns) __attribute__((weak));   // rp_draw.c 长帧拆账「取程序」：慢路墙钟纳秒；隔离宿主用例不链它

static void inflight_abort(const uint8_t identity[32]) {
    struct peek_sub detached[PEEK_SUB_MAX]; int n_det = 0; uint64_t ep = 0;
    pthread_mutex_lock(&g_progs_mu);
    inflight_done_locked(identity);
    ep = g_progs_epoch;
    if (pf_queued_find_locked(identity, ep) < 0) n_det = peek_subs_detach_locked(identity, detached, PEEK_SUB_MAX);
    pthread_mutex_unlock(&g_progs_mu);
    if (n_det) peek_subs_dispatch(detached, n_det, 0, ep);
}
// 绑定核对拒收（lib_bad）的出库程序被现编版顶替后，旧 entry 从身份表摘除但对象不立刻释放：
// 预热后台可能还借用它（rp_prog* 在借用方手里）。登记到这里，收尾按借用判据统一回收；表满宁可泄漏不 UAF。
static struct entry *g_orphan[128]; static unsigned g_n_orphan;
static void orphan_note(struct entry *e) {   // 调用方持 g_progs_mu
    if (g_n_orphan < sizeof g_orphan / sizeof g_orphan[0]) g_orphan[g_n_orphan++] = e;
}
// 发布。返回 1 = 插入（entry 归 g_progs）；0 = 同身份已存在（*existing 给出，调用方释放自己的 entry）；
// -1 = 丢弃（停局 / 代际变了 / 预热已静默；调用方释放自己的 entry）。首次结果为准：失败项与成功项互不覆盖
// （与原有 g_progs 语义一致：同一份输入只编一次，失败也不反复编）。lib_bad 旧项例外：绑定核对拒收的出库版
// 被现编版顶替（对象转入孤儿表，借用方手里那份仍有效）。
// 一组着色器句柄 → 第一个带着它发布的身份（预热清单的代表，见 rp_prog.warm_identity）。句柄由已发布的 entry 持有到会话收尾，
// 指针在一局内不会复用；g_progs_mu 下读写，随 rp_shader_reset 清。值 = 32 字节身份（malloc，表里持有）。
// 哈希只读到 draw 末尾，忽略结构尾部对齐填充。
#define WARM_REP_KEY_BYTES (offsetof(struct warm_rep_key, draw) + sizeof(struct nvk_warm_draw))
static nvn_hmap g_warm_rep = {.klen = WARM_REP_KEY_BYTES};
static void warm_rep_locked(struct entry *e, const uint8_t identity[32]) {
    struct rp_prog *p = &e->prog;
    if (p->mesh) return;   // 拉取 VS/FS 句柄相同不能代表同一对任务/网格核
    // 即使本笔屏蔽了整数输出、当前模块句柄相同，下一局也不能把不同变体的管线事实归到同一代表。
    struct warm_rep_key key = {.draw = e->draw};
    int any = 0;
    for (int st = 0; st < RP_PROG_STAGES; st++) { key.sh[st] = (void *)p->sh[st]; any |= p->sh[st] != NULL; }
    if (!any) return;
    uint8_t *rep = nvn_hm_get(&g_warm_rep, &key);
    if (!rep && (rep = malloc(32))) {
        memcpy(rep, identity, 32);
        (void)nvn_hm_put(&g_warm_rep, &key, rep);
    }
    if (rep) memcpy(p->warm_identity, rep, 32);
}
static const uint8_t *prog_warm_identity(const struct rp_prog *p) {
    uint8_t acc = 0;
    for (int i = 0; i < 32; i++) acc |= p->warm_identity[i];
    return acc ? p->warm_identity : p->identity;
}
// 记进程序清单：这份程序不是代表，就给代表那条加一次使用，自己按「变体」记（rec.alias = 1）——管线预热靠代表就够，
//   但变体身份不预热发布的话，真实绘制首遇它要在提交线程上从跨局缓存读盘、建程序（12-06 鸿蒙 01004D300C5A：
//   一窗 100–130 个、长帧里「取程序」538 / 817 毫秒）；变体在预热里排在管线之后（nvk_prog_warm_take_alias）。
//   代表不在清单里（被挤掉）就照代表记自己。
static void prog_warm_note(const struct nvk_prog_rec *rec, const struct rp_prog *p) {
    const uint8_t *rep = prog_warm_identity(p);
    struct nvk_prog_rec r = *rec;
    r.alias = memcmp(rep, rec->identity, 32) && nvk_prog_warm_touch(rep);
    nvk_prog_warm_note(&r);
}
static uint64_t canon_digest(const uint8_t *bytes, uint32_t len) {
    return nvn_hm_hash(bytes, len);
}

static void warm_prove_entry(struct nvk_prog_note_proof *proof, const struct nvk_prog_rec *rec, const struct rp_prog *p) {
    // 绑定实际发布对象持有的不可变 C1，覆盖复制失败或工件与清单不一致的情况。
    struct nvk_prog_rec r = *rec;
    r.c1_ok = 0;
    for (int st = 0; st < NVK_PROG_REC_STAGES; st++)
        if (p->c1_ok & (1u << st)) (void)rec_c1_put(&r, st, p->c1[st], p->c1_len[st]);
    (void)nvk_prog_warm_prove(proof, &r, prog_warm_identity(p));
}

static void canon_publish_locked(const uint8_t identity[32], struct entry *entry) {
    if (!atomic_load_explicit(&g_prog_canon_key, memory_order_relaxed) ||
        atomic_load_explicit(&g_canon_pub_n, memory_order_relaxed) >= 16384u) return;
    struct nvk_prog_rec rec;
    struct nvk_prog_canon_input *input = nvk_prog_warm_take_input(identity, &rec);
    if (!input) return;
    struct canon_pub *pub = calloc(1, sizeof *pub);
    if (!pub) { free(input); return; }
    pub->input = input;
    pub->entry = entry;
    if (memcmp(identity, entry->prog.identity, 32) && atomic_load_explicit(&g_prog_warm_fast, memory_order_relaxed))
        warm_prove_entry(&pub->alias_proof, &rec, &entry->prog);
    const uint64_t key = canon_digest(input->bytes, input->len);
    pub->next = nvn_hm_get(&g_canon_pub, &key);
    (void)nvn_hm_put(&g_canon_pub, &key, pub);
    atomic_fetch_add_explicit(&g_canon_pub_n, 1, memory_order_release);
}

static int progs_publish(const uint8_t identity[32], struct entry *e, const struct nvk_prog_rec *warm_rec,
                         uint64_t epoch, struct entry **existing, int *failed) {
    const int from_warm = warm_rec != NULL;
    if (existing) *existing = NULL;
    if (failed) *failed = 0;
    struct peek_sub detached[PEEK_SUB_MAX]; int n_det = 0; int sub_ok = 0; uint64_t pub_epoch = 0;
    pthread_mutex_lock(&g_progs_mu);
    struct entry *have = progs_get_locked(identity);
    int rc;
    if (have && !have->prog.lib_bad) { if (existing) *existing = have; if (failed) *failed = have->failed; sub_ok = !have->failed; inflight_done_locked(identity); rc = 0; }
    else if (shader_stopped() || epoch != g_progs_epoch || (from_warm && g_warm_quiesced)) {
        // 发布被拒（停局 / 换代 / 预热已静默）：认领必须在这里结束——否则在途表里留一条永不完成的记录，
        // 之后同身份的 draw 会在 await_inflight 上一直等到停局，预热静默检查也会一直报「有在途」。
        inflight_done_locked(identity);
        rc = -1;
    } else {
        e->warm = from_warm;
        if (failed) *failed = e->failed;
        sub_ok = !e->failed;
        if (!e->failed) {
            warm_rep_locked(e, identity);
            if (warm_rec && warm_rec->stage_mask != 32u && atomic_load_explicit(&g_prog_warm_fast, memory_order_relaxed))
                warm_prove_entry(&e->note_proof, warm_rec, &e->prog);
        }
        struct entry *old = (struct entry *)nvn_hm_put(&g_progs, identity, e);
        if (from_warm && !e->failed) canon_publish_locked(identity, e);
        if (old && old != e) orphan_note(old);   // lib_bad 旧项被顶替：转孤儿表，借用方持有的指针仍有效
        if (alias_on() && e->res_ok && !e->failed && !nvn_hm_get(&g_res_tab, e->res_key)) {
            (void)nvn_hm_put(&g_res_tab, e->res_key, e);   // 比对键相同的以后由它代表
            if (g_res_tab.n == 1) atomic_store_explicit(&g_res_ready, 1, memory_order_release);
        }
        inflight_done_locked(identity);
        rc = 1;
    }
    pub_epoch = g_progs_epoch;
    if (rc >= 0 || pf_queued_find_locked(identity, pub_epoch) < 0) n_det = peek_subs_detach_locked(identity, detached, PEEK_SUB_MAX);
    pthread_mutex_unlock(&g_progs_mu);
    if (n_det) peek_subs_dispatch(detached, n_det, sub_ok, pub_epoch);
    return rc;
}
// 结果合并的比对键（#1355）。除「结果摘要 + 负载长度」外，挂在程序对象上、**由身份推出来而不是由负载字节读出来**的东西都在这里比对，不一致就不合并：
//   · nst：阶段数（由身份的阶段掩码来；build 用它校验结果阶段、也用它定支持绑定的阶段掩码）；
//   · c1：每个阶段的 c1 常量段 + 「有没有」（来自请求方的源快照；c1 不在身份里——身份的源摘要只覆盖 control‖code——所以不能靠「身份相同」推出它相同）。
// 其余字段（着色器句柄、绑定表 / 反射、贴图声明、支持缓冲长度、属性 / 片元输出掩码、c0 读集、base instance 判定）全由负载字节唯一决定，
// z_raw 只由设备能力决定（本局内是常数）；出包预编库 / 离线库来的程序不带结果摘要，永远不进结果表。
struct alias_key { int nst; uint8_t c1_ok; const uint8_t *c1[RP_PROG_STAGES]; uint32_t c1_len[RP_PROG_STAGES]; };   // c1[st] / c1_len[st] 仅当 c1_ok 的位 st 为 1 时有效（整段）
// 比对键 = SHA-256(结果摘要 ‖ 负载长度 ‖ 阶段数 ‖ c1 有无位 ‖ 各有 c1 阶段的（c1 长度 ‖ c1 整段）)。键里每一项都改一下 → 键就变 → 不合并（见 nvk_shader_alias_test.c 的逐项负对照）。
// 有无位单独编进去：否则「只有阶段 0 有这段 c1」与「只有阶段 1 有同样的 c1」字节流相同；长度编进去：否则前段相同、长短不同的两段 c1 拼出同一串。
static void alias_key_hash(const uint8_t res[32], uint64_t rlen, const struct alias_key *k, uint8_t out[32]) {
    s2a_sha256 h; s2a_sha256_init(&h);
    uint8_t head[32 + 8 + 2]; size_t n = 0;
    memcpy(head, res, 32); n += 32;
    for (int i = 0; i < 8; i++) head[n++] = (uint8_t)(rlen >> (8 * i));
    head[n++] = (uint8_t)k->nst;
    const uint8_t mask = (uint8_t)((1u << k->nst) - 1u);
    head[n++] = (uint8_t)(k->c1_ok & mask);
    s2a_sha256_update(&h, head, n);
    for (int st = 0; st < k->nst; st++)
        if (k->c1_ok & (1u << st)) {
            const uint8_t len4[4] = {(uint8_t)k->c1_len[st], (uint8_t)(k->c1_len[st] >> 8), (uint8_t)(k->c1_len[st] >> 16), (uint8_t)(k->c1_len[st] >> 24)};
            s2a_sha256_update(&h, len4, 4); s2a_sha256_update(&h, k->c1[st], k->c1_len[st]);
        }
    s2a_sha256_final(&h, out);
}
// 建好的程序挂上自己的比对键（结果摘要来自缓存文件头已校验的值 / 现编结果现算；阶段数与 c1 取自程序对象本身，与 build 用的是同一份）。
static void entry_set_res(struct entry *e, const uint8_t rsha[32], uint64_t rlen, int nst) {
    struct alias_key k; memset(&k, 0, sizeof k);
    k.nst = nst; k.c1_ok = e->prog.c1_ok;
    for (int st = 0; st < nst && st < RP_PROG_STAGES; st++) { k.c1[st] = e->prog.c1[st]; k.c1_len[st] = e->prog.c1_len[st]; }
    alias_key_hash(rsha, rlen, &k, e->res_key);
    e->res_ok = 1;
}
// 结果合并（#1355）：读这个身份缓存文件的 88 字节头；头里的结果摘要对得上某份已常驻的程序，就把这个身份也登记成指向同一个 entry
// （g_progs 里同一个 entry 多个键；拥有者只有以规范身份登记的那一项，见 rp_shader_reset）。不读负载、不建后端着色器。
// 对得上 = 比对键（结果摘要、负载长度、阶段数、c1）一致。头本身没有校验字段：摘要由文件自己声明，正式读取才重算比对；负载长度也进键，把偶发位翻转挡在外面。
// bg：1 = 预热带（受静默 / 换代约束）；0 = 前台。返回 entry（非 NULL = 这个身份已登记，可直接用）；失败项不合并；读头 / 没常驻 / 同身份在途 = NULL（走原来的路）。
// *adopted：同 progs_get_adopted_locked（预热带建的那份第一次被前台采用时为 1）。
static struct entry *alias_try(const uint8_t identity[32], int bg, const struct alias_key *key, int *adopted) {
    if (adopted) *adopted = 0;
    const int v2 = atomic_load_explicit(&g_lp_prep_v2, memory_order_relaxed);
    if (v2 && !atomic_load_explicit(&g_res_ready, memory_order_acquire)) {
        lp_diag_add(LP_ALIAS_EMPTY);
        return NULL;
    }
    const char *cdir = getenv("S2A_DIRECT_CACHE_DIR");
    if (!cdir || !*cdir || nvn_plat_flag("no_disk_cache", 0)) return NULL;
    pthread_mutex_lock(&g_progs_mu);
    const uint64_t epoch = g_progs_epoch;
    const int empty = v2 && !g_res_tab.n;
    const int busy = !empty && (progs_get_locked(identity) != NULL || inflight_find_locked(identity) != NULL);
    pthread_mutex_unlock(&g_progs_mu);
    if (empty) lp_diag_add(LP_ALIAS_EMPTY);
    if (empty || busy) return NULL;
    uint8_t res[32]; uint64_t rlen = 0; char why[96];
    atomic_fetch_add_explicit(&g_n_alias_probe, 1, memory_order_relaxed);
    const int prc = s2a_program_cache_probe(cdir, identity, res, &rlen, why, sizeof why);
    if (prc > 0) { atomic_fetch_add_explicit(&g_n_alias_nofile, 1, memory_order_relaxed); return NULL; }   // 这个身份没有缓存文件（换翻译器闭包后的第一局几乎全是这种）
    if (prc < 0) {   // 有文件但头不对（版本 / 内部身份 / 长度）：前几条把原因打出来
        const uint64_t nb = atomic_fetch_add_explicit(&g_n_alias_badfile, 1, memory_order_relaxed) + 1;
        if (nb <= 4) { char b[200]; snprintf(b, sizeof b, "结果合并：缓存文件头不对（第 %llu 个，身份 %02x%02x%02x%02x…）：%s", (unsigned long long)nb,
            identity[0], identity[1], identity[2], identity[3], why); nvn_plat_log(NVN_PLAT_LOG_WARN, "shader", b); }
        return NULL;
    }
    uint8_t rk[32];
    alias_key_hash(res, rlen, key, rk);
    struct entry *ret = NULL;
    pthread_mutex_lock(&g_progs_mu);
    struct entry *r = (struct entry *)nvn_hm_get(&g_res_tab, rk);
    if (shader_stopped() || epoch != g_progs_epoch || (bg && g_warm_quiesced)) { /* 停局 / 换代 / 静默：不登记 */ }
    else if (!r || r->failed) atomic_fetch_add_explicit(&g_n_alias_nores, 1, memory_order_relaxed);
    else if (!progs_get_locked(identity)) {   // 竞态里别人先发布了这个身份就不动它（调用方下一步照旧命中它）
        (void)nvn_hm_put(&g_progs, identity, r);
        if (bg && !r->prog.lib_bad) canon_publish_locked(identity, r);
        atomic_fetch_add_explicit(bg ? &g_n_alias_bg : &g_n_alias_fg, 1, memory_order_relaxed);
        ret = progs_get_adopted_locked(identity, NULL, adopted);   // 与正常命中同一口径
    }
    pthread_mutex_unlock(&g_progs_mu);
    return ret;
}
// ---- 首遇并行（同 iOS e213e8beb：不跳绘制、不用替身；一笔提交只等它最慢的那一条）----
// 首遇推演（rp_peek.inc）把这次提交要用的程序一次交给推演取库线程（rp_shader_peek_fetch），线程数 = 编译槽数（大核数 − 1，按 CPU 容量档，
//   上限 8，同 compile_worker 的口径）；库取不到就在那条线程上现编（WR_BG_LIVE）。提交线程到了这笔时按在途表等它发布（await_inflight），
//   单条等满 fu_unsafe_ms（缺省 10 秒）就具名报红放弃这一笔（卡死阀，不是常态路径）。
// 为什么不撞 #1501（9400 冷局开后台现编前推帧率 −9.2%，2b2f 缺省关）/ 74cc6434c：那两次都没量机理（只量了帧指标）。当时的设计是现编超每帧预算
//   就跳这一笔、画面照走，后台编译与出帧同时进行、抢同一批大核。这里提交线程照旧停着等，编译只占用本来就停着的那段时间；站定段没有首遇，
//   这些线程全闲。判据「站定段帧率不低于对照」验的就是这一条。
enum { WR_FG, WR_BG_LIB, WR_BG_LIVE };
unsigned s2a_compile_worker_recommended_slots(void) __attribute__((weak));   // direct/compile_worker.c；隔离宿主用例不链它，缺了按 1 条
static _Atomic uint64_t g_fu_bg_n, g_fu_bg_ns, g_fu_bg_max_ns, g_fu_bg_rejected, g_fu_bg_final;   // 后台现编：份数 / 合计 / 最长一份 / 被拒交回提交线程 / 计算定性被拒直接发布失败项
static _Atomic uint64_t g_fu_wait_n, g_fu_wait_ns, g_fu_wait_max_ns, g_fu_wait_cap;   // 提交线程等在途：次数 / 合计 / 最长一次 / 等满卡死阀放弃
static _Atomic uint64_t g_fu_fg_n, g_fu_fg_ns, g_fu_fg_live_ns, g_fu_fg_max_ns;     // 提交线程自己取程序（work_run WR_FG：库 / 缓存 / 出包预编建 / 现编）：份数 / 合计 / 其中现编 / 最长一份
static _Atomic uint64_t g_fu_note_ms;
static _Atomic unsigned g_pf_threads;   // 推演取库线程条数（第一次推演取库时起）
static int peek_live(void) { static int v = -1; if (v < 0) v = nvn_plat_flag("nvk_peek_live", 1) ? 1 : 0; return v; }
static unsigned peek_threads_want(void) {
    int n = nvn_plat_flag("nvk_peek_threads", 0);
    if (n <= 0) n = s2a_compile_worker_recommended_slots ? (int)s2a_compile_worker_recommended_slots() : 1;
    return n < 1 ? 1u : n > 8 ? 8u : (unsigned)n;
}
static uint32_t fu_wait_cap_ms(void) { static int v = -2; if (v == -2) v = nvn_plat_flag("fu_unsafe_ms", 10000); return v > 0 ? (uint32_t)v : 0; }   // 同 iOS pso_unsafe_wait_ms / 管线侧 nvk_fu_unsafe_ms
static void fu_max(_Atomic uint64_t *m, uint64_t v) {
    uint64_t o = atomic_load_explicit(m, memory_order_relaxed);
    while (v > o && !atomic_compare_exchange_weak_explicit(m, &o, v, memory_order_relaxed, memory_order_relaxed)) {}
}
static void fu_par_note(int force);
static void fu_bg_compiled(uint64_t ns) {
    atomic_fetch_add_explicit(&g_fu_bg_n, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_fu_bg_ns, ns, memory_order_relaxed);
    fu_max(&g_fu_bg_max_ns, ns);
    fu_par_note(0);
}
// [提交线程] 同一身份已被别人（预热带 / 推演取库线程 / 另一笔）认领：等它发布，自己不重复做。
// 返回 1 = 已发布（*out 有效，可能是失败项）；0 = 在途已消失且没发布（本线程接手）；-1 = 停局；-2 = 等满卡死阀（fu_unsafe_ms，缺省 10 秒）。
// 等待超过 2 秒打一行红（不是失败：继续等到出结果、停局或卡死阀，iOS pso_pend_take 的 late 同义）。卡死阀：这一笔放弃（调用方按取不到处理、
//   具名记账 nvk_inflight_wait_cap），在途那条照旧做完发布，后面的笔照常命中。正常路径不该碰到：碰到就是那条编译卡住了。
static void fu_wait_done(uint64_t t0, int waited) {
    if (!waited) return;
    const uint64_t ms = mono_ms() - t0;
    atomic_fetch_add_explicit(&g_fu_wait_n, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_fu_wait_ns, ms * 1000000ull, memory_order_relaxed);
    fu_max(&g_fu_wait_max_ns, ms * 1000000ull);
    fu_par_note(0);
}
static int await_inflight(const uint8_t identity[32], struct entry **out) {
    *out = NULL;
    uint64_t t0 = mono_ms();
    int warned = 0, waited = 0;
    const uint32_t cap = fu_wait_cap_ms();
    pthread_mutex_lock(&g_progs_mu);
    for (;;) {
        int adopted = 0;
        struct entry *e = progs_get_adopted_locked(identity, NULL, &adopted);
        if (e) {
            pthread_mutex_unlock(&g_progs_mu);
            if (adopted) note_warm_adoption(e, identity);   // 等到的正是预建对象：这份程序第一次被真实 draw 采用
            *out = e;
            fu_wait_done(t0, waited);
            return 1;
        }
        if (!inflight_find_locked(identity)) { pthread_mutex_unlock(&g_progs_mu); fu_wait_done(t0, waited); return 0; }
        if (shader_stopped()) { pthread_mutex_unlock(&g_progs_mu); return -1; }
        waited = 1;
        if (cap && mono_ms() - t0 >= cap) {
            pthread_mutex_unlock(&g_progs_mu);
            atomic_fetch_add_explicit(&g_fu_wait_cap, 1, memory_order_relaxed);
            fu_wait_done(t0, waited);
            char b[160];
            snprintf(b, sizeof b, "同一程序在途等满 %u 毫秒（卡死阀 debug.s2a.fu_unsafe_ms）：这一笔取不到，在途那条照旧做完发布", (unsigned)cap);
            if (nvn_unimpl("shader", "nvk_inflight_wait_cap", NULL) == 1) nvn_plat_log(NVN_PLAT_LOG_RED, "shader", b);
            return -2;
        }
        if (!warned && mono_ms() - t0 >= 2000) {
            warned = 1;
            pthread_mutex_unlock(&g_progs_mu);
            nvn_plat_log(NVN_PLAT_LOG_RED, "shader", "【红】同一程序的预热在途超过 2 秒，本笔绘制继续等（不重复准备、不跳过绘制）");
            pthread_mutex_lock(&g_progs_mu);
            continue;
        }
        struct timespec dl;
        clock_gettime(CLOCK_MONOTONIC, &dl);
        dl.tv_nsec += 20L * 1000000L;
        while (dl.tv_nsec >= 1000000000L) { dl.tv_sec++; dl.tv_nsec -= 1000000000L; }
        (void)s2a_cond_wait_mono(&g_progs_cv, &g_progs_mu, &dl);
    }
}
// 拒绝原因（兜底直连编译器 ResolvePoolSlots 拒绝的按原因计数）在玩家包里也数、也打：拒绝只在编译时偶发，不在每帧热路径上；
// 全库普查按款汇总这几行（定「贴图句柄从常量缓冲取」这类还剩多少）。整份程序统计与借用读数仍只在诊断开关（nvk_texpool_log）下打。
static uint64_t g_pool_log_ms; static int g_pool_log_dirty;   // 上次打拒绝原因的时刻；之后又有新拒绝还没打
static void pool_reject_lines(void) {
    char line[320];
    for (unsigned i = 0; i < g_pool_reason_count; i++) {
        snprintf(line, sizeof line, "texture_pool_compile_reject reason=%.79s count=%llu", g_pool_reasons[i].name,
                 (unsigned long long)g_pool_reasons[i].count);
        nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", line);
    }
    if (g_pool_request_facts) {
        snprintf(line, sizeof line, "texture_pool_request_reject reason=descriptor_pool_facts count=%llu", (unsigned long long)g_pool_request_facts);
        nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", line);
    }
    if (g_pool_request_other) {
        snprintf(line, sizeof line, "texture_pool_request_reject reason=other count=%llu", (unsigned long long)g_pool_request_other);
        nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", line);
    }
    if (g_reject_total > g_reject_lines || g_img_reject_total > g_img_reject_lines) {   // 被拒上下文日志（reject_context）超出行数预算：读日志的人要知道少了多少
        snprintf(line, sizeof line, "texture_pool_reject_lines_truncated 已截断，共 程序行 %u 条（只打了前 %u 条）、image 行 %u 条（只打了前 %u 条）；具名计数不受截断影响",
                 g_reject_total, g_reject_lines, g_img_reject_total, g_img_reject_lines);
        nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", line);
    }
    g_pool_log_ms = mono_ms(); g_pool_log_dirty = 0;
}
static void pool_stats(const char *phase) {
    if (!g_texpool_diag) { if (g_pool_reason_count || g_pool_request_facts || g_pool_request_other) pool_reject_lines(); return; }
    char line[320];
    snprintf(line, sizeof line, "texture_pool_program_stats phase=%s programs=%llu compile_attempts=%llu compile_successes=%llu compile_rejected=%llu array_unsupported=%llu request_rejected=%llu",
        phase, (unsigned long long)g_pool_programs, (unsigned long long)g_pool_attempts,
        (unsigned long long)g_pool_compiled, (unsigned long long)g_pool_rejected,
        (unsigned long long)g_pool_unsupported, (unsigned long long)g_pool_request_rejected);
    nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", line);
    pool_reject_lines();
    // 借用读数跟着同一份诊断走：管线预热在用程序时，「借用」非 0 就是收尾必须等的那部分。
    { struct borrow_snap bs; borrow_snap_take(&bs); borrow_log(NVN_PLAT_LOG_INFO, phase, &bs); }
}
/* The normal Android process exit calls this after services/GPU stop. It does
 * not pass through rp_shader_reset, which belongs to session retirement. */
static void pool_final_summary(int normal) {
    if (normal && (g_pool_programs || g_pool_request_rejected || g_pool_reason_count)) pool_stats("final");
}
// 新拒绝：第一次立刻打，之后最多每 5 秒打一次（普查局是强停收局，等不到 final）；没打的由 pool_log_flush 在后续取程序时补
static void pool_reject_tick(void) {
    if (!g_pool_log_ms || mono_ms() - g_pool_log_ms >= 5000) pool_stats("progress"); else g_pool_log_dirty = 1;
}
static void pool_log_flush(void) {   // 取程序路径上调，每 1024 次才看一次时钟
    static unsigned k;
    if (g_pool_log_dirty && !(++k & 1023) && mono_ms() - g_pool_log_ms >= 5000) pool_stats("progress");
}
struct work_snap;
static void reject_context(const struct work_snap *s, const char *reason, const char *message);
/* The producer's failure summary embeds its s2a-direct-error-v1 JSON. Missing,
 * truncated or malformed errors stay explicitly unclassified.
 * snap 非空时（图形阶段现场编译被拒）另打一行程序键与图像槽的上下文，见 reject_context。 */
static void compiler_rejected(const char *summary, const struct work_snap *snap) {
    char code[64] = "", message[256] = "", schema[48] = "", reason[80] = "unclassified";
    const char *p = strstr(summary, " 原因=");
    if (p) {
        p += strlen(" 原因=");
        struct s2a_jv doc = {p, strlen(p)}, v;
        if (s2a_jv_is_object(doc) && !s2a_jv_obj_find(doc, "schema", &v) && !s2a_jv_str(v, schema, sizeof schema) &&
            !strcmp(schema, "s2a-direct-error-v1") && !s2a_jv_obj_find(doc, "code", &v) && !s2a_jv_str(v, code, sizeof code) &&
            !s2a_jv_obj_find(doc, "message", &v) && !s2a_jv_str(v, message, sizeof message)) {
            size_t n = strspn(code, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_");
            if (n && n == strlen(code)) snprintf(reason, sizeof reason, "%s", code);
            if (!strcmp(code, "UNSUPPORTED_PROGRAM") && strstr(message, "texture handle from cbuf slot "))
                snprintf(reason, sizeof reason, "cbuf_handle_unsupported");
            else if (!strcmp(code, "UNSUPPORTED_PROGRAM") && strstr(message, "separate sampler slot is not implemented"))
                snprintf(reason, sizeof reason, "separate_sampler_unsupported");
            else if (!strcmp(code, "MISSING_FACT")) {
                snprintf(reason, sizeof reason, "MISSING_FACT.unclassified");
                size_t method = strspn(message, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_");
                if (method && method < 64 && ((message[0] >= 'A' && message[0] <= 'Z') ||
                    (message[0] >= 'a' && message[0] <= 'z')) &&
                    !strncmp(message + method, " has no source (", strlen(" has no source (")))
                    snprintf(reason, sizeof reason, "MISSING_FACT.%.*s", (int)method, message);
                else if (strstr(message, ": control segment is shorter than 0x758"))
                    snprintf(reason, sizeof reason, "MISSING_FACT.control_segment");
                else if (!strncmp(message, "control section for stage ", strlen("control section for stage ")))
                    snprintf(reason, sizeof reason, "MISSING_FACT.control_section");
                else if (!strncmp(message, "request.program.textures[", strlen("request.program.textures[")) &&
                         strstr(message, "].format is not a TextureFormat name"))
                    snprintf(reason, sizeof reason, "MISSING_FACT.texture_format");
            }
        }
    }
    unsigned i = 0;
    for (; i < g_pool_reason_count; i++) if (!strcmp(g_pool_reasons[i].name, reason)) break;
    if (i == 63 && i == g_pool_reason_count) snprintf(reason, sizeof reason, "other");
    if (i == g_pool_reason_count) {
        if (i == 64) i = 63;
        else { snprintf(g_pool_reasons[i].name, sizeof g_pool_reasons[i].name, "%s", reason); g_pool_reason_count++; }
    }
    g_pool_reasons[i].count++; g_pool_rejected++;
    if (snap) reject_context(snap, reason, message);
    pool_reject_tick();
}
static void array_unsupported(const char *why) {
    nvn_unimpl("shader", "texture_pool_array_unsupported", NULL);
    nvn_plat_log(NVN_PLAT_LOG_RED, "shader", why);
    if (g_texpool_diag) { g_pool_unsupported++; pool_stats("progress"); }
}

// 编译器 DirectProgram 的 program.textureArrayLength 合同：1..1048576。
// 不修改池值；零/负数是没有有效绑定，超限的真实值必须留在错误里。
static int shader_texture_pool_ready(void) {
    const int n = rp_S.tex_pool_n;
    if (n > 0 && !g_texpool_logged) {
        g_texpool_logged = 1;
        g_texpool_diag = nvn_plat_flag("nvk_texpool_log", 0);
        if (g_texpool_diag) {
            s2a_direct_summary_register(pool_final_summary);
            char line[160];
            snprintf(line, sizeof line, "texture_pool_capacity=%d sampler_pool_capacity=%d", n, rp_S.samp_pool_n);
            nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", line);
        }
    }
    if (n <= 0) {
        char why[96]; snprintf(why, sizeof why, "贴图池未绑定或容量无效：%d", n);
        red1("texture_pool_missing", why);
        return 0;
    }
    if (n > 1048576) {
        uint64_t count = nvn_unimpl("shader", "texture_pool_over_limit", NULL);
        if (count == 1 || g_texpool_last_over_limit != n) {
            char why[128]; snprintf(why, sizeof why, "贴图池容量 %d 超过编译器上限 1048576", n);
            nvn_plat_log(NVN_PLAT_LOG_RED, "shader", why);
            g_texpool_last_over_limit = n;
        }
        return 0;
    }
    return 1;
}

// ---- 事实换算（同 nvn_vk_compile_facts.c）----
// 顶点属性 / 颜色附件的数值类：整数格式按 Uint / Sint，其余（归一化、浮点、打包、未绑定）都是 Float。
// 带「整数存储、取样时转 float」的顶点格式（I2F / UI2F，0x51–0x68、0x6B、0x6C）是 Float。
enum shader_num_type { SH_NUM_FLOAT, SH_NUM_UINT, SH_NUM_SINT, SH_NUM_UNKNOWN };
static unsigned num_type_code(uint32_t fmt, int vertex) {
    if (!fmt || (vertex && ((fmt >= 0x51 && fmt <= 0x68) || fmt == 0x6B || fmt == 0x6C))) return SH_NUM_FLOAT;
    static uint8_t memo[2][512];  // NVN 格式表不随会话变化；这里只由提交线程读取。
    uint8_t *cached = fmt < sizeof memo[0] ? &memo[vertex][fmt] : NULL;
    if (cached && *cached) return *cached - 1u;
    nvn_fmt_info fi;
    unsigned type = !nvn_fmt_info_of(fmt, &fi) ? SH_NUM_UNKNOWN :
                    fi.kind == NVN_FMT_UINT ? SH_NUM_UINT : fi.kind == NVN_FMT_SINT ? SH_NUM_SINT : SH_NUM_FLOAT;
    if (cached) *cached = (uint8_t)(type + 1);
    return type;
}
static const char *num_type(uint32_t fmt, int vertex) {
    static const char *const names[] = {"Float", "Uint", "Sint", NULL};
    return names[num_type_code(fmt, vertex)];
}
static const char *alpha_op(uint32_t func) {
    static const char *const names[] = {NULL, "Never", "Less", "Equal", "LessOrEqual", "Greater", "NotEqual", "GreaterOrEqual", "Always"};
    return func >= 1 && func <= 8 ? names[func] : "Always";
}
static int src1(unsigned f) { return (f & ~3u) == 0x10u; }
static int graphics_dual_source_blend(const struct rp_state *S) {
    int dual = 0;
    for (int i = 0; i < 8; i++) {
        const blend_st *b = &S->blend[i];
        dual |= src1(b->src_rgb) | src1(b->dst_rgb) | src1(b->src_a) | src1(b->dst_a);
    }
    return dual;
}

// The request carries BUFFER facts so the compiler can distinguish them.
static int request_texture_fact(uint32_t fmt, uint32_t target, uint32_t layers,
                                struct s2a_nvn_texture_fact *out, char *why, size_t why_size) {
    return target == NVN_TEXTURE_TARGET_BUFFER ? s2a_nvn_texture_buffer_fact(fmt, out, why, why_size) :
        s2a_nvn_texture_fact(fmt, target, layers, out, why, why_size);
}

// 图像高槽（c2 字 72 + 2×槽）没出编译事实的原因（#999；只记录，不改行为）。fill_facts 的高槽循环对下面三种情形静默跳过；
// 编译器随后若按「image 句柄没有同字直接事实」拒绝这份程序，拒收时按这份请求当时记下的原因说清是哪一种（reject_context）。
enum { IMGF_GIVEN = 0, IMGF_UNBOUND, IMGF_NO_TEXTURE, IMGF_NO_FACT };
struct img_miss { uint8_t why; int32_t id; uint32_t handle, fmt, target, layers; };
struct facts {
    struct s2a_compile_graphics_src gfx;
    uint32_t color_writes; // channel masks of bound attachments only
    int unused_unaligned_ssbo;  // 旧口径有非对齐绑定，槽证明后才清掉
    int ntex;
    uint32_t ubo_use[6];
    uint32_t ubo_bytes[RP_PROG_STAGES][16];   // 用户常量缓冲绑定字节数（0 = 没绑）；QueryTextureArrayLengthFromBuffer 的按阶段长度来源
    struct img_miss img[RP_PROG_STAGES][8];   // [阶段][高槽]：why = IMGF_*（0 = 事实给了）
    struct s2a_compile_texture_src tex[S2A_COMPILE_TEXTURE_MAX];
    char tfmt[S2A_COMPILE_TEXTURE_MAX][S2A_TEX_FORMAT_MAX], tsmp[S2A_COMPILE_TEXTURE_MAX][S2A_TEX_SAMPLER_MAX];
};

// c2 字 72..86（组合槽 32..39）与图像表重叠，来源同 iOS tex_slot_h。
static void graphics_high_handles(const struct rp_state *S, int st, uint64_t handles[8]) {
    for (int slot = 0; slot < 8; slot++)
        handles[slot] = S->img[st][slot] ? S->img[st][slot] : S->tex[st][32 + slot];
}

// ---- 句柄在游戏用户常量缓冲里的贴图事实（#999 第 4 片；编译器侧契约见 DirectGpuAccessor.NeedTexture）----
// 编译器对 c3..c18 里的句柄字只认精确事实 (阶段, 字下标, cbufSlot)，缺了按这个坐标报 MISSING_FACT。宿主事先不知道一份着色器
// 读哪些常量缓冲字，所以按编译器报的坐标学：记在「阶段 + 阶段键」名下（ubo_need_learn），之后这份着色器每次建请求都读那个字
// （同回放 rp_draw.c ubo_word：这一刻游戏内存里的值），低 20 位 + 池起点 = 贴图号，按登记快照给事实。读不到 / 没登记就不给，
// 编译器照实报缺、这笔照旧取不到——不猜类型。表只有提交线程读写（fill_facts / input_sig / work_run 现编段都在提交线程），rp_shader_reset 清。
int rp_pool_find(uint64_t addr, uint64_t len, const uint8_t **mem, uint64_t *size);   // rp_entry.c
static const uint8_t *stage_key(unsigned st);
static const uint8_t *stage_key_of(const struct rp_state *S, unsigned st);
// UBO_NEED_COORDS：一份着色器能学的坐标数。8 不够：真机 01006FE013472000 的片元着色器读十几个（c8 / c9 各一串），学满 8 个后其余永远缺事实、
//   那批程序编不出来、引用它们的绘制全跳（未接 ubo_handle_need_coords_full）。
// UBO_NEED_SLOTS / PROBE：按着色器记的表。256 项、探测 16 步也不够：真机 01007820196A6000 一局里几百份片元着色器都读句柄，
//   表满（未接 ubo_handle_need_table_full）的那几份同样永远编不出来。4096 项 × 528 字节 ≈ 2.1 MB（坐标 8 字节 × 64）（静态区，换局清零）；
//   查找遇到空格就停，表稀疏时没登记的着色器探测一两步就返回
enum { UBO_NEED_SLOTS = 4096, UBO_NEED_PROBE = 64, UBO_NEED_COORDS = 64 };
// len_mask：这份着色器要句柄数组长度（QueryTextureArrayLengthFromBuffer）的用户常量缓冲槽，位 i = cbuf 3+i；同样按编译器报缺学（见 ubo_len_mask）
// c[]：句柄坐标，编码同编译器 MISSING_FACT 的 handle / cbufSlot：普通 c3..c18 是（字下标, 槽号）；分离双槽类型 1/2 是打包的两半（ubo_coord_unpack）
struct ubo_need { uint8_t key[8], st, used, n; uint16_t len_mask; struct { uint32_t handle; int32_t cbuf; } c[UBO_NEED_COORDS]; };
static struct ubo_need g_ubo_need[UBO_NEED_SLOTS];
static unsigned g_ubo_need_n;     // 有坐标的项数：0 时 input_sig / fill_facts 一步不多走（绝大多数游戏）
static int g_ubo_learned;         // 本次现编学到了新坐标（resolve_slow 据此当场重编一次）
static _Atomic uint64_t g_ubo_seeded, g_ubo_learnt;   // 程序累计行「句柄坐标 种 / 学」：种 = 照库补上的坐标数，学 = 编译器报缺后学到的
static int ubo_coord_unpack(uint32_t handle, int32_t cbuf, unsigned *cb0, unsigned *w0, unsigned *cb1, unsigned *w1, unsigned *type) {
    if (cbuf >= 3 && cbuf <= 18 && handle < 0x10000u / 4u) {
        *cb0 = (unsigned)cbuf; *w0 = handle; *cb1 = 0; *w1 = 0; *type = 0;
        return 1;
    }
    if (cbuf < 0) return 0;
    const unsigned t = handle >> 28;
    if (t != 1u && t != 2u) return 0;   // TextureHandleType: 1 = SeparateSamplerHandle, 2 = SeparateSamplerId
    const unsigned c0 = (unsigned)cbuf & 0xFFFFu;
    const unsigned hi = (unsigned)cbuf >> 16;
    const unsigned c1 = hi ? hi - 1u : c0;
    if (c0 < 3u || c0 > 18u || c1 < 3u || c1 > 18u) return 0;
    *cb0 = c0; *w0 = handle & 0x3FFFu; *cb1 = c1; *w1 = (handle >> 14) & 0x3FFFu; *type = t;
    return 1;
}
static struct ubo_need *ubo_need_at(int st, const uint8_t key[8], int add) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < 8; i++) { h ^= key[i]; h *= 1099511628211ull; }
    h ^= (uint64_t)st; h *= 1099511628211ull;
    for (unsigned k = 0; k < UBO_NEED_PROBE; k++) {
        struct ubo_need *e = &g_ubo_need[(h + k) & (UBO_NEED_SLOTS - 1)];
        if (e->used && e->st == st && !memcmp(e->key, key, 8)) return e;
        if (!e->used) {
            if (!add) return NULL;
            memset(e, 0, sizeof *e); memcpy(e->key, key, 8); e->st = (uint8_t)st; e->used = 1; g_ubo_need_n++;
            return e;
        }
    }
    return NULL;
}
static struct ubo_need *ubo_need_find(const struct rp_state *S, int st) {
    if (!g_ubo_need_n) return NULL;
    struct ubo_need *e = ubo_need_at(st, stage_key_of(S, (unsigned)st), 0);
    return e && e->n ? e : NULL;
}
// 学到的常量缓冲句柄坐标跨局落盘（<direct-cache>/ubo-handles-v2.bin）：RDR 等无出包预编库的游戏，
// 每份着色器第一次见都要先被编译器报 MISSING_FACT 拒一次再重编；坐标持久化后下一局直接带齐事实。
// v2：一条 20 字节 = 阶段 1 + 填 0 三字节 + 句柄 u32 小端 + 槽 i32 小端 + 键 8（坐标放宽到分离双槽的打包句柄后格式变了；
//   v1 文件 ubo-handles.bin 是 16 位字号 + 8 位槽号，换文件名不读不续写，旧坐标下一局重学）
#define UBO_CACHE_MAGIC "S2AUBO2\n"
enum { UBO_CACHE_REC = 20 };
#define UBO_CACHE_MAX_BYTES (4u * 1024u * 1024u)
#define UBO_CACHE_PATH 640
static int g_ubo_cache_loaded;
static char *ubo_cache_path(char *buf, size_t n) {
    const char *cdir = getenv("S2A_DIRECT_CACHE_DIR");
    if (!cdir || !*cdir) return NULL;
    int w = snprintf(buf, n, "%s/ubo-handles-v2.bin", cdir);
    return (w > 0 && (size_t)w < n) ? buf : NULL;
}
static void ubo_cache_load(void) {
    if (g_ubo_cache_loaded) return;
    g_ubo_cache_loaded = 1;
    char path[UBO_CACHE_PATH];
    if (!ubo_cache_path(path, sizeof path)) return;
    FILE *f = fopen(path, "rb");
    if (!f) return;
    char hdr[8];
    uint8_t b[UBO_CACHE_REC];
    if (fread(hdr, 1, 8, f) != 8 || memcmp(hdr, UBO_CACHE_MAGIC, 8)) { fclose(f); return; }
    while (fread(b, 1, sizeof b, f) == sizeof b) {
        const int st = b[0];
        const uint32_t handle = (uint32_t)b[4] | (uint32_t)b[5] << 8 | (uint32_t)b[6] << 16 | (uint32_t)b[7] << 24;
        const int32_t cbuf = (int32_t)((uint32_t)b[8] | (uint32_t)b[9] << 8 | (uint32_t)b[10] << 16 | (uint32_t)b[11] << 24);
        unsigned cb0, w0, cb1, w1, type;
        if (st < 0 || st > 5 || !ubo_coord_unpack(handle, cbuf, &cb0, &w0, &cb1, &w1, &type)) continue;
        struct ubo_need *e = ubo_need_at(st, b + 12, 1);
        if (!e) break;
        int dup = 0;
        for (unsigned i = 0; i < e->n; i++) if (e->c[i].handle == handle && e->c[i].cbuf == cbuf) { dup = 1; break; }
        if (!dup && e->n < UBO_NEED_COORDS) {
            e->c[e->n].handle = handle; e->c[e->n].cbuf = cbuf; e->n++;
            atomic_fetch_add_explicit(&g_ubo_seeded, 1, memory_order_relaxed);
        }
    }
    fclose(f);
}
static void ubo_cache_append(int st, const uint8_t key[8], uint32_t handle, int32_t cbuf) {
    char path[UBO_CACHE_PATH];
    if (!ubo_cache_path(path, sizeof path)) return;
    const char *cdir = getenv("S2A_DIRECT_CACHE_DIR");
    if (cdir && *cdir) { if (mkdir(cdir, 0700) != 0 && errno != EEXIST) return; }
    FILE *f = fopen(path, "a+b");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    if (sz < 0 || (unsigned long)sz > UBO_CACHE_MAX_BYTES) { fclose(f); return; }
    if (sz == 0) fwrite(UBO_CACHE_MAGIC, 1, 8, f);
    const uint32_t ucb = (uint32_t)cbuf;
    uint8_t b[UBO_CACHE_REC] = {(uint8_t)st, 0, 0, 0,
        (uint8_t)handle, (uint8_t)(handle >> 8), (uint8_t)(handle >> 16), (uint8_t)(handle >> 24),
        (uint8_t)ucb, (uint8_t)(ucb >> 8), (uint8_t)(ucb >> 16), (uint8_t)(ucb >> 24)};
    memcpy(b + 12, key, 8);
    fwrite(b, 1, sizeof b, f);
    fclose(f);
}
// 现编失败的摘要里带编译器错误 JSON；只认 MISSING_FACT 且坐标是用户常量缓冲（普通 c3..c18 或分离双槽类型 1/2 且两槽都在 c3..c18）的那种。1 = 学到新坐标
// 阶段号 = NVN 阶段（0 顶点 / 1 片元 / 2 几何 / 5 计算）；keys[st] 是该阶段的键，nst 是 keys 的项数，st_mask 是调用方这份请求里有的阶段
// （图形传 0x7 = 顶点 / 片元 / 几何，计算传 1 << 5）：编译器报的阶段不在里面的不学，免得把别的阶段的坐标记到不相干的键名下。
static int ubo_need_learn(const char *summary, const uint8_t (*keys)[8], int nst, unsigned st_mask) {
    if (!summary || !strstr(summary, "\"code\":\"MISSING_FACT\"")) return 0;
    const char *m = strstr(summary, " has no source (stage=");
    if (!m) return 0;
    static const char lq[] = "QueryTextureArrayLengthFromBuffer";
    const int len_query = (size_t)(m - summary) >= sizeof lq - 1 && !memcmp(m - (sizeof lq - 1), lq, sizeof lq - 1);
    m += strlen(" has no source (stage=");
    int st = !strncmp(m, "vs,", 3) ? 0 : !strncmp(m, "fs,", 3) ? 1 : !strncmp(m, "gs,", 3) ? 2 :
             !strncmp(m, "tcs,", 4) ? 3 : !strncmp(m, "tes,", 4) ? 4 : !strncmp(m, "cs,", 3) ? 5 : -1;
    const size_t nlen = (st == 3 || st == 4) ? 4u : 3u;
    unsigned word = 0; int cbuf = 0; char close = 0;
    if (len_query) {   // 句柄数组长度：学 (阶段, 槽)，之后这份着色器的请求带上这个槽的绑定字节数 ÷ 8
        if (st < 0 || st >= nst || !(st_mask >> st & 1u) || sscanf(m + nlen, "slot=%d%c", &cbuf, &close) != 2 || close != ')') return 0;
        if (cbuf < 3 || cbuf > 18) return 0;
        struct ubo_need *e = ubo_need_at(st, keys[st], 1);
        if (!e) { red1("ubo_handle_need_table_full", "着色器的常量缓冲句柄坐标表满"); return 0; }
        if (e->len_mask >> (cbuf - 3) & 1u) return 0;
        e->len_mask |= (uint16_t)(1u << (cbuf - 3));
        atomic_fetch_add_explicit(&g_ubo_learnt, 1, memory_order_relaxed);
        return 1;
    }
    if (st < 0 || st >= nst || !(st_mask >> st & 1u) || sscanf(m + nlen, "handle=%u,cbufSlot=%d%c", &word, &cbuf, &close) != 3 || close != ')') return 0;
    unsigned cb0, w0, cb1, w1, type;
    if (!ubo_coord_unpack(word, cbuf, &cb0, &w0, &cb1, &w1, &type)) return 0;
    struct ubo_need *e = ubo_need_at(st, keys[st], 1);
    if (!e) { red1("ubo_handle_need_table_full", "着色器的常量缓冲句柄坐标表满"); return 0; }
    for (unsigned i = 0; i < e->n; i++) if (e->c[i].handle == word && e->c[i].cbuf == cbuf) return 0;
    if (e->n == UBO_NEED_COORDS) { red1("ubo_handle_need_coords_full", "一份着色器读的常量缓冲句柄超过 64 个"); return 0; }
    e->c[e->n].handle = word; e->c[e->n].cbuf = cbuf; e->n++;
    ubo_cache_append(st, keys[st], word, cbuf);
    atomic_fetch_add_explicit(&g_ubo_learnt, 1, memory_order_relaxed);
    return 1;
}
// 现编前照出包预编库种坐标（libpack_vk.h s2a_libpack_ubo_texture_coords）：出包时翻译器已解出这份着色器读哪些常量缓冲句柄字
//   （_b.json 的 tex_ubo / tbuf_ubo），照它补事实，第一次编就带齐。原先只靠编译器报缺再学，学到的又只记在本局、按着色器键记，
//   同一个材质常量缓冲坐标被几十份着色器共用、每份每局都要先失败一次（12-08 安卓实机：一局 39 个坐标被报缺 733 次、失败 762）。
//   每个 (阶段, 键) 只查一次库（g_ubo_seed_seen，含没坐标的）；库里没有这把键、或没有这类句柄的，照旧按编译器报缺学（ubo_need_learn）。
static pthread_mutex_t g_lp_mu;   // 出包预编库句柄锁（定义在下面「出包预编库」一节）
static struct s2a_libpack *libpack_for_locked(const char *root);
enum { UBO_SEED_SEEN = 8192 };
static uint64_t g_ubo_seed_seen[UBO_SEED_SEEN];   // (键 ^ 阶段) 的指纹，0 = 空格；表满就不记（只是多查几次库）
static void ubo_need_seed(int st, const uint8_t key[8]) {
    ubo_cache_load();
    const char *root = getenv("S2A_SHADER_REVISION_ROOT");
    if (!root || !*root || nvn_plat_flag("no_libpack", 0) || ubo_need_at(st, key, 0)) return;
    uint64_t fp = 1469598103934665603ull;
    for (int i = 0; i < 8; i++) { fp ^= key[i]; fp *= 1099511628211ull; }
    fp ^= (uint64_t)st + 1; fp *= 1099511628211ull; if (!fp) fp = 1;
    for (unsigned k = 0; k < 64; k++) {
        uint64_t *slot = &g_ubo_seed_seen[(fp + k) & (UBO_SEED_SEEN - 1)];
        if (*slot == fp) return;
        if (!*slot) { *slot = fp; break; }
    }
    uint8_t cb[UBO_NEED_COORDS]; uint16_t wd[UBO_NEED_COORDS];
    pthread_mutex_lock(&g_lp_mu);
    struct s2a_libpack *lp = libpack_for_locked(root);
    int n = lp ? s2a_libpack_ubo_texture_coords(lp, key, cb, wd, UBO_NEED_COORDS) : -1;
    pthread_mutex_unlock(&g_lp_mu);
    if (n <= 0) return;
    struct ubo_need *e = ubo_need_at(st, key, 1);
    if (!e) { red1("ubo_handle_need_table_full", "着色器的常量缓冲句柄坐标表满"); return; }
    for (int i = 0; i < n && e->n < UBO_NEED_COORDS; i++) {
        e->c[e->n].handle = wd[i]; e->c[e->n].cbuf = cb[i]; e->n++;
    }
    atomic_fetch_add_explicit(&g_ubo_seeded, (uint64_t)n, memory_order_relaxed);
}
// 句柄数组长度（QueryTextureArrayLengthFromBuffer = 用户常量缓冲绑定字节数 ÷ 8，Ryujinx 口径）只给学过的槽（ubo_need_learn 的 len_mask）：
//   请求、规范身份、快路摘要三处同一个口径。不学、每份程序都带所有槽的绑定字节数的话，几乎所有程序（都绑常量缓冲）的身份
//   逐字节换新、已有缓存全部作废，同一份着色器绑定范围一变就再拆一份程序；Ryujinx 也只按真查过的槽记特化状态。
static uint16_t ubo_len_mask(const struct rp_state *S, int st) {
    if (!g_ubo_need_n) return 0;
    const struct ubo_need *e = ubo_need_at(st, stage_key_of(S, (unsigned)st), 0);
    return e ? e->len_mask : 0;
}
static uint32_t ubo_len_bytes(const struct rp_state *S, int st, int i) { const uint64_t sz = S->ubo[st][i].size; return (uint32_t)(sz > 0x10000u ? 0x10000u : sz); }   // 与绑定侧 cbuf_len 同一个 64 KiB 上限
static const char *ubo_st_name(int st) { return st == 0 ? "vs" : st == 1 ? "fs" : st == 2 ? "gs" : st == 3 ? "tcs" : st == 4 ? "tes" : "cs"; }   // 用户常量缓冲句柄表里的阶段号（NVN 阶段）→ 编译器的阶段名
static int ubo_read_word(const struct rp_state *S, int st, unsigned cbuf, unsigned word, uint32_t *out) {
    const unsigned reg = cbuf - 3, off = word * 4;
    if (reg >= 16) return 0;
    const p_bind_buf *u = &S->ubo[st][reg];
    if (!u->addr || (uint64_t)off + 4 > u->size || !rp_pool_find(u->addr + off, 4, NULL, NULL)) return 0;
    memcpy(out, (const void *)(uintptr_t)(u->addr + off), 4);
    return 1;
}
// 常量缓冲 cbuf（普通 c3..c18 或分离双槽类型 1/2）字下标 handle 处的句柄 → 贴图号。-1 = 槽没绑 / 越界 / 不在登记过的池里
// S 不是回放状态（推演）时不报红：推演读到的可能是还没回放到的绑定
static long ubo_tex_id(const struct rp_state *S, int st, int32_t cbuf, uint32_t handle) {
    unsigned cb0, w0, cb1, w1, type;
    if (!ubo_coord_unpack(handle, cbuf, &cb0, &w0, &cb1, &w1, &type)) return -1;
    uint32_t v0 = 0, v1 = 0;
    int ok0 = ubo_read_word(S, st, cb0, w0, &v0);
    if (!type) {
        if (!ok0) {
            const p_bind_buf *u = &S->ubo[st][cb0 - 3];
            const unsigned off = w0 * 4;
            char b[200];
            snprintf(b, sizeof b, "常量缓冲句柄读不到：%s c%u 第 %u 字，槽地址 0x%llx 大小 %llu（%s）", ubo_st_name(st), cb0, w0,
                     (unsigned long long)u->addr, (unsigned long long)u->size, !u->addr ? "槽没绑" : (uint64_t)off + 4 > u->size ? "越界" : "不在登记过的池里");
            if (S == &rp_S) red1("ubo_handle_unreadable", b);
            return -1;
        }
        return (long)(v0 & 0xFFFFFu) + S->tex_base;
    }
    int ok1 = ubo_read_word(S, st, cb1, w1, &v1);
    if (!ok0 && !ok1) {
        const p_bind_buf *u = &S->ubo[st][cb0 - 3];
        const unsigned off = w0 * 4;
        char b[200];
        snprintf(b, sizeof b, "常量缓冲句柄读不到：%s c%u/%u 第 %u/%u 字，槽地址 0x%llx 大小 %llu（%s）", ubo_st_name(st), cb0, cb1, w0, w1,
                 (unsigned long long)u->addr, (unsigned long long)u->size, !u->addr ? "槽没绑" : (uint64_t)off + 4 > u->size ? "越界" : "不在登记过的池里");
        if (S == &rp_S) red1("ubo_handle_unreadable", b);
        return -1;
    }
    uint32_t h = (ok0 ? v0 : 0u) | (ok1 ? (type == 2u ? v1 << 20 : v1) : 0u);
    return (long)(h & 0xFFFFFu) + S->tex_base;
}
static int request_texture_fact(uint32_t fmt, uint32_t target, uint32_t layers, struct s2a_nvn_texture_fact *out, char *why, size_t why_size);
// 常量缓冲句柄指向没登记的贴图号、按默认描述符给了事实的次数（信息计数，不是未接；换局清零）。每局首次打一行，带贴图号和池容量。
static _Atomic uint64_t g_ubo_default_fact;
uint64_t rp_shader_ubo_default_fact_count(void) { return atomic_load(&g_ubo_default_fact); }
static void ubo_default_fact_note(int st, int32_t cbuf, uint32_t word, long id) {
    if (atomic_fetch_add(&g_ubo_default_fact, 1) != 0) return;
    char b[240];
    snprintf(b, sizeof b, "常量缓冲句柄指向没登记的贴图：%s c%d 第 %u 字 → 贴图号 %ld（贴图池基址 %d、容量 %d）：同 Ryujinx，按默认描述符给事实，整笔照常编译",
             ubo_st_name(st), cbuf, word, id, (int)rp_S.tex_base, (int)rp_S.tex_pool_n);
    nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", b);
}
// 一笔图形请求内同号只查登记表一次。存有效视图的事实，含缺项；各槽仍独立决定如何处理缺项。
struct texture_snapshot {
    int id;
    uint32_t format, target, layers;
    uint16_t next;
    uint8_t present;
};
struct texture_snapshots {
    uint16_t head[256], count;
    // 每阶段最多 32 个组合槽、8 个图像槽、128 个分离槽和 64 个学到的常量槽。
    struct texture_snapshot entries[RP_PROG_STAGES * (32 + 8 + 128 + UBO_NEED_COORDS)];
};

static struct texture_snapshot read_texture_snapshot(int id) {
    tex_t t;
    view_t view;
    int has_view = 0;
    struct texture_snapshot snap = {.id = id};
    if (rp_tex_snap_by_id(id, &t, &view, &has_view)) {
        snap.present = 1;
        snap.format = has_view && view.set_format ? view.format : t.d.format;
        snap.target = has_view && view.set_target ? view.target : t.d.target;
        snap.layers = t.d.depth;
    }
    return snap;
}

static struct texture_snapshot lookup_texture_snapshot(struct texture_snapshots *cache, int id) {
    if (!cache) return read_texture_snapshot(id);  // 计算请求的常量槽沿用直接查询
    unsigned bucket = ((uint32_t)id * 2654435761u) >> 24;
    for (uint16_t link = cache->head[bucket]; link; link = cache->entries[link - 1].next) {
        if (cache->entries[link - 1].id == id) return cache->entries[link - 1];
    }
    struct texture_snapshot snap = read_texture_snapshot(id);
    snap.next = cache->head[bucket];
    cache->entries[cache->count++] = snap;
    cache->head[bucket] = cache->count;
    return snap;
}

// 把阶段 st 学到的每个坐标补成编译事实，接在 tex[n0..) 后面（tfmt / tsmp 是各项事实的字符串存放处），返回新的项数；最多填到 cap 项。
// 图形（struct facts）和计算（resolve_compute_slow 的局部数组）共用这一份：口径只此一处，两边不会各自走样。
static int ubo_facts_into(const struct rp_state *S, int st, struct s2a_compile_texture_src *tex, char (*tfmt)[S2A_TEX_FORMAT_MAX], char (*tsmp)[S2A_TEX_SAMPLER_MAX], int n0, int cap, struct texture_snapshots *cache) {
    ubo_need_seed(st, stage_key_of(S, (unsigned)st));   // 建请求（慢路）时先照库种坐标；快路 input_sig 不查库；推演也要种（键坐标与状态无关，否则推演快照缺句柄事实、后台取库核对失败）
    const struct ubo_need *e = ubo_need_find(S, st);
    int ntex = n0;
    for (unsigned i = 0; e && i < e->n && ntex < cap; i++) {
        long id = ubo_tex_id(S, st, e->c[i].cbuf, e->c[i].handle);
        struct s2a_nvn_texture_fact nf; char why[96];
        if (id < 0) continue;   // ubo_tex_id 已具名报过
        struct texture_snapshot snap = lookup_texture_snapshot(cache, (int)id);
        if (!snap.present) {
            // 号没登记（越过池容量 / 池里没登记；0xFFFFF 常是游戏的「这一路不用贴图」哨兵）：Ryujinx 取到默认描述符、整笔照画。
            //   事实同组合槽（默认事实只此一份）。不是红行：计数 + 每局首次一行，号越界在读数里仍看得见
            s2a_nvn_default_texture_fact(id, S->tex_base, (uint32_t)S->tex_pool_n, &nf);
            if (S == &rp_S) ubo_default_fact_note(st, e->c[i].cbuf, e->c[i].handle, id);
        } else if (request_texture_fact(snap.format, snap.target, snap.layers, &nf, why, sizeof why)) {
            char b[240]; snprintf(b, sizeof b, "常量缓冲句柄的贴图出不了编译事实：贴图号 %ld 格式 0x%x 目标 %u：%s", id, snap.format, snap.target, why);
            if (S == &rp_S) red1("ubo_handle_no_fact", b);
            continue;
        }
        int n = ntex++;
        memcpy(tfmt[n], nf.format, sizeof tfmt[n]); memcpy(tsmp[n], nf.sampler_type, sizeof tsmp[n]);
        tex[n] = (struct s2a_compile_texture_src){ubo_st_name(st), e->c[i].handle, e->c[i].cbuf, tsmp[n], tfmt[n], nf.is_buffer, nf.normalized, 0, nf.array_length};
    }
    return ntex;
}
static void ubo_facts_add(const struct rp_state *S, struct facts *f, int st, struct texture_snapshots *cache) { f->ntex = ubo_facts_into(S, st, f->tex, f->tfmt, f->tsmp, f->ntex, S2A_COMPILE_TEXTURE_MAX, cache); }
// 快路摘要用：这份着色器学过的每个坐标此刻指向的贴图的编译事实（格式 / 目标 / 深度；读不到记「无」）
static uint64_t ubo_fact_sig(const struct rp_state *S, int st) {
    const struct ubo_need *e = ubo_need_find(S, st);
    if (!e) return 0;
    uint64_t h = 1469598103934665603ull;
    #define UMIX(v) do { h ^= (uint64_t)(v); h *= 1099511628211ull; } while (0)
    for (unsigned i = 0; i < e->n; i++) {
        long id = ubo_tex_id(S, st, e->c[i].cbuf, e->c[i].handle);
        tex_t t; view_t tv; int has_tv = 0;
        if (id >= 0 && rp_tex_snap_by_id((int)id, &t, &tv, &has_tv)) {
            UMIX(1); UMIX(has_tv && tv.set_format ? tv.format : t.d.format); UMIX(has_tv && tv.set_target ? tv.target : t.d.target); UMIX(t.d.depth);
        } else UMIX(id < 0 ? 2 : 3 + !s2a_nvn_default_texture_fact(id, S->tex_base, (uint32_t)S->tex_pool_n, NULL));   // 读不到 / 没登记（池内、池外两种默认事实）各是一个值
    }
    #undef UMIX
    return h;
}

static unsigned identity_stage_index(uint32_t mask, unsigned st) {
    return (unsigned)__builtin_popcount(mask & ((1u << st) - 1u));
}

static int depth_clip_cap(void);
static int gfx_ssbo_align(const struct rp_state *S, const struct rp_shader_req *q, const struct s2a_direct_compile_context *pc, int nst, int count, int *any, int *un);
// 颜色目标 0 的 NVN 高级混合事实（compile_request advancedBlend：位 0–7 模式、8–9 重叠、10 源已预乘）：目标 0 有图、开了混合、模式在片元能算的范围
//   （同 graphics/nvn/advblend/S2AAdvancedBlend.cs Supported：0x05–0x32，含 PINLIGHT 与 HSL 族）。不在范围的照旧按普通混合函数画，
//   回放具名记账（rp_draw.c advanced_blend_not_emulated）。input_sig 混入同一个值
static int adv_blend_fact(const struct rp_state *S, const struct rp_shader_req *q) {
    const blend_st *bl = &S->blend[0];
    const unsigned m = bl->adv_mode;
    if (!m || !q->rt_count || !q->rt_format[0] || !(S->color.blend_en & 1u) || m < 0x05u || m > 0x32u) return 0;
    return (int)(m | (unsigned)(bl->adv_overlap & 3u) << 8 | (unsigned)(bl->adv_premul & 1u) << 10);
}
static uint32_t gfx_color_writes(const struct rp_state *S, const struct rp_shader_req *q) {
    uint32_t mask = 0;
    for (int i = 0; i < q->rt_count && i < 8; i++)
        if (q->rt_format[i]) mask |= S->chmask.mask & (15u << (4*i));
    return mask;
}
// 提交线程按实际槽缓存有效视图与规范事实，换登记代、句柄或池范围即重读。
struct gfx_slot_fact {
    struct texture_snapshot snap;
    struct s2a_nvn_texture_fact fact;
    uint64_t registry;
    int base, pool_n, ready, valid;
};
static struct gfx_slot_fact g_slot_fact[RP_PROG_STAGES][32 + 8 + 128];
static const struct gfx_slot_fact *gfx_slot_fact(const struct rp_state *S, struct texture_snapshots *cache, int st, int slot, int id,
                                                int memo, uint64_t registry, struct gfx_slot_fact *tmp) {
    struct gfx_slot_fact *m = memo ? &g_slot_fact[st][slot] : tmp;
    if (memo && m->ready && m->registry == registry && m->snap.id == id &&
        m->base == S->tex_base && m->pool_n == S->tex_pool_n) return m;
    m->snap = lookup_texture_snapshot(cache, id);
    m->registry = registry;
    m->base = S->tex_base;
    m->pool_n = S->tex_pool_n;
    if (m->snap.present)
        m->valid = !request_texture_fact(m->snap.format, m->snap.target, m->snap.layers, &m->fact, NULL, 0);
    else {
        m->valid = slot < 32;
        if (m->valid) s2a_nvn_default_texture_fact(id, S->tex_base, (uint32_t)S->tex_pool_n, &m->fact);
    }
    m->ready = 1;
    return m;
}
static void fill_facts(const struct rp_state *S, const struct rp_shader_req *q, const struct s2a_direct_compile_context *pc, struct facts *f, uint32_t stages, int nst, int memo, uint64_t registry) {
    // gfx 含规范编码器读取的可选字段。清到数组之前，数组只读取本次写满的 [0,ntex)。
    memset(f, 0, offsetof(struct facts, tex));
    struct texture_snapshots cache;
    struct gfx_slot_fact tmp;
    memset(cache.head, 0, sizeof cache.head);
    cache.count = 0;
    struct s2a_compile_graphics_src *g = &f->gfx;
    g->topology = nvk_topology_name(nvk_warm_topology(q->prim));
    g->rt_count = q->rt_count;
    f->color_writes = gfx_color_writes(S, q);
    g->has_alpha_test = 1; g->alpha_test_compare = alpha_op(S->color.alpha_func);
    g->has_alpha_to_coverage = 1; g->alpha_to_coverage_enable = S->ms.a2c ? 1 : 0; g->alpha_to_coverage_dither = S->ms.a2c_dither ? 1 : 0;
    g->has_blend = 1;
    g->dual_source_blend = graphics_dual_source_blend(S);
    // 设备能把管线裁剪深度设成 [-1, 1]（CAP_DEPTH_CLIP_CTL）时现编也不改写 z，深度一律交给管线（rp_draw clip_neg1）：
    //   出包预编库的程序不改写 z，两条路必须同一种算法，否则同一几何的深度不逐位相等，先画深度、再按「深度相等」画的引擎
    //   在预编 / 现编程序混用时整块画不上（11-15 王国之泪用预编库整屏发暗，二分下去「两段同时开才坏」）
    g->has_depth_mode = 1; g->depth_mode = !rp_depth_zero() && depth_clip_cap() != 1;
    // 片元坐标一律不翻，同 iOS 与出包预编库：左下原点时后端用正高视口，存储第 0 行就是画面底行，Vulkan 的 gl_FragCoord.y 已经从底往上数。
    //   再让翻译器翻一次会读支持缓冲里没人填的视口高（0），片元行号变成负数：按屏幕分块查光源表的游戏只有底下 64 行有光（#3178）。
    g->has_y_negate = 1; g->y_negate = 0;
    g->has_origin = 1; g->origin_upper_left = 1;
    g->has_halve_primitive_id = 1; g->halve_primitive_id = g->topology && q->prim == 0x7u;
    g->has_cb_draw_params = 1; g->cb_draw_params = pc->shader_draw_parameters;
    g->advanced_blend = adv_blend_fact(S, q);
    g->has_point_size = 1; g->program_point_size_enable = 1; g->point_size = 1.0f;
    // 参考值是绘制时的状态（OP_ALPHA_REF）。测试没开（函数是 ALWAYS）时固定给 0：不让同一个程序因为一个用不到的数拆成多份
    g->has_alpha_test_reference = 1; g->alpha_test_reference = S->color.alpha_func >= 1 && S->color.alpha_func <= 7 ? S->alpha_ref : 0.0f;
    int any_ssbo = 0, unaligned = 0;
    f->unused_unaligned_ssbo = gfx_ssbo_align(S, q, pc, nst, 1, &any_ssbo, &unaligned);   // 非对齐只看这个程序真用到的槽（口径见 gfx_ssbo_align）；input_sig 读同一份答案
    if (!any_ssbo || pc->storage_buffer_offset_alignment) { g->has_unaligned_ssbo = 1; g->unaligned_ssbo = unaligned; }
    for (int i = 0; i < 32; i++) g->attribute_types[i] = num_type(i < S->nattr && i < NVN_VATTR_MAX ? S->attr[i].fmt : 0, 1);
    for (int i = 0; i < 8; i++) g->fragment_output_types[i] = i < q->rt_count && q->rt_format[i] ? num_type(q->rt_format[i], 0) : "Float";
    for (int st = 0; st < nst; st++) if (stages & (1u << st)) {
        uint32_t m = 0;
        const uint16_t lm = ubo_len_mask(S, st);
        for (int i = 0; i < 16; i++) {
            if (!S->ubo[st][i].size) continue;
            m |= 1u << i;
            if (lm >> i & 1u) f->ubo_bytes[st][i] = ubo_len_bytes(S, st, i);   // 只给学过要句柄数组长度的槽（见 ubo_len_mask）
        }
        f->ubo_use[st] = m << 3;   // 用户常量缓冲从 c3 起
    }
    // 组合贴图槽事实：顶点、片元各 32 槽。槽里是「贴图号 | 采样器号 << 20」；没绑过的槽读作池里的第 0 项。
    for (int st = 0; st < nst; st++) if (stages & (1u << st)) for (int slot = 0; slot < 32; slot++) {
        uint64_t h = S->tex[st][slot]; long id = h ? (long)(h & 0xFFFFF) : (long)S->tex_base;
        const struct gfx_slot_fact *m = gfx_slot_fact(S, &cache, st, slot, (int)id, memo, registry, &tmp);
        if (!m->valid) continue;   // 表达不了的格式或目标由编译器按缺项拒绝
        const struct s2a_nvn_texture_fact *nf = &m->fact;
        int n = f->ntex++;
        memcpy(f->tfmt[n], nf->format, sizeof f->tfmt[n]); memcpy(f->tsmp[n], nf->sampler_type, sizeof f->tsmp[n]);
        f->tex[n] = (struct s2a_compile_texture_src){ubo_st_name(st), (uint32_t)(8 + 2 * slot), -1, f->tsmp[n], f->tfmt[n], nf->is_buffer, nf->normalized, 0, nf->array_length};
    }
    // 高槽只给实际登记且能表达的描述符出事实；不沿用低槽的 Unknown 占位。
    for (int st = 0; st < nst; st++) if (stages & (1u << st)) {
        uint64_t handles[8]; graphics_high_handles(S, st, handles);
        for (int slot = 0; slot < 8; slot++) {
            long id = handles[slot] ? (long)(handles[slot] & 0xFFFFF) : (long)S->tex_base;
            const struct gfx_slot_fact *m = gfx_slot_fact(S, &cache, st, 32 + slot, (int)id, memo, registry, &tmp);
            struct img_miss *miss = &f->img[st][slot];
            miss->why = IMGF_GIVEN; miss->id = (int32_t)id; miss->handle = (uint32_t)handles[slot];
            if (!m->snap.present) { miss->why = handles[slot] ? IMGF_NO_TEXTURE : IMGF_UNBOUND; continue; }
            miss->fmt = m->snap.format;
            miss->target = m->snap.target; miss->layers = m->snap.layers;
            if (!m->valid) { miss->why = IMGF_NO_FACT; continue; }
            const struct s2a_nvn_texture_fact *nf = &m->fact;
            int n = f->ntex++;
            memcpy(f->tfmt[n], nf->format, sizeof f->tfmt[n]); memcpy(f->tsmp[n], nf->sampler_type, sizeof f->tsmp[n]);
            f->tex[n] = (struct s2a_compile_texture_src){ubo_st_name(st),
                (uint32_t)(72 + 2 * slot), -1, f->tsmp[n], f->tfmt[n], nf->is_buffer, nf->normalized, 0, nf->array_length};
        }
    }
    // Separate texture table c2: 0x168 + 8*slot, mapped to replay slot 128+slot.
    // Only registered descriptors are facts. A zero handle names pool entry zero,
    // just like the existing combined-table producer; no descriptor means no fact.
    for (int st = 0; st < nst; st++) if (stages & (1u << st)) for (int slot = 0; slot < 128; slot++) {
        uint64_t h = S->tex[st][128 + slot];
        long id = h ? (long)(h & 0xFFFFF) : (long)S->tex_base;
        const struct gfx_slot_fact *m = gfx_slot_fact(S, &cache, st, 40 + slot, (int)id, memo, registry, &tmp);
        if (!m->valid) continue;
        const struct s2a_nvn_texture_fact *nf = &m->fact;
        int n = f->ntex++;
        memcpy(f->tfmt[n], nf->format, sizeof f->tfmt[n]); memcpy(f->tsmp[n], nf->sampler_type, sizeof f->tsmp[n]);
        f->tex[n] = (struct s2a_compile_texture_src){ubo_st_name(st), (uint32_t)(90 + 2 * slot), 2, f->tsmp[n], f->tfmt[n], nf->is_buffer, nf->normalized, 1, nf->array_length};
    }
    for (int st = 0; st < nst; st++) if (stages & (1u << st)) ubo_facts_add(S, f, st, &cache);   // 句柄在用户常量缓冲里的贴图（见 ubo_need_learn）
}

#include "nvk_shader_fact_cache.h"
#include "nvk_spv_override.h"
// 预热带发布的程序进事实复用表（12-12）：变体表只有提交线程读写，预热线程把「基键 + 变体键 + 掩码 / 探查」算好放进这条待登记链，
//   提交线程在查表前（rp 解析 1b）倒进表里。没有这一步，上一局的程序这一局按新身份（只差没读过的贴图事实）来查时永远查不到，
//   每局都现编、现建管线（真机：同路线每局约 120 个程序换新身份，两局新记身份交集 0）。epoch：会话换代后旧链作废（条目已随 reset 释放）。
struct fact_warm_pend { struct fact_warm_pend *next; uint64_t epoch; uint8_t base[32], key[32]; uint32_t mask[4]; struct fact_probes probes; const struct rp_prog *prog; };
static pthread_mutex_t g_fwp_mu = PTHREAD_MUTEX_INITIALIZER;
static struct fact_warm_pend *g_fwp;
static _Atomic unsigned g_fwp_n;
static _Atomic unsigned long long g_n_fact_warm;   // 读数：预热程序登记进复用表的份数
static void fact_warm_drop_all(void) {
    pthread_mutex_lock(&g_fwp_mu);
    struct fact_warm_pend *q = g_fwp; g_fwp = NULL; atomic_store(&g_fwp_n, 0);
    pthread_mutex_unlock(&g_fwp_mu);
    while (q) { struct fact_warm_pend *n = q->next; free(q); q = n; }
}
// [预热线程] 发布之前（entry 还归本线程）：取这份程序的本局规范输入，算基键与变体键，备好一条待登记项。只备能复用的：
//   带探查记录的（不看形状），或位置掩码且本身份事实表形状合格的；其余照旧只按全身份命中。发布成功后 fact_warm_push 挂链
//   （发布之后 entry 归缓存，会话收尾可能释放它，所以这里不在发布后读 entry）。
static struct fact_warm_pend *fact_warm_prepare(const uint8_t identity[32], const struct entry *e) {
    if (!e || e->failed || !e->fact_ok) return NULL;
    uint8_t *buf = malloc(S2A_INPUT_IDENTITY_MAX);
    struct s2a_input_identity_decoded *d = malloc(sizeof *d);
    size_t n = 0;
    struct fact_warm_pend *pe = calloc(1, sizeof *pe);
    int ok = buf && d && pe && nvk_prog_warm_input(identity, buf, S2A_INPUT_IDENTITY_MAX, &n) &&
             !s2a_input_identity_decode(buf, n, d, NULL, 0) &&
             (e->fact_probes.on || fact_cache_shape(&d->id)) &&
             fact_cache_hash(&d->id, NULL, pe->base) && fact_cache_key(&d->id, e->fact_mask, &e->fact_probes, pe->key);
    if (ok) { memcpy(pe->mask, e->fact_mask, sizeof pe->mask); pe->probes = e->fact_probes; pe->prog = &e->prog; }
    else { free(pe); pe = NULL; }
    free(d); free(buf);
    return pe;
}
static void fact_warm_push(struct fact_warm_pend *pe, uint64_t epoch) {
    if (!pe) return;
    pe->epoch = epoch;
    pthread_mutex_lock(&g_fwp_mu);
    pe->next = g_fwp; g_fwp = pe; atomic_fetch_add(&g_fwp_n, 1);
    pthread_mutex_unlock(&g_fwp_mu);
}
// [提交线程] 待登记链倒进变体表（同一会话代际的才收）。
static void fact_warm_drain(void) {
    if (!atomic_load_explicit(&g_fwp_n, memory_order_relaxed)) return;
    pthread_mutex_lock(&g_fwp_mu);
    struct fact_warm_pend *q = g_fwp; g_fwp = NULL; atomic_store(&g_fwp_n, 0);
    pthread_mutex_unlock(&g_fwp_mu);
    const uint64_t now = g_progs_epoch;
    while (q) {
        struct fact_warm_pend *n = q->next;
        if (q->epoch == now) { fact_cache_put(q->base, q->key, q->mask, &q->probes, q->prog); atomic_fetch_add(&g_n_fact_warm, 1); }
        free(q); q = n;
    }
}

// fd_binding → 后端布局项（核心按 src_kind / src_reg 绑定）。0 = 这一项首版不支持
static int layout_ent(const struct fd_binding *b, nvn_gpu_layout_ent *e) {
    memset(e, 0, sizeof *e);
    if (b->binding < 0 || b->binding > UINT16_MAX) return 0;   // 布局项的绑定号是 16 位：超界不截断，按不支持的项具名拒
    e->src_reg2 = UINT16_MAX;
    e->set = (uint8_t)b->set; e->binding = (uint16_t)b->binding; e->count = 1; e->access = NVN_GPU_ACC_R;
    if (b->kind == 0) {
        e->cls = NVN_GPU_RES_UBO;
        if (b->is_support) e->src_kind = NVN_RB_SUPPORT;
        else if (b->slot == 0) e->src_kind = NVN_RB_DRV0;
        else if (b->slot == 1) e->src_kind = NVN_RB_C1;
        else if (b->slot == 2) e->src_kind = NVN_RB_DRV2;   // 驱动的贴图句柄表（着色器自己从表里读句柄时才会出现）
        else if (b->slot >= 3 && b->slot - 3 < 16) { e->src_kind = NVN_RB_CBUF; e->src_reg = (uint16_t)(b->slot - 3); }
        // NVN2（Switch 2）推常量槽 k = 常量库 c[24 + k]（nvn2_cmd.h；图形各阶段与计算阶段同一口径，同 iOS nvn_refl.m NVN_RB_PUSH）：回放绑本笔之前最后推进来的 256 字节
        else if (b->slot >= NVN2_PUSH_BANK && b->slot < NVN2_PUSH_BANK + NVN2_PUSH_SLOTS) { e->src_kind = NVN_RB_PUSH; e->src_reg = (uint16_t)(b->slot - NVN2_PUSH_BANK); }
        else return 0;
        return 1;
    }
    // 高级混合的目标快照（编译结果 kind = framebuffer）：没有客体来源，回放绑当前颜色附件 0 的视图（rp_draw.c NVN_RB_FBC）
    if (b->kind == 2 && b->fb_color) { e->cls = NVN_GPU_RES_TEX_SAMP; e->src_kind = NVN_RB_FBC; return 1; }
    // 句柄在游戏用户常量缓冲里（iOS NVN_RB_TEXU / TBUFU）：src_reg / src_off = 句柄字所在的常量槽与字节偏移；
    //   另一半与采样器来源放进程序的 usrc 表（usrc_put，src_reg2 = 表下标），核心逐笔从常量缓冲读句柄
    if (b->kind == 2 && b->tex_ubo && b->count >= 1) {
        e->cls = b->texel_buffer ? NVN_GPU_RES_TBUF : NVN_GPU_RES_TEX_SAMP;
        e->src_kind = b->texel_buffer ? NVN_RB_TBUFU : NVN_RB_TEXU;
        e->src_reg = b->tex_u.slot; e->src_off = b->tex_u.offset;
        e->count = (uint16_t)b->count;
        return 1;
    }
    // 贴图数组：着色器按运行时下标取句柄，数组第 k 项 = 驱动句柄表的第 (src_reg + k) 个 8 字节项（核心按项逐个绑）
    if (b->kind == 2 && b->texel_buffer && b->count == 1 && b->tex_slot >= 0) {
        e->cls = NVN_GPU_RES_TBUF; e->src_kind = NVN_RB_TBUF; e->src_reg = (uint16_t)b->tex_slot; return 1;
    }
    // 整池数组（解析器 pool = 1 贴图池 / 2 采样器池）：布局来源 NVN_RB_TEXP / NVN_RB_SAMPP，整表一个绑定，count = 池长 + 1（表尾 dummy，
    //   nvn_backend.h nvn_gpu_pool_*）；资源半边分开（贴图池只是贴图、采样器池只是采样器），回放按池建快照绑（rp_draw.c）。
    //   贴图池里声明为纹理缓冲（texel_buffer，SPIR-V Dim=Buffer）时类别是 NVN_GPU_RES_TBUF，池表写 UNIFORM_TEXEL_BUFFER 描述符数组。
    if (b->kind == 2 && b->pool) {
        if (b->count >= 0xffff) return 0;
        const int tbuf_pool = b->pool == 1 && b->texel_buffer;
        e->cls = b->pool == 1 ? (tbuf_pool ? NVN_GPU_RES_TBUF : NVN_GPU_RES_TEX) : NVN_GPU_RES_SAMP;
        e->src_kind = b->pool == 1 ? NVN_RB_TEXP : NVN_RB_SAMPP;
        e->src_reg = 0; e->count = (uint16_t)(b->count + 1);
        return 1;
    }
    if (b->kind == 2 && !b->texel_buffer && b->count > 1 && b->slot == 0) { e->cls = NVN_GPU_RES_TEX_SAMP; e->src_kind = NVN_RB_TEX; e->src_reg = 0; e->count = b->count; return 1; }
    if (b->kind == 2 && !b->texel_buffer && b->tex_slot >= 0) {
        e->cls = NVN_GPU_RES_TEX_SAMP; e->src_kind = NVN_RB_TEX; e->src_reg = (uint16_t)b->tex_slot;
        // 分离采样器来源：c2 采样器表的槽（samp_slot）/ 着色器里的立即数采样器池下标（#1594，解析器把它放在 samp_src = FD_SAMP_ID，
        // tex_ubo = 0 只有这一种）/ 没有（采样器取贴图字高位）。常量采样器编成标记位 + 池下标，旧回放读到会具名跳过。
        if (b->samp_slot >= 0) e->src_reg2 = (uint16_t)b->samp_slot;
        else if (b->samp_src == FD_SAMP_ID) {
            if (b->samp_val > NVN_GPU_SAMP2_ID_MASK) return 0;   // 解析器已限 0..4095；越界不截断成别的下标，当作不支持的项
            e->src_reg2 = (uint16_t)(NVN_GPU_SAMP2_CONST | b->samp_val);
        }
        return 1;
    }
    // 存储缓冲：NVN 存储槽（反射里的 nvnSlot）。
    if (b->kind == 1 && b->storage_kind == NVK_STORAGE_GMEM) {
        // 游戏内存池表 + 数据镜像：物理指针降级后的读写与访问位图原子都落在这块 SSBO，后端须按可写建立依赖。
        e->cls = NVN_GPU_RES_SSBO;
        e->src_kind = NVN_RB_GMEM;
        e->access = NVN_GPU_ACC_RW;
        return 1;
    }
    if (b->kind == 1 && b->storage_kind == NVK_STORAGE_GMEM_LOG) {
        // 池表写日志位图（编译器 GmemLogCbOffset）：回放绑本轮池表镜像里的位图区间，完成后按位置回写。
        e->cls = NVN_GPU_RES_SSBO;
        e->src_kind = NVN_RB_GMEML;
        e->access = NVN_GPU_ACC_RW;
        return 1;
    }
    if (b->kind == 1 && b->storage_kind == 1 && b->storage_slot >= 0 && b->storage_slot < 16) {
        e->cls = NVN_GPU_RES_SSBO;
        e->src_kind = NVN_RB_SBUFP;
        e->src_reg = (uint16_t)b->storage_slot;
        if (b->storage_writable) e->access = NVN_GPU_ACC_R | NVN_GPU_ACC_W;
        return 1;
    }
    // 存储缓冲的地址放在用户常量缓冲里（与计算阶段同一来源，build_compute 的 map 2 / map 3）：
    //   storage_kind 2 = UBO 槽 uboSlot 内 uboOffset 处的 8 字节 guest 裸指针（回放 NVN_RB_UBOA，逐笔读指针）；
    //   storage_kind 3 = uboPtr 指向的 UBO 槽本体当存储缓冲（回放 NVN_RB_UBOP）。
    //   读指针失败 / 可写来源长度未知时由回放逐笔具名跳过（rp_draw.c uboa_snapshot），这里不猜槽位。
    if (b->kind == 1 && b->storage_kind == 2 && b->storage_slot >= 0 && b->storage_slot < 16 &&
        b->storage_cb_offset >= 0 && !(b->storage_cb_offset & 3)) {
        e->cls = NVN_GPU_RES_SSBO;
        e->src_kind = NVN_RB_UBOA;
        e->src_reg = (uint16_t)b->storage_slot;
        e->src_off = (uint32_t)b->storage_cb_offset;
        if (b->storage_writable) e->access = NVN_GPU_ACC_R | NVN_GPU_ACC_W;
        return 1;
    }
    // storage_kind 4 = NVN2 推常量槽 storage_slot 内 storage_cb_offset 处的 {8 字节地址, 4 字节大小}（回放 NVN_RB_SBUFQ：逐笔从 rp_S.push 读，同 iOS nvn_mtl.m SBUFQ）
    if (b->kind == 1 && b->storage_kind == 4 && b->storage_slot >= 0 && b->storage_slot < NVN2_PUSH_SLOTS &&
        b->storage_cb_offset >= 0 && !(b->storage_cb_offset & 3) && b->storage_cb_offset + 8 <= NVN2_PUSH_BYTES) {
        e->cls = NVN_GPU_RES_SSBO;
        e->src_kind = NVN_RB_SBUFQ;
        e->src_reg = (uint16_t)b->storage_slot;
        e->src_off = (uint32_t)b->storage_cb_offset;
        if (b->storage_writable) e->access = NVN_GPU_ACC_R | NVN_GPU_ACC_W;
        return 1;
    }
    if (b->kind == 1 && b->storage_kind == 3 && b->storage_slot >= 0 && b->storage_slot < 16) {
        e->cls = NVN_GPU_RES_SSBO;
        e->src_kind = NVN_RB_UBOP;
        e->src_reg = (uint16_t)b->storage_slot;
        if (b->storage_writable) e->access = NVN_GPU_ACC_R | NVN_GPU_ACC_W;
        return 1;
    }
    // 共享内存溢出缓冲（计算）：没有客体来源，回放按派发组数 × 程序的 spill_bytes 从暂存区分配（rp_draw.c rp_dispatch）
    if (b->kind == 4 && b->count == 1) { e->cls = NVN_GPU_RES_SSBO; e->src_kind = NVN_RB_SPILL; e->access = NVN_GPU_ACC_R | NVN_GPU_ACC_W; return 1; }
    // 整池贴图已读标记缓冲（编译器 S2APoolReadMark）：没有客体来源，回放绑自持的那块（rp_res.c rp_pool_mark_buf）。
    //   着色器只往里写常量 1、GPU 上没人读它，所以布局里记只读：可写项会让后端把这一笔算成「图形存储写」（pd_store，之后的读要等屏障），
    //   对这块是白等。主机读它在段完成之后，段末的「全部写对主机可见」屏障（backend_vulkan.c 段末 mem_barrier）已经管到
    if (b->kind == 5 && b->count == 1) { e->cls = NVN_GPU_RES_SSBO; e->src_kind = NVN_RB_PMARK; e->access = NVN_GPU_ACC_R; return 1; }
    // 图像：单个存储图像（解析器给出 NVN 图像槽 0..7，放在 tex_slot），计算与图形阶段同一形态；回放按槽取这一阶段 BindImage 的句柄
    //   建存储视图（rp_draw.c image_resolve：计算派发与绘制共用）。imageBuffer（Dim=Buffer）是存储纹素缓冲：同一个图像槽，
    //   类别 IMAGE_TBUF（描述符 STORAGE_TEXEL_BUFFER），回放按槽里的缓冲贴图建缓冲视图（rp_draw.c texel_view，同 Ryujinx 按 isImage 绑 TextureBuffer）
    if (b->kind == 3 && b->count == 1 && b->tex_slot >= 0 && b->tex_slot < 8) {
        e->cls = b->texel_buffer ? NVN_GPU_RES_IMAGE_TBUF : NVN_GPU_RES_IMAGE; e->src_kind = NVN_RB_IMG; e->src_reg = (uint16_t)b->tex_slot;
        e->access = NVN_GPU_ACC_R | NVN_GPU_ACC_W;
        return 1;
    }
    return 0;   // 图像数组、存储缓冲的其它地址来源：随对应命令接
}

// TEXU / TBUFU 项的句柄来源进程序的 usrc 表（rp_shader.h rp_usrc），布局项 src_reg2 = 下标。0 = 表满
static struct rp_uword uword_of(const struct fd_ubo_word *w) {
    return (struct rp_uword){ .reg = w->slot, .sid = w->sid, .pair = w->pair, .pair_sid = w->pair_sid, .pair_reg = w->pair_slot, .off = w->offset, .pair_off = w->pair_offset };
}
static int usrc_put(struct rp_prog *pg, const struct fd_binding *b, nvn_gpu_layout_ent *e) {
    if (pg->nusrc >= RP_PROG_USRC_MAX) return 0;
    struct rp_usrc *u = &pg->usrc[pg->nusrc];
    memset(u, 0, sizeof *u);
    u->tex = uword_of(&b->tex_u);
    if (b->samp_src == FD_SAMP_UBO) { u->samp_kind = NVN_RB_SAMPU; u->samp = uword_of(&b->samp_u); }
    else if (b->samp_src == FD_SAMP_ID) { u->samp_kind = NVN_RB_SAMPI; u->samp_reg = b->samp_val; u->samp_pool = b->samp_pool; }   // samp_pool：立即数采样器池下标（#1594 片 3）
    else if (b->samp_src == FD_SAMP_SLOT) { u->samp_kind = NVN_RB_SAMP; u->samp_reg = b->samp_val; }
    e->src_reg2 = (uint16_t)pg->nusrc++;
    return 1;
}

// 组合采样贴图与存储图像的声明；无法识别时保留 0，不根据绑定对象猜类型。
//   ifmt（可为 NULL）：存储图像 OpTypeImage 的 Image Format 操作数（SPIR-V 枚举，0 = Unknown），回放按它与数值类选视图格式
static void sampled_decl(struct fd_stage *stage, uint32_t set, uint32_t binding,
                         uint8_t *dtt, uint8_t *dcls, uint8_t *ifmt) {
    const struct fd_image_declaration *d = nvn_vk_image_declaration(stage, set, binding);
    if (!d) return;
    unsigned target;
    switch (d->dim) {
    case 0: target = d->arrayed ? NVN_TEXTURE_TARGET_1D_ARRAY : NVN_TEXTURE_TARGET_1D; break;
    case 1:
        if (d->ms) target = d->arrayed ? NVN_TEXTURE_TARGET_2D_MULTISAMPLE_ARRAY : NVN_TEXTURE_TARGET_2D_MULTISAMPLE;
        else target = d->arrayed ? NVN_TEXTURE_TARGET_2D_ARRAY : NVN_TEXTURE_TARGET_2D;
        break;
    case 2: target = NVN_TEXTURE_TARGET_3D; break;
    case 3: target = d->arrayed ? NVN_TEXTURE_TARGET_CUBEMAP_ARRAY : NVN_TEXTURE_TARGET_CUBEMAP; break;
    case 5: target = NVN_TEXTURE_TARGET_BUFFER; break;
    default: return;
    }
    *dtt = (uint8_t)(target + 1);
    *dcls = d->cls;
    if (ifmt && d->format < 256) *ifmt = (uint8_t)d->format;
}

// 驱动的贴图句柄表：贴图槽 s 的句柄在第 8 + 2s 个 32 位字，即第 4 + s 个 8 字节项；32 个槽 → 36 项
enum { HANDLE_TABLE_ENTRIES = 4 + 32 };

// 解析结果字节 + 建后端着色器与绑定布局（提交线程与预热带都会调；nvn_gpu_shader_load 契约允许 [后台]）。
// identity 是这份程序的内容身份：写进 rp_prog.identity（管线配方 / 清单用它跨会话定位同一份程序）。
// 具名拒收行带 8 字节程序键（同 rp_S.skey[5]，spill 派发 / 现编日志里的那个键）：
//   同一份代码的多个身份、不同代码的同类拒绝，才能在日志里逐个对上（身份是 32 字节哈希，键才是游戏代码的名字）
static void with_program_key(char *out, size_t cap, const char *why, const uint8_t key[8]) {
    int n = snprintf(out, cap, "%s", why);
    if (key && n > 0 && (size_t)n < cap)
        snprintf(out + n, cap - (size_t)n, "（程序键 %02x%02x%02x%02x%02x%02x%02x%02x）",
                 key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7]);
}
// #2918：程序用了 warp（32 道）指令、本机子组却不到 32 道（Mali 为 16）。计算着色器由翻译器按 32 道 warp 模拟（S2ANarrowWarp，
//   共享内存 + 工作组屏障），里面不再有原生子组运算，不进这里；图形阶段没有共享内存、交换落在发散控制流里的计算着色器也模拟不了，仍出原生子组运算，vote / ballot / shuffle 只看得到半个 warp，
//   结果不对但不报错——这里把它变成具名读数：首次进未接清单，前 8 条和之后每 50 条打程序身份。
static atomic_uint g_warp_narrow;
static void warp_narrow_note(const uint8_t *bytes, size_t len, const uint8_t identity[32], const char *stage) {
    const int lanes = nvn_vk_program_warp_lanes(bytes, len);
    if (lanes <= 0 || lanes >= 32) return;
    const unsigned n = atomic_fetch_add(&g_warp_narrow, 1u) + 1u;
    nvn_unimpl("shader", "warp_on_narrow_subgroup", NULL);
    if (n > 8 && n % 50) return;
    char msg[192];
    snprintf(msg, sizeof msg, "warp 指令（按 32 道写）跑在 %d 道子组上：%s 程序 %02x%02x%02x%02x，本局第 %u 条", lanes, stage,
             identity[0], identity[1], identity[2], identity[3], n);
    nvn_plat_log(NVN_PLAT_LOG_RED, "shader", msg);
}
// 布局项 / 线格式的绑定号是 16 位：超界单独具名拒（binding_number_over_16bit，原因带绑定号和程序键），不和「资源种类不支持」混成 binding_kind_*，也不截断。
static int binding_over_16bit(const struct fd_binding *b, const uint8_t key[8], const char *stage) {
    if (b->binding >= 0 && b->binding <= UINT16_MAX) return 0;
    char why[96], wy[160];
    snprintf(why, sizeof why, "绑定号 %d 超过 16 位（阶段 %s）", b->binding, stage && stage[0] ? stage : "?");
    with_program_key(wy, sizeof wy, why, key);
    red1("binding_number_over_16bit", wy);
    return 1;
}
#ifdef S2A_ANDROID_DEBUG_ENV
// 预热与提交线程走同一拒收点。按文件加锁，让追加与 1 MiB 上限在并发和跨局时仍成立。
static void record_link_refusal(const struct s2a_source_entry_view views[3], int nst, uint64_t miss) {
    if (!nvn_plat_flag("nvk_link_refused_file", 0)) return;
    const char *root = nvn_plat_dir(NVN_PLAT_DIR_CACHE);
    char path[1200], row[128], keys[3][17] = {"", "", "-"};
    int fd = -1;
    const char *warning = "预编接口拒绝清单写入失败，本次采集可能不完整";
    if (!root || !*root || nst < 2 || nst > 3) goto failed;
    int len = snprintf(path, sizeof path, "%s/libpack-link-refused-v1.tsv", root);
    if (len < 0 || (size_t)len >= sizeof path) goto failed;
    for (int st = 0; st < nst; st++) {
        if (!views[st].key) goto failed;
        for (int i = 0; i < 8; i++)
            snprintf(&keys[st][2 * i], 3, "%02x", views[st].key[i]);
    }
    len = snprintf(row, sizeof row, "%s\t%s\t0x%016llx\t%s\t%s\n",
                   keys[0], keys[1], (unsigned long long)miss, DMSH_CHAIN, keys[2]);
    if (len <= 0 || (size_t)len >= sizeof row) goto failed;
    fd = open(path, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
    if (fd < 0) goto failed;
    while (flock(fd, LOCK_EX) < 0) {
        if (errno != EINTR) goto failed;
    }
    struct stat st;
    if (fstat(fd, &st) < 0 || !S_ISREG(st.st_mode)) goto failed;
    if (st.st_size > 1024 * 1024 - len) {
        warning = "预编接口拒绝清单达到 1 MiB 上限，后续拒绝未收录";
        goto failed;
    }
    ssize_t wrote;
    do { wrote = write(fd, row, (size_t)len); } while (wrote < 0 && errno == EINTR);
    if (wrote != len) {
        if (wrote > 0 && ftruncate(fd, st.st_size) != 0)
            warning = "预编接口拒绝清单回滚失败，末行可能不完整";
        goto failed;
    }
    close(fd);
    return;
failed:
    if (fd >= 0) close(fd);
    static _Atomic int warned;
    if (!atomic_exchange(&warned, 1)) nvn_plat_log(NVN_PLAT_LOG_WARN, "shader", warning);
}
#endif

// Android APK AssetManager 在隔离宿主用例里没有实现。
int s2a_android_read_native_asset(const char *, size_t, void **, size_t *) __attribute__((weak));
int nvn_vk_cold_guard_mode(void) __attribute__((weak));
int nvn_vk_cold_shader_digest(nvn_gpu_shader, uint8_t[32]) __attribute__((weak));

static void load_cold_fragment(struct rp_prog *p, const nvn_gpu_shader_src *source) {
    if (!s2a_android_read_native_asset || !nvn_vk_cold_guard_mode || !nvn_vk_cold_shader_digest) return;
    const int mode = nvn_vk_cold_guard_mode();
    if (!mode) return;
    uint8_t original_sha[32], raw_sha[32];
    if (!nvn_vk_cold_shader_digest(p->sh[NVN_GPU_SH_FS], original_sha)) return;
    cold_asset_digest(source->blob, source->bytes, raw_sha);
    if (memcmp(original_sha, raw_sha, sizeof raw_sha)) return;  // backend rewrote the module
    char identity[65], path[96];
    s2a_sha256_hex(p->identity, identity);
    snprintf(path, sizeof path, "s2a-cold-guard-v1/%s.bin", identity);
    void *buf = NULL;
    size_t bytes = 0;
    if (!s2a_android_read_native_asset(path, COLD_ASSET_MAX, &buf, &bytes)) return;
    struct nvk_cold_asset file;
    if (!nvk_cold_asset_parse(buf, bytes, p->identity, original_sha, source->layout, &file)) {
        free(buf);
        return;
    }
    struct rp_cold_proof *cold = calloc(1, sizeof *cold);
    if (!cold) { free(buf); return; }
    nvn_gpu_shader_src variant = *source;
    if (mode == 1) {
        variant.blob = file.variant;
        variant.bytes = file.variant_size;
    }
    const uint8_t *expected_sha = mode == 1 ? file.variant_sha : original_sha;
    nvn_gpu_err err = {0};
    uint8_t variant_sha[32];
    if (nvn_gpu_ok(nvn_gpu_shader_load(&variant, &cold->fragment, &err)) &&
        nvn_vk_cold_shader_digest(cold->fragment, variant_sha) &&
        !memcmp(variant_sha, expected_sha, sizeof variant_sha)) {
        memcpy(cold->variant_sha, variant_sha, sizeof variant_sha);
        cold->fragment_ent = file.recipe.fragment_ent;
        cold->first_word = file.recipe.first_word;
        cold->stride_words = file.recipe.stride_words;
        cold->count = file.recipe.count;
        cold->prefix_ent = file.recipe.prefix_ent;
        cold->prefix_byte = file.recipe.prefix_byte;
        cold->prefix_mask = file.recipe.prefix_mask;
        p->cold = cold;
        char original[65], modified[65], line[272];
        s2a_sha256_hex(original_sha, original);
        s2a_sha256_hex(variant_sha, modified);
        snprintf(line, sizeof line, "nvk-cold-guard asset mode=%d program=%s original=%s variant=%s",
                 mode, identity, original, modified);
        nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", line);
    } else {
        if (cold->fragment) nvn_gpu_shader_release(cold->fragment);
        free(cold);
    }
    free(buf);
}

// 顶点存储拆分（编译结果 vertexCompute，Ryujinx 顶点转计算）：建这笔绘制之前派发的计算版。客体绑定照图形阶段的写法逐项进布局（layout_ent：
//   状态按顶点阶段的槽取，回放 rp_draw.c vac_dispatch 绑到计算管线），再加保留位（NVN_RB_VAC：0 vb_info、1 vertex_output、2 索引缓冲纹理、3 + 位置 属性缓冲纹理）。
//   失败已具名记账，返回 NULL（整份程序按失败处理，这笔不画——不拿去写版的 vs 照画）
static void vac_free(const struct rp_vac *v) {
    if (!v) return;
    if (v->prog.sh[0]) nvn_gpu_shader_release(v->prog.sh[0]);
    free((void *)v->prog.c1[0]);
    free((void *)v);
}
static struct rp_vac *build_vac(struct fd_vertex_compute *vc, uint32_t support_bytes, const struct s2a_source_entry_view *vs, const uint8_t identity[32]) {
    struct rp_vac *v = calloc(1, sizeof *v);
    if (!v) { red1("vertex_compute_alloc_failed", "vs"); return NULL; }
    struct rp_prog *p = &v->prog;
    p->is_compute = 1; p->support_bytes = support_bytes; memcpy(p->identity, identity, 32);
    memcpy(v->local, vc->local_size, sizeof v->local); v->out_bytes = vc->output_bytes; v->atomic = vc->has_atomic;
    const uint8_t *k = vs && vs->key ? vs->key : identity;
    const uint32_t nres = 3u + (uint32_t)__builtin_popcount(vc->vb_mask);   // 保留位：三项 + 每个属性位置一项
    for (int i = 0; i < vc->binding_count; i++) {
        const struct fd_binding *b = &vc->bindings[i];
        if (p->nent[0] + nres >= RP_PROG_ENT_MAX) { red1("too_many_bindings", "vertex compute"); goto fail; }   // 留出保留位
        nvn_gpu_layout_ent *le = &p->ent[0][p->nent[0]];
        if (binding_over_16bit(b, k, "vs")) goto fail;
        if (!layout_ent(b, le)) {
            char nm[56], wy[96]; snprintf(nm, sizeof nm, "vertex_compute_binding_kind_%d_slot_%d", b->kind, b->slot);
            with_program_key(wy, sizeof wy, "vs", k); red1(nm, wy); goto fail;
        }
        if ((le->src_kind == NVN_RB_TEXU || le->src_kind == NVN_RB_TBUFU) && !usrc_put(p, b, le)) { red1("too_many_uniform_handles", "vs"); goto fail; }
        if (le->cls == NVN_GPU_RES_TBUF && le->src_kind != NVN_RB_TBUF && !(le->src_kind == NVN_RB_TEXP && le->count > 1)) { red1("texture_buffer_replay_unsupported", "vs"); goto fail; }
        le->stages = 1u << NVN_GPU_SH_CS;
        const uint32_t n = p->nent[0];
        if (b->kind == 2 || b->kind == 3) sampled_decl(&vc->stage, (uint32_t)b->set, (uint32_t)b->binding, &p->dtt[0][n], &p->dcls[0][n], &p->difmt[0][n]);
        if (le->cls == NVN_GPU_RES_TBUF && p->dtt[0][n] != NVN_TEXTURE_TARGET_BUFFER + 1) { red1("tbuf_shader_type_unproven", "vs"); goto fail; }
        if (le->cls == NVN_GPU_RES_IMAGE_TBUF && p->dtt[0][n] != NVN_TEXTURE_TARGET_BUFFER + 1) { red1("image_tbuf_shader_type_unproven", "vs"); goto fail; }
        if (le->src_kind == NVN_RB_TEX && le->src_reg >= 32 && le->src_reg < 40 && le->src_reg2 == UINT16_MAX && le->cls == NVN_GPU_RES_TEX_SAMP && le->count == 1)
            p->sampler_unused[0][n] = (uint8_t)s2a_spirv_sampler_unused((const uint32_t *)vc->stage.spirv, vc->stage.spirv_bytes, (unsigned)b->set, (unsigned)b->binding);
        p->nent[0]++;
    }
    { const struct { uint8_t set, cls, access; uint32_t binding; } r[3] = {
          { 0, NVN_GPU_RES_UBO, NVN_GPU_ACC_R, vc->info_binding }, { 1, NVN_GPU_RES_SSBO, NVN_GPU_ACC_RW, vc->output_binding }, { 2, NVN_GPU_RES_TBUF, NVN_GPU_ACC_R, vc->index_binding } };
      for (int i = 0; i < 3; i++) {
          nvn_gpu_layout_ent *le = &p->ent[0][p->nent[0]++]; memset(le, 0, sizeof *le);
          le->set = r[i].set; le->binding = (uint16_t)r[i].binding; le->cls = r[i].cls; le->access = r[i].access; le->count = 1;
          le->src_kind = NVN_RB_VAC; le->src_reg = (uint16_t)i; le->src_reg2 = UINT16_MAX; le->stages = 1u << NVN_GPU_SH_CS;
      }
      for (uint32_t loc = 0; loc < 32; loc++) {   // 顶点属性缓冲纹理（set 2、vb_binding + 位置）：src_reg = 3 + 位置，回放 vac_dispatch 按游戏的属性 / 流状态现建
          if (!(vc->vb_mask >> loc & 1u)) continue;
          if (p->nent[0] >= RP_PROG_ENT_MAX) { red1("too_many_bindings", "vertex compute"); goto fail; }
          nvn_gpu_layout_ent *le = &p->ent[0][p->nent[0]++]; memset(le, 0, sizeof *le);
          le->set = 2; le->binding = (uint16_t)(vc->vb_binding + loc); le->cls = NVN_GPU_RES_TBUF; le->access = NVN_GPU_ACC_R; le->count = 1;
          le->src_kind = NVN_RB_VAC; le->src_reg = (uint16_t)(3u + loc); le->src_reg2 = UINT16_MAX; le->stages = 1u << NVN_GPU_SH_CS;
      } }
    { nvn_gpu_layout L = {0}; L.ent = p->ent[0]; L.nent = p->nent[0]; L.support_bytes = support_bytes; L.id_src = "s2a-direct-program-v1";
      nvn_gpu_shader_src ss = {0}; ss.stage = NVN_GPU_SH_CS; ss.kind = NVN_GPU_BLOB_SPIRV; ss.blob = vc->stage.spirv; ss.bytes = vc->stage.spirv_bytes; ss.entry = "main"; ss.layout = &L;
      if (vs && vs->key) memcpy(ss.key, vs->key, 8);
      nvn_gpu_err err = {0};
      nvn_gpu_rc lr = nvn_gpu_shader_load(&ss, &p->sh[0], &err);
      if (!nvn_gpu_ok(lr)) { red_load(lr, &ss, "vertex_compute_shader_load_failed", err.why); goto fail; } }
    if (vs) prog_c1_take(p, 0, vs->c1, vs->c1_bytes);   // 计算版读的 c1 就是顶点阶段的那一段
    return v;
fail:
    vac_free(v);
    return NULL;
}

// 调试开关 nvk_spv_override=1（缺省关）：缓存目录 spv-override/<程序键>_<阶段号>.spv 在就替换这一阶段（nvk_spv_override.h）。
//   替换后按现编装载（precompiled=0）；后端着色器内容键含字节摘要，替换版与原版不会互认。只在调试时用，读到的字节常驻到局终。
static void spv_override(const uint8_t key[8], int st, nvn_gpu_shader_src *src) {
    static _Atomic int on = -1;   // 提交线程与预热线程都会问
    int v = atomic_load_explicit(&on, memory_order_relaxed);
    if (v < 0) { v = nvn_plat_flag("nvk_spv_override", 0) != 0; atomic_store_explicit(&on, v, memory_order_relaxed); }
    if (!v) return;
    const char *dir = nvn_plat_dir(NVN_PLAT_DIR_CACHE);
    char path[400];
    if (!dir || nvk_spv_override_path(dir, key, st, path, sizeof path)) return;
    size_t bytes = 0; int status = 0;
    uint32_t *b = nvk_spv_override_read(path, &bytes, &status);
    if (!status) return;
    if (b) { src->blob = b; src->bytes = bytes; src->precompiled = 0; }
    char m[sizeof path + 96]; snprintf(m, sizeof m, "着色器替换：%s（%zu 字节）%s", path, bytes, b ? "已用" : "不是 SPIR-V 模块，照旧用原版");
    nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", m);
}
// lib = 这份结果字节来自出包预编库（shader_src.precompiled=1）：装载闸对表外声明按拒收，
//   调用方照旧 mark_bad 退回现编。离线库 / 跨局缓存 / 现编结果传 0。
uint32_t nvn_vk_max_vertex_output_components(void) __attribute__((weak));
uint32_t nvn_vk_subgroup_size(void) __attribute__((weak));
uint32_t nvn_vk_lp_dynset_limit(void) __attribute__((weak));
int nvn_vk_gpl_stage_sets_on(void) __attribute__((weak));
int nvn_vk_gpl_dynrender_on(void) __attribute__((weak));
int nvn_vk_gpl_eds_on(void) __attribute__((weak));
// 隔离宿主测试不链 backend_vulkan.c（实机 APK 与 backend_vulkan.c 同链强定义）。
void nvn_gpu_vk_shader_retain(nvn_gpu_shader sh) __attribute__((weak));
int nvn_gpu_vk_shader_content(nvn_gpu_shader sh, uint8_t out[32]) __attribute__((weak));
static inline uint32_t nvk_lp_dynset_limit(void) {
    return nvn_vk_lp_dynset_limit ? nvn_vk_lp_dynset_limit() : 0u;
}
static inline int nvk_gpl_stage_sets_on(void) {
    return nvn_vk_gpl_stage_sets_on ? nvn_vk_gpl_stage_sets_on() : 0;
}
static inline int nvk_gpl_dynrender_on(void) {
    return nvn_vk_gpl_dynrender_on ? nvn_vk_gpl_dynrender_on() : 0;
}
static inline int nvk_gpl_eds_on(void) {
    return nvn_vk_gpl_eds_on ? nvn_vk_gpl_eds_on() : 0;
}
static _Atomic uint64_t g_lp_link_padded;
static _Atomic uint64_t g_lp_link_refused;   // 出包预编程序因两段接口对不上退回现编的份数（本局）
// 64 位程序对象的上限包含 C1 落位表、读扫描和存储访问事实。取图倍率证明只留片元阶段，
//   省出的 512 字节容纳布局分组位图，不增加每份程序的内联开销。
_Static_assert(sizeof(void *) != 8 || sizeof(struct rp_prog) <= 13840, "rp_prog inline layout grew");
static int lp_fixed_binding(const nvn_gpu_layout_ent *ent, const struct fd_stage *stage, int v2) {
    if (ent->count != 1) return 0;
    switch (ent->src_kind) {
    case NVN_RB_SUPPORT: case NVN_RB_DRV0: case NVN_RB_C1:
    case NVN_RB_CBUF: case NVN_RB_SBUFP:
        return 1;
    case NVN_RB_TEX: case NVN_RB_TEXU:
        if (!v2 && (ent->src_kind == NVN_RB_TEXU || ent->src_reg >= 32 || ent->src_reg2 != UINT16_MAX)) return 0;
        return ent->cls == NVN_GPU_RES_TEX_SAMP &&
               s2a_libpack_single_combined(stage->spirv, stage->spirv_bytes, ent->set, ent->binding);
    default:
        return 0;
    }
}

struct lp_build_options {
    int fixed, c0_bound, fu_reflection, v2, gpl_warm, mesh_pull;
    nvn_gpu_pipe_desc *canon;
    int canon_unproven, canon_oom;
};

// 该描述符只由包装器产生，不从程序 JSON 推断，尤其不能把它放进客体 SSBO 写回集合。
static int mesh_xo_add(struct rp_prog *p, nvn_gpu_stage stage) {
    uint32_t n = p->nent[0];
    if (n >= RP_PROG_ENT_MAX) return 0;
    for (uint32_t i = 0; i < n; i++)
        if (!p->ent[0][i].set && p->ent[0][i].binding == S2A_MESH_XO_BINDING) return 0;
    p->ent[0][n] = (nvn_gpu_layout_ent){
        .binding = S2A_MESH_XO_BINDING, .count = 1, .stages = 1u << stage,
        .cls = NVN_GPU_RES_SSBO, .access = stage == NVN_GPU_SH_CS ? NVN_GPU_ACC_RW : NVN_GPU_ACC_R,
        .src_kind = NVN_RB_MESH_XO,
    };
    p->nent[0]++;
    return 1;
}

enum lp_build_route { LP_BUILD_LOCAL, LP_BUILD_FG, LP_BUILD_WARM };

// 后端只把参数、布局或能力不符认作固定拒收。内存、设备、超时和未分类的失败都允许重试。
static int mesh_load_retry(nvn_gpu_rc rc) {
    return rc.code != NVN_GPU_E_ARG && rc.code != NVN_GPU_E_LAYOUT && rc.code != NVN_GPU_E_UNSUPPORTED;
}

static struct entry *build_graphics(const uint8_t *bytes, size_t len,
                                    const struct s2a_source_entry_view views[RP_PROG_STAGES],
                                    uint32_t stages, const uint8_t identity[32], enum lp_build_route route,
                                    struct lp_build_options *opt) {
    const int lib = route != LP_BUILD_LOCAL;
    struct entry *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    memcpy(e->prog.identity, identity, 32);
    struct fd_program fp; char why[192] = "";
    memset(&fp, 0, sizeof fp);
    const int nst = s2a_direct_graphics_stage_span(stages);
    if (lib) lp_diag_add(route == LP_BUILD_FG ? LP_FG_PARSE : LP_WARM_PARSE);
    int parsed = nvn_vk_program_parse_graphics_stages(bytes, len, &fp, !(stages & 2u), why, sizeof why);
    if (parsed) {
        if (parsed == NVK_PROGRAM_ARRAY_UNSUPPORTED) array_unsupported(why); else red1("program_parse_failed", why);
        if (opt && opt->mesh_pull && parsed != NVK_PROGRAM_ARRAY_UNSUPPORTED) e->transient_fail = 1;
        nvn_vk_program_free(&fp); e->failed = 1; return e;
    }
    warp_narrow_note(bytes, len, identity, "图形");
    for (int st = 0; st < FD_MAX_STAGES; st++) {
        if (fp.stage[st].present != (int)(stages >> st & 1u)) {
            red1("result_stage_mismatch", "compiler result stages do not match request");
            nvn_vk_program_free(&fp); e->failed = 1; return e;
        }
    }
    uint64_t miss = 0;
    int link_ok = 1, link_padded = 0;
    if (lib && nst >= 2) {
        const struct fd_stage *pre = nst >= 3 && fp.stage[2].present ? &fp.stage[2] : &fp.stage[0];
        const struct fd_stage *fs = &fp.stage[1];
        link_ok = nvn_vk_spirv_link_ok(pre->spirv, pre->spirv_bytes, fs->spirv, fs->spirv_bytes, &miss);
        if (opt && link_ok == NVK_LINK_NOMEM) opt->canon_oom = 1;
        if (!link_ok && stages == 3u) {
            int pad_oom;
            const uint32_t limit = nvn_vk_max_vertex_output_components ? nvn_vk_max_vertex_output_components() : 0;
            uint32_t *patched;
            size_t patched_bytes;
            // LibPack has already applied the depth remap for this variant. The parsed
            // stage owns its decoded bytes. The pack mmap and synthesis memo stay immutable.
            if (s2a_spirv_vs_link_pad((const uint32_t *)pre->spirv, pre->spirv_bytes,
                                    (const uint32_t *)fs->spirv, fs->spirv_bytes, miss, limit ? limit : 64u,
                                    &patched, &patched_bytes, &pad_oom)) {
                const int checked = nvn_vk_spirv_link_ok((const uint8_t *)patched, patched_bytes,
                                                         fs->spirv, fs->spirv_bytes, NULL);
                if (opt && checked == NVK_LINK_NOMEM) opt->canon_oom = 1;
                if (checked) {
                    free(fp.stage[0].spirv);
                    fp.stage[0].spirv = (uint8_t *)patched;
                    fp.stage[0].spirv_bytes = patched_bytes;
                    link_ok = link_padded = 1;
                } else {
                    free(patched);
                }
            }
            if (opt && pad_oom) opt->canon_oom = 1;
        }
    }
    int canon_oom = 0;
    if (opt && opt->canon && !canon_make_desc(&fp, opt->canon, NULL, &canon_oom)) {
        opt->canon_oom |= canon_oom;
        opt->canon_unproven = 1;
        nvn_vk_program_free(&fp);
        e->failed = 1;
        return e;
    }
    if (stages & 0x18u) {
        e->prog.tess = calloc(RP_PROG_STAGES - RP_PROG_INLINE_STAGES, sizeof *e->prog.tess);
        if (!e->prog.tess) {
            red1("tess_layout_allocation_failed", "");
            nvn_vk_program_free(&fp); e->failed = 1; return e;
        }
    }
    e->prog.support_bytes = fp.support_bytes; e->prog.attr_mask = fp.stage[0].attr_mask;
    // 两个读集在同一个结果内，开关只改变消费侧，不改变请求 / 缓存键。旧结果没有静态字段时关档保守未知。
    int c0_bound = opt ? opt->c0_bound : nvn_plat_flag("nvk_c0_bound", 1) != 0;
    for (int st = 0; st < nst && st < RP_PROG_STAGES; st++)
        if (nvn_vk_binst_unread(&fp.stage[st], c0_bound)) e->prog.binst_unread |= (uint8_t)(1u << st);
    { static _Atomic int c0_said;
      if (nvn_plat_flag("nvk_c0_bound_diag", 0) && atomic_fetch_add(&c0_said, 1) < 40) {
          char m[160]; snprintf(m, sizeof m, "c0 定界=%d 静态读集存在=%d/%d 动态不读=%d/%d 静态不读=%d/%d 采用掩码=%u",
              c0_bound, fp.stage[0].binst_static_present, fp.stage[1].binst_static_present,
              fp.stage[0].binst_unread, fp.stage[1].binst_unread,
              fp.stage[0].binst_unread_static, fp.stage[1].binst_unread_static, e->prog.binst_unread);
          nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", m);
      } }
    e->prog.z_raw = depth_clip_cap() == 1;   // 同 fill_facts：有管线裁剪深度时所有图形程序都不改写 z（预编库的程序另在取用处置 1）
    e->prog.color_out_mask = nst >= 2 && fp.stage[1].present ? fp.stage[1].fragment_output_map : 0xffffffffu;
    // 顶点 / 几何阶段写层号：回放核心按分层通道开（八方旅人的 32x32x32 调色 LUT 每个实例写一层，单层通道只剩第 0 层 → 整幅画面黑）
    for (int st = 0; st < nst && st < FD_MAX_STAGES; st += 2)
        if (fp.stage[st].present && s2a_spirv_writes_layer((const uint32_t *)fp.stage[st].spirv, fp.stage[st].spirv_bytes)) e->prog.layer_out = 1;
    // 不能证明补齐的接口仍拒收：调用方按原合同 mark_bad 后走 linked 现编。
    if (lib && nst >= 2) {
        e->outputs_unknown = s2a_libpack_spv_frag_interface(fp.stage[1].spirv, fp.stage[1].spirv_bytes, &e->outputs) != 0;
        if (!link_ok) {
#ifdef S2A_ANDROID_DEBUG_ENV
            if (!(opt && opt->canon)) record_link_refusal(views, nst, miss);
#endif
            uint64_t k = atomic_fetch_add(&g_lp_link_refused, 1);
            if (k < 4) { char m[200]; snprintf(m, sizeof m, "出包预编程序两段接口对不上：片元读的位置 %#llx 上一段没写（身份 %02x%02x%02x%02x…），这份退回现编",
                (unsigned long long)miss, identity[0], identity[1], identity[2], identity[3]); nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", m); }
            nvn_vk_program_free(&fp); e->failed = 1; return e;
        }
    }
    { static _Atomic int said; if (nst >= 2 && nvn_plat_flag("nvk_drawlog", 0) && atomic_fetch_add(&said, 1) < 40) { char m[96]; snprintf(m, sizeof m, "片元输出映射 %#x（片元代码 %zu 字节）", (unsigned)e->prog.color_out_mask, fp.stage[1].spirv_bytes); nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", m); } }
    // 拆组要求所有阶段的描述符都在 fp.bindings 中。拉取 VS 的宿主 dm_xo (0,0) 由 mesh_xo_add 另补并检查冲突，
    // 因此保留原 set 0 布局，动态 UBO 偏移仍由后端按上限决定。
    if (lib && !(opt && opt->mesh_pull)) {
        const uint32_t dynset_limit = nvk_lp_dynset_limit();
        if (dynset_limit > 0) {
            enum nvk_lp_dynset_reason dynset_reason = NVK_LP_DYNSET_OK;
            const int dynset_rc = nvk_lp_dynset_split(&fp, dynset_limit, NULL, &dynset_reason);
            if (dynset_rc < 0) {
                if (dynset_reason == NVK_LP_DYNSET_ERR_OOM) {
                    red1("lp_dynset_oom", "动态 UBO 拆分临时表分配失败");
                    e->transient_fail = 1;
                } else {
                    char why_ds[64];
                    snprintf(why_ds, sizeof why_ds, "reason=%d", (int)dynset_reason);
                    red1("lp_dynset_corrupt", why_ds);
                }
                nvn_vk_program_free(&fp);
                e->failed = 1;
                return e;
            }
        }
    }
    int fs_done = 0, fs_exact = 0, fs_n = 0; s2a_fetch_scale fs_tab[32];   // 内部分辨率：片元程序的取纹素倍率表（见下）
    for (int st = 0; st < nst && !e->failed; st++) {
        if (!fp.stage[st].present) continue;
        if (opt && opt->fixed) {
            // 这些能力允许绕过固定的描述符槽。原取库路径照旧，准备复用只认固定绑定表。
            enum { PHYSICAL_STORAGE_BUFFER_ADDRESSES = 5347, BINDLESS_TEXTURE_NV = 5390 };
            const struct fd_stage *stage = &fp.stage[st];
            if (s2a_spirv_declares_cap(stage->spirv, stage->spirv_bytes, PHYSICAL_STORAGE_BUFFER_ADDRESSES) ||
                s2a_spirv_declares_cap(stage->spirv, stage->spirv_bytes, BINDLESS_TEXTURE_NV))
                opt->fixed = 0;
        }
        struct rp_tess_layout *tess = st < RP_PROG_INLINE_STAGES ? NULL : &e->prog.tess[st - RP_PROG_INLINE_STAGES];
        nvn_gpu_layout_ent *ent = tess ? tess->ent : e->prog.ent[st];
        uint8_t *dtt = tess ? tess->dtt : e->prog.dtt[st];
        uint8_t *dcls = tess ? tess->dcls : e->prog.dcls[st];
        uint8_t *difmt = tess ? tess->difmt : e->prog.difmt[st];
        for (int i = 0; i < fp.binding_count && !e->failed; i++) {
            const struct fd_binding *b = &fp.bindings[i];
            if (!(b->is_support || b->stage_idx == st)) continue;
            if (e->prog.nent[st] == RP_PROG_ENT_MAX) { red1("too_many_bindings", ""); e->failed = 1; break; }
            nvn_gpu_layout_ent *le = &ent[e->prog.nent[st]];
            if (binding_over_16bit(b, views[st].key ? views[st].key : identity, b->stage)) { e->failed = 1; break; }
            if (!layout_ent(b, le)) {
                char nm[40], wy[96]; const uint8_t *k = views[st].key ? views[st].key : identity;
                snprintf(nm, sizeof nm, "binding_kind_%d_slot_%d", b->kind, b->slot);
                with_program_key(wy, sizeof wy, b->stage[0] ? b->stage : "?", k);
                red1(nm, wy); e->failed = 1; break;
            }
            if ((le->src_kind == NVN_RB_TEXU || le->src_kind == NVN_RB_TBUFU) && !usrc_put(&e->prog, b, le)) { red1("too_many_uniform_handles", b->stage); e->failed = 1; break; }
            if (le->cls == NVN_GPU_RES_TBUF && le->src_kind != NVN_RB_TBUF && le->src_kind != NVN_RB_TBUFU && !(le->src_kind == NVN_RB_TEXP && le->count > 1)) { red1("texture_buffer_replay_unsupported", b->stage); e->failed = 1; break; }
            le->stages = b->is_support ? stages : 1u << st;
            if (opt && opt->fixed && !lp_fixed_binding(le, &fp.stage[st], opt->v2)) opt->fixed = 0;
            if (le->src_kind == NVN_RB_FBC) e->prog.adv_blend = 1;   // 片元自算高级混合：管线对目标 0 不再混合（rp_draw.c）
            if (b->kind == 2) sampled_decl(&fp.stage[st], (uint32_t)b->set, (uint32_t)b->binding,
                &dtt[e->prog.nent[st]], &dcls[e->prog.nent[st]], NULL);
            // 内部分辨率（rp_rscale.h）：片元阶段的单项贴图——rs_norm 1 = 证明只按归一化坐标采样；2 = 取纹素 / 查尺寸都经过 Ryujinx 的倍率辅助函数，
            //   倍率槽 rs_si = render_scale 下标（整份片元程序的倍率表精确时才给）。回放核心 rp_draw.c 读这两项决定缩放图要不要退回原尺寸；
            //   开关关着不扫（两项留 0，回放核心也不看）
            if (b->kind == 2 && st == 1 && le->count == 1 && rp_rs_on()) {
                const uint32_t ni = e->prog.nent[st];
                if (!fs_done) {   // 倍率表按整份片元程序算一次
                    fs_done = 1;
                    int sset = -1, sbind = -1;
                    for (int k = 0; k < fp.binding_count; k++) if (fp.bindings[k].is_support) { sset = fp.bindings[k].set; sbind = fp.bindings[k].binding; break; }
                    fs_exact = sbind >= 0 && s2a_spirv_fetch_scales((const uint32_t *)fp.stage[st].spirv, fp.stage[st].spirv_bytes, sset, sbind, fs_tab, 32, &fs_n);
                    static _Atomic int said;
                    if (atomic_fetch_add(&said, 1) < 32) { char m[160]; snprintf(m, sizeof m, "内部分辨率 片元程序倍率表：%s（%d 项）", fs_exact ? "精确" : "不精确", fs_n); nvn_plat_log(NVN_PLAT_LOG_INFO, "rscale", m); }
                }
                static _Atomic int rs_lit = -1; if (rs_lit < 0) rs_lit = nvn_plat_flag("nvk_rs_lit", 0) != 0;   // 字面量不当结果号（spirv_sampler_use.h s2a_spirv_lit_word；缺省关）
                if (s2a_spirv_sample_only_ex((const uint32_t *)fp.stage[st].spirv, fp.stage[st].spirv_bytes, (unsigned)b->set, (unsigned)b->binding, rs_lit)) e->prog.rs_norm[ni] = 1;
                else if (fs_exact) for (int k = 0; k < fs_n; k++) if (fs_tab[k].set == b->set && fs_tab[k].binding == b->binding) { e->prog.rs_norm[ni] = 2; e->prog.rs_si[ni] = (uint8_t)fs_tab[k].index; break; }
            }
            // 图形阶段的存储图像（含 imageBuffer）：回放按着色器声明的目标 / 数值类 / 格式选视图（image_resolve / image_tbuf_resolve，同计算阶段 build_compute）；
            //   声明没解析出来（目标记录为 0）时回放照旧用贴图自己的格式
            if (le->src_kind == NVN_RB_IMG) sampled_decl(&fp.stage[st], (uint32_t)b->set, (uint32_t)b->binding,
                &dtt[e->prog.nent[st]], &dcls[e->prog.nent[st]], &difmt[e->prog.nent[st]]);
            if (le->cls == NVN_GPU_RES_TBUF && dtt[e->prog.nent[st]] != NVN_TEXTURE_TARGET_BUFFER + 1) {
                red1("tbuf_shader_type_unproven", b->stage); e->failed = 1; break;
            }
            if (le->cls == NVN_GPU_RES_IMAGE_TBUF && dtt[e->prog.nent[st]] != NVN_TEXTURE_TARGET_BUFFER + 1) {
                red1("image_tbuf_shader_type_unproven", b->stage); e->failed = 1; break;
            }
            e->prog.nent[st]++;
        }
        if (e->failed) break;
        if (!st && opt && opt->mesh_pull && !mesh_xo_add(&e->prog, NVN_GPU_SH_VS)) {
            red1("mesh_xo_binding", "vs"); e->failed = 1; break;
        }
        if (opt ? opt->fu_reflection : atomic_load_explicit(&g_fu_reflection, memory_order_relaxed)) {
            // Both LibPack and live builds reach here with the loaded module and its checked layout.
            static const unsigned model[RP_PROG_STAGES] = {0, 4, 3, 1, 2};
            int need = s2a_spirv_storage_need(fp.stage[st].spirv, fp.stage[st].spirv_bytes, model[st]);
            // SSBO access is a required compiler reflection fact. Image layouts are
            // conservatively RW even for NonWritable images, so use the module proof for them.
            for (uint32_t i = 0; i < e->prog.nent[st]; ++i)
                if (ent[i].cls == NVN_GPU_RES_SSBO && (ent[i].access & NVN_GPU_ACC_W)) need = 1;
            if (need == 0) e->prog.fu_readonly_stages |= 1u << st;
            if (need > 0) e->prog.fu_storage_stages |= 1u << st;
        }
        nvn_gpu_layout L = {0}; L.ent = ent; L.nent = e->prog.nent[st]; L.support_bytes = fp.support_bytes; L.id_src = "s2a-direct-program-v1";
        nvn_gpu_shader_src src = {0}; src.stage = (nvn_gpu_stage)st; src.kind = NVN_GPU_BLOB_SPIRV;
        src.blob = fp.stage[st].spirv; src.bytes = fp.stage[st].spirv_bytes; src.entry = "main"; src.layout = &L;
        src.precompiled = (uint8_t)lib;
        if (views[st].key) memcpy(src.key, views[st].key, 8);
        if (views[st].key) spv_override(views[st].key, st, &src);
        nvn_gpu_err err = {0};
        if (lib) lp_diag_add(route == LP_BUILD_FG ? LP_FG_LOAD : LP_WARM_LOAD);
        nvn_gpu_rc lr = nvn_gpu_shader_load(&src, &e->prog.sh[st], &err);
        if (!nvn_gpu_ok(lr)) {
            red_load(lr, &src, "shader_load_failed", err.why);
            if (opt && opt->mesh_pull) e->transient_fail = mesh_load_retry(lr);
            e->failed = 1;
        }
        else if (st == NVN_GPU_SH_FS && nst == 2 && !(opt && (opt->canon || opt->gpl_warm))) load_cold_fragment(&e->prog, &src);
        prog_c1_take(&e->prog, st, views[st].c1, views[st].c1_bytes);
    }
    // 顶点存储拆分：出包预编库件不接（库件的特化常量只按图形阶段给，计算版没有同一份证明），按失败退回现编；现编的建计算版
    if (!e->failed && fp.vc.present) {
        if (lib) { red1("vertex_compute_from_library", "vs"); e->failed = 1; }
        else if (!(e->prog.vac = build_vac(&fp.vc, fp.support_bytes, &views[0], identity))) e->failed = 1;
    }
    // 即使装载成功，稍后的贴图数值核对也可能因索引分配失败缺声明。只让这一种缺失重试。
    if (opt && opt->mesh_pull)
        for (int st = 0; st < nst; ++st)
            if (fp.stage[st].images_oom) e->transient_fail = 1;
    nvn_vk_program_free(&fp);
    if (e->failed) for (int st = 0; st < RP_PROG_STAGES; st++) if (e->prog.sh[st]) { nvn_gpu_shader_release(e->prog.sh[st]); e->prog.sh[st] = NULL; }
    if (e->failed) { vac_free(e->prog.vac); e->prog.vac = NULL; }
    if (!e->failed && rp_prog_read_mask_update) rp_prog_read_mask_update(&e->prog);   // 布局定了：计算读扫描的位图在这里算一次
    if (!e->failed && link_padded) {
        e->link_padded = 1;
        atomic_fetch_add_explicit(&g_lp_link_padded, 1, memory_order_relaxed);
    }
    return e;
}

static struct entry *build(const uint8_t *bytes, size_t len,
                           const struct s2a_source_entry_view views[RP_PROG_STAGES],
                           uint32_t stages, const uint8_t identity[32], enum lp_build_route route) {
    return build_graphics(bytes, len, views, stages, identity, route, NULL);
}

// ---- 解析的不可变输入快照（三段式的第一段）----
// 提交线程只做「读 rp_S 填事实 / 算内容身份 / pin 住源引用」，之后工作函数只吃快照：
// 预热带（[后台]）与提交线程跑的是同一份 work_run，后台因此永远不读 rp_S、不编码命令、不提交。
// 出包预编库按一组固定的特化状态翻译（translator/dmsh_xlate：深度不改写 = near 为 0、片元坐标不做 Y 取反、透明测试 Always、
//   不开 alpha 转覆盖、无双源混合；Metal 那边按入口补深度改写，这里没有）。状态不同时取到的 SPIR-V 与现场编的语义不一致：
//   11-14 王国之泪深度为 near=-w，用了预编库的图形程序画面整片暗 / 缺。只在状态相符时用（状态都进了程序身份，身份即状态）。
//   深度例外：管线能设裁剪深度时，near=-w 取原始库件并置 clip_neg1。否则只给恰好中深度闸的末级 VS 改写 z，程序不标 z_raw。
static int depth_clip_cap(void) {   // 1 = 有；能力还没取到时按没有（0），取到后定死
    static _Atomic int v = -1; int c = atomic_load(&v);
    if (c < 0) { nvn_gpu_caps cp; nvn_gpu_caps_get(&cp); c = (cp.caps & NVN_GPU_CAP_DEPTH_CLIP_CTL) != 0; if (!cp.caps) return 0; atomic_store(&v, c); }
    return c;
}
// 状态闸：每条闸一位。非对齐若是唯一条件，可以尝试带 SSBO 窗口合同的库件。
enum { LPG_DEPTH = 1, LPG_ALPHA = 2, LPG_A2C = 4, LPG_DUAL = 8, LPG_UNALIGNED = 16, LPG_ADV = 32, LPG_N = 6 };
static unsigned libpack_gate_mask(const struct s2a_compile_graphics_src *g) {
    unsigned m = 0;
    if (g->depth_mode && !depth_clip_cap()) m |= LPG_DEPTH;
    if (g->alpha_test_compare && strcmp(g->alpha_test_compare, "Always")) m |= LPG_ALPHA;
    if (g->alpha_to_coverage_enable) m |= LPG_A2C;
    if (g->dual_source_blend) m |= LPG_DUAL;
    if (g->has_unaligned_ssbo && g->unaligned_ssbo) m |= LPG_UNALIGNED;   // 预编库按 Metal 翻译、存储缓冲一律当对齐：Vulkan 绑定要往下对齐到 minStorageBufferOffsetAlignment，偏差只有现编（读 c0 的偏移）会补
    // 高级混合：片元要读目标快照自算，库件没有这个变体（第一版只现编；变体键已带模式，离线库以后可按键出）
    if (g->advanced_blend) m |= LPG_ADV;
    return m;
}
enum libpack_state { LIBPACK_OTHER_STATE, LIBPACK_ALIGNED, LIBPACK_SSBO_WINDOW, LIBPACK_ZREMAP, LIBPACK_ZREMAP_SSBO_WINDOW };
// 两段取用时改写各自独立、能叠：VS 深度重映射改顶点段 Position.z（libpack_vk.c s2a_spirv_vs_depth），存储窗口改具名掩码常量（lp_fix_ssbo_window_mask）
static int lp_state_zremap(enum libpack_state st) { return st == LIBPACK_ZREMAP || st == LIBPACK_ZREMAP_SSBO_WINDOW; }
static int lp_state_window(enum libpack_state st) { return st == LIBPACK_SSBO_WINDOW || st == LIBPACK_ZREMAP_SSBO_WINDOW; }

static enum libpack_state libpack_state_for_gate(unsigned gate, uint32_t stages, int tf_on) {
    if (tf_on) return LIBPACK_OTHER_STATE;
    if (!gate) return LIBPACK_ALIGNED;
    if (gate == LPG_DEPTH && (stages == 0x1u || stages == 0x3u)) return LIBPACK_ZREMAP;
    if (gate == (LPG_DEPTH | LPG_UNALIGNED) && (stages == 0x1u || stages == 0x3u)) return LIBPACK_ZREMAP_SSBO_WINDOW;
    return gate == LPG_UNALIGNED ? LIBPACK_SSBO_WINDOW : LIBPACK_OTHER_STATE;
}

static void libpack_note_state(struct nvk_prog_rec *rec, enum libpack_state state, const struct rp_prog *prog) {
    rec->lp_ssbo_window = lp_state_window(state) && prog->lib_sourced;
    rec->lp_zremap = lp_state_zremap(state) && prog->lib_sourced && !prog->z_raw;
    rec->lp_ok = state == LIBPACK_ALIGNED || rec->lp_ssbo_window || rec->lp_zremap ? 2 : 0;
}
// 状态闸读数（只读，不改任何取程序决定）。取库在 state_ok 假时无声返回，「程序累计」里命中 / 没有 / 坏 / 不可用四个数都看不到这部分程序：
// 只知道现场编译很多、不知道是库里没有还是根本没问库。下标 = 被挡下的闸位集合（0 = 放行）；
// snap = 每份进入取程序的新快照一次（不论最后从哪来），live = 其中真走了现场编译的（与「现场编」同口径，同一处累加）。
static _Atomic uint64_t g_lp_gate_snap[1 << LPG_N], g_lp_gate_live[1 << LPG_N];
// 「放开闸会怎样」的只读探测（nvk_gate_probe=1 才做，缺省 0 一次都不探）：被闸挡下、马上要现编的程序，库里其实有没有这几段的记录。
// probe_n = 探了几份，probe_has = 其中库里各阶段的 _b.json 与 _b.spv 都在的份数（上限估计：真取还要过合成与绑定核对）。同样按被挡下的闸位集合分格。
static _Atomic uint64_t g_lp_probe_n[1 << LPG_N], g_lp_probe_has[1 << LPG_N];
// 可选的直连诊断在调试包显式启用时记录每次现场编译。
__attribute__((weak)) int s2a_direct_diag_enabled(void);
__attribute__((weak)) uint64_t s2a_direct_diag_compile_begin(const uint8_t *, unsigned, int, int);
__attribute__((weak)) void s2a_direct_diag_compile_end(uint64_t, int);
// 配对接口表诊断（开关 nvk_link_map_diag，缺省关）：新编出的配对 VS+FS 每对打一行，两侧各自实际发射的
// 「客体逻辑 location → 宿主 Location」（编译器在结果信封外层 linkMap 里带出，不进 content / 缓存身份），
// 带程序键（两段 8 字节阶段键）与输入身份前 8 字节；SPIR-V 没有变量名时用它直接核两侧对应关系。只打前 LINK_MAP_DIAG_MAX 对。
// 档位：1 全打；2 只打任一侧 ≥2 个 varying 或两侧对不上的；3 只打两侧对不上的（标题 / 菜单那些单 varying 程序不再占满名额）。
#define LINK_MAP_DIAG_MAX 40
static _Atomic int g_link_map_said;
static int link_map_diag_want(void) {
    return nvn_plat_flag("nvk_link_map_diag", 0) && atomic_load_explicit(&g_link_map_said, memory_order_relaxed) < LINK_MAP_DIAG_MAX;
}
// 一侧 [[逻辑, 宿主], …] → "0>0,3>1"；格式不对写 "?"（诊断只读，不影响建程序）。
static void link_map_side(struct s2a_jv map, const char *side, char *out, size_t cap) {
    struct s2a_jv arr; int n; size_t o = 0; out[0] = 0;
    if (s2a_jv_obj_find(map, side, &arr) || (n = s2a_jv_arr_count(arr)) < 0) { snprintf(out, cap, "?"); return; }
    if (!n) { snprintf(out, cap, "-"); return; }
    struct s2a_jv_it arr_it; s2a_jv_arr_begin(arr, &arr_it);   // 顺序取（见 jv.h s2a_jv_arr_next）
    for (int i = 0; i < n && o < cap; i++) {
        struct s2a_jv pair, a, b; uint32_t lg, ph;
        if (s2a_jv_arr_next(&arr_it, &pair) != 1 || s2a_jv_arr_count(pair) != 2 || s2a_jv_arr_item(pair, 0, &a) || s2a_jv_arr_item(pair, 1, &b) ||
            s2a_jv_u32(a, &lg) || s2a_jv_u32(b, &ph)) { snprintf(out, cap, "?"); return; }
        int w = snprintf(out + o, cap - o, "%s%u>%u", i ? "," : "", lg, ph);
        if (w < 0) return;
        o += (size_t)w;
    }
}
// 「0>0,3>1」逐项拆开：FS 的每一项（逻辑>宿主）都必须在 VS 里原样出现，否则算对不上；「?」一律算对不上（看不懂就打出来）。
static int link_map_count(const char *t) { if (!t[0] || !strcmp(t, "-")) return 0; int n = 1; for (; *t; t++) n += *t == ','; return n; }
static int link_map_mismatch(const char *vs, const char *fs) {
    if (!strcmp(vs, "?") || !strcmp(fs, "?")) return 1;
    if (!strcmp(fs, "-")) return 0;
    const char *p = fs;
    while (*p) {
        const char *q = strchr(p, ','); size_t n = q ? (size_t)(q - p) : strlen(p);
        int found = 0;
        for (const char *v = vs; *v && !found; ) {
            const char *w = strchr(v, ','); size_t m = w ? (size_t)(w - v) : strlen(v);
            if (m == n && !strncmp(v, p, n)) found = 1;
            v = w ? w + 1 : v + m;
        }
        if (!found) return 1;
        p = q ? q + 1 : p + n;
    }
    return 0;
}
static int link_map_interesting(const char *vs, const char *fs, int level) {
    if (link_map_mismatch(vs, fs)) return 1;
    return level == 2 && (link_map_count(vs) >= 2 || link_map_count(fs) >= 2);
}
static void link_map_note(const uint8_t *bytes, size_t len, const char *keys_hex, const uint8_t identity[32]) {
    struct s2a_jv top = {(const char *)bytes, len}, map;
    char vs[256], fs[256], m[sizeof vs + sizeof fs + 192];   // 固定文字 + 键 + 身份不到 192 字节，两侧表各自最长 255
    if (s2a_jv_obj_find(top, "linkMap", &map)) { snprintf(vs, sizeof vs, "?"); snprintf(fs, sizeof fs, "?"); }
    else { link_map_side(map, "vs", vs, sizeof vs); link_map_side(map, "fs", fs, sizeof fs); }
    {   // 档位（nvk_link_map_diag）：1 全打；2 只打「任一侧 ≥2 个 varying 或两侧对不上」；3 只打「两侧对不上」。不合档的不占名额
        const int level = nvn_plat_flag("nvk_link_map_diag", 0);
        if (level >= 2 && !link_map_interesting(vs, fs, level)) return;
    }
    if (atomic_fetch_add_explicit(&g_link_map_said, 1, memory_order_relaxed) >= LINK_MAP_DIAG_MAX) return;
    snprintf(m, sizeof m, "配对接口表 程序键=vs:%.16s fs:%.16s 身份=%02x%02x%02x%02x%02x%02x%02x%02x VS输出(逻辑>宿主)=%s FS输入(逻辑>宿主)=%s",
             keys_hex, keys_hex + 16, identity[0], identity[1], identity[2], identity[3], identity[4], identity[5], identity[6], identity[7], vs, fs);
    nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", m);
}
static uint64_t diag_begin(const uint8_t *id, unsigned stages, int submit) {
    return s2a_direct_diag_enabled && s2a_direct_diag_compile_begin && s2a_direct_diag_compile_end && s2a_direct_diag_enabled()
        ? s2a_direct_diag_compile_begin(id, stages, submit, 0) : 0;
}
static void diag_end(uint64_t token, int success) {
    if (token && s2a_direct_diag_compile_end) s2a_direct_diag_compile_end(token, success);
}
struct work_snap {
#ifdef S2A_ANDROID_DEBUG_ENV
    uint8_t *preimage;
    size_t preimage_len;
#endif
    uint64_t epoch;
    uint32_t stages;
    int nst;
    uint32_t tex_pool_n, samp_pool_n;
    int tf_on;
    struct facts f;                          // 编译事实（gfx + textures 的字符串存储都在这里）
    uint8_t identity[32];
    uint8_t keys[RP_PROG_STAGES][8];
    struct s2a_direct_compile_context pc;    // profile_json / closure / profile_hash 指向本结构内的私有副本
    struct s2a_source_entry_view views[RP_PROG_STAGES];   // acquire 的 pin；build() 从这里逐字节拷 c1
    int acquired;
    unsigned lp_gate;                        // 快照保存的状态闸位，兼作归因读数
    char *profile_json, *closure, *profile_hash;
};
static void snap_free(struct work_snap *s) {
    if (!s) return;
    if (s->acquired) for (int st = 0; st < s->nst; st++) if (s->stages & (1u << st)) s2a_source_release(s->views[st].ref);
#ifdef S2A_ANDROID_DEBUG_ENV
    free(s->preimage);
#endif
    free(s->profile_json); free(s->closure); free(s->profile_hash);
    free(s);
}
// [提交线程] 捕获。NULL = 源快照缺失 / 内存不足（调用方准确失败，不猜、不退化成短 key）。
static struct work_snap *snap_capture(const struct facts *f, const struct s2a_input_identity *id, const uint8_t sha[32],
                                      const struct s2a_direct_compile_context *pc, uint32_t stages, int nst) {
    struct work_snap *s = (struct work_snap *)calloc(1, sizeof *s);
    if (!s) return NULL;
    // The submit-thread scratch keeps its previous tail. Transfer only live facts
    // and their backing strings into this zero-initialized, independently owned snapshot.
    memcpy(&s->f, f, offsetof(struct facts, tex));
    size_t n = (size_t)f->ntex;
    memcpy(s->f.tex, f->tex, n * sizeof f->tex[0]);
    memcpy(s->f.tfmt, f->tfmt, n * sizeof f->tfmt[0]);
    memcpy(s->f.tsmp, f->tsmp, n * sizeof f->tsmp[0]);
    for (int i = 0; i < s->f.ntex; i++) {   // 指针修正：事实里的字符串原本指向提交线程的 static 存储
        s->f.tex[i].sampler_type = s->f.tsmp[i];
        s->f.tex[i].format = s->f.tfmt[i];
    }
    s->stages = stages; s->nst = nst;
    s->lp_gate = libpack_gate_mask(&s->f.gfx);
    atomic_fetch_add_explicit(&g_lp_gate_snap[s->lp_gate], 1, memory_order_relaxed);
    memcpy(s->identity, sha, 32);
    for (int st = 0; st < nst; st++)
        if (stages & (1u << st)) memcpy(s->keys[st], id->keys[identity_stage_index(stages, st)], 8);
    s->tex_pool_n = id->texture_array_length;
    s->samp_pool_n = id->sampler_array_length;
    s->tf_on = id->transform_feedback_enabled;
    s->pc = *pc;
    s->profile_json = (char *)malloc(pc->profile_bytes + 1);
    s->closure = dup_str(pc->translator_closure);
    s->profile_hash = dup_str(pc->profile_hash);
    if (!s->profile_json || !s->closure || (pc->profile_hash && !s->profile_hash)) { snap_free(s); return NULL; }
    memcpy(s->profile_json, pc->profile_json, pc->profile_bytes);
    s->profile_json[pc->profile_bytes] = 0;
    s->pc.profile_json = s->profile_json;
    s->pc.translator_closure = s->closure;
    s->pc.profile_hash = s->profile_hash;
    s->acquired = 1;   // 先置位：中途失败时 snap_free 会释放已经 pin 住的阶段
    for (int st = 0; st < nst; st++) {
        if (!(stages & (1u << st))) continue;
        if (!s2a_source_acquire(s->keys[st], &s->views[st]) || !s->views[st].complete) {
            snap_free(s);
            return NULL;
        }
    }
    return s;
}
// ---- 出包预编库（LibPack，shaders/direct/b-<DMSH_CHAIN>-vk，出包 direct 段编好随包装进来；同 iOS 按每阶段 8 字节键取）----
// 提交线程与预热带都会来取：容器句柄与「取到但 build 不过」表都在 g_lp_mu 下（取一次是 mmap 读一条，锁粒度够用）。
// 取到的 v1 程序走同一个 build；build 不过（绑定映射 / 解析不认）记进不可用表、退回现编——不把失败记成这份输入的终态。
// 跨局缓存排在它前面：那是本机按现场事实编的，比出包推导的准。开关 debug.s2a.no_libpack=1 关掉（对照用）
static pthread_mutex_t g_lp_mu = PTHREAD_MUTEX_INITIALIZER;
static nvn_hmap g_lp_bad; static int g_lp_bad_init;   // 值 = 记坏原因（LPBAD_*，非 0；表里的指针位只当整数用）
// 库键去重读数（「程序累计」行的「库键不同」，g_lp_mu 下读写）：命中库的身份里，不同的整组阶段键（keys[6][8] + 阶段位）有几个、
//   不同的单阶段键有几个。身份 = 状态档案 + 阶段键 + 源，同一套着色器换状态就是新身份、整份库 JSON 再核一遍；两数远小于命中次数
//   = 库件解析可以按键备忘（11-26 一款大型开放世界游戏室外回放线程 s2a_jv_scan 占 7.5–9.1%）。只计数，不改取程序的任何决定。
static nvn_hmap g_lp_keysets, g_lp_stagekeys; static int g_lp_keys_init;
static void lp_note_keys(const uint8_t keys[6][8], int nst, uint32_t stages) {   // 调用方持 g_lp_mu
    if (!g_lp_keys_init) { nvn_hm_init(&g_lp_keysets, 52); nvn_hm_init(&g_lp_stagekeys, 9); g_lp_keys_init = 1; }
    uint8_t ks[52]; memcpy(ks, keys, 48); memcpy(ks + 48, &stages, 4);
    if (!nvn_hm_get(&g_lp_keysets, ks)) nvn_hm_put(&g_lp_keysets, ks, (void *)1);
    for (int st = 0; st < nst; st++) {
        uint8_t k[9]; memcpy(k, keys[st], 8); k[8] = (uint8_t)st;
        if (!nvn_hm_get(&g_lp_stagekeys, k)) nvn_hm_put(&g_lp_stagekeys, k, (void *)1);
    }
}
enum { LPBAD_BUILD = 1 };   // 取到了库程序、build 不过（绑定映射 / 解析不认 / 绑定数超限 / 绑定核对回退）
static _Atomic uint64_t g_n_libpack, g_n_libpack_bad, g_lp_unaligned_refused;
// 计算程序「为什么没走出包预编库」的备忘（只作诊断，不影响取程序）：按计算阶段键记最近 64 个，回放层的 spill 派发行与调查用。
//   命中库的键撤掉旧备忘；备忘满了按轮转覆盖。查表的是回放线程、写表的是提交线程 / 预热线程，一把小锁。
enum { CSN_NONE, CSN_UNALIGNED, CSN_SHARED, CSN_MISS, CSN_REJECT, CSN_REFLECT, CSN_BUILD };
#define CS_NOTE_N 64
static pthread_mutex_t g_cs_note_mu = PTHREAD_MUTEX_INITIALIZER;
static struct { uint8_t key[8]; uint8_t why; } g_cs_note[CS_NOTE_N];
static unsigned g_cs_note_next;
static void cs_note_set(const uint8_t key[8], int why) {
    pthread_mutex_lock(&g_cs_note_mu);
    int at = -1;
    for (int i = 0; i < CS_NOTE_N; i++) if (g_cs_note[i].why && !memcmp(g_cs_note[i].key, key, 8)) { at = i; break; }
    if (!why) { if (at >= 0) g_cs_note[at].why = 0; }
    else {
        if (at < 0) at = (int)(g_cs_note_next++ % CS_NOTE_N);
        memcpy(g_cs_note[at].key, key, 8); g_cs_note[at].why = (uint8_t)why;
    }
    pthread_mutex_unlock(&g_cs_note_mu);
}
// 库返回的原因码 → 备忘类别：诊断只读码（enum s2a_libpack_why），不读 why 文本；库里没有这一键（MISS）不带码，由返回值定。
static int cs_note_of_lib(int lrc, int reason) {
    if (lrc == S2A_LIBPACK_HIT) return CSN_NONE;
    if (lrc == S2A_LIBPACK_MISS) return CSN_MISS;
    switch (reason) {
    case S2A_LIBPACK_WHY_UNALIGNED: return CSN_UNALIGNED;
    case S2A_LIBPACK_WHY_SHARED_LIMIT: return CSN_SHARED;
    case S2A_LIBPACK_WHY_REFLECT: return CSN_REFLECT;
    default: return CSN_REJECT;
    }
}
// 回放层（rp_draw.c，弱链接）用：这个计算阶段键最近一次没走库的原因；没有记录 / 已命中库返回 NULL
const char *nvk_shader_cs_lib_note(const uint8_t key[8]);
const char *nvk_shader_cs_lib_note(const uint8_t key[8]) {
    static const char *const text[] = {NULL, "库闸：存储缓冲非对齐（只有对齐变体）", "库闸：共享内存超设备上限（出库拒，只能现编改写 spill）", "库里没有这一键", "库件被拒收",
                                       "库件被拒收：SPIR-V 反射 / 能力核不过", "库件 build 失败（取到但建不出程序，已记坏、退回现编）"};
    int why = 0;
    pthread_mutex_lock(&g_cs_note_mu);
    for (int i = 0; i < CS_NOTE_N; i++) if (g_cs_note[i].why && !memcmp(g_cs_note[i].key, key, 8)) { why = g_cs_note[i].why; break; }
    pthread_mutex_unlock(&g_cs_note_mu);
    return text[why];
}
// 库状态（「程序累计」行的「库」列）：没查过 / 已打开 / 不在 / 坏。目录不在原先静默返回，读数只剩「命中 0 / 没有 0」，
// 分不出「资源包没带这一层」和「库里没有这个键」（offline-shader-miss 调查：测试包全是前者）。
//   「旧版」：本版链号的库不在、包里是别的链号的库（App 更新换了链号，包要重新出；游戏页同一判据标「需更新」）。
enum { LP_ST_UNSEEN, LP_ST_OPEN, LP_ST_MISSING, LP_ST_BAD, LP_ST_STALE };
static _Atomic int g_lp_state;
static const char *const k_lp_state[] = {"没查过", "已打开", "不在", "坏", "旧版"};
static void lp_memo_clear_locked(void);
// 「包里带了几支着色器」一行，直接写进宿主日志：nvn_plat_log 的普通行只进系统日志，玩家诊断里收不到，
//   数残缺包时安卓一台都算不进来。开头与 iOS（nvn_mtl.m lp_pack_get）逐字相同，收取端一起数。
//   开库时写一次；之后随「程序累计」的 5 秒窗口，新程序比上次写时多了四分之一（至少 20 支）再写，一局几十行封顶。
//   应有条数：现在的安卓包里没有记，如实写不知道。
static struct { uint32_t records, shards, shaders; char dir[1200]; } g_lp_count;   // g_lp_mu 下写，开库后不变（换根重开时重写）
static size_t lp_count_text(char *b, size_t bn) {
    const int n = snprintf(b, bn, "[s2a] direct library container: %u records in %u shards (%s/lib.idx) 库%s，着色器 %u 支、应有不知道；累计 命中 %llu / 没有 %llu / 拒收 %llu / 跨局缓存 %llu / 现编 %llu / 失败 %llu\n",
        g_lp_count.records, g_lp_count.shards, g_lp_count.dir, k_lp_state[atomic_load(&g_lp_state)], g_lp_count.shaders,
        (unsigned long long)atomic_load(&g_n_libpack), (unsigned long long)s2a_libpack_misses(), (unsigned long long)(s2a_libpack_rejects() + atomic_load(&g_n_libpack_bad)),
        (unsigned long long)atomic_load(&g_n_cache), (unsigned long long)atomic_load(&g_n_compiled), (unsigned long long)atomic_load(&g_n_failed));
    return n < 0 ? 0 : (size_t)n < bn ? (size_t)n : bn - 1;
}
static void lp_count_log_locked(void) {
    char b[1600]; const size_t n = lp_count_text(b, sizeof b);
    (void)!write(STDERR_FILENO, b, n);   // 一行一次写出：托管层也往同一个文件写
}
static struct s2a_libpack *libpack_for_locked(const char *root) {
    static struct s2a_libpack *lp; static char lp_root[1024], said_root[1024]; static int lp_red;
    if (!lp || strcmp(lp_root, root)) {
        char dir[1200], stale[256];
        // 新库句柄可复用旧库的堆地址。释放旧代之前，先让同阶段键的合成结果失效。
        if (lp) lp_memo_clear_locked();
        s2a_libpack_close(lp);
        lp = NULL;
        int orc = s2a_libpack_open_root(&lp, root, dir, sizeof dir, stale, sizeof stale);   // 与 App 扫库同一判据（libpack_vk.h）
        if (orc == S2A_LIBPACK_ROOT_OPEN) { snprintf(lp_root, sizeof lp_root, "%s", root); atomic_store(&g_lp_state, LP_ST_OPEN);
            char b[1300]; snprintf(b, sizeof b, "出包预编库已打开：%s", dir); nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", b);
            s2a_libpack_counts(lp, &g_lp_count.records, &g_lp_count.shards, &g_lp_count.shaders);
            snprintf(g_lp_count.dir, sizeof g_lp_count.dir, "%s", dir); lp_count_log_locked(); }
        else {
            lp_root[0] = 0;
            atomic_store(&g_lp_state, orc == S2A_LIBPACK_ROOT_BAD ? LP_ST_BAD : orc == S2A_LIBPACK_ROOT_STALE ? LP_ST_STALE : LP_ST_MISSING);
            if (orc == S2A_LIBPACK_ROOT_BAD) { if (!lp_red++) red1("libpack_container_rejected", dir); }
            else if (strcmp(said_root, root)) {   // 不在 / 旧版：每个资源根只说一次（之后每次取程序都还会再试开，不重复打）
                snprintf(said_root, sizeof said_root, "%s", root);
                g_lp_count.records = g_lp_count.shards = g_lp_count.shaders = 0;
                snprintf(g_lp_count.dir, sizeof g_lp_count.dir, "%s", dir); lp_count_log_locked();   // 不在 / 旧版也写：0 条
                char b[2048];   // 旧版那句要放下 stale（≤255）+ dir（≤1199）+ 说明
                if (orc == S2A_LIBPACK_ROOT_STALE)
                    snprintf(b, sizeof b, "【黄】出包预编库是旧版：包里是 %s，本版要 %s（App 更新换了着色器链号，这个包要重新出；本局首遇的程序只能靠跨局缓存或现场编）", stale, dir);
                else
                    snprintf(b, sizeof b, "【黄】出包预编库不在：%s（资源包没带这一层：本局出包预编一份都取不到，首遇的程序只能靠跨局缓存或现场编）", dir);
                nvn_plat_log(NVN_PLAT_LOG_WARN, "shader", b);
            }
        }
    }
    return lp;
}
// 库件结果备忘（g_lp_mu 下读写）：整组阶段键、阶段位、SSBO 窗口与片元颜色输出事实，
//   再核对本局的 direct_abi、profile_hash、翻译器闭包。程序身份另外包含状态档案与源，
//   同一套着色器换状态就是新身份：11-26 一款大型开放世界游戏室外一局库命中 28580 次，不同整组键只有 475 个（「库键不同」读数），
//   每次都重读库件、整份核 JSON、把 SPIR-V 转 base64 再合成，是回放线程第一大项。改为按键备忘合成好的字节，命中拷一份
//   （调用方照旧 free）。本局常量逐字比对，不一致按没备忘走原路并替换；库句柄换了整表清空。总量封顶 LP_MEMO_CAP，
//   满了不再新记（照走原路，结果不变）。只记命中：没有 / 坏照旧每次如实取。几何程序（0x7）按输入图元挑变体，不进备忘。
enum { LP_MEMO_KLEN = 78, LP_MEMO_CAP = 64u << 20, LP_PREPARED_CAP = 16u << 20 };
struct lp_memo {
    uint8_t *json;
    size_t n;
    uint32_t tex_n, samp_n;   // 都为 0 表示合成字节不依赖池长
    uint32_t abi;
    char *profile_hash, *closure;
    uint64_t revision;
    struct lp_prepared *prepared;
};
struct lp_prepare {
    const struct work_snap *snap;
    struct lp_build_options options;
    uint8_t memo_key[LP_MEMO_KLEN], source_key[32];
    uint64_t revision;
    struct entry *entry;
};
static nvn_hmap g_lp_memo;
static int g_lp_memo_init;
static size_t g_lp_memo_bytes, g_lp_prepared_bytes;
static uint64_t g_lp_memo_revision;   // 标出这份实际合成结果；换库、换档或替换备忘后旧票据失效
static _Atomic uint64_t g_n_lp_memo_hit, g_n_lp_memo_full, g_n_lp_prepared_hit;

static void lp_memo_drop_prepared(struct lp_memo *m) {
    if (!m->prepared) return;
    g_lp_prepared_bytes -= m->prepared->bytes;
    lp_prepared_release(m->prepared);
    m->prepared = NULL;
}
static void lp_memo_free(void *v) {
    struct lp_memo *m = v;
    lp_memo_drop_prepared(m);
    free(m->json);
    free(m->profile_hash);
    free(m->closure);
    free(m);
}
static void lp_memo_clear_locked(void) {
    if (g_lp_memo_init) nvn_hm_clear(&g_lp_memo, lp_memo_free);
    g_lp_memo_bytes = 0;
}
static void lp_prepared_reset(void) {
    pthread_mutex_lock(&g_lp_mu);
    for (uint32_t i = 0; i < g_lp_memo.cap; i++)
        if (nvn_hm_val_at(&g_lp_memo, i)) lp_memo_drop_prepared(nvn_hm_val_at(&g_lp_memo, i));
    pthread_mutex_unlock(&g_lp_mu);
}

static int lp_streq(const char *a, const char *b) { return !strcmp(a ? a : "", b ? b : ""); }
static void lp_memo_key(uint8_t k[LP_MEMO_KLEN], const uint8_t keys[6][8], uint32_t stages,
                        uint32_t state, const struct s2a_libpack_gfx *gfx) {
    const struct s2a_libpack_color_outputs *color = gfx->color_outputs;
    memcpy(k, keys, 48);
    memcpy(k + 48, &stages, 4);
    memcpy(k + 52, &state, 4);
    memcpy(k + 56, &gfx->storage_alignment, 4);
    uint32_t writes = 0, types = 0;
    if (color) {
        writes = color->write_components;
        types = color->uint_locations | (uint32_t)color->sint_locations << 8 |
                (uint32_t)color->unknown_locations << 16;
    }
    memcpy(k + 60, &writes, 4);
    memcpy(k + 64, &types, 4);
    k[68] = (uint8_t)gfx->static_c0_reads;
    memcpy(k + 69, &gfx->attr_types, 8);
    k[77] = (uint8_t)gfx->attr_types_valid;
}

// 只有整池程序在 SPIR-V 中固化了长度。普通着色器换池仍可复用，避免重复建模块。
static int lp_memo_pool_matches(const struct lp_memo *m, const struct s2a_libpack_gfx *gfx) {
    return (!m->tex_n && !m->samp_n) ||
           (m->tex_n == gfx->texture_array_length && m->samp_n == gfx->sampler_array_length);
}
static struct lp_memo *lp_memo_get_locked(const uint8_t k[LP_MEMO_KLEN], const struct s2a_direct_compile_context *pc) {
    if (!g_lp_memo_init) { nvn_hm_init(&g_lp_memo, LP_MEMO_KLEN); g_lp_memo_init = 1; }
    struct lp_memo *m = nvn_hm_get(&g_lp_memo, k);
    if (m && (m->abi != (uint32_t)pc->direct_abi || !lp_streq(m->profile_hash, pc->profile_hash) || !lp_streq(m->closure, pc->translator_closure))) return NULL;
    return m;
}
static struct lp_memo *lp_memo_put_locked(const uint8_t k[LP_MEMO_KLEN], const struct s2a_direct_compile_context *pc, const uint8_t *json, size_t n) {
    struct lp_memo *old = nvn_hm_get(&g_lp_memo, k);
    if (g_lp_memo_bytes + n - (old ? old->n : 0) > LP_MEMO_CAP) { atomic_fetch_add_explicit(&g_n_lp_memo_full, 1, memory_order_relaxed); return NULL; }
    struct lp_memo *m = calloc(1, sizeof *m);
    if (!m) return NULL;
    m->json = malloc(n ? n : 1); m->n = n; m->abi = (uint32_t)pc->direct_abi;
    m->profile_hash = pc->profile_hash ? strdup(pc->profile_hash) : NULL; m->closure = pc->translator_closure ? strdup(pc->translator_closure) : NULL;
    if (!m->json || (pc->profile_hash && !m->profile_hash) || (pc->translator_closure && !m->closure)) { lp_memo_free(m); return NULL; }
    memcpy(m->json, json, n);
    old = nvn_hm_put(&g_lp_memo, k, m);
    if (old) { g_lp_memo_bytes -= old->n; lp_memo_free(old); }
    g_lp_memo_bytes += n;
    m->revision = ++g_lp_memo_revision;
    return m;
}
static int lp_prepare_scope(const struct lp_prepared *p, const struct work_snap *s) {
    return p && p->epoch == s->epoch && p->session == s->pc.session && p->generation == s->pc.generation;
}

static void lp_prepare_source_key(struct lp_prepare *q, const struct s2a_libpack_color_outputs *color) {
    const struct work_snap *s = q->snap;
    s2a_sha256 h;
    s2a_sha256_init(&h);
    for (int st = 0; st < s->nst; st++) {
        const struct s2a_source_entry_view *v = &s->views[st];
        const uint32_t sizes[] = {v->code_bytes, v->control_bytes, v->c1_bytes};
        s2a_sha256_update(&h, v->content_sha, sizeof v->content_sha);
        s2a_sha256_update(&h, sizes, sizeof sizes);
    }
    const uint32_t switches[] = {q->options.c0_bound, q->options.fu_reflection, s->lp_gate,
        s->pc.storage_buffer_offset_alignment};
    s2a_sha256_update(&h, switches, sizeof switches);
    if (color) {
        const uint32_t writes[] = {color->write_components, color->uint_locations,
            color->sint_locations, color->unknown_locations};
        s2a_sha256_update(&h, writes, sizeof writes);
    }
    {   // 库件准入要看顶点段输入数值类是否与本笔顶点格式一致：属性类型变了就不能复用这份准备产物
        struct nvk_warm_draw d = {0};
        for (unsigned i = 0; i < 32; i++) nvk_warm_attr_type(&d, i, s->f.gfx.attribute_types[i]);
        s2a_sha256_update(&h, &d.attr_types, sizeof d.attr_types);
    }
    s2a_sha256_final(&h, q->source_key);
}

// 0 无法证明；1 Float（含显式 Unknown），2 Uint，3 Sint。与取库数值校验共用。
static uint8_t lp_sampled_num_class(const char *format) {
    uint16_t index;
    uint32_t nvn;
    if (s2a_nvn_texture_format_index(format, &index) || s2a_nvn_texture_format_at(index, &nvn, NULL)) return 0;
    if (nvn == S2A_NVN_FORMAT_UNKNOWN) return 1;
    nvn_fmt_info fi;
    if (!nvn_fmt_info_of(nvn, &fi)) return 0;
    return fi.kind == NVN_FMT_UINT ? 2 : fi.kind == NVN_FMT_SINT ? 3 : 1;
}

// 与逐身份数值类闸同源的坐标：驱动普通 / 分离贴图表，或用户常量缓冲。
static int sampled_fact_coord(const struct rp_prog *p, const nvn_gpu_layout_ent *b, int *bank, uint32_t *word) {
    *bank = -1;
    if (b->src_kind == NVN_RB_TEX || b->src_kind == NVN_RB_TBUF) {
        if (b->src_reg < 40) *word = 8 + 2 * b->src_reg;
        else if (b->src_reg >= 128 && b->src_reg < 256) {
            *bank = 2; *word = 90 + 2 * (b->src_reg - 128);
        } else return 0;
    } else {
        if (b->src_reg2 >= p->nusrc) return 0;
        const struct rp_uword *u = &p->usrc[b->src_reg2].tex;
        if (u->pair || u->sid || u->off % 4) return 0;
        *bank = u->reg + 3; *word = u->off / 4;
    }
    return 1;
}

static int lp_fixed_sampler(const struct rp_prog *p, const nvn_gpu_layout_ent *b) {
    if (b->src_kind == NVN_RB_TEX) {
        const uint16_t samp = b->src_reg2;
        return samp == UINT16_MAX || samp < 128 ||
               (samp & NVN_GPU_SAMP2_CONST && !(samp & ~(NVN_GPU_SAMP2_CONST | NVN_GPU_SAMP2_ID_MASK)));
    }
    if (b->src_reg2 >= p->nusrc) return 0;
    const struct rp_usrc *u = &p->usrc[b->src_reg2];
    return u->tex.reg < 16 && (!u->samp_kind ||
           (u->samp_kind == NVN_RB_SAMP && u->samp_reg < 128) ||
           (u->samp_kind == NVN_RB_SAMPI && (!u->samp_pool || u->samp_reg <= NVN_GPU_SAMP2_ID_MASK)));
}

// 单描述符的图像数组与描述符数组分别校验。各笔的句柄和层仍由原布局绑定，
// 缓存只记 SPIR-V 声明所读位置的采样数值类（未用位置留 0）。逐身份数值类闸继续验证准备产物和本笔事实。
static int lp_prepare_texture_facts(const struct rp_prog *p, const struct facts *f, int v2,
                                    uint8_t num_class[2][RP_PROG_ENT_MAX]) {
    static const char *const targets[] = {
        [NVN_TEXTURE_TARGET_1D + 1] = "1d", [NVN_TEXTURE_TARGET_2D + 1] = "2d",
        [NVN_TEXTURE_TARGET_3D + 1] = "3d", [NVN_TEXTURE_TARGET_CUBEMAP + 1] = "cube",
        [NVN_TEXTURE_TARGET_1D_ARRAY + 1] = "1d-array", [NVN_TEXTURE_TARGET_2D_ARRAY + 1] = "2d-array",
        [NVN_TEXTURE_TARGET_CUBEMAP_ARRAY + 1] = "cube-array",
    };
    for (int st = 0; st < 2; st++) {
        const char *stage = ubo_st_name(st);
        uint8_t seen[S2A_COMPILE_TEXTURE_MAX] = {0};
        for (uint32_t i = 0; i < p->nent[st]; i++) {
            const nvn_gpu_layout_ent *b = &p->ent[st][i];
            if (b->src_kind != NVN_RB_TEX && !(v2 && b->src_kind == NVN_RB_TEXU)) continue;
            unsigned target = p->dtt[st][i];
            const int arrayed = target == NVN_TEXTURE_TARGET_1D_ARRAY + 1 ||
                target == NVN_TEXTURE_TARGET_2D_ARRAY + 1 || target == NVN_TEXTURE_TARGET_CUBEMAP_ARRAY + 1;
            if (target >= sizeof targets / sizeof targets[0] || !targets[target] ||
                (!v2 && (arrayed || b->src_reg >= 32))) return 0;
            int bank;
            uint32_t word;
            if (!sampled_fact_coord(p, b, &bank, &word) || (v2 && !lp_fixed_sampler(p, b))) return 0;
            int found = -1;
            for (int j = 0; j < f->ntex; j++) {
                const struct s2a_compile_texture_src *t = &f->tex[j];
                if (t->handle != word || t->cbuf_slot != bank || strcmp(t->stage, stage)) continue;
                if (found >= 0 || seen[j]) return 0;
                found = j;
            }
            if (found < 0) return 0;
            const struct s2a_compile_texture_src *t = &f->tex[found];
            if (t->separate != (b->src_kind == NVN_RB_TEX && bank == 2) || t->is_buffer || !t->normalized ||
                (arrayed ? !t->array_length || t->array_length > 65536 : t->array_length != 1) ||
                strcmp(t->sampler_type, targets[target])) return 0;
            const uint8_t cls = lp_sampled_num_class(t->format);
            if (!cls) return 0;
            seen[found] = 1;
            num_class[st][v2 ? i : b->src_reg] = cls;
        }
    }
    return 1;
}

static int lp_prepared_c1_ok(const struct rp_prog *p, const struct lp_prepare *q) {
    for (int st = 0; st < q->snap->nst; st++) {
        const struct s2a_source_entry_view *v = &q->snap->views[st];
        const uint32_t bytes = q->options.v2 && (!v->c1 || v->c1_bytes < NVK_PROG_REC_C1_MIN) ? 0 : v->c1_bytes;
        if (bytes != p->c1_len[st] ||
            (bytes && (!v->c1 || !p->c1[st] || memcmp(v->c1, p->c1[st], bytes)))) return 0;
    }
    return 1;
}

static struct entry *lp_prepared_clone(struct lp_prepared *p, const struct lp_prepare *q) {
    const struct work_snap *s = q->snap;
    if (!p) { lp_diag_add(LP_CLONE_NO_PREP); return NULL; }
    if (!lp_prepare_scope(p, s)) { lp_diag_add(LP_CLONE_SCOPE); return NULL; }
    if (memcmp(p->source_key, q->source_key, sizeof p->source_key)) { lp_diag_add(LP_CLONE_SOURCE); return NULL; }
    if (!lp_prepared_c1_ok(&p->prog, q)) { lp_diag_add(LP_CLONE_C1); return NULL; }
    uint8_t num_class[2][RP_PROG_ENT_MAX] = {{0}};
    if (!lp_prepare_texture_facts(&p->prog, &s->f, q->options.v2, num_class)) {
        lp_diag_add(LP_CLONE_FACT); return NULL;
    }
    if (memcmp(p->num_class, num_class, sizeof num_class)) { lp_diag_add(LP_CLONE_CLASS); return NULL; }

    struct entry *e = calloc(1, sizeof *e);
    if (!e) { lp_diag_add(LP_CLONE_OOM); return NULL; }
    lp_diag_add(LP_CLONE_HIT);
    e->prog = p->prog;
    memcpy(e->prog.identity, s->identity, sizeof e->prog.identity);
    e->outputs = p->outputs;
    e->outputs_unknown = p->outputs_unknown;
    e->prepared = p;
    atomic_fetch_add_explicit(&p->refs, 1, memory_order_relaxed);
    return e;
}

static void lp_prepared_publish(struct lp_prepare *q, struct entry *e) {
    if (!q->snap) return;
    if (!q->revision) { lp_diag_add(LP_PUB_NO_REV); return; }
    if (!q->options.fixed) { lp_diag_add(LP_PUB_FIXED); return; }
    if (e->prog.cold) { lp_diag_add(LP_PUB_COLD); return; }
    const struct work_snap *s = q->snap;
    uint8_t num_class[2][RP_PROG_ENT_MAX] = {{0}};
    if (!lp_prepare_texture_facts(&e->prog, &s->f, q->options.v2, num_class)) { lp_diag_add(LP_PUB_FACT); return; }
    if (!lp_prepared_c1_ok(&e->prog, q)) { lp_diag_add(LP_PUB_C1); return; }
    size_t bytes = sizeof(struct lp_prepared);
    for (int st = 0; st < s->nst; st++)
        bytes += ((size_t)e->prog.c1_len[st] + 15u) & ~(size_t)15u;
    pthread_mutex_lock(&g_lp_mu);
    struct lp_memo *m = nvn_hm_get(&g_lp_memo, q->memo_key);
    if (m && m->revision == q->revision && g_progs_epoch == s->epoch && !shader_stopped() &&
        !lp_prepare_scope(m->prepared, s)) {
        const size_t old_bytes = m->prepared ? m->prepared->bytes : 0;
        const int room = g_lp_prepared_bytes - old_bytes + bytes <= LP_PREPARED_CAP;
        struct lp_prepared *p = room ? calloc(1, sizeof *p) : NULL;
        if (p) {
            atomic_init(&p->refs, 2);
            p->prog = e->prog;
            p->outputs = e->outputs;
            p->outputs_unknown = e->outputs_unknown;
            memcpy(p->source_key, q->source_key, sizeof p->source_key);
            memcpy(p->num_class, num_class, sizeof num_class);
            p->epoch = s->epoch;
            p->session = s->pc.session;
            p->generation = s->pc.generation;
            p->bytes = bytes;
            lp_memo_drop_prepared(m);
            m->prepared = e->prepared = p;
            g_lp_prepared_bytes += bytes;
            lp_diag_add(LP_PUB_OK);
            if (atomic_load_explicit(&g_lp_prep_diag, memory_order_relaxed) &&
                g_lp_prepared_bytes > atomic_load_explicit(&g_lp_diag[LP_PUB_PEAK_BYTES], memory_order_relaxed))
                atomic_store_explicit(&g_lp_diag[LP_PUB_PEAK_BYTES], g_lp_prepared_bytes, memory_order_relaxed);
        } else lp_diag_add(room ? LP_PUB_OOM : LP_PUB_CAP);
    } else lp_diag_add(LP_PUB_SCOPE);
    pthread_mutex_unlock(&g_lp_mu);
}

static void libpack_mark_bad(const uint8_t identity[32], const uint8_t *ckey);

// 取一份（图形：stages 是只有 vs 0x1、vs+fs 0x3 或 vs+fs+gs 0x7，keys 按 NVN 位序紧排 vs / fs / gs；计算：ckey 非空）。1 = 取到（*bytes 归调用方 free）
//   绘制快照提供图元与实绑颜色附件数值类，分别用于几何阶段和片元输出变体。后台只读快照。
static struct nvk_warm_draw libpack_draw(const struct facts *f) {
    struct nvk_warm_draw draw = {.topology = nvk_topology_from_name(f->gfx.topology)};
    for (unsigned i = 0; i < 8; i++)
        nvk_warm_output_type(&draw, i, f->gfx.fragment_output_types[i]);
    for (unsigned i = 0; i < 32; i++)
        nvk_warm_attr_type(&draw, i, f->gfx.attribute_types[i]);
    return draw;
}

static int libpack_fetch(const uint8_t identity[32], const uint8_t (*gkeys)[8], uint32_t stages, const uint8_t *ckey, enum libpack_state state_ok,
                         const struct nvk_warm_draw *draw, uint64_t attr_types, uint32_t writes, const struct s2a_direct_compile_context *pc, uint8_t **bytes, size_t *len,
                         uint32_t tex_n, uint32_t samp_n, struct lp_prepare *prepare) {
    const char *root = getenv("S2A_SHADER_REVISION_ROOT");
    if (lp_state_zremap(state_ok) && (ckey || depth_clip_cap() || (stages != 0x1u && stages != 0x3u)))
        return 0;
    // 窗口 ABI 必须经过库件校验。关闭时，计算走原对齐拒查与具名诊断。
    if (lp_state_window(state_ok) && !nvn_plat_flag("nvk_libpack_ssbo_window", 1))
        state_ok = LIBPACK_OTHER_STATE;
    if (!root || !state_ok || (!ckey && stages != 0x1u && stages != 0x3u && stages != 0x7u) || nvn_plat_flag("no_libpack", 0)) {
        // 计算侧对齐闸的拒查有界具名（程序键 + 原因）：库根在、ckey 非空、state_ok 假 = 非对齐 sbuf 拒查，
        //   真机直接看到闸生效。每次取程序都可能撞上：一行一个事件只打前 8 条防日志洪泛，之后只累计。
        if (root && ckey && !state_ok) {
            uint64_t n = atomic_fetch_add_explicit(&g_lp_unaligned_refused, 1, memory_order_relaxed);
            cs_note_set(ckey, cs_note_of_lib(S2A_LIBPACK_REJECT, S2A_LIBPACK_WHY_UNALIGNED));
            char kh[17]; for (int i = 0; i < 8; i++) snprintf(kh + 2 * i, 3, "%02x", ckey[i]);
            if (n < 8) {
                char b[256]; snprintf(b, sizeof b,
                    "libpack_cs_unaligned_refused 键 %s：计算取库因存储缓冲非对齐被对齐闸拒——库件只有对齐变体，退回现编（身份 %02x%02x%02x%02x…）",
                    kh, identity[0], identity[1], identity[2], identity[3]);
                nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", b);
            } else if (n == 8)
                nvn_plat_log(NVN_PLAT_LOG_INFO, "shader",
                    "libpack_cs_unaligned_refused 行已截断（前 8 条逐条，之后每 64 条一行带最近键与身份的汇总）");
            else if (!((n + 1) & 63)) {   // 第 64、128… 次：一行汇总（累计次数 + 最近一次的键与身份），长局里仍能看到这个闸在咬哪些程序
                char b[256]; snprintf(b, sizeof b,
                    "libpack_cs_unaligned_refused 累计 %llu 次（最近一次：键 %s，身份 %02x%02x%02x%02x…）",
                    (unsigned long long)(n + 1), kh, identity[0], identity[1], identity[2], identity[3]);
                nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", b);
            }
        }
        return 0;
    }
    char lw[192] = ""; int lrc = S2A_LIBPACK_MISS, lwhy = S2A_LIBPACK_WHY_NONE;
    pthread_mutex_lock(&g_lp_mu);
    if (!g_lp_bad_init) { nvn_hm_init(&g_lp_bad, 32); g_lp_bad_init = 1; }
    // 这个身份取过库程序但 build 不过、已记坏：不再取，但把原因写进备忘（原先这里直接返回，备忘还是上次命中时的「没有」，
    //   spill 派发行会报「没有出库记录」）。按记坏原因归类，不是按文本。
    void *bad = nvn_hm_get(&g_lp_bad, identity);
    if (bad && ckey) cs_note_set(ckey, (uintptr_t)bad == LPBAD_BUILD ? CSN_BUILD : CSN_REJECT);
    struct s2a_libpack *lp = bad ? NULL : libpack_for_locked(root);
    if (lp) {
        nvn_gpu_caps caps;
        nvn_gpu_caps_get(&caps);
        struct s2a_libpack_color_outputs color = {0};
        const int adapt = draw && (stages & 2u) && atomic_load_explicit(&g_libpack_fout_adapt, memory_order_relaxed);
        if (adapt || (prepare && draw)) {
            color.write_components = writes;
            for (unsigned i = 0; i < 8; i++) {
                if (!(color.write_components >> (4 * i) & 15u)) continue;
                uint8_t bit = (uint8_t)(1u << i);
                color.uint_locations |= draw->uint_slots & bit;
                color.sint_locations |= draw->sint_slots & bit;
                color.unknown_locations |= draw->unknown_slots & bit;
            }
        }
        int uses_pool_arrays = 0;
        const struct s2a_libpack_gfx g = {
            .uses_pool_arrays = &uses_pool_arrays,
            .topology = draw ? nvk_topology_name(draw->topology) : NULL,
            .attr_types = attr_types,
            .attr_types_valid = !ckey,
            .texture_array_length = tex_n,
            .sampler_array_length = samp_n,
            .profile_json = pc->profile_json,
            .profile_bytes = pc->profile_bytes,
            .storage_alignment = caps.min_ssbo_align,
            .require_ssbo_window = lp_state_window(state_ok),
            .zremap = lp_state_zremap(state_ok),
            .static_c0_reads = atomic_load_explicit(&g_libpack_c0_reads, memory_order_relaxed) != 0,
            .color_outputs = adapt && (color.uint_locations | color.sint_locations) ? &color : NULL,
            .reflect_only = ckey && t_cs_refl,   // 张量核网络顶替只要绑定表：模块不执行，执行闸（窗口变体 / 能力 / 共享内存）不核
        };
        if (ckey) {
            // 出库共享内存闸要设备 maxComputeSharedMemorySize 真值：取本局 provider profile（现编同一来源）；
            //   profile 解不出来按 REJECT 记账，不猜上限放行。
            struct nvk_compute_profile_facts pf; char pw[160] = "";
            if (nvk_compute_profile_parse(pc, &pf, pw, sizeof pw)) {
                snprintf(lw, sizeof lw, "compute profile: %s", pw[0] ? pw : "invalid");
                lrc = S2A_LIBPACK_REJECT; lwhy = S2A_LIBPACK_WHY_OTHER;
            } else {
                lrc = s2a_libpack_compute_v1(lp, ckey, (uint32_t)pc->direct_abi, pc->profile_hash,
                                             pc->translator_closure, pf.max_shared, &g, bytes, len, lw, sizeof lw, &lwhy);
            }
        }
        else {
            uint8_t keys[6][8]; memset(keys, 0, sizeof keys);
            for (int st = 0; st < (stages == 0x7u ? 3 : stages == 0x3u ? 2 : 1); st++) memcpy(keys[st], gkeys[st], 8);
            const int memo_ok = stages != 0x7u;   // 几何程序按输入图元挑变体，不进备忘
            uint8_t mk[LP_MEMO_KLEN];
            lp_memo_key(mk, (const uint8_t (*)[8])keys, stages, state_ok, &g);
            struct lp_memo *m = memo_ok ? lp_memo_get_locked(mk, pc) : NULL;
            if (m && !lp_memo_pool_matches(m, &g)) m = NULL;
            if (prepare && memo_ok) {
                // 浮点写掩码只供逐身份校验。改写程序的整数变体仍由 memo 键选取。
                lp_prepare_source_key(prepare, prepare->options.v2 ? g.color_outputs : &color);
                if (m) prepare->entry = lp_prepared_clone(m->prepared, prepare);
                else lp_diag_add(LP_CLONE_NO_MEMO);
            }
            if (m && ((prepare && prepare->entry) || (*bytes = malloc(m->n ? m->n : 1)))) {
                if (*bytes) { memcpy(*bytes, m->json, m->n); *len = m->n; }
                lrc = S2A_LIBPACK_HIT;
                atomic_fetch_add_explicit(&g_n_lp_memo_hit, 1, memory_order_relaxed);
            } else {
                lrc = s2a_libpack_program_v1(lp, keys, stages, &g, (uint32_t)pc->direct_abi, pc->profile_hash, pc->translator_closure, bytes, len, lw, sizeof lw);
                if (lrc == S2A_LIBPACK_HIT && memo_ok) {
                    m = lp_memo_put_locked(mk, pc, *bytes, *len);
                    if (m && uses_pool_arrays) { m->tex_n = tex_n; m->samp_n = samp_n; }
                }
            }
            if (prepare && m && !prepare->entry && !lp_prepare_scope(m->prepared, prepare->snap)) {
                memcpy(prepare->memo_key, mk, sizeof mk);
                prepare->revision = m->revision;
            }
            if (lrc == S2A_LIBPACK_HIT) lp_note_keys((const uint8_t (*)[8])keys, stages == 0x7u ? 3 : stages == 0x3u ? 2 : 1, stages);
        }
    }
    pthread_mutex_unlock(&g_lp_mu);
    if (!lp) return 0;
    if (ckey) cs_note_set(ckey, cs_note_of_lib(lrc, lwhy));
    if (lrc != S2A_LIBPACK_HIT) {   // 没找到 / 容器里这一键坏：前几条把原因打出来（键 = 每阶段 8 字节控制键）
        if (lp_state_zremap(state_ok)) libpack_mark_bad(identity, NULL);
        lpm_note(ckey ? ckey : gkeys[0], lrc != S2A_LIBPACK_MISS, lw);   // 全部记进汇总（lp_miss_tally.h）；下面逐条打印照旧限量
        static _Atomic int nm; if ((ckey && t_cs_refl) || atomic_fetch_add(&nm, 1) < 6) {   // 只要反射的每个程序键一局只取一次（rp_tensor.inc refl_tried）：原因逐键都打，不占前 6 条的额度
            const uint8_t *k = ckey ? ckey : gkeys[0];
            char b[400]; snprintf(b, sizeof b, "出包预编库没取到%s（%s，键 %02x%02x%02x%02x…）：%s", ckey ? "计算程序" : "",
                lrc == S2A_LIBPACK_MISS ? "没有" : "坏", k[0], k[1], k[2], k[3], lw); nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", b); }
        return 0;
    }
    return 1;
}
// 库件取用失败：记住，下次直接走现编（不再取一遍、拼一遍）。
static void libpack_mark_bad(const uint8_t identity[32], const uint8_t *ckey) {
    uint64_t n = atomic_fetch_add(&g_n_libpack_bad, 1) + 1;
    pthread_mutex_lock(&g_lp_mu);
    if (!g_lp_bad_init) { nvn_hm_init(&g_lp_bad, 32); g_lp_bad_init = 1; }
    if (!nvn_hm_get(&g_lp_bad, identity)) nvn_hm_put(&g_lp_bad, identity, (void *)(uintptr_t)LPBAD_BUILD);
    pthread_mutex_unlock(&g_lp_mu);
    if (ckey) cs_note_set(ckey, CSN_BUILD);   // 计算：当场写进备忘（调用方知道阶段键）；不知道键的路径由下一次取库命中记坏表时补
    if (n <= 4) { char b[200]; snprintf(b, sizeof b, "出包预编程序不可用、退回现编（第 %llu 个，身份 %02x%02x%02x%02x…）", (unsigned long long)n,
        identity[0], identity[1], identity[2], identity[3]); nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", b); }
}
static void libpack_note_hit(const uint8_t identity[32], const char *route, enum libpack_state state) {
    atomic_fetch_add(&g_n_libpack, 1);
    if (!lp_state_window(state) || !nvn_plat_flag("nvk_hitch_log", 0)) return;
    static _Atomic unsigned noted;
    if (atomic_fetch_add_explicit(&noted, 1, memory_order_relaxed) >= 128) return;
    char ident[65], line[128];
    s2a_sha256_hex(identity, ident);
    snprintf(line, sizeof line, "libpack_ssbo_window_hit route=%s identity=%s", route, ident);
    nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", line);
}
// 只读探测（见 g_lp_probe_*）：只看库里有没有这几段，不合成程序、不动「程序累计」的命中 / 没有 / 坏，不改取程序的任何决定。
// 几何程序（0x7）按输入图元挑变体，不在探测范围。
static void lp_gate_probe(const struct work_snap *s) {
    const char *root = getenv("S2A_SHADER_REVISION_ROOT");
    if (!s->lp_gate || !root || (s->stages != 0x1u && s->stages != 0x3u) || !nvn_plat_flag("nvk_gate_probe", 0) || nvn_plat_flag("no_libpack", 0)) return;
    int has = 1;
    pthread_mutex_lock(&g_lp_mu);
    struct s2a_libpack *lp = libpack_for_locked(root);
    if (!lp) has = 0;
    for (int st = 0; lp && st < s->nst && has; st++)
        for (unsigned k = 0; k < 2 && has; k++) {
            uint8_t *b = NULL; size_t n = 0; char w[64];
            if (s2a_libpack_get(lp, s->keys[st], k ? 52u : 1u, &b, &n, w, sizeof w) != 0) has = 0;
            free(b);
        }
    pthread_mutex_unlock(&g_lp_mu);
    atomic_fetch_add_explicit(&g_lp_probe_n[s->lp_gate], 1, memory_order_relaxed);
    if (has) atomic_fetch_add_explicit(&g_lp_probe_has[s->lp_gate], 1, memory_order_relaxed);
}
// ---- 图形存储缓冲「非对齐」事实：只看程序真用到的槽 ----
// fill_facts（程序身份里的 hasUnalignedStorageBuffer）、input_sig（快路摘要）与状态闸（libpack_gate_mask 的 LPG_UNALIGNED）都读这一份答案，
// 三处不许各算各的。
//   旧口径：阶段 0..4 × 槽 0..15 里只要有一个绑定地址不是 minStorageBufferOffsetAlignment 的整数倍，整个程序就记「非对齐」——
//   连这个程序根本没用到的槽（上一个通道留下的旧绑定）也算。出包预编库只有对齐变体，这个程序就被挡在库外、改成现场编。
//   新口径：着色器只访问它自己声明的存储缓冲，没用到的槽绑成什么都不影响它的代码，所以「非对齐」只在这个程序真用到的槽上才有意义。
//   用到的槽取自出包预编库里这个阶段键的 _b.json（s2a_libpack_stage_sbuf_slots）。任何一段说不准（库里没有这个键 / 读不出 / 有别的存储种类 /
//   几何输入图元没有那一份 / 这一段的 SPIR-V 带 PhysicalStorageBufferAddresses 能力（按地址直接访问内存，不经槽）/ 库被关掉）就退回旧口径——不猜。
//   只有真有非对齐绑定的阶段才查：这个阶段的绑定全对齐，它用哪些槽都不受影响。
//   槽集按阶段键取，归一后的非对齐位进编译身份。快路还记是否因槽证明清位，以区分旧种采用和真正对齐。
//   缺省启用逐阶段槽证明。debug.s2a.nvk_lp_used_slots=0 可恢复整阶段地址判断。
// 提交线程独占（同 g_comb_sig 的约定）：缓存不加锁；读库那一下在 g_lp_mu 下（和工作线程共用容器句柄）。
//   判定结果按阶段键（键 + 阶段号 + 几何输入图元）缓存，开放寻址、只增不换：同一个阶段键一局里只读一次库，
//   后面不管来多少种新的绑定 / 状态组合，都只是查表。读库的次数、命中缓存的次数、读库的耗时都进读数行（lp_ssbo_text）。
enum { SBU_KNOWN = 1, SBU_UNKNOWN = 2, SBU_PSB = 3 };   // 判定结果：读到了 / 说不准 / 说不准且原因是 SPIR-V 带按地址访问内存的能力（单列计数，处理同「说不准」）
static struct sbu_ent { uint8_t key[8]; uint8_t nvn, prim, state; uint16_t mask; } *g_sbu;   // state 0 = 空格
static uint32_t g_sbu_cap, g_sbu_n;   // 格数（2 的幂）/ 已存条数；装载不超过一半，探查必然碰到空格
static _Atomic uint64_t g_sbu_calls, g_sbu_cleared, g_sbu_used, g_sbu_unknown, g_sbu_psb;   // 只给读数：fill_facts 每份新程序记一次（input_sig 每笔绘制都调，不记）
static _Atomic uint64_t g_sbu_reads, g_sbu_hits, g_sbu_read_ns, g_sbu_read_max_ns;   // 判定本身的开销：读库（缓存里没有）的次数 / 命中缓存的次数 / 读库合计耗时 / 最长一次；只有提交线程写
static struct sbu_ent *sbu_slot(const uint8_t key[8], unsigned nvn, uint8_t pr) {   // 这个阶段键的格子：已有条目，或该放它的空格（表还没建时 NULL）
    if (!g_sbu_cap) return NULL;
    uint64_t k; memcpy(&k, key, 8);
    k = (k ^ (((uint64_t)nvn << 8) | pr)) * 0x9E3779B97F4A7C15ull;
    for (uint32_t i = (uint32_t)(k >> 32) & (g_sbu_cap - 1); ; i = (i + 1) & (g_sbu_cap - 1)) {
        struct sbu_ent *e = &g_sbu[i];
        if (!e->state || (e->nvn == nvn && e->prim == pr && !memcmp(e->key, key, 8))) return e;
    }
}
static int sbu_grow(void) {   // 装载过半就翻倍；分配不到就不缓存（照样答对，只是下次再读一遍库）
    if (g_sbu_cap >= (1u << 22)) return 0;
    const uint32_t nc = g_sbu_cap ? g_sbu_cap * 2 : 4096;
    struct sbu_ent *nt = calloc(nc, sizeof *nt);
    if (!nt) return 0;
    struct sbu_ent *old = g_sbu; const uint32_t oc = g_sbu_cap;
    g_sbu = nt; g_sbu_cap = nc;
    for (uint32_t i = 0; i < oc; i++) if (old[i].state) *sbu_slot(old[i].key, old[i].nvn, old[i].prim) = old[i];
    free(old);
    return 1;
}
// 返回 SBU_KNOWN（*mask = 这一段用到的槽位集合）/ SBU_UNKNOWN / SBU_PSB（后两种 *mask = 0）
static int sbu_stage_slots(const uint8_t key[8], unsigned nvn, uint32_t prim, uint32_t *mask) {
    const uint8_t pr = nvn == 2u ? (uint8_t)prim : 0;
    struct sbu_ent *e = sbu_slot(key, nvn, pr);
    if (e && e->state) {
        atomic_store_explicit(&g_sbu_hits, atomic_load_explicit(&g_sbu_hits, memory_order_relaxed) + 1, memory_order_relaxed);   // 单写者：不用带锁的加法
        *mask = e->mask;
        return e->state;
    }
    uint32_t m = 0; int rc = 1;   // s2a_libpack_stage_sbuf_slots 的返回：0 读到 / 1 说不准 / 2 说不准（SPIR-V 带按地址访问内存的能力）
    const char *root = getenv("S2A_SHADER_REVISION_ROOT");
    if (root && !nvn_plat_flag("no_libpack", 0)) {
        const uint64_t t0 = now_ns();
        pthread_mutex_lock(&g_lp_mu);
        struct s2a_libpack *lp = libpack_for_locked(root);
        if (lp) rc = s2a_libpack_stage_sbuf_slots(lp, key, nvn, nvk_topology_name(nvk_warm_topology(prim)), &m);
        pthread_mutex_unlock(&g_lp_mu);
        const uint64_t dt = now_ns() - t0;
        atomic_fetch_add_explicit(&g_sbu_reads, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_sbu_read_ns, dt, memory_order_relaxed);
        if (dt > atomic_load_explicit(&g_sbu_read_max_ns, memory_order_relaxed)) atomic_store_explicit(&g_sbu_read_max_ns, dt, memory_order_relaxed);
    }
    const int st = rc == 0 ? SBU_KNOWN : rc == 2 ? SBU_PSB : SBU_UNKNOWN;
    if (st != SBU_KNOWN) m = 0;
    if ((uint64_t)(g_sbu_n + 1) * 2 > g_sbu_cap) e = sbu_grow() ? sbu_slot(key, nvn, pr) : NULL;   // 表要扩（扩不了就不存，答案照给）
    if (e) { memcpy(e->key, key, 8); e->nvn = (uint8_t)nvn; e->prim = pr; e->mask = (uint16_t)m; e->state = (uint8_t)st; g_sbu_n++; }
    *mask = m;
    return st;
}
static int g_sbu_on = -1;   // 每局第一次用到时读取，rp_shader_reset 清回 -1。
static int ssbo_used_slots_on(void) {
    if (g_sbu_on < 0) g_sbu_on = nvn_plat_flag("nvk_lp_used_slots", 1) != 0;
    return g_sbu_on;
}
// any = 阶段 0..4 里有没有绑过存储缓冲；un = 这个程序的编译结果会不会受存储缓冲非对齐影响（口径见上）。
// nst = 程序的图形阶段数（vs / vs+fs / vs+fs+gs），阶段号即 NVN 阶段号；count 非 0 时记读数（只有 fill_facts 记）。
// 返回 1 表示非对齐位因槽证明而清除，前台用它区分真正对齐的请求。
static __attribute__((noinline)) int ssbo_unaligned(uint64_t addr, uint32_t alignment) {
    return addr % alignment != 0;
}
static int gfx_ssbo_align(const struct rp_state *S, const struct rp_shader_req *q, const struct s2a_direct_compile_context *pc, int nst, int count, int *any_out, int *un_out) {
    const uint32_t al = pc->storage_buffer_offset_alignment;
    const uint64_t mask = al - 1u;
    const int power_of_two = al && !(al & mask);
    int any = 0, un = 0; uint32_t um[5] = {0, 0, 0, 0, 0};   // um[阶段]：这个阶段上地址非 0 又不对齐的槽位集合
    for (int st = 0; st < 5; st++) {
        const p_bind_buf *slots = S->ssbo[st];
        uint64_t addr_or = 0;
        for (int i = 0; i < 16; i++) addr_or |= slots[i].addr;
        if (!addr_or) continue;
        any = 1;
        // 2 的幂对齐时，地址的 OR 只要低位全零，整段都对齐。
        if (!al || (power_of_two && !(addr_or & mask))) continue;
        for (int i = 0; i < 16; i++)
            if (power_of_two ? (slots[i].addr & mask) != 0 : ssbo_unaligned(slots[i].addr, al)) { un = 1; um[st] |= 1u << i; }
    }
    *any_out = any;
    const int was_unaligned = un;
    // LibPack 没有细分阶段的存储槽证明，细分程序照地址保守判断。
    if (un && nst <= RP_PROG_INLINE_STAGES && ssbo_used_slots_on()) {
        int used_unaligned = 0, unknown = 0, by_addr = 0;
        for (int st = 0; st < nst && st < 3 && !used_unaligned && !unknown; st++) {
            if (!um[st]) continue;   // 这个阶段没有非对齐的绑定：它用哪些槽都不受影响，不必读库
            uint32_t used = 0;
            const int r = sbu_stage_slots(stage_key_of(S, (unsigned)st), (unsigned)st, q->prim, &used);
            if (r != SBU_KNOWN) { unknown = 1; by_addr = r == SBU_PSB; }
            else if (used & um[st]) used_unaligned = 1;
        }
        un = used_unaligned || unknown;
        if (count) {
            atomic_fetch_add_explicit(&g_sbu_calls, 1, memory_order_relaxed);
            if (used_unaligned) atomic_fetch_add_explicit(&g_sbu_used, 1, memory_order_relaxed);
            else if (unknown) {
                atomic_fetch_add_explicit(&g_sbu_unknown, 1, memory_order_relaxed);
                if (by_addr) atomic_fetch_add_explicit(&g_sbu_psb, 1, memory_order_relaxed);
            }
            else atomic_fetch_add_explicit(&g_sbu_cleared, 1, memory_order_relaxed);
        }
    }
    *un_out = un;
    return was_unaligned && !un;
}
// 读数一行（与「状态闸」同一节拍；没有一份「旧口径说有非对齐」的新程序就不打）：返回 0 = 没有读数。
static uint64_t lp_ssbo_text(char *b, size_t bn) {
    const uint64_t n = atomic_load_explicit(&g_sbu_calls, memory_order_relaxed);
    if (!n) return 0;
    const uint64_t ns = atomic_load_explicit(&g_sbu_read_ns, memory_order_relaxed);
    snprintf(b, bn, "存储缓冲非对齐（只看程序真用到的槽）：新程序里绑定有非对齐的 %llu 份：程序没用到非对齐的槽、按对齐放行 %llu、用到了、照旧按非对齐 %llu、"
                    "库里说不准、退回旧口径按非对齐 %llu（其中 SPIR-V 带按地址访问内存的能力 %llu）；"
                    "判定读库 %llu 次、命中缓存 %llu 次，读库合计 %llu.%03llu 毫秒、平均每份新程序 %llu 微秒、最长一次 %llu 微秒",
             (unsigned long long)n, (unsigned long long)atomic_load_explicit(&g_sbu_cleared, memory_order_relaxed),
             (unsigned long long)atomic_load_explicit(&g_sbu_used, memory_order_relaxed), (unsigned long long)atomic_load_explicit(&g_sbu_unknown, memory_order_relaxed),
             (unsigned long long)atomic_load_explicit(&g_sbu_psb, memory_order_relaxed),
             (unsigned long long)atomic_load_explicit(&g_sbu_reads, memory_order_relaxed), (unsigned long long)atomic_load_explicit(&g_sbu_hits, memory_order_relaxed),
             (unsigned long long)(ns / 1000000ull), (unsigned long long)(ns / 1000ull % 1000ull), (unsigned long long)(ns / n / 1000ull),
             (unsigned long long)(atomic_load_explicit(&g_sbu_read_max_ns, memory_order_relaxed) / 1000ull));
    return n;
}
// 程序累计一行：出包预编 / 离线库 / 跨局缓存 / 现场编 合计第 1 个和每 50 个打一次（每发布一份新程序合计正好加 1）
// 「程序累计」一行的缓冲：各段都在、计数取到十几位时约 800 字节。原先 640 字节，真机一局（库件备忘之后）被截在汉字中间，
//   排在末尾的「库件准备复用」读不到（logcat 与 App 文件日志是同一份截断文字）。单测按这个大小读整行（nvk_shader_test_tally_line）
enum { NVK_TALLY_LINE = 1024 };
static void prog_tally_text(char *b, size_t bn) {
    int bo = snprintf(b, bn, "程序累计：出包预编（库%s）命中 %llu / 没有 %llu / 坏 %llu / 不可用 %llu（删 64 位能力声明 %llu）、离线库 %llu、跨局缓存 %llu、现场编 %llu、失败 %llu，VS 深度重映射 %llu、VS 接口补齐 %llu",
        k_lp_state[atomic_load(&g_lp_state)], (unsigned long long)atomic_load(&g_n_libpack), (unsigned long long)s2a_libpack_misses(), (unsigned long long)s2a_libpack_rejects(),
        (unsigned long long)atomic_load(&g_n_libpack_bad), (unsigned long long)s2a_libpack_caps_stripped(), (unsigned long long)atomic_load(&g_n_offline), (unsigned long long)atomic_load(&g_n_cache),
        (unsigned long long)atomic_load(&g_n_compiled), (unsigned long long)atomic_load(&g_n_failed), (unsigned long long)s2a_libpack_vs_depth_patches(),
        (unsigned long long)atomic_load_explicit(&g_lp_link_padded, memory_order_relaxed));
    if (alias_on() && bo > 0 && (size_t)bo < bn) {   // 结果合并读数（开着才出）
        uint32_t resn = 0;
        pthread_mutex_lock(&g_progs_mu); resn = g_res_tab.n; pthread_mutex_unlock(&g_progs_mu);
        snprintf(b + bo, bn - (size_t)bo, "、结果合并 前台 %llu / 预热 %llu（读头 %llu、没有可合并的常驻程序 %llu、没有缓存文件 %llu、缓存文件坏 %llu；常驻比对键 %u 个）",
            (unsigned long long)atomic_load(&g_n_alias_fg), (unsigned long long)atomic_load(&g_n_alias_bg), (unsigned long long)atomic_load(&g_n_alias_probe),
            (unsigned long long)atomic_load(&g_n_alias_nores), (unsigned long long)atomic_load(&g_n_alias_nofile), (unsigned long long)atomic_load(&g_n_alias_badfile), (unsigned)resn);
    }
    const size_t used = strnlen(b, bn);   // 事实复用读数：命中的新身份数（不进「合计」节拍：命中不发布新程序）
    unsigned fp_max = 0, fp_p99 = 0; fact_probe_dist(&fp_max, &fp_p99);
    if (used + 1 < bn) snprintf(b + used, bn - used, "、事实复用 命中 %llu（预热登记 %llu；探查键 收 %llu / 超硬顶 %llu / 没覆盖 %llu，每程序探查 最大 %u / P99 %u）、句柄坐标 照库种 %llu / 报缺学 %llu", (unsigned long long)atomic_load(&g_n_fact), (unsigned long long)atomic_load(&g_n_fact_warm), (unsigned long long)atomic_load(&g_n_probe_ok), (unsigned long long)atomic_load(&g_n_probe_hard), (unsigned long long)atomic_load(&g_n_probe_uncovered), fp_max, fp_p99,
                                (unsigned long long)atomic_load(&g_ubo_seeded), (unsigned long long)atomic_load(&g_ubo_learnt));
    {   // 库键去重读数（见 lp_note_keys）
        uint32_t nks = 0, nsk = 0;
        pthread_mutex_lock(&g_lp_mu); nks = g_lp_keysets.n; nsk = g_lp_stagekeys.n; pthread_mutex_unlock(&g_lp_mu);
        const size_t u0 = strnlen(b, bn);
        size_t mb = 0;
        pthread_mutex_lock(&g_lp_mu); mb = g_lp_memo_bytes; pthread_mutex_unlock(&g_lp_mu);
        if (u0 + 1 < bn) snprintf(b + u0, bn - u0, "、库键不同 整组 %u / 单阶段 %u、库件备忘 命中 %llu / 记满未记 %llu（%zu KB）", (unsigned)nks, (unsigned)nsk,
                                  (unsigned long long)atomic_load(&g_n_lp_memo_hit), (unsigned long long)atomic_load(&g_n_lp_memo_full), mb >> 10);
        const size_t u1 = strnlen(b, bn);
        const uint64_t prepared = atomic_load_explicit(&g_n_lp_prepared_hit, memory_order_relaxed);
        if (prepared && u1 + 1 < bn)
            snprintf(b + u1, bn - u1, "、库件准备复用 %llu", (unsigned long long)prepared);
    }
}
// 状态闸读数一行（与「程序累计」同一节拍）：哪几条闸把程序挡在出包预编库之外。
//   闸位集合 → 「透明测试+存储缓冲不对齐」这样的名字；直方图按「被挡下」的份数取前 5 名（并列按位集合小的在前），0 号格是放行。
static void lp_gate_name(unsigned mask, char *b, size_t bn) {
    static const char *const k_name[LPG_N] = {"深度模式", "透明测试", "透明转覆盖", "双源混合", "存储缓冲不对齐", "高级混合"};
    size_t o = 0; b[0] = 0;
    for (int i = 0; i < LPG_N && o < bn; i++) if (mask >> i & 1) o += (size_t)snprintf(b + o, bn - o, "%s%s", o ? "+" : "", k_name[i]);
}
static size_t lp_gate_hist_text(char *b, size_t bn, _Atomic uint64_t *h) {
    uint64_t v[1 << LPG_N], blocked = 0;
    v[0] = 0;
    for (unsigned m = 1; m < (1u << LPG_N); m++) { v[m] = atomic_load_explicit(&h[m], memory_order_relaxed); blocked += v[m]; }
    size_t o = (size_t)snprintf(b, bn, "放行 %llu、挡下 %llu", (unsigned long long)atomic_load_explicit(&h[0], memory_order_relaxed), (unsigned long long)blocked);
    int listed = 0;
    for (; listed < 5 && o < bn; listed++) {
        unsigned best = 0;
        for (unsigned m = 1; m < (1u << LPG_N); m++) if (v[m] > v[best]) best = m;
        if (!best) break;
        char nm[96]; lp_gate_name(best, nm, sizeof nm);
        o += (size_t)snprintf(b + o, bn - o, "%s%s %llu", listed ? "、" : "（最多的：", nm, (unsigned long long)v[best]);
        v[best] = 0;
    }
    if (listed && o < bn) o += (size_t)snprintf(b + o, bn - o, "）");
    return o < bn ? o : bn - 1;
}
static void lp_gate_text(char *b, size_t bn) {
    size_t o = (size_t)snprintf(b, bn, "出包预编库状态闸：新程序 ");
    if (o < bn) o += lp_gate_hist_text(b + o, bn - o, g_lp_gate_snap);
    if (o < bn) o += (size_t)snprintf(b + o, bn - o, "；现场编 ");
    if (o < bn) lp_gate_hist_text(b + o, bn - o, g_lp_gate_live);
}
// 探测读数一行（只在开了 nvk_gate_probe 且真探过时才有）：返回探过的份数，0 = 没有读数、不打这一行。
static uint64_t lp_gate_probe_text(char *b, size_t bn) {
    uint64_t n[1 << LPG_N], has[1 << LPG_N], tn = 0, th = 0;
    n[0] = has[0] = 0;
    for (unsigned m = 1; m < (1u << LPG_N); m++) {
        n[m] = atomic_load_explicit(&g_lp_probe_n[m], memory_order_relaxed); has[m] = atomic_load_explicit(&g_lp_probe_has[m], memory_order_relaxed);
        tn += n[m]; th += has[m];
    }
    if (!tn) return 0;
    size_t o = (size_t)snprintf(b, bn, "出包预编库放开状态闸会怎样（只读探测）：被挡下又现场编的 %llu 份里，库里有这几段记录的 %llu 份", (unsigned long long)tn, (unsigned long long)th);
    int listed = 0;
    for (; listed < 5 && o < bn; listed++) {
        unsigned best = 0;
        for (unsigned m = 1; m < (1u << LPG_N); m++) if (n[m] > n[best]) best = m;
        if (!best) break;
        char nm[96]; lp_gate_name(best, nm, sizeof nm);
        o += (size_t)snprintf(b + o, bn - o, "%s%s %llu/%llu", listed ? "、" : "（按闸 有/共：", nm, (unsigned long long)has[best], (unsigned long long)n[best]);
        n[best] = 0;
    }
    if (listed && o < bn) snprintf(b + o, bn - o, "）");
    return tn;
}
static void prog_tally_log(void) {
    uint64_t n = atomic_load(&g_n_libpack) + atomic_load(&g_n_offline) + atomic_load(&g_n_cache) + atomic_load(&g_n_compiled) + atomic_load(&g_n_alias_fg);
    if (n != 1 && (!n || n % 50)) return;
    char b[NVK_TALLY_LINE]; prog_tally_text(b, sizeof b);
    nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", b);
    lp_gate_text(b, sizeof b);
    nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", b);
    if (lp_ssbo_text(b, sizeof b)) nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", b);
    if (lp_gate_probe_text(b, sizeof b)) nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", b);
}
// 分时窗口（rp_present.c 每 5 秒）顺带打一次「程序累计」：原来只在发布第 1 / 每 50 份新程序时打，程序全由预热带建好的局一行都没有、读不出现编数。
//   四项合计与上一窗口相同就不打（不刷屏）
static void lpm_emit_log(const char *line) { nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", line); }
void rp_shader_tally_window(void);
void rp_shader_tally_window(void) {
    static uint64_t last = UINT64_MAX;
    const uint64_t n = atomic_load(&g_n_libpack) + atomic_load(&g_n_offline) + atomic_load(&g_n_cache) + atomic_load(&g_n_compiled) + atomic_load(&g_n_alias_fg) + atomic_load(&g_n_failed);
    struct nvk_pipe_creation_stats ps[NVK_PIPE_CREATION_BUCKETS]; (void)nvn_vk_pipe_creation_stats(ps);
    uint64_t pn = 0; for (unsigned i = 0; i < NVK_PIPE_CREATION_BUCKETS; i++) pn += ps[i].created;
    static uint64_t last_p = UINT64_MAX;
    if (n != last) { last = n; char b[NVK_TALLY_LINE]; prog_tally_text(b, sizeof b); nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", b); }
    (void)lpm_flush(lpm_emit_log);   // 没取到的程序：有新增才打（汇总 + 新增键明细）
    static uint64_t next_host = 20;   // 宿主日志那行的下一个节拍（见 lp_count_text）
    if (n >= next_host) {
        next_host = n + (n / 4 > 20 ? n / 4 : 20);
        pthread_mutex_lock(&g_lp_mu); if (g_lp_count.dir[0]) lp_count_log_locked(); pthread_mutex_unlock(&g_lp_mu);
    }
    if (pn != last_p) {   // 管线建（累计，只数真调 vkCreate 的）：预热带 / 绘制时首遇，图形与计算分开，次数与墙钟毫秒
        last_p = pn; char b[320];
        snprintf(b, sizeof b, "管线建累计：图形 预热 %llu 条 %.1f 毫秒、绘制时首遇 %llu 条 %.1f 毫秒；计算 预热 %llu 条 %.1f 毫秒、绘制时首遇 %llu 条 %.1f 毫秒",
                 (unsigned long long)ps[NVK_PIPE_GFX_WARM].created, ps[NVK_PIPE_GFX_WARM].wall_ns / 1e6, (unsigned long long)ps[NVK_PIPE_GFX_DRAW].created, ps[NVK_PIPE_GFX_DRAW].wall_ns / 1e6,
                 (unsigned long long)ps[NVK_PIPE_COMPUTE_WARM].created, ps[NVK_PIPE_COMPUTE_WARM].wall_ns / 1e6, (unsigned long long)ps[NVK_PIPE_COMPUTE_DRAW].created, ps[NVK_PIPE_COMPUTE_DRAW].wall_ns / 1e6);
        nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", b);
    }
}
// 测试读数：当下的「程序累计」行（不受每 50 个打一次的节拍限制）；结果合并读头的三个计数（读头 / 没有缓存文件 / 缓存文件坏）
void nvk_shader_test_tally_line(char *out, size_t n) { if (out && n) { char b[NVK_TALLY_LINE]; prog_tally_text(b, sizeof b); snprintf(out, n, "%s", b); } }   // 按生产的行缓冲取，截断照生产
// 测试读数：事实复用放宽开关当下的取值（进程内首次读取），*dflt 回生产缺省——缺省值不在测试里写死，--fact-wide-default 进程只比对两者是否一致
int nvk_shader_test_fact_wide(int *dflt) { if (dflt) *dflt = NVK_FACT_WIDE_DEFAULT ? 1 : 0; return fact_wide(); }
void nvk_shader_test_count_line(char *out, size_t n) { if (out && n) { pthread_mutex_lock(&g_lp_mu); lp_count_text(out, n); pthread_mutex_unlock(&g_lp_mu); } }
void nvk_shader_test_gate_line(char *out, size_t n) { if (out && n) lp_gate_text(out, n); }
void nvk_shader_test_gate_probe_line(char *out, size_t n) { if (out && n && !lp_gate_probe_text(out, n)) out[0] = 0; }
void nvk_shader_test_ssbo_line(char *out, size_t n) { if (out && n && !lp_ssbo_text(out, n)) out[0] = 0; }
// 单测：事实复用两张表（依赖索引 g_fact_variants / 别名 g_fact_aliases）现存项数。会话重置后必须都是 0；
//   夹具直接读它判「重置清空」，不靠下一次取程序去碰可能已悬空的旧别名（那样撤掉重置时是未定义行为：Linux 上段错误、macOS 上照常读到）
// 用例钩子：把探查记录硬顶调小（0 = 恢复生产值 FACT_PROBE_HARD），验「超顶打红计数、整程序不进复用」；返回此前的值。
unsigned nvk_shader_test_fact_probe_hard(unsigned v) { const unsigned o = g_fact_probe_hard; g_fact_probe_hard = v && v < FACT_PROBE_HARD ? v : FACT_PROBE_HARD; return o; }
void nvk_shader_test_fact_cache_size(uint32_t out[2]) { out[0] = g_fact_variants.n; out[1] = g_fact_aliases.n; }
void nvk_shader_test_alias_probe(uint64_t out[3]) {
    out[0] = atomic_load(&g_n_alias_probe); out[1] = atomic_load(&g_n_alias_nofile); out[2] = atomic_load(&g_n_alias_badfile);
}

// ---- 编译被拒时的上下文日志（#999；只加日志、不改任何行为）----
// 1) 每次被拒（图形阶段现场编译）打一行「拒绝原因 + 程序键」，会话内最多 REJECT_LINES_MAX 行：TRANSLATION_DIAGNOSTIC 这类拒收消息里没有程序键，
//    靠这一行对到具体程序。程序键 = 各阶段键的十六进制按阶段顺序连起来，与发给编译器的 requestId 是同一个字符串。
// 2) 拒收是「image 句柄没有同字直接事实」（消息里带 [kind=image word=N …]）时，各记一个具名计数并打一行 image_fact_reject。
//    消息里的常量缓冲槽号（「texture handle from cbuf slot N is not implemented」的 N）是 2（c2 驱动句柄表）时，
//    按这份请求当时记下的原因分类：
//    image_fact_unbound         图像槽没绑句柄（池第 0 项也没登记快照）
//    image_fact_no_texture      槽里有句柄，但这个贴图号没登记快照
//    image_fact_no_fact         登记了，但格式 / 目标出不了编译事实
//    image_fact_given           事实给了、编译器仍然拒（说明「缺这个事实」的读法不对，要换方向查）
//    image_fact_word_unexpected 字不在 72..86 的偶数里，或消息里的阶段不在这份程序里
//    槽号不是 2 时，word 是那一槽自己的字偏移，与 c2 图像句柄表的字 72 + 2×槽不是同一个坐标系，不拿它去查上面的记录，单独一类：
//    image_fact_cbuf_other      其它常量缓冲槽的 image 句柄；行里 cbuf=<槽号>、slot=-1
// 所有 image_fact_reject 行都带 cbuf=<槽号>。计数的含义是「被拒的编译次数」：同一份程序身份被拒后按身份缓存（fe->failed），只记第一次的原因，
// 不是逐绘制的分布。
static void reject_context(const struct work_snap *s, const char *reason, const char *message) {
    char key[RP_PROG_STAGES * 16 + 1] = "", line[400];
    int o = 0;
    for (int st = 0; st < s->nst; st++) if (s->stages & (1u << st))
        for (int b = 0; b < 8; b++) o += snprintf(key + o, sizeof key - (size_t)o, "%02x", s->keys[st][b]);
    g_reject_total++;
    if (g_reject_lines < REJECT_LINES_MAX) {
        g_reject_lines++;
        snprintf(line, sizeof line, "texture_pool_reject_program reason=%.79s stages=%d key=%s", reason, s->nst, key);
        nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", line);
    }
    const char *img = strstr(message, "[kind=image ");
    if (!img || strcmp(reason, "cbuf_handle_unsupported")) return;
    const int st = !strncmp(message, "vs:", 3) ? 0 : !strncmp(message, "fs:", 3) ? 1 : !strncmp(message, "gs:", 3) ? 2 : -1;   // 消息以阶段名开头
    // 常量缓冲槽号：只有 2 才是 c2 图像句柄表；槽号带高 16 位的打包值照原样记，不是 2 就不是 c2（没解出数字得 0，也不是 c2）。
    static const char slot_text[] = "texture handle from cbuf slot ";
    const char *cs = strstr(message, slot_text);
    const unsigned long cbuf = cs ? strtoul(cs + sizeof slot_text - 1, NULL, 10) : 0;
    const int c2 = cbuf == 2;
    const char *w = strstr(img, " word=");
    const unsigned long word = w ? strtoul(w + 6, NULL, 10) : 0;
    const int slot = c2 && w && word >= 72 && word <= 86 && !(word & 1) ? (int)((word - 72) / 2) : -1;   // 字 72 + 2×槽（仅 c2）
    const struct img_miss *m = st >= 0 && st < s->nst && slot >= 0 ? &s->f.img[st][slot] : NULL;
    const char *name = !c2 ? "image_fact_cbuf_other" : !m ? "image_fact_word_unexpected" : m->why == IMGF_UNBOUND ? "image_fact_unbound" :
                       m->why == IMGF_NO_TEXTURE ? "image_fact_no_texture" : m->why == IMGF_NO_FACT ? "image_fact_no_fact" : "image_fact_given";
    nvn_unimpl("shader", name, NULL);
    g_img_reject_total++;
    if (g_img_reject_lines >= REJECT_LINES_MAX) return;
    g_img_reject_lines++;
    int n = snprintf(line, sizeof line, "image_fact_reject reason=%s stage=%s cbuf=%lu slot=%d word=%lu key=%s", name + strlen("image_fact_"),
                     st == 0 ? "vs" : st == 1 ? "fs" : st == 2 ? "gs" : "?", cbuf, slot, word, key);
    if (m && n > 0 && (size_t)n < sizeof line) {
        n += snprintf(line + n, sizeof line - (size_t)n, " handle=0x%x texture=%d", (unsigned)m->handle, (int)m->id);
        if ((m->why == IMGF_NO_FACT || m->why == IMGF_GIVEN) && (size_t)n < sizeof line)
            snprintf(line + n, sizeof line - (size_t)n, " format=0x%x target=%u layers=%u", (unsigned)m->fmt, (unsigned)m->target, (unsigned)m->layers);
    }
    nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", line);
}

enum live_status { LIVE_OK, LIVE_REJECTED, LIVE_ABORT };
uint64_t nvk_shader_live_compile_total(void) { return atomic_load_explicit(&g_n_compiled,memory_order_relaxed); }

static enum live_status live_compile(uint64_t session, uint64_t generation, const char *json, size_t len,
                                     const uint8_t identity[32], unsigned stages, struct s2a_compile_outcome *oc,
                                     enum nvn_lf_event reason, int bg) {
    if (!shader_compile_admit()) {
        nvn_unimpl("shader", "compile_stopped", NULL);
        return LIVE_ABORT;
    }
    if (g_texpool_diag && !bg) g_pool_attempts++;   // 池诊断计数只在提交线程上加（非原子）
    const uint64_t trace = diag_begin(identity, stages, !bg);
#if NVN_LONGFRAME_DIAG
    const int measure = !bg && nvn_longframe_on();   // 长帧记账只记提交线程上的现编（后台那份不占帧）
    const int section = measure ? nvn_longframe_begin(reason, 0) : 0;
    const uint64_t start = measure ? now_ns() : 0;
#else
    (void)reason;
#endif
    const int ran = s2a_compile_request_execute(session, generation, json, len, oc);
    const int ok = !ran && oc->bytes && oc->bytes_len;
#if NVN_LONGFRAME_DIAG
    if (measure) {
        const uint64_t elapsed = now_ns() - start;
        nvn_longframe_end(section);
        nvn_longframe_note(reason, elapsed, !ok);
    }
#endif
    diag_end(trace, ok);
    return ok ? LIVE_OK : LIVE_REJECTED;
}

#ifdef S2A_ANDROID_DEBUG_ENV
// 一次发布完整请求与身份原文；内容摘要让宿主核对重编的输出，排除传输字段的影响。
static int capture_warm_request(const struct work_snap *s, const char *json, size_t len,
                                const uint8_t *result, size_t result_len) {
    struct s2a_jv content;
    if (s2a_jv_obj_find((struct s2a_jv){(const char *)result, result_len}, "content", &content)) return -1;
    const char *root = nvn_plat_dir(NVN_PLAT_DIR_CACHE);
    char dir[1024], path[sizeof dir + 75], tmp[sizeof dir + 24], hex[65];
    if (!root || !*root || snprintf(dir, sizeof dir, "%s/warm-nowindow-capture", root) >= (int)sizeof dir) return -1;
    if (mkdir(dir, 0700) && errno != EEXIST) return -1;
    s2a_sha256_hex(s->identity, hex);
    snprintf(path, sizeof path, "%s/%s.request", dir, hex);
    snprintf(tmp, sizeof tmp, "%s/.capture-XXXXXX", dir);
    int fd = mkstemp(tmp);
    if (fd < 0) return -1;
    FILE *out = fdopen(fd, "wb");
    if (!out) { close(fd); unlink(tmp); return -1; }
    uint8_t header[76] = "S2AWREQ1";
    for (int i = 0; i < 4; ++i) header[8+i] = (uint8_t)(s->preimage_len >> (8*i));
    sha256(content.p, content.n, header + 12);
    s2a_sha256 hash;
    s2a_sha256_init(&hash);
    s2a_sha256_update(&hash, header, 44);
    s2a_sha256_update(&hash, s->preimage, s->preimage_len);
    s2a_sha256_update(&hash, json, len);
    s2a_sha256_final(&hash, header + 44);
    int ok = fwrite(header, 1, sizeof header, out) == sizeof header &&
             fwrite(s->preimage, 1, s->preimage_len, out) == s->preimage_len &&
             fwrite(json, 1, len, out) == len;
    if (fclose(out) || !ok || rename(tmp, path)) { unlink(tmp); return -1; }
    return 0;
}
#endif
static int lib_check_outputs(const struct entry *e, uint32_t writes, const char *const types[8], int report) {
    if (e->outputs_unknown && writes) {
        if (report) nvn_unimpl("shader", "lib_output_numeric_unproven", NULL);
        return 0;
    }
    uint32_t written = writes & e->outputs.components;
    for (unsigned location = 0; written; location++, written >>= 4) {
        if (!(written & 15)) continue;
        unsigned bit = 1u << location;
        const char *declared = e->outputs.uint_locations & bit ? "Uint" :
                               e->outputs.sint_locations & bit ? "Sint" : "Float";
        const char *required = types[location];
        if (!required || strcmp(declared, required)) {
            if (report) nvn_unimpl("shader", "lib_output_numeric_mismatch", NULL);
            return 0;
        }
    }
    return 1;
}

static int lib_outputs_ok(const struct entry *e, const struct facts *f, int report) {
    return lib_check_outputs(e, f->color_writes, f->gfx.fragment_output_types, report);
}

static int warm_outputs_ok(const struct entry *e, const struct nvk_warm_draw *draw, uint32_t writes) {
    const char *types[8];
    for (unsigned i = 0; i < 8; i++) {
        unsigned bit = 1u << i;
        types[i] = draw->unknown_slots & bit ? NULL : draw->uint_slots & bit ? "Uint" :
                   draw->sint_slots & bit ? "Sint" : "Float";
    }
    return lib_check_outputs(e, writes, types, 0);
}

// Compare ordinary textures and texel buffers to the request, separately from descriptor arrays.
// 1 = 相符（记 numeric_checked）；0 = 证出不符；-1 = 证不出（缺声明 / 缺事实 / 坐标不认）。一项证不出不挡后面的项：后面证出不符照样是 0。
// 计算阶段的存储图像也核：出包时没有图像格式事实，没写具体格式的一律按浮点声明；实绑整数图时，小整数按位当浮点写是非规格化数，
//   写出来的值靠不住（光照剔除 / 间接参数这类整数缓冲全靠它）。声明了具体格式的（原子操作的 R32ui 一类）由派发处按声明建视图，不在这里判。
//   图形阶段的请求不带图像槽事实，照旧不看。
static int lib_sampled_numeric_stage(struct entry *e, const struct s2a_compile_texture_src *tex, int ntex, int cs_slot) {
    if (!e->prog.lib_sourced || e->numeric_checked) return 1;
    const struct rp_prog *p = &e->prog;
    int unproven = 0;
    for (int st = 0; st < RP_PROG_STAGES; st++) {
        for (uint32_t i = 0; i < p->nent[st]; i++) {
            const nvn_gpu_layout_ent *b = &rp_prog_ent(p, st)[i];
            if (b->count != 1) continue;
            uint32_t word;
            int bank = -1;
            if (b->src_kind == NVN_RB_IMG && p->is_compute) {
                if (rp_prog_difmt(p, st)[i]) continue;
                if (b->src_reg >= 8) goto unproven;
                word = 72 + 2 * b->src_reg;
            } else if (b->src_kind != NVN_RB_TEX && b->src_kind != NVN_RB_TBUF &&
                       b->src_kind != NVN_RB_TEXU && b->src_kind != NVN_RB_TBUFU) continue;
            else if (!sampled_fact_coord(p, b, &bank, &word)) goto unproven;
            if (!rp_prog_dtt(p, st)[i]) goto unproven;
            const char *format = NULL;
            for (int j = 0; j < ntex; j++) {
                const struct s2a_compile_texture_src *t = &tex[j];
                if (t->handle == word && t->cbuf_slot == bank && !strcmp(t->stage, ubo_st_name(p->is_compute ? cs_slot : st))) {
                    if (format && strcmp(format, t->format)) goto unproven;
                    format = t->format;
                }
            }
            const uint8_t cls = lp_sampled_num_class(format);
            if (!cls) goto unproven;
            const uint8_t declared = rp_prog_dcls(p, st)[i];
            if (cls != (declared == 3 ? 1 : declared + 1)) {
                nvn_unimpl("shader", "lib_sampled_numeric_mismatch", NULL);
                return 0;
            }
            continue;
unproven:
            unproven = 1;
        }
    }
    if (unproven) return -1;
    e->numeric_checked = 1;
    return 1;
}

static int lib_sampled_numeric(struct entry *e, const struct s2a_compile_texture_src *tex, int ntex) {
    return lib_sampled_numeric_stage(e, tex, ntex, 5);
}

static int lib_sampled_numeric_ok(struct entry *e, const struct facts *f) {
    const int rc = lib_sampled_numeric(e, f->tex, f->ntex);
    if (rc < 0) nvn_unimpl("shader", "lib_sampled_numeric_unproven", NULL);
    return rc == 1;
}

// [提交] 只吃快照：离线库 → 跨局缓存 → 现场编译 → parse + 建后端着色器。
//   mode（推演取库的后台线程 peek_fetch_one 用后两种）：
//     WR_FG       提交线程：照旧，取不到库就当场现编；被拒按编译器报缺学坐标、发布失败项。
//     WR_BG_LIB   后台：只走前三样、不现编，取不到返回 NULL；这一段与预热带 warm_work_run 同样在后台可做。
//     WR_BG_LIVE  后台：库取不到就在本线程现编（翻译器入口可并发：编译请求的在途槽按线程分，11-21 f5e7be7df 起多槽跑过）。
//                 被编译器拒收时不学坐标、不报红、不发布失败项，返回 NULL：撤回认领后由提交线程照旧自己编、自己学（学坐标的表只有提交线程写）。
// 仅真实编译器拒收生成 failed entry；Stop 不作永久失败缓存。
static struct entry *work_run(const struct work_snap *s, enum nvn_lf_event lf_reason, struct prog_epoch_diag *diag, int mode) {
    uint8_t *bytes = NULL; size_t len = 0; char why[256] = "";
#ifdef S2A_ANDROID_DEBUG_ENV
    char *capture_json = NULL;
    size_t capture_len = 0;
#endif
    uint8_t rsha[32]; int have_res = 0;   // 结果摘要（跨局缓存读到的已校验摘要 / 现编结果现算的）：挂在 entry 上给结果合并用，离线库 / 预编库来的不挂
    const char *root = getenv("S2A_SHADER_REVISION_ROOT"), *cdir = getenv("S2A_DIRECT_CACHE_DIR");
    if (root && s->pc.profile_hash && s->pc.profile_hash[0] && !nvn_plat_flag("no_offline", 0)) {
        struct s2a_offline_request oq = {0};
        memcpy(oq.identity, s->identity, 32);
        oq.direct_abi = (uint32_t)s->pc.direct_abi;
        oq.profile_hash = s->pc.profile_hash;
        oq.profile_declared = s->pc.offline_profile_available;
        struct s2a_offline_program op = {0};
        if (s2a_offline_library_fetch(root, &oq, &op, why, sizeof why) == S2A_OFFLINE_HIT) {
            bytes = op.bytes; len = op.len;
            atomic_fetch_add_explicit(&g_n_offline, 1, memory_order_relaxed);
        }
    }
    if (!bytes && cdir && !nvn_plat_flag("no_disk_cache", 0) &&
        s2a_program_cache_load(cdir, s->identity, &bytes, &len, rsha, why, sizeof why) == 0) {
        atomic_fetch_add_explicit(&g_n_cache, 1, memory_order_relaxed);
        have_res = 1;
    }
    // 变换反馈开着（s->tf_on）不取出包预编库：库按阶段键取，库里程序出包时不知道捕获状态、顶点前末阶段不声明 Xfb；捕获开着时
    //   绑这种管线开始捕获是非法调用（VUID-vkCmdBeginTransformFeedbackEXT-None-04128），Adreno 830 原厂驱动崩在录制线程。
    //   真机 010074F013262000：没声明 Xfb 的笔 4096 笔全是出包预编、现场编 0。现场编译带着 transform_feedback_enabled，编出的程序声明 Xfb；
    //   离线库 / 跨局缓存按身份摘要查，身份本就含捕获状态，不受影响
    const enum libpack_state lib_state = libpack_state_for_gate(s->lp_gate, s->stages, s->tf_on);
    struct nvk_warm_draw draw;
    struct lp_prepare prep = {0};
    if (!bytes && !s->tf_on) {
        draw = libpack_draw(&s->f);
        lp_diag_add(LP_FG_REQUEST);
    }
    if (!bytes && !s->tf_on && s->f.gfx.has_unaligned_ssbo && (s->stages == 1u || s->stages == 3u) &&
        atomic_load_explicit(&g_libpack_prepare_reuse, memory_order_relaxed) &&
        (!nvn_vk_cold_guard_mode || !nvn_vk_cold_guard_mode())) {
        prep.snap = s;
        prep.options.fixed = 1;
        prep.options.v2 = atomic_load_explicit(&g_lp_prep_v2, memory_order_relaxed);
        prep.options.c0_bound = nvn_plat_flag("nvk_c0_bound", 1) != 0;
        prep.options.fu_reflection = atomic_load_explicit(&g_fu_reflection, memory_order_relaxed);
    }
    if (!bytes && !s->tf_on && !prep.snap) lp_diag_add(LP_FG_UNSUPPORTED);
    if (!bytes && !s->tf_on && libpack_fetch(s->identity, (const uint8_t (*)[8])s->keys, s->stages, NULL,
        lib_state, &draw, draw.attr_types, s->f.color_writes, &s->pc, &bytes, &len, s->tex_pool_n, s->samp_pool_n, prep.snap ? &prep : NULL)) {
        lp_diag_add(LP_FG_HIT);
        struct entry *le = prep.entry;
        if (!le) le = build_graphics(bytes, len, s->views, s->stages, s->identity, LP_BUILD_FG,
                                    prep.revision ? &prep.options : NULL);
        if (le) {
            le->prog.z_raw = !lp_state_zremap(lib_state); le->prog.lib_sourced = 1;
            le->draw = draw;
        }
        free(bytes); bytes = NULL; len = 0;
        const int built = le && !le->failed;
        const int outputs_ok = built && lib_outputs_ok(le, &s->f, 1);
        if (outputs_ok && lib_sampled_numeric_ok(le, &s->f)) {
            lp_diag_add(LP_FG_ADMITTED);
            if (prep.entry) {
                if (diag) diag->v[GPD_CLONE]++;
                atomic_fetch_add_explicit(&g_n_lp_prepared_hit, 1, memory_order_relaxed);
            } else lp_prepared_publish(&prep, le);
            libpack_note_hit(s->identity, "gfx", lib_state);
            // 两道核对都过了才算掩码；发布后由提交线程入事实复用表（resolve_slow 的登记处）
            if (fact_lib_on()) le->fact_ok = (uint8_t)fact_cache_mask_lib(&le->prog, le->fact_mask);
            return le;
        }
        lp_diag_add(!built ? LP_FG_BUILD_REJECT : !outputs_ok ? LP_FG_OUTPUT_REJECT : LP_FG_NUMERIC_REJECT);
        const int transient_fail = (le && le->transient_fail);
        if (le) entry_free(le);
        if (!transient_fail) libpack_mark_bad(s->identity, NULL);
    }
    if (!bytes && mode == WR_BG_LIB) return NULL;   // 推演取库（peek_fetch_one）：只取库，不现编
    if (!bytes) {
        if (mode == WR_FG && rp_peek_on_shader_miss) rp_peek_on_shader_miss();   // 前台即将现编：先往后推演，让后台并行编后续程序与管线
        if (mode == WR_FG) lp_gate_probe(s);   // 只读读数：被状态闸挡下的程序，库里其实有没有（nvk_gate_probe=1 才探）
        // 现场编译只读取已捕获的请求，回到原 owner 处理事实学习和结果发布。
        static _Thread_local struct s2a_compile_request_input in;   // 每线程一份（提交线程 + 推演取库线程各自现编）
        memset(&in, 0, sizeof in);
        in.session = s->pc.session; in.generation = s->pc.generation;
        in.requires_linked_varying_interface = s2a_direct_requires_linked_varying_interface(s->stages);
        in.link_map_diag = mode == WR_FG && in.requires_linked_varying_interface && link_map_diag_want();   // 诊断只在提交线程上做
        in.profile_json = s->pc.profile_json; in.profile_bytes = s->pc.profile_bytes;
        in.direct_abi = (int)s->pc.direct_abi; in.translator_closure = s->pc.translator_closure;
        in.texture_array_length = s->tex_pool_n; in.sampler_array_length = s->samp_pool_n;
        in.transform_feedback_enabled = s->tf_on;
        in.gfx = s->f.gfx;
        memcpy(in.textures, s->f.tex, (size_t)s->f.ntex * sizeof in.textures[0]);
        in.texture_count = s->f.ntex;
        in.handle_table_entries = HANDLE_TABLE_ENTRIES;
        memcpy(in.ubo_bytes, s->f.ubo_bytes, sizeof in.ubo_bytes);
        if (s->stages & 0x18u) {
            const struct s2a_source_entry_view *tes = &s->views[NVN_GPU_SH_TES];
            // NVN1 域着色器控制段存 GL 枚举。布局与 iOS TessCtl.Nvn1 一致。
            uint32_t dom = 0, spacing = 0, winding = 0;
            if (tes->control_bytes >= 0x748) {
                memcpy(&dom, tes->control + 0x738, 4);
                memcpy(&spacing, tes->control + 0x73c, 4);
                memcpy(&winding, tes->control + 0x744, 4);
            }
            in.gfx.tess_mode = 1;   // 与 iOS 一致：缺省三角、等距、逆时针。
            if ((dom == 0x8e7a || dom == 4 || dom == 7) &&
                (spacing == 0x202 || spacing == 0x8e7b || spacing == 0x8e7c) &&
                (winding == 0 || winding == 0x900 || winding == 0x901)) {
                const unsigned domain = dom == 0x8e7a ? 0 : dom == 7 ? 2 : 1;
                // Ryujinx TessSpacing 的顺序为 Equal, FractionalEven, FractionalOdd。
                const unsigned partition = spacing == 0x8e7c ? 1 : spacing == 0x8e7b ? 2 : 0;
                in.gfx.tess_mode = domain | (partition << 4) | (winding == 0x900 ? 0x100 : 0);
            }
            in.gfx.has_tess_mode = 1;
            // 若带 GS，它消费 TES 的输出图元，而非输入装配器的补丁。
            in.gfx.topology = (in.gfx.tess_mode & 3) == 0 ? "Lines" : "Triangles";
        }
        char ident[RP_PROG_STAGES * 16 + 1]; int o = 0;
        for (int st = 0; st < s->nst; st++) {
            if (!(s->stages & (1u << st))) continue;
            struct s2a_compile_stage_src *d = &in.stages[in.stage_count++];
            const uint8_t *code = s->views[st].code; uint32_t nb = s->views[st].code_bytes;
            if (nb > 0x30 && code[0] == 0x78 && code[1] == 0x56 && code[2] == 0x34 && code[3] == 0x12) { code += 0x30; nb -= 0x30; }   // 带 0x30 字节头的代码段
            d->stage = ubo_st_name(st);
            d->code = code; d->code_bytes = nb;
            d->control = s->views[st].control; d->control_bytes = s->views[st].control_bytes;
            d->c1 = s->views[st].c1; d->c1_bytes = s->views[st].c1_bytes;
            d->constant_buffer_use = s->f.ubo_use[st];
            if (!in.gfx.has_tess_mode && s->views[st].control_bytes >= 0x748) { memcpy(&in.gfx.tess_mode, s->views[st].control + 0x744, 4); in.gfx.has_tess_mode = 1; }
            for (int b = 0; b < 8; b++) o += snprintf(ident + o, sizeof ident - (size_t)o, "%02x", s->keys[st][b]);
        }
        in.request_id = ident;
        char *json = NULL; size_t jl = 0; char gaps[1024] = "";
        if (s2a_compile_request_build(&in, &json, &jl, gaps, sizeof gaps)) { red1("request_build_failed", gaps); return NULL; }
        struct s2a_compile_outcome oc; memset(&oc, 0, sizeof oc);
        const uint64_t tc0 = now_ns();
        enum live_status status = live_compile(in.session, in.generation, json, jl, s->identity, s->stages, &oc, lf_reason, mode != WR_FG);
        const uint64_t tc = now_ns() - tc0;
        atomic_fetch_add_explicit(&g_live_ns, tc, memory_order_relaxed);
        if (mode != WR_FG) fu_bg_compiled(tc);   // 逐项耗时：后台现编一份（成败都算）
        else atomic_fetch_add_explicit(&g_fu_fg_live_ns, tc, memory_order_relaxed);   // 提交线程现编（「首遇并行」行的「其中现编」）
#ifdef S2A_ANDROID_DEBUG_ENV
        if (status == LIVE_OK && oc.bytes && s->preimage && mode == WR_FG) {
            capture_json = json;
            capture_len = jl;
            json = NULL;
        }
#endif
        free(json);
        if (status == LIVE_ABORT) {
            s2a_compile_outcome_free(&oc);
            return NULL;
        }
        if (status == LIVE_REJECTED && mode != WR_FG) {   // 后台被拒：交回提交线程自己编、自己学（见上面 mode 注释）
            atomic_fetch_add_explicit(&g_fu_bg_rejected, 1, memory_order_relaxed);
            s2a_compile_outcome_free(&oc);
            return NULL;
        }
        if (status == LIVE_REJECTED) {
            atomic_fetch_add_explicit(&g_n_failed, 1, memory_order_relaxed);
            // 编译器报缺的是用户常量缓冲里的句柄事实、且学到了新坐标：resolve_slow 会带上它当场重编，这次拒绝是学习的一步，
            // 不记成「未接 compile_failed」（不然每份着色器第一次见这类句柄都多几条假红）。学不到 / 重编到上限仍失败的，下一次照常报红。
            const int learned = ubo_need_learn(oc.summary, (const uint8_t (*)[8])s->keys, s->nst, s->stages);
            if (learned) g_ubo_learned = 1;
            else red1("compile_failed", oc.summary);
            compiler_rejected(oc.summary, learned ? NULL : s);   // 学坐标的那一步马上重编，不打上下文；其余被拒打程序键与图像槽原因（只加日志）
            s2a_compile_outcome_free(&oc);
            struct entry *fe = (struct entry *)calloc(1, sizeof *fe);
            if (fe) { fe->failed = 1; memcpy(fe->prog.identity, s->identity, 32); }
            return fe;
        }
        bytes = oc.bytes; len = oc.bytes_len; oc.bytes = NULL;
        s2a_compile_outcome_free(&oc);
        if (in.link_map_diag) link_map_note(bytes, len, ident, s->identity);
        atomic_fetch_add_explicit(&g_n_compiled, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_lp_gate_live[s->lp_gate], 1, memory_order_relaxed);
        if (g_texpool_diag && mode == WR_FG) { g_pool_compiled++; if (g_pool_attempts == 1 || !(g_pool_attempts % 50)) pool_stats("progress"); }
        if (cdir && !nvn_plat_flag("no_disk_cache", 0)) s2a_program_cache_store_async(cdir, s->identity, bytes, len);
        if (alias_on()) { sha256(bytes, len, rsha); have_res = 1; }   // 与缓存文件头里写的是同一个量（整份负载的 SHA-256）
    }
    if (!bytes) return NULL;
    struct entry *e = build(bytes, len, s->views, s->stages, s->identity, 0);
#ifdef S2A_ANDROID_DEBUG_ENV
    if (capture_json && e && !e->failed) {
        int rc = capture_warm_request(s, capture_json, capture_len, bytes, len);
        nvn_plat_log(rc ? NVN_PLAT_LOG_RED : NVN_PLAT_LOG_INFO, "warm",
                     rc ? "非窗口采集失败：无法发布完整请求" : "非窗口采集：普通程序请求已落盘");
    }
    free(capture_json);
#endif
    if (e && !e->failed && have_res && alias_on()) entry_set_res(e, rsha, (uint64_t)len, s->nst);
    // 事实复用（#1187 nvk_shader_fact_cache.h）：结果字节在这里释放，掩码先算好挂在 entry 上（纯函数，后台线程也能算）
    if (e && !e->failed && !(s->stages & 0x18u)) e->fact_ok = (uint8_t)fact_cache_mask(bytes, len, &e->prog, e->fact_mask, &e->fact_probes);
    free(bytes);
    return e;
}
// [后台] 预热带专用：只走离线库 / 跨局缓存（按内容身份读结果字节），不现场编译。
// 预热失败诊断：只打前几条 + 之后每 500 条一条（真机上不刷屏，但足以定位「为什么一条都建不出来」）。
// 失败原因写清是「上下文不可用 / 离线库 miss + 缓存 miss（带 why）/ parse 失败（red1 已有）」。
static void warm_diag(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void warm_diag(const char *fmt, ...) {
    static _Atomic unsigned n;
    unsigned k = atomic_fetch_add(&n, 1);
    if (k >= 8 && (k % 500) != 0) return;
    char b[320];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    nvn_plat_log(NVN_PLAT_LOG_INFO, "warm", b);
}
static struct entry *build_compute(const uint8_t *, size_t, const struct s2a_source_entry_view *, const uint8_t[32], const uint8_t[8], int lib);

static int nowindow_result_matches(const uint8_t *bytes, size_t len, const struct s2a_direct_compile_context *pc) {
    struct s2a_jv content, id, field;
    uint32_t abi;
    char closure[256], profile[96];
    return pc->translator_closure && pc->profile_hash &&
        !s2a_jv_obj_find((struct s2a_jv){(const char *)bytes, len}, "content", &content) &&
        !s2a_jv_obj_find(content, "identity", &id) &&
        !s2a_jv_obj_find(id, "directABI", &field) && !s2a_jv_u32(field, &abi) && abi == (uint32_t)pc->direct_abi &&
        !s2a_jv_obj_find(id, "translatorClosure", &field) && !s2a_jv_str(field, closure, sizeof closure) &&
        !strcmp(closure, pc->translator_closure) &&
        !s2a_jv_obj_find(id, "profileHash", &field) && !s2a_jv_str(field, profile, sizeof profile) &&
        !strcmp(profile, pc->profile_hash);
}

// 某些宿主只链接程序生产者。没有管线清单时仍按无配方路径在首绘核对。
extern int nvk_pipe_warm_color_writes(const uint8_t identity[32], uint32_t stages,
    const struct nvk_warm_draw *draw, uint32_t *writes) __attribute__((weak));

static struct entry *warm_work_run(const struct nvk_prog_rec *rec, int nst) {
    uint8_t *bytes = NULL; size_t len = 0; char why[256] = "";
    struct s2a_direct_compile_context pc;
    memset(&pc, 0, sizeof pc);
    if (s2a_direct_provider_compile_context(&pc)) {
        warm_diag("程序预热：编译上下文不可用（provider 还没发布本局会话），本局预热整体不可用");
        return NULL;
    }
    const char *root = getenv("S2A_SHADER_REVISION_ROOT"), *cdir = getenv("S2A_DIRECT_CACHE_DIR");
    if (root && pc.profile_hash && pc.profile_hash[0] && !nvn_plat_flag("no_offline", 0)) {
        struct s2a_offline_request oq = {0};
        memcpy(oq.identity, rec->identity, 32);
        oq.direct_abi = pc.direct_abi;
        oq.profile_hash = pc.profile_hash;
        oq.profile_declared = pc.offline_profile_available;
        struct s2a_offline_program op = {0};
        if (s2a_offline_library_fetch(root, &oq, &op, why, sizeof why) == S2A_OFFLINE_HIT) {
            bytes = op.bytes; len = op.len;
            atomic_fetch_add_explicit(&g_n_offline, 1, memory_order_relaxed);
        }
    }
    const int had_bytes = bytes != NULL;
    uint8_t rsha[32]; int have_res = 0;   // 同 work_run：跨局缓存读到的已校验结果摘要，挂在 entry 上给结果合并用
    if (!bytes && cdir && !nvn_plat_flag("no_disk_cache", 0) &&
        s2a_program_cache_load(cdir, rec->identity, &bytes, &len, rsha, why, sizeof why) == 0) {
        atomic_fetch_add_explicit(&g_n_cache, 1, memory_order_relaxed);
        have_res = 1;
    }
    // 出包预编库：清单记着每阶段键，预热带直接按键取（新装的游戏第一局没有跨局缓存，靠的就是这一份）
    const int compute = rec->stage_mask == 32u;
    struct s2a_source_entry_view views[RP_PROG_STAGES];
    memset(views, 0, sizeof views);
    for (int st = 0; st < nst && st < NVK_PROG_REC_STAGES; st++) {
        views[st].key = rec->keys[st];   // 拒收 / 合规核对行要靠它打程序键
        if (rec->c1_ok & (1u << st)) { views[st].c1 = rec->c1[st]; views[st].c1_bytes = rec->c1_len[st]; }
    }
    const enum libpack_state lib_state = rec->lp_ok != 2 ? LIBPACK_OTHER_STATE :
        rec->lp_zremap ? (rec->lp_ssbo_window ? LIBPACK_ZREMAP_SSBO_WINDOW : LIBPACK_ZREMAP) :
        rec->lp_ssbo_window ? LIBPACK_SSBO_WINDOW : LIBPACK_ALIGNED;
    uint32_t writes = 0;
    const struct nvk_warm_draw *draw = NULL;
    if (!bytes && !compute && nvk_pipe_warm_color_writes &&
        nvk_pipe_warm_color_writes(rec->identity, rec->stage_mask, &rec->draw, &writes))
        draw = &rec->draw;
    // 随包种子可跨设备。DCC 设备记下的原始 near=-w 库件在本机无 DCC 时留给首用解析。
    const int raw_without_dcc = rec->depth_neg1 && !rec->lp_zremap && !depth_clip_cap();
    if (!bytes && !raw_without_dcc && libpack_fetch(rec->identity, compute ? NULL : (const uint8_t (*)[8])rec->keys,
                                compute ? 0 : rec->stage_mask, compute ? rec->keys[0] : NULL, lib_state, draw,
                                compute ? 0 : rec->draw.attr_types, writes, &pc, &bytes, &len,
                                rec->texture_array_length, rec->sampler_array_length, NULL)) {
        if (!compute) lp_diag_add(LP_WARM_HIT);
        struct entry *le = compute ? build_compute(bytes, len, &views[0], rec->identity, rec->keys[0], 1)
                                   : build(bytes, len, views, rec->stage_mask, rec->identity, LP_BUILD_WARM);
        if (le) {
            if (!compute) le->prog.z_raw = !lp_state_zremap(lib_state);
            le->prog.lib_sourced = 1;
            if (draw) le->draw = *draw;
        }
        free(bytes); bytes = NULL; len = 0;
        if (le && le->transient_fail) {
            /* 临时分配失败不把健康预编库件永久记坏 */
        } else if (le && !le->failed) {
            if (!draw || warm_outputs_ok(le, draw, writes)) {
                if (!compute) lp_diag_add(LP_WARM_ADMITTED);
                libpack_note_hit(rec->identity, compute ? "warm-cs" : "warm-gfx", lib_state);
                return le;
            }
            warm_diag("程序预热：片元输出与配方不相容（身份 %02x%02x%02x%02x…，写掩码 %#x），留给首绘核对",
                      rec->identity[0], rec->identity[1], rec->identity[2], rec->identity[3], writes);
        } else libpack_mark_bad(rec->identity, compute ? rec->keys[0] : NULL);
        if (!compute) lp_diag_add(LP_WARM_REJECT);
        if (le) entry_free(le);
    }
    int nowindow_seed = 0;
    if (!bytes && !compute && nvk_warm_nowindow_enabled()) {
        char cohort[1024], dir[sizeof cohort + sizeof "/nowindow"];
        if (nvk_prog_warm_seed_dir(cohort, sizeof cohort) == 1) {
            snprintf(dir, sizeof dir, "%s/nowindow", cohort);
            if (!s2a_program_cache_load_installed(dir, rec->identity, &bytes, &len, rsha, why, sizeof why)) {
                if (nowindow_result_matches(bytes, len, &pc)) {
                    have_res = 1;
                    nowindow_seed = 1;
                } else {
                    free(bytes);
                    bytes = NULL;
                    snprintf(why, sizeof why, "非窗口种子结果的闭包、profile 或 ABI 不符");
                }
            }
        }
    }
    if (!bytes) {
        warm_diag("程序预热：结果字节取不到（身份 %02x%02x%02x%02x…，离线库 %s，跨局缓存 %s「%s」，缓存目录 %s）",
                  rec->identity[0], rec->identity[1], rec->identity[2], rec->identity[3],
                  had_bytes ? "命中" : "未命中",
                  cdir ? "查了" : "没有目录",
                  why[0] ? why : "无",
                  cdir ? cdir : "(null)");
        return NULL;
    }
    // c1 随清单落盘（开局 source_store 是空的）：views 在上面按清单填好、传给 build()，逐位与真实解析一致。
    struct entry *e = compute ? build_compute(bytes, len, &views[0], rec->identity, rec->keys[0], 0) : build(bytes, len, views, rec->stage_mask, rec->identity, 0);
    if (nowindow_seed && (!e || e->failed)) {
        // 补件的字节过了读入核对、build() 却失败（缺阶段 / 绑定号超 16 位 / 贴图缓冲类型未证…）：不发布。发布出去的失败项会让前台对这个身份直接返回失败、
        //   不再现编，这局里这份程序的绘制全被跳过；丢掉它，让调用方 inflight_abort，留给前台现编。
        if (e) entry_free(e);
        free(bytes);
        char msg[112];
        snprintf(msg, sizeof msg, "非窗口种子程序建失败，不发布、留给前台现编 %02x%02x%02x%02x",
                 rec->identity[0], rec->identity[1], rec->identity[2], rec->identity[3]);
        nvn_plat_log(NVN_PLAT_LOG_INFO, "warm", msg);
        return NULL;
    }
    if (nowindow_seed && e && !e->failed) {
        e->nowindow_seed = 1;
        char msg[96];
        snprintf(msg, sizeof msg, "非窗口种子程序建成 %02x%02x%02x%02x", rec->identity[0], rec->identity[1], rec->identity[2], rec->identity[3]);
        nvn_plat_log(NVN_PLAT_LOG_INFO, "warm", msg);
    }
    if (!compute && e && !e->failed && have_res && alias_on()) entry_set_res(e, rsha, (uint64_t)len, nst);
    // 结果合并命中时前台要把事实复用（#1187）登记到这份程序上，登记要用「编译器实际读了哪些绑定事实」的掩码：
    // 前台自己建的（work_run）本来就算好了，预热带建的也要算（纯函数，后台线程能算）。关着开关时保持原样不算。
    // 事实复用掩码 / 探查（纯函数，后台能算）：前台结果合并命中时要它，预热发布的程序登记进复用表也要它（fact_warm_note）。
    if (e && !e->failed && !e->prog.lib_sourced && compute) e->fact_ok = (uint8_t)fact_cache_mask(bytes, len, &e->prog, e->fact_mask, &e->fact_probes);
    if (!compute && e && !e->failed && !(rec->stage_mask & 0x18u)) e->fact_ok = (uint8_t)fact_cache_mask(bytes, len, &e->prog, e->fact_mask, &e->fact_probes);
    free(bytes);
    return e;
}
static int stage_nst(uint32_t mask) { return mask == 32u ? 1 : s2a_direct_graphics_stage_span(mask); }

// 快路径：输入跟上一次取程序时一样，就还是那个程序。下面的摘要盖住 fill_facts 与身份用到的全部回放状态
// （游戏每笔绘制前都会重绑贴图 / 缓冲，绑的东西对编译来说通常没变；不走快路径时每笔要重填事实、编码身份、算一次 SHA-256）。
// 调试开关 nvk_resolve_check=1：命中后仍走一遍慢路径核对，不一致报红。
// 表是「4096 个桶 × 4 路」而不是只记上一次：相邻两笔常在两三种材质之间来回换，只记一项时每次都落空；同桶 4 路让
// 几种材质共存，桶内轮转淘汰（桶内热点不超过 4 个时就与 LRU 等价）。取不到程序的那次结果不占位：它本来也不会命中，
// 只会把有用的项挤掉（同一份输入再进来时由 g_progs 里的失败项挡掉重复编译）。只在提交线程上用。
// 为什么是 4096 桶（#1146）：一帧里不同的摘要有几百个，散进 512 个桶总有几个桶落进 ≥ 5 个键；4 路装不下 5 个键，
// 而一帧里又周期性地依次访问它们，轮转替换遇上周期访问就是这几个键每次都落空（真机世界场景稳态每窗仍有十来次，每次走一遍慢路径）。
// 桶数加到 4096，同一批键散得开。最近命中的键先查表头，其余键只读一个 64 字节桶。
// 表在会话里第一次存项时按需分配（约 260 KiB），rp_shader_reset 释放：不跑游戏的进程不背这一块。分配不到就不缓存，
// 每笔走慢路径，答案不变。
enum { LAST_BITS = 12, LAST_BUCKETS = 1 << LAST_BITS, LAST_WAYS = 4 };
struct last_ent { uint64_t key; const struct rp_prog *prog; };
struct gfx_source_proof {
    uint64_t epoch;
    struct s2a_source_stamp stamps[RP_PROG_STAGES];
};
static struct last_tab {
    uint64_t session, generation, lib_bad_gen;
    uint64_t hot_key;
    const struct rp_prog *hot_prog;
    struct gfx_source_proof *proofs;  // 按槽附存源证据，保留原快表的 64 字节桶宽
    uint64_t hot_epoch;
    unsigned hot_slot;
    _Alignas(64) struct last_ent e[LAST_BUCKETS][LAST_WAYS];
    uint8_t next[LAST_BUCKETS];
} *g_last_tab;
_Static_assert(sizeof(struct last_ent) == 16, "last table entry");
_Static_assert(sizeof(((struct last_tab *)0)->e[0]) == 64 &&
               offsetof(struct last_tab, e) == 64, "last table bucket alignment");

static const struct rp_prog g_prog_failed_mark;
// lib_entry_retire 发布拒收标记：退役第 n 个（从 0 数）把程序指针写进环的 n % LAST_RETIRED 格，再把代号推到 n + 1（同在 g_progs_mu 里）。
// 快表发现代号变了，只摘掉指向这几个程序的项（定点清）；落后超过一环（格子已被覆盖）才整表清。
// 为什么不一律整表清：真机一局出库拒收几百次（开局 2 秒内上百次，之后每秒 0.5–2 次），每次整表清后几百个程序都要各走一遍慢路。
// 被退役的程序对象不在会话内释放（转孤儿表，收尾统一回收），所以按指针比对不会撞上复用的地址。
enum { LAST_RETIRED = 64 };
static _Atomic uint64_t g_lib_bad_gen;
static int g_prog_epoch_reval = -1;
static int prog_epoch_reval_on(void) {
    if (g_prog_epoch_reval < 0) g_prog_epoch_reval = nvn_plat_flag("nvk_prog_epoch_reval", 1) != 0;
    return g_prog_epoch_reval;
}
static void last_tab_free(struct last_tab *t) {
    if (!t) return;
    free(t->proofs);
    free(t);
}
static const struct rp_prog *g_retired[LAST_RETIRED];   // g_progs_mu 保护
static uint64_t g_last_full, g_last_spot, g_last_spot_dropped;   // 读数：整表清 / 定点清次数 / 定点清摘掉的项（提交线程独占）

static __attribute__((noinline, cold)) const struct rp_prog *last_tab_reset(
        struct last_tab *t, uint64_t session, uint64_t generation, uint64_t bad_gen) {
    g_last_full++;
    memset(t->e, 0, sizeof t->e);
    memset(t->next, 0, sizeof t->next);
    t->hot_prog = NULL;
    if (g_prog_hitch > 0) nvn_hm_clear(&g_prog_diag_seen, NULL);
    t->session = session;
    t->generation = generation;
    t->lib_bad_gen = bad_gen;
    return NULL;
}

// 代号从 t->lib_bad_gen 走到 bad_gen：摘掉指向这期间退役程序的项。环里这段已被覆盖（落后超过一环）就整表清。
static __attribute__((noinline, cold)) void last_tab_retired(struct last_tab *t, uint64_t bad_gen) {
    const uint64_t g0 = t->lib_bad_gen;
    const struct rp_prog *gone[LAST_RETIRED];
    unsigned k = 0;
    int ok = 0;
    if (g0 < bad_gen) {
        pthread_mutex_lock(&g_progs_mu);
        // 这期间又退役的会继续写环：以现在的代号核这段格子还没被覆盖
        if (atomic_load_explicit(&g_lib_bad_gen, memory_order_relaxed) - g0 <= LAST_RETIRED) {
            for (uint64_t n = g0; n < bad_gen && k < LAST_RETIRED; n++) gone[k++] = g_retired[n & (LAST_RETIRED - 1)];
            ok = 1;
        }
        pthread_mutex_unlock(&g_progs_mu);
    }
    if (!ok) { last_tab_reset(t, t->session, t->generation, bad_gen); return; }
    unsigned dropped = 0;
    for (unsigned b = 0; b < LAST_BUCKETS; b++)
        for (unsigned w = 0; w < LAST_WAYS; w++) {
            const struct rp_prog *p = t->e[b][w].prog;
            if (!p) continue;
            for (unsigned i = 0; i < k; i++)
                if (p == gone[i]) { t->e[b][w].prog = NULL; dropped++; break; }
        }
    for (unsigned i = 0; i < k && t->hot_prog; i++)
        if (t->hot_prog == gone[i]) t->hot_prog = NULL;
    t->lib_bad_gen = bad_gen;
    g_last_spot++;
    g_last_spot_dropped += dropped;
}

static const struct rp_prog *last_find(uint64_t key, uint64_t session, uint64_t generation, uint64_t bad_gen) {
    struct last_tab *t = g_last_tab;
    if (!t) return NULL;
    if (t->session != session || t->generation != generation)
        return last_tab_reset(t, session, generation, bad_gen);
    if (t->lib_bad_gen != bad_gen) last_tab_retired(t, bad_gen);
    if (t->hot_prog && t->hot_key == key) return t->hot_prog;
    const unsigned bucket = (key ^ (key >> 32)) & (LAST_BUCKETS - 1);
    struct last_ent *b = t->e[bucket];
    for (int i = 0; i < LAST_WAYS; i++) {
        if (b[i].prog && b[i].key == key) {
            t->hot_key = key;
            t->hot_prog = b[i].prog;
            t->hot_slot = bucket * LAST_WAYS + (unsigned)i;
            t->hot_epoch = t->proofs ? t->proofs[t->hot_slot].epoch : 0;
            return t->hot_prog;
        }
    }
    return NULL;
}

static int last_put(uint64_t key, uint64_t session, uint64_t generation, uint64_t bad_gen0,
                     const struct rp_prog *prog) {
    if (prog && prog != &g_prog_failed_mark) {
        // 与退役写入用同一把锁。命中路径只检查代号，无需读程序或取锁。
        pthread_mutex_lock(&g_progs_mu);
        const int bad = prog->lib_bad;
        pthread_mutex_unlock(&g_progs_mu);
        if (bad) return 0;
    }
    if (atomic_load_explicit(&g_lib_bad_gen, memory_order_acquire) != bad_gen0) return 0;
    struct last_tab *t = g_last_tab;
    if (!t) {
        void *p;
        if (posix_memalign(&p, 64, sizeof *t)) return 0;
        t = p;
        memset(t, 0, sizeof *t);
        t->session = session;
        t->generation = generation;
        t->lib_bad_gen = bad_gen0;
        g_last_tab = t;
    } else if (t->session != session || t->generation != generation) {
        last_tab_reset(t, session, generation, bad_gen0);
    } else if (t->lib_bad_gen != bad_gen0) {
        last_tab_retired(t, bad_gen0);
    }
    const unsigned b = (unsigned)((key ^ (key >> 32)) & (LAST_BUCKETS - 1));
    unsigned w = t->next[b];
    if (t->hot_prog && t->hot_key == key)
        w = t->hot_slot % LAST_WAYS;  // 源版本变化走慢路后覆盖原槽
    else
        t->next[b] = (uint8_t)((w + 1) & (LAST_WAYS - 1));
    if (g_prog_hitch > 0) {
        const struct last_ent *old = &t->e[b][w];
        if (old->prog && old->key != key && nvn_hm_get(&g_prog_diag_seen, &old->key))
            nvn_hm_put(&g_prog_diag_seen, &old->key, (void *)(uintptr_t)PROG_DIAG_EVICTED);
        if (nvn_hm_get(&g_prog_diag_seen, &key))
            nvn_hm_put(&g_prog_diag_seen, &key, (void *)(uintptr_t)PROG_DIAG_SEEN);
    }
    t->e[b][w] = (struct last_ent){key, prog};
    t->hot_key = key;
    t->hot_prog = prog;
    t->hot_slot = b * LAST_WAYS + w;
    t->hot_epoch = 0;
    if (t->proofs) t->proofs[t->hot_slot].epoch = 0;
    return 1;
}
// 失败也走快路：同一摘要 = 同一编译请求 = 同一身份（成功那条快路靠的就是这一点），而身份的失败项一经发布就不再被替换
//   （progs_publish 先到先得；只有出库拒收 lib_bad 例外，失败项不是出库件）。所以慢路判定「这份身份是已发布的失败项、
//   且这次没学到新的常量缓冲坐标」之后，把这个标记存进快表：之后同摘要的每笔直接取不到，不再每笔重做事实收集、身份编码、
//   SHA-256 和查表。学到坐标会进摘要（ubo_fact_sig）、换键，不撞这个标记。
//   起因：真机进 3D 后一批程序因池表被拒编，之后每笔都走一遍慢路才发现是失败项。
static int g_failed_perm;   // 慢路最近一次返回 -1 是不是「已发布的失败项、不会再变」（提交线程独占；慢路入口清零）
// 快路读数（平台件读不到回放核心的 rp_perf）：开关 nvk_shader_cache_log=1 时每 4096 次取程序打一行，真机 A/B 看命中率
// 与两条路的平均耗时。计时只在开关打开时做（此时那点 clock_gettime 相对 3.5µs 可忽略）。
static uint64_t g_cache_calls, g_cache_hits, g_cache_misses, g_cache_hit_ns, g_cache_miss_ns, g_sig_recomp;
static uint64_t g_mark_calls, g_mark_hits, g_mark_misses, g_mark_hit_ns, g_mark_miss_ns, g_mark_sig;   // 上一窗读数：打的是每 4096 次这一窗，不累加
static int g_cache_log = -1;
static uint64_t now_ns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec; }
static void cache_log(void) {
    const uint64_t calls = g_cache_calls - g_mark_calls, hits = g_cache_hits - g_mark_hits, misses = g_cache_misses - g_mark_misses;
    const uint64_t hit_ns = g_cache_hit_ns - g_mark_hit_ns, miss_ns = g_cache_miss_ns - g_mark_miss_ns;
    char line[288];
    // sig = 这一窗重算组合槽事实摘要的次数（每个它 = 32 次随机访存 + 一次取锁）：它不随笔数涨就说明摘要缓存命中了。
    snprintf(line, sizeof line, "shader_cache window calls=%llu hits=%llu misses=%llu hit_permille=%llu sig=%llu hit_ns=%llu miss_ns=%llu"
        " tab_full=%llu tab_spot=%llu tab_spot_dropped=%llu retired=%llu",
        (unsigned long long)calls, (unsigned long long)hits, (unsigned long long)misses,
        (unsigned long long)(calls ? hits * 1000 / calls : 0), (unsigned long long)(g_sig_recomp - g_mark_sig),
        (unsigned long long)(hits ? hit_ns / hits : 0), (unsigned long long)(misses ? miss_ns / misses : 0),
        (unsigned long long)g_last_full, (unsigned long long)g_last_spot, (unsigned long long)g_last_spot_dropped,
        (unsigned long long)atomic_load_explicit(&g_lib_bad_gen, memory_order_relaxed));   // 后四项是会话累计
    nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", line);
    g_mark_calls = g_cache_calls; g_mark_hits = g_cache_hits; g_mark_misses = g_cache_misses;
    g_mark_hit_ns = g_cache_hit_ns; g_mark_miss_ns = g_cache_miss_ns; g_mark_sig = g_sig_recomp;
}
// 计算程序快路的读数（同一个开关 nvk_shader_cache_log=1；单独计数，因为图形一帧上千次、计算一帧二十来次）：
// 每 256 次计算取程序（约十来帧）打一行：命中 / 未命中次数与两条路各自的平均耗时。
static uint64_t g_cs_hits, g_cs_misses, g_cs_hit_ns, g_cs_miss_ns;
static uint64_t g_mark_cs_hits, g_mark_cs_misses, g_mark_cs_hit_ns, g_mark_cs_miss_ns;
static int cache_log_on(void) { if (g_cache_log < 0) g_cache_log = nvn_plat_flag("nvk_shader_cache_log", 0); return g_cache_log; }
static void cs_cache_log(void) {
    const uint64_t hits = g_cs_hits - g_mark_cs_hits, misses = g_cs_misses - g_mark_cs_misses;
    const uint64_t hit_ns = g_cs_hit_ns - g_mark_cs_hit_ns, miss_ns = g_cs_miss_ns - g_mark_cs_miss_ns;
    char line[160];
    snprintf(line, sizeof line, "shader_cache_cs window calls=%llu hits=%llu misses=%llu hit_ns=%llu miss_ns=%llu",
        (unsigned long long)(hits + misses), (unsigned long long)hits, (unsigned long long)misses,
        (unsigned long long)(hits ? hit_ns / hits : 0), (unsigned long long)(misses ? miss_ns / misses : 0));
    nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", line);
    g_mark_cs_hits = g_cs_hits; g_mark_cs_misses = g_cs_misses; g_mark_cs_hit_ns = g_cs_hit_ns; g_mark_cs_miss_ns = g_cs_miss_ns;
}
uint64_t nvk_shader_cs_fast_hits(void) { return g_cs_hits; }   // 读数出口：计算快路累计命中次数（单测用；会话清空时归零）
uint64_t nvk_shader_gfx_fast_hits(void) { return g_cache_hits; }   // 读数出口：图形快路累计命中次数（单测用；会话清空时归零）
// 快表的单测出口：键由测试自己造（用来钉「同一旧桶里的 5 个键能不能共存」），session / generation 固定为 1；allocated 说明表现在有没有分配
// （会话外 / 收尾后应当没有）。
int nvk_shader_last_allocated(void) { return g_last_tab != NULL; }
void nvk_shader_last_test_put(uint64_t key, const struct rp_prog *prog) {
    last_put(key, 1, 1, atomic_load_explicit(&g_lib_bad_gen, memory_order_acquire), prog);
}
const struct rp_prog *nvk_shader_last_test_find(uint64_t key) {
    return last_find(key, 1, 1, atomic_load_explicit(&g_lib_bad_gen, memory_order_acquire));
}
void nvk_shader_last_test_drop(void) { struct last_tab *t = g_last_tab; g_last_tab = NULL; last_tab_free(t); }   // 单测：丢掉快表，让下一次取程序走慢路（量身份计算本身）
// 阶段键一律经核心导出接口取（rp_shader_stage_key）：没绑定 / 键缺失给全 0，不读可能过期的核心内部分量。
//   _of：取给定的那份状态（推演用自己那份）；不带后缀的取回放状态 rp_S
static const uint8_t *stage_key_of(const struct rp_state *S, unsigned st) {
    static uint8_t k[RP_PROG_STAGES][8], kc[8];
    if (st == 5) {   // 计算阶段不在 rp_shader_stage_key 的图形范围（0..4）里：直接读核心状态里的键（同 shader_resolve_compute 的 skey_ok 判据），没绑定给全 0
        if (S->skey_ok >> 5 & 1) memcpy(kc, S->skey[5], 8); else memset(kc, 0, 8);
        return kc;
    }
    unsigned i = st < RP_PROG_STAGES ? st : 0u;
    if (!rp_shader_stage_key_of(S, st, k[i])) memset(k[i], 0, 8);
    return k[i];
}
static const uint8_t *stage_key(unsigned st) { return stage_key_of(&rp_S, st); }

// 推演（rp_shader_peek）自己的摘要备忘：按内容对（句柄逐个混成 64 位摘要 + 登记表代号 + 池起点容量），不按槽的代号——
//   下面三份回放备忘里分离槽那份只比代号（rp_tex_sep_gen 跟着 rp_S 走），换一份状态会配错；三份也都不许被推演写坏（换出回放的热项）。
//   推演一次走几百上千笔、材质来回换，单格备忘留不住：每类 256 格直接映射。只比 64 位摘要不逐个比句柄：撞了只会推错一条配方（白建），
//   不影响回放（回放照旧自己取程序）。只在提交线程上用
enum { PEEK_SIG_N = 256 };
struct peek_sig { uint64_t key, sig; };
static struct peek_sig g_peek_comb[PEEK_SIG_N], g_peek_sep[PEEK_SIG_N], g_peek_high[PEEK_SIG_N];
static uint64_t peek_fact_sig(struct peek_sig *tab, const uint64_t *h, int n, const struct rp_state *S) {
    uint64_t k = 1469598103934665603ull ^ rp_tex_reg_gen();
    k = (k ^ (uint64_t)(uint32_t)S->tex_base) * 1099511628211ull; k = (k ^ (uint64_t)(uint32_t)S->tex_pool_n) * 1099511628211ull; k = (k ^ (uint64_t)n) * 1099511628211ull;
    for (int i = 0; i < n; i++) { k ^= h[i]; k *= 1099511628211ull; }
    k |= 1;
    struct peek_sig *e = &tab[(k ^ (k >> 29)) & (PEEK_SIG_N - 1)];
    if (e->key != k) { e->sig = rp_tex_fact_sig(h, n, S->tex_base, S->tex_pool_n); e->key = k; }
    return e->sig;
}
// 分离贴图槽（每阶段 128 格）的编译事实摘要，带缓存。这条路每笔绘制都走：每次都把两个阶段各 128 格扫一遍的话，
// 一款每帧 1480 笔的游戏「取程序」从 2.6 涨到 3.7 毫秒 / 帧（真机直接计时）。摘要只取决于这 128 格的句柄和它们在
// 贴图登记表里的内容，所以槽的代号（rp_tex_sep_gen）、登记表的代号（rp_tex_reg_gen）、池的起点和大小都没变时用上次的。
// 代号先读、再算：算的中途登记表变了，下次代号对不上会重算，不会把旧摘要配到新代号上。只在提交线程上用。
static uint64_t sep_fact_sig(const struct rp_state *S, int st) {
    if (S != &rp_S) return peek_fact_sig(g_peek_sep, &S->tex[st][128], 128, S);
    static struct { uint64_t sg, rg, sig; int base, pn, ok; } c[6];   // 0..2 图形阶段，5 计算阶段
    const uint64_t sg = rp_tex_sep_gen[st], rg = rp_tex_reg_gen();
    if (c[st].ok && c[st].sg == sg && c[st].rg == rg && c[st].base == (int)rp_S.tex_base && c[st].pn == (int)rp_S.tex_pool_n) return c[st].sig;
    c[st].sig = rp_tex_fact_sig(&rp_S.tex[st][128], 128, rp_S.tex_base, rp_S.tex_pool_n);
    c[st].sg = sg; c[st].rg = rg; c[st].base = (int)rp_S.tex_base; c[st].pn = (int)rp_S.tex_pool_n; c[st].ok = 1;
    return c[st].sig;
}

// 组合贴图槽（每阶段 0..31 格）的编译事实摘要，带缓存（做法同上一条）：input_sig 每笔绘制都要这一份，
// 不缓存的话一笔要逐槽查一遍登记表 —— 两个阶段共 64 次随机访存 + 两次取锁，一帧 1114 笔就是 7 万次。
// 摘要只取决于这 32 格的句柄、它们在登记表里的内容（登记 / 注销 / 清空会推进 rp_tex_reg_gen）、池的起点和大小：
// 句柄逐个记下，代号与起点容量都对得上就沿用上次算的。代号先读、再比句柄：算的中途登记表变了，下次代号对不上
// 会重算，不会把旧摘要配到新代号上。只在提交线程上用。
struct comb_sig { uint64_t h[32], rg, sig; int base, pn; uint8_t ok; };
static struct comb_sig g_comb_sig[6];   // 0..2 图形阶段，5 计算阶段
static int handles_equal(const uint64_t *a, const uint64_t *b, int n) {
    uint64_t diff = 0;
    for (int i = 0; i < n; i++) diff |= a[i] ^ b[i];
    return diff == 0;
}
static uint64_t combined_fact_sig(const struct rp_state *S, int st) {
    if (S != &rp_S) return peek_fact_sig(g_peek_comb, S->tex[st], 32, S);
    struct comb_sig *c = &g_comb_sig[st];
    const uint64_t rg = rp_tex_reg_gen();
    if (c->ok && c->rg == rg && c->base == (int)rp_S.tex_base && c->pn == (int)rp_S.tex_pool_n &&
        handles_equal(c->h, rp_S.tex[st], 32)) return c->sig;
    g_sig_recomp++;
    c->sig = rp_tex_fact_sig(rp_S.tex[st], 32, rp_S.tex_base, rp_S.tex_pool_n);
    memcpy(c->h, rp_S.tex[st], sizeof c->h);
    c->rg = rg; c->base = (int)rp_S.tex_base; c->pn = (int)rp_S.tex_pool_n; c->ok = 1;
    return c->sig;
}
// 缓存有效高槽的事实摘要；被 image 遮住的 tex 变化不改变编译输入。
static struct { uint64_t handles[8], rg, sig; int base, pn; uint8_t ok; } g_high_sig[RP_PROG_STAGES];
static struct { uint64_t rg, sig; int base, pn, ok; } g_high_zero_sig;
static uint64_t graphics_high_fact_sig(const struct rp_state *S, int st) {
    if (S != &rp_S) { uint64_t handles[8]; graphics_high_handles(S, st, handles); return peek_fact_sig(g_peek_high, handles, 8, S); }
    uint64_t rg = rp_tex_reg_gen();
    uint64_t any = 0;
    for (int slot = 0; slot < 8; slot++) any |= rp_S.img[st][slot] | rp_S.tex[st][32 + slot];
    if (!any) {
        if (!g_high_zero_sig.ok || g_high_zero_sig.rg != rg || g_high_zero_sig.base != (int)rp_S.tex_base ||
            g_high_zero_sig.pn != (int)rp_S.tex_pool_n) {
            // 句柄 0 仍指向池起点的贴图。生成和失效条件与普通高槽相同，答案可供各阶段共用。
            static const uint64_t zero[8];
            g_sig_recomp++;
            g_high_zero_sig.sig = rp_tex_fact_sig(zero, 8, rp_S.tex_base, rp_S.tex_pool_n);
            g_high_zero_sig.rg = rg; g_high_zero_sig.base = (int)rp_S.tex_base;
            g_high_zero_sig.pn = (int)rp_S.tex_pool_n; g_high_zero_sig.ok = 1;
        }
        return g_high_zero_sig.sig;
    }
    uint64_t handles[8]; graphics_high_handles(S, st, handles);
    if (!g_high_sig[st].ok || g_high_sig[st].rg != rg || g_high_sig[st].base != (int)rp_S.tex_base ||
        g_high_sig[st].pn != (int)rp_S.tex_pool_n || !handles_equal(g_high_sig[st].handles, handles, 8)) {
        g_sig_recomp++;
        g_high_sig[st].sig = rp_tex_fact_sig(handles, 8, rp_S.tex_base, rp_S.tex_pool_n);
        memcpy(g_high_sig[st].handles, handles, sizeof handles);
        g_high_sig[st].rg = rg; g_high_sig[st].base = (int)rp_S.tex_base;
        g_high_sig[st].pn = (int)rp_S.tex_pool_n; g_high_sig[st].ok = 1;
    }
    return g_high_sig[st].sig;
}

// 单测出口（android/tests/nvk_shader_peek_test.c）：给定状态下第 st 阶段的贴图事实摘要。kind 0 组合槽、1 分离槽、2 高槽
uint64_t nvk_shader_fact_sig_test(const struct rp_state *S, int kind, int st);
uint64_t nvk_shader_fact_sig_test(const struct rp_state *S, int kind, int st) {
    return kind == 0 ? combined_fact_sig(S, st) : kind == 1 ? sep_fact_sig(S, st) : graphics_high_fact_sig(S, st);
}
// MIX(0) 只乘一次。合并连续空位，保留原摘要的位值与字段顺序。
#define SIG_P UINT64_C(1099511628211)
#define SIG_P2 (SIG_P * SIG_P)
#define SIG_P4 (SIG_P2 * SIG_P2)
#define SIG_P8 (SIG_P4 * SIG_P4)
static const uint64_t sig_zero_run[17] = {
    1, SIG_P, SIG_P2, SIG_P2 * SIG_P,
    SIG_P4, SIG_P4 * SIG_P, SIG_P4 * SIG_P2, SIG_P4 * SIG_P2 * SIG_P,
    SIG_P8, SIG_P8 * SIG_P, SIG_P8 * SIG_P2, SIG_P8 * SIG_P2 * SIG_P,
    SIG_P8 * SIG_P4, SIG_P8 * SIG_P4 * SIG_P, SIG_P8 * SIG_P4 * SIG_P2,
    SIG_P8 * SIG_P4 * SIG_P2 * SIG_P, SIG_P8 * SIG_P8,
};
#undef SIG_P8
#undef SIG_P4
#undef SIG_P2
// with_tex_facts=0：不混入贴图槽事实——只给「身份粒度」诊断当分组键用（同一份着色器 = 同一组）。
static uint64_t input_sig(const struct rp_state *S, const struct rp_shader_req *q, const struct s2a_direct_compile_context *pc,
                          uint32_t stages, const uint64_t stage_keys[RP_PROG_STAGES], int with_tex_facts, int canon) {
    uint64_t h = 1469598103934665603ull;
    #define MIX(v) do { h ^= (uint64_t)(v); h *= SIG_P; } while (0)
    // 来源登记冲突会毒化短键并推进代际；命中快表前也必须失效。旧路让来源代际换键；
    //   代际复核（prog_epoch_reval_on）开着时用同一输入键找到槽，再单独验证绑定阶段的源代际。
    MIX(prog_epoch_reval_on() ? 0 : s2a_source_epoch());
    MIX(stages);
    if (canon) {
        MIX(adv_blend_fact(S, q)); MIX(q->rt_count);
        MIX(gfx_color_writes(S, q));
        MIX(nvk_warm_topology(q->prim) | ((q->prim == 0x7u) << 4));
        unsigned types = 0;
        for (int i = 0; i < q->rt_count && i < 8; i++)
            types |= num_type_code(q->rt_format[i], 0) << (2 * i);
        MIX(types);
    } else {
        MIX(S->chmask.mask); MIX(q->prim); MIX(adv_blend_fact(S, q)); MIX(q->rt_count);
        MIX(q->rt_format[0]);
        uint32_t other_rt = 0;
        for (int i = 1; i < 8; i++) other_rt |= q->rt_format[i];
        if (!other_rt) h *= sig_zero_run[7];
        else for (int i = 1; i < 8; i++) MIX(q->rt_format[i]);
    }
    for (uint32_t active = stages; active; active &= active - 1) MIX(stage_keys[__builtin_ctz(active)]);
    const unsigned alpha = S->color.alpha_func;
    MIX(canon && (alpha == 0 || alpha >= 8) ? 8 : alpha); { uint32_t ar; float r = S->color.alpha_func >= 1 && S->color.alpha_func <= 7 ? S->alpha_ref : 0.0f; memcpy(&ar, &r, 4); MIX(ar); }
    MIX(S->ms.a2c ? 1 : 0); MIX(S->ms.a2c_dither ? 1 : 0);
    MIX(graphics_dual_source_blend(S));
    MIX(rp_depth_zero()); MIX(pc->shader_draw_parameters);
    { int any = 0, un = 0;
      const int unused = gfx_ssbo_align(S, q, pc, stage_nst(stages), 0, &any, &un);
      MIX(any); MIX(un | (unused << 1)); MIX(pc->storage_buffer_offset_alignment); }   // 真对齐与未用槽放行可能选用不同程序
    if (canon) {
        uint64_t types = 0;
        for (int i = 0; i < S->nattr && i < NVN_VATTR_MAX && i < 32; i++)
            types |= (uint64_t)num_type_code(S->attr[i].fmt, 1) << (2 * i);
        MIX(types);
    } else {
        MIX(S->nattr);
        const int nattr = S->nattr < 0 ? 0 : S->nattr > 16 ? 16 : S->nattr;
        for (int i = 0; i < nattr; i++) MIX(S->attr[i].fmt);
        h *= sig_zero_run[16 - nattr];
        for (int i = 16; i < S->nattr && i < NVN_VATTR_MAX; i++) MIX(S->attr[i].fmt);   // NVN2 的 16..31 槽只在用到时进键：n ≤ 16 的旧键不变
    }
    for (uint32_t active = stages; active; active &= active - 1) {
        const int st = __builtin_ctz(active);
        uint32_t m = 0;
        const uint16_t lm = ubo_len_mask(S, st);
        for (int i = 0; i < 16; i++) if (S->ubo[st][i].size) {
            m |= 1u << i;
            if (lm >> i & 1u) MIX(ubo_len_bytes(S, st, i));   // 学过要句柄数组长度的槽：绑定字节数进请求 / 身份，摘要同口径（见 ubo_len_mask）
        }
        MIX(m);
    }
    MIX(S->tex_pool_n); MIX(S->samp_pool_n); MIX(S->tf_on); MIX(S->tex_base);
    if (with_tex_facts) {
        MIX(combined_fact_sig(S, 0));
        if (!canon || (stages & 2u)) MIX(combined_fact_sig(S, 1));
        MIX(sep_fact_sig(S, 0));
        if (!canon || (stages & 2u)) MIX(sep_fact_sig(S, 1));
        // 几何阶段（VS|FS|GS）在重场景里极少出现，不进上面那张小表：直接算这 32 格的摘要（省下每次比 32 个句柄）。
        for (int st = 2; st < RP_PROG_STAGES; st++) if (stages & (1u << st)) {
            MIX(rp_tex_fact_sig(S->tex[st], 32, S->tex_base, S->tex_pool_n));
            MIX(sep_fact_sig(S, st));
        }
        for (uint32_t active = stages; active; active &= active - 1) {
            const int st = __builtin_ctz(active);
            MIX(graphics_high_fact_sig(S, st));
        }
        if (g_ubo_need_n)
            for (uint32_t active = stages; active; active &= active - 1) MIX(ubo_fact_sig(S, __builtin_ctz(active)));
    }
    #undef MIX
    return h;
}
#undef SIG_P
static int resolve_slow(const struct rp_shader_req *q, const struct rp_prog **out, const struct s2a_direct_compile_context *pcp,
                        uint32_t stages, int nst, uint64_t group, struct gfx_source_proof *proof, struct prog_epoch_diag *diag, int canon);

// ---------- 身份粒度诊断（开关 nvk_ident_diag，缺省 0；调试包里 debug.s2a.nvk_ident_diag=1 打开；只读计数，不改变任何语义） ----------
// 要回答的问题：同一份着色器（阶段键 + gfx 块 + 池级事实 + cbo 使用位，「同一组」）在本局被拆成了多少份
// 程序身份？拆出来的每一份都要单独读盘/解析/编译，所以「身份数 / 组数」就是重复量。删诊断时整块删掉。
// 缺省 0 的原因（#1328）：玩家包里 nvn_plat_flag 恒返回缺省值，缺省 1 就意味着玩家包每笔绘制多算一遍 input_sig（分组键）、
// 慢路径多记账、每 5 秒多打一行日志；「续 36」那轮测量已经出了结论（身份粒度不是主因），不该再留在玩家包的热路径上。
static int g_ident_diag = -1;
enum { IDG_SLOTS = 1024, IDG_SET = 16384 };
static struct { uint64_t key; uint32_t compiles, loads; } g_idg[IDG_SLOTS];
static uint64_t g_idg_set[IDG_SET];          // 身份集合（sha 折叠成 64 位；0 = 空）
static uint64_t g_idg_groups, g_idg_idents, g_idg_resolves, g_idg_compiles, g_idg_loads, g_idg_multi;
static uint64_t g_idg_last_ns;
static int idg_on(void) { if (g_ident_diag < 0) g_ident_diag = nvn_plat_flag("nvk_ident_diag", 0); return g_ident_diag; }
static void idg_work(uint64_t group, int compiled) {
    if (!group) return;
    if (compiled) g_idg_compiles++; else g_idg_loads++;
    unsigned s = (unsigned)((group ^ (group >> 32)) & (IDG_SLOTS - 1));
    for (unsigned k = 0; k < 8; k++) {
        unsigned idx = (s + k) & (IDG_SLOTS - 1);
        if (g_idg[idx].key == group) {
            if (compiled) { if (g_idg[idx].compiles == 1) g_idg_multi++; g_idg[idx].compiles++; } else g_idg[idx].loads++;
            return;
        }
        if (!g_idg[idx].key) { g_idg[idx].key = group; g_idg_groups++; if (compiled) g_idg[idx].compiles++; else g_idg[idx].loads++; return; }
    }
}
// 这份身份第一次被用到（不管它后来是预热命中、读盘还是现场编）：算进「身份数 / 组数」。
static void idg_note_ident(uint64_t group, const uint8_t sha[32]) {
    if (!group) return;
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < 32; i++) { h ^= sha[i]; h *= 1099511628211ull; }
    h |= 1ull;
    g_idg_resolves++;
    unsigned s = (unsigned)((h ^ (h >> 32)) & (IDG_SET - 1));
    for (unsigned k = 0; k < 8; k++) {
        unsigned idx = (s + k) & (IDG_SET - 1);
        if (g_idg_set[idx] == h) break;
        if (!g_idg_set[idx]) { g_idg_set[idx] = h; g_idg_idents++; break; }
    }
    // 分组也要先登记（第一份身份出现时组可能是新的）
    s = (unsigned)((group ^ (group >> 32)) & (IDG_SLOTS - 1));
    for (unsigned k = 0; k < 8; k++) {
        unsigned idx = (s + k) & (IDG_SLOTS - 1);
        if (g_idg[idx].key == group) return;
        if (!g_idg[idx].key) { g_idg[idx].key = group; g_idg_groups++; return; }
    }
}
static void idg_log(void) {
    if (!idg_on()) return;
    const uint64_t now = now_ns();
    if (!g_idg_last_ns) { g_idg_last_ns = now; return; }
    if (now - g_idg_last_ns < 5000000000ull) return;
    g_idg_last_ns = now;
    char b[256];
    snprintf(b, sizeof b, "身份粒度：组 %llu、身份 %llu（身份/组 %llu‰）、慢路 %llu（读盘 %llu / 现场编 %llu）、编译≥2 的组 %llu",
             (unsigned long long)g_idg_groups, (unsigned long long)g_idg_idents,
             (unsigned long long)(g_idg_groups ? g_idg_idents * 1000 / g_idg_groups : 0),
             (unsigned long long)g_idg_resolves, (unsigned long long)g_idg_loads,
             (unsigned long long)g_idg_compiles, (unsigned long long)g_idg_multi);
    nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", b);
}
// 用例钩子（#1328，宿主单测 nvk_shader_prog_lease_test.c 用）：返回身份粒度诊断此刻开没开；force_log 非 0 时先把
// 「上次打日志的时刻」拨到很早，再调一次 idg_log——诊断开着就会立刻打一行「身份粒度」，缺省（关）一行都不打。
// 平台替身的 nvn_plat_flag 取缺省值，所以读到的就是玩家包的状态。
int nvk_shader_ident_diag_test(int force_log);
int nvk_shader_ident_diag_test(int force_log) {
    if (force_log) { g_idg_last_ns = 1; idg_log(); }
    return idg_on();
}

static int shader_resolve_graphics(const struct rp_shader_req *q, const struct rp_prog **out) {
    *out = NULL;
    if (g_cache_log < 0) g_cache_log = nvn_plat_flag("nvk_shader_cache_log", 0);   // 只读一次：平台开关在进程内不变
    const uint64_t t0 = g_cache_log ? now_ns() : 0;
    uint32_t stages = rp_shader_graphics_stages();
    const int nst = s2a_direct_graphics_stage_span(stages);
    if (!nst) { char nm[32]; snprintf(nm, sizeof nm, "stages_%#x_not_vs_fs", stages); nvn_unimpl("shader", nm, NULL); return -1; }
    if (stages & 0x1cu) {
        nvn_gpu_caps caps = {0}; nvn_gpu_caps_get(&caps);
        if ((stages & 4u) && !(caps.caps & NVN_GPU_CAP_GEOMETRY)) { nvn_unimpl("shader", "geometry_not_enabled", NULL); return -1; }
        if (stages & 0x18u) {
            if (!(caps.caps & NVN_GPU_CAP_TESSELLATION)) { nvn_unimpl("shader", "tessellation_not_enabled", NULL); return -1; }
            if (q->prim != NVN_DRAW_PRIMITIVE_PATCHES) { nvn_unimpl("shader", "tessellation_without_patches_topology", NULL); return -1; }
        } else if (q->prim >= NVN_DRAW_PRIMITIVE_PATCHES || !nvk_warm_topology(q->prim)) {
            nvn_unimpl("shader", "geometry_topology_unimplemented", NULL); return -1;
        }
    }
    uint64_t stage_keys[RP_PROG_STAGES];
    for (uint32_t active = stages; active; active &= active - 1) {
        const unsigned st = (unsigned)__builtin_ctz(active);
        if (!rp_shader_stage_key(st, (uint8_t *)&stage_keys[st])) { nvn_unimpl("shader", "stage_key_missing", NULL); return -1; }
    }
    if (!shader_texture_pool_ready()) return -1;
    struct s2a_direct_compile_context pc; memset(&pc, 0, sizeof pc);
    if (s2a_direct_provider_compile_context(&pc) || !pc.profile_json || !pc.profile_bytes) { nvn_unimpl("shader", "no_compile_context", NULL); return -1; }
    if (g_prog_hitch < 0) g_prog_hitch = nvn_plat_flag("nvk_hitch_log", 0) != 0;
    struct prog_epoch_diag sample, *diag = NULL;
    if (g_prog_hitch) { sample = (struct prog_epoch_diag){0}; diag = &sample; }
    const int reval = prog_epoch_reval_on();
    const uint64_t epoch = reval ? s2a_source_epoch() : 0;
    const int canon = atomic_load_explicit(&g_prog_canon_key, memory_order_relaxed);
    uint64_t key = input_sig(&rp_S, q, &pc, stages, stage_keys, 1, canon);
    uint64_t group = idg_on() ? input_sig(&rp_S, q, &pc, stages, stage_keys, 0, canon) : 0;   // 身份粒度诊断：同一份着色器的分组键
    static int check = -1; if (check < 0) check = nvn_plat_flag("nvk_resolve_check", 0);
    g_cache_calls++;
    const uint64_t bad_gen = atomic_load_explicit(&g_lib_bad_gen, memory_order_acquire);
    const struct rp_prog *hit = last_find(key, pc.session, pc.generation, bad_gen);
    if (diag && !hit) {
        const uintptr_t seen = (uintptr_t)nvn_hm_get(&g_prog_diag_seen, &key);
        if (!seen && g_prog_diag_seen.n < PROG_DIAG_SEEN_LIMIT) {
            diag->v[GPD_FIRST]++;
            nvn_hm_put(&g_prog_diag_seen, &key, (void *)(uintptr_t)PROG_DIAG_SEEN);
        } else if (seen == PROG_DIAG_EVICTED) diag->v[GPD_EVICTED]++;
    }
    if (hit && reval) {
        struct last_tab *t = g_last_tab;
        if (!t->hot_epoch || s2a_source_epoch() != epoch) hit = NULL;
        else if (t->hot_epoch != epoch) {
            struct gfx_source_proof *proof = &t->proofs[t->hot_slot];
            // 失败标记只在原来源代际内有效。
            uint64_t verified = 0;
            const unsigned count = (unsigned)__builtin_popcount(stages);
            unsigned i = 0;
            for (uint32_t active = stages; active && hit != &g_prog_failed_mark; active &= active - 1) {
                uint8_t stage[8];
                if (!rp_shader_stage_key((unsigned)__builtin_ctz(active), stage) ||
                    memcmp(stage, proof->stamps[i].sha, sizeof stage)) break;
                i++;
            }
            if (i != count || s2a_source_stamp_verify(proof->stamps, count, &verified) ||
                verified != epoch || s2a_source_epoch() != verified ||
                atomic_load_explicit(&g_lib_bad_gen, memory_order_acquire) != bad_gen)
                hit = NULL;
            else {
                t->hot_epoch = proof->epoch = verified;
                if (diag) { diag->v[GPD_EPOCH]++; prog_diag_add(diag); }
            }
        }
    }
    if (hit == &g_prog_failed_mark) {   // 已知失败项：本笔取不到（与慢路命中失败项同义）
        *out = NULL;
        if (check) { const struct rp_prog *chk = NULL; if (!resolve_slow(q, &chk, &pc, stages, nst, 0, NULL, NULL, 0)) red1("resolve_fast_path_mismatch", "快路径记的失败项，慢路径取到了程序"); }
        g_cache_hits++;
        if (g_cache_log) { g_cache_hit_ns += now_ns() - t0; if (!(g_cache_calls & 4095)) cache_log(); }
        return -1;
    }
    if (hit) {
        *out = hit;   // 快路径不记 draw_hits：同一份程序会被画几千笔，计数口径是「份数」不是「笔数」
        if (check) { const struct rp_prog *chk = NULL; int rc = resolve_slow(q, &chk, &pc, stages, nst, 0, NULL, NULL, 0); if (rc || chk != hit) red1("resolve_fast_path_mismatch", "快路径给的程序与慢路径不一致"); }
        g_cache_hits++;
        if (g_cache_log) { g_cache_hit_ns += now_ns() - t0; if (!(g_cache_calls & 4095)) cache_log(); }
        return 0;
    }
    struct gfx_source_proof proof = {0};
    const int need_proof = reval || canon || atomic_load_explicit(&g_prog_warm_fast, memory_order_relaxed);
    const uint64_t slow0 = rp_lf_prog_add ? now_ns() : 0;   // 长帧拆账「取程序」只记慢路：快表命中不取时钟（非采样帧不取时钟，#1103）
    int rc = resolve_slow(q, out, &pc, stages, nst, group, need_proof ? &proof : NULL, diag, canon ? 1 + !!check : 0);
    if (rp_lf_prog_add) rp_lf_prog_add(now_ns() - slow0);
    const struct rp_prog *candidate = !rc ? *out : g_failed_perm ? &g_prog_failed_mark : NULL;
    if (candidate && (!reval || (proof.epoch == epoch && s2a_source_epoch() == epoch)) &&
        last_put(key, pc.session, pc.generation, bad_gen, candidate) && reval) {
        struct last_tab *t = g_last_tab;
        if (!t->proofs) t->proofs = calloc(LAST_BUCKETS * LAST_WAYS, sizeof *t->proofs);
        if (t->proofs) {
            t->proofs[t->hot_slot] = proof;
            t->hot_epoch = proof.epoch;
        }
    }
    if (diag) prog_diag_add(diag);
    g_cache_misses++;
    if (g_cache_log) { g_cache_miss_ns += now_ns() - t0; if (!(g_cache_calls & 4095)) cache_log(); }
    return rc;
}

// [提交线程] 前台的结果合并入口：取各阶段的源快照（c1 来自它），再走 alias_try。源快照取不到 / 不完整 = 不合并（后面照旧由现编 / 读盘路径同样处理这件事）。
static struct entry *alias_try_fg(const uint8_t sha[32], const struct s2a_input_identity *id, int nst, int *adopted) {
    if (atomic_load_explicit(&g_lp_prep_v2, memory_order_relaxed) &&
        !atomic_load_explicit(&g_res_ready, memory_order_acquire)) {
        if (adopted) *adopted = 0;
        lp_diag_add(LP_ALIAS_FG_EMPTY);
        return NULL;
    }
    struct s2a_source_entry_view v[RP_PROG_STAGES]; struct alias_key k; int got = 0;
    memset(&k, 0, sizeof k); k.nst = nst;
    for (; got < nst; got++) {
        if (!(id->stage_mask & (1u << got))) continue;
        if (!s2a_source_acquire(id->keys[identity_stage_index(id->stage_mask, got)], &v[got])) break;
        if (!v[got].complete) { s2a_source_release(v[got].ref); break; }
        if (v[got].c1 && v[got].c1_bytes >= NVK_PROG_REC_C1_MIN) { k.c1_ok |= (uint8_t)(1u << got); k.c1[got] = v[got].c1; k.c1_len[got] = v[got].c1_bytes; }   // 与 build() 的 c1 判据同源（整段）
    }
    struct entry *e = got == nst ? alias_try(sha, 0, &k, adopted) : NULL;
    for (int st = 0; st < got; st++) if (id->stage_mask & (1u << st)) s2a_source_release(v[st].ref);
    return e;
}

// [提交线程] 真实用过的身份记进预热清单：uses++，并**把程序对象里真实的 c1 一起记进清单**。
// 这里原先只记身份（没有源快照，就没有 c1）。后果是：只要某份程序第一次是被「已发布对象命中」记进清单的，
// 清单里这条就永远 c1_ok=0；下一局预热按它建出来的程序也 c1_ok=0，而 rp_draw 对带 C1 绑定的绘制
// （火把/粒子等用 BRX 跳表的着色器）直接跳过 → 光消失、画面发黑。程序对象里就有 c1，直接抄过来即可。
// 「已发布命中」与「结果合并命中」（#1355）共用这一份。
// input / input_len：sha 的规范输入原文（清单第一次收这个身份时存它，下一局按当时的翻译器重算身份）。
static void prog_note_use(const uint8_t sha[32], uint32_t stages, int nst, const struct s2a_input_identity *id,
                          const uint8_t *input, size_t input_len, struct entry *e, struct nvk_prog_note_proof *memo,
                          const struct gfx_source_proof *source, struct prog_epoch_diag *diag) {
    const struct rp_prog *prog = &e->prog;
    struct nvk_prog_note_proof *note = memo ? memo : &e->note_proof;
    struct nvk_prog_rec rec; memset(&rec, 0, sizeof rec); memcpy(rec.identity, sha, 32); rec.stage_mask = stages;
    rec.input = input; rec.input_len = (uint32_t)input_len;
    libpack_note_state(&rec, libpack_state_for_gate(libpack_gate_mask(id->gfx), stages, id->transform_feedback_enabled), prog);
    for (int st = 0; st < nst; st++)
        if (stages & (1u << st)) memcpy(rec.keys[st], id->keys[identity_stage_index(stages, st)], 8);
    for (int st = 0; st < nst; st++)
        if (prog->c1_ok & (1u << st)) (void)rec_c1_put(&rec, st, prog->c1[st], prog->c1_len[st]);
    const uint8_t *rep = prog_warm_identity(prog);
    const uint32_t missing = stages & ~rec.c1_ok;
    const int fast = atomic_load_explicit(&g_prog_warm_fast, memory_order_relaxed);
    if (fast && note->version) {
        int stable = !missing || (source && source->epoch && source->epoch == s2a_source_epoch());
        for (uint32_t m = missing; stable && m; m &= m - 1) {
            const unsigned st = (unsigned)__builtin_ctz(m);
            const unsigned i = identity_stage_index(stages, st);
            stable = note->source_c1[st] == source->stamps[i].version;
        }
        rec.alias = memcmp(rep, rec.identity, 32) != 0;
        if (stable && nvk_prog_warm_touch_proven(note, &rec, rep)) {
            if (diag) diag->v[GPD_NOTE_FAST]++;
            return;
        }
    }
    // 程序对象本身也没有 c1（例如它是上一局按残缺清单预热出来的）：这一笔手上正好有源快照，补采一次，
    // 让清单在下一次落盘时被修好（这一局仍会跳过该笔，下一局不再跳）。
    // 源快照钉到记完清单才放：记录里只带指针，清单在 note 里拷自己的副本。
    struct s2a_source_entry_view v[RP_PROG_STAGES]; int held[RP_PROG_STAGES] = {0};
    if ((rec.c1_ok & stages) != stages) {
        for (int st = 0; st < nst && st < RP_PROG_STAGES; st++) {
            if (!(stages & (1u << st)) || (rec.c1_ok & (1u << st))) continue;
            if (s2a_source_acquire(rec.keys[st], &v[st])) {
                held[st] = 1;
                if (v[st].complete) (void)rec_c1_put(&rec, st, v[st].c1, v[st].c1_bytes);
            }
        }
    }
    prog_warm_note(&rec, prog);
    if (fast && (rec.c1_ok & stages) == stages) {
        rec.alias = memcmp(rep, rec.identity, 32) != 0;
        if (nvk_prog_warm_prove(note, &rec, rep)) {
            // acquire 的 ref 与源证明的 version 同源；不保存视图或 C1 指针。
            for (uint32_t m = missing; m; m &= m - 1) {
                const unsigned st = (unsigned)__builtin_ctz(m);
                if (held[st]) note->source_c1[st] = v[st].ref;
            }
        }
    }
    for (int st = 0; st < RP_PROG_STAGES; st++) if (held[st]) s2a_source_release(v[st].ref);
}

// 暖种的 c1 来自清单。采用前把清单带的整段与本笔源快照核对；缺少必需 c1 的种子在发布前已拒收。
static int nowindow_c1_matches(const struct rp_prog *prog, const struct s2a_input_identity *id, int nst) {
    for (int st = 0; st < nst; st++) {
        if (!(prog->c1_ok & (1u << st))) continue;
        struct s2a_source_entry_view src;
        unsigned i = identity_stage_index(id->stage_mask, st);
        if (!s2a_source_acquire(id->keys[i], &src)) return 0;
        const int same = src.complete && !memcmp(src.content_sha, id->source_sha[i], 32) &&
            src.c1 && src.c1_bytes == prog->c1_len[st] && !memcmp(src.c1, prog->c1[st], src.c1_bytes);
        s2a_source_release(src.ref);
        if (!same) return 0;
    }
    return 1;
}

// 槽证明只改了一个编译事实。随包 nowindow 程序及管线仍按旧的保守身份预建，
// 用同一快照恢复该位即可定位整份旧身份。前台先遇、旧种尚未就绪时，照旧走归一身份。
//   旧身份的原文编在自己的缓冲里：调用方的 idbuf 还要留着当前身份的原文（清单记它、采集局记它），不能被这里改写。
static const struct rp_prog *nowindow_for_unused_ssbo(const struct s2a_input_identity *id, const uint8_t sha[32], int nst,
                                                     const struct gfx_source_proof *proof, struct prog_epoch_diag *diag) {
    const uint64_t id_begin = prog_diag_start(diag);
    struct s2a_compile_graphics_src gfx = *id->gfx;
    gfx.unaligned_ssbo = 1;
    struct s2a_input_identity old = *id;
    old.gfx = &gfx;
    static uint8_t oldbuf[S2A_INPUT_IDENTITY_MAX];   // 提交线程独占（同 resolve_candidate 的 idbuf）
    size_t len;
    uint8_t old_sha[32];
    if (s2a_input_identity_encode(&old, oldbuf, sizeof oldbuf, &len)) return NULL;
    sha256(oldbuf, len, old_sha);
    prog_diag_end(diag, GPD_ID, id_begin);

    // 真对齐的请求仍可单独发布归一身份。这个槽情形一旦采用旧种，就保留该选择，避免后来另一次描述命中而换管线。
    const struct rp_prog *alias = nvn_hm_get(&g_fact_aliases, sha);
    uint64_t lock_begin = prog_diag_start(diag);
    pthread_mutex_lock(&g_progs_mu);
    prog_diag_end(diag, GPD_LOCK, lock_begin);
    struct entry *seed = progs_get_locked(old_sha);
    const int reused = seed && seed->nowindow_reused;
    const int eligible = seed && seed->nowindow_seed && !seed->failed && !seed->prog.lib_sourced &&
        !memcmp(seed->prog.identity, old_sha, sizeof old_sha) &&
        (reused || (!progs_get_locked(sha) && !inflight_find_locked(sha) && (!alias || alias->lib_bad)));
    pthread_mutex_unlock(&g_progs_mu);
    if (!eligible || (!reused && !nowindow_c1_matches(&seed->prog, &old, nst))) return NULL;

    int adopted;
    lock_begin = prog_diag_start(diag);
    pthread_mutex_lock(&g_progs_mu);
    prog_diag_end(diag, GPD_LOCK, lock_begin);
    seed->nowindow_reused = 1;
    (void)progs_get_adopted_locked(old_sha, NULL, &adopted);
    pthread_mutex_unlock(&g_progs_mu);
    if (adopted) note_warm_adoption(seed, old_sha);
    if (diag) diag->v[GPD_PUBLISHED]++;
    const uint64_t note_begin = prog_diag_start(diag);
    prog_note_use(old_sha, old.stage_mask, nst, &old, oldbuf, len, seed, NULL, proof, diag);
    prog_diag_end(diag, GPD_NOTE, note_begin);
    return &seed->prog;
}

static struct entry *canon_find(const struct s2a_direct_compile_context *pc, const uint8_t *bytes, size_t n,
                                const struct gfx_source_proof *proof, uint64_t reg, uint64_t bad_gen,
                                uint8_t identity[32], int *adopted, struct nvk_prog_note_proof **memo,
                                struct prog_epoch_diag *diag, int check) {
    const uint64_t hash_begin = prog_diag_start(diag);
    const uint64_t key = canon_digest(bytes, (uint32_t)n);
    prog_diag_end(diag, GPD_ID, hash_begin);
    const uint64_t lock_begin = prog_diag_start(diag);
    struct entry *hit = NULL;
    pthread_mutex_lock(&g_progs_mu);
    prog_diag_end(diag, GPD_LOCK, lock_begin);
    if (proof->epoch && proof->epoch == s2a_source_epoch() && reg == rp_tex_reg_gen() &&
        bad_gen == atomic_load_explicit(&g_lib_bad_gen, memory_order_acquire)) {
        for (struct canon_pub *pub = nvn_hm_get(&g_canon_pub, &key); pub; pub = pub->next) {
            const struct nvk_prog_canon_input *e = pub->input;
            if (e->session != pc->session || e->generation != pc->generation ||
                e->len != n || memcmp(e->bytes, bytes, n)) continue;
            struct entry *p = progs_get_locked(e->identity);
            if (!p || p != pub->entry || p->failed || p->prog.lib_bad) continue;
            if (check) {
                uint8_t expected[32];
                sha256(bytes, n, expected);
                if (memcmp(expected, e->identity, 32)) {
                    red1("resolve_fast_path_mismatch", "规范发布索引与完整输入 SHA 不一致");
                    continue;
                }
            }
            memcpy(identity, e->identity, 32);
            if (memcmp(identity, p->prog.identity, 32)) *memo = &pub->alias_proof;
            hit = progs_get_adopted_locked(identity, NULL, adopted);
            break;
        }
    }
    pthread_mutex_unlock(&g_progs_mu);
    return hit;
}

// [提交线程] 三段式的第二、三段：先查已发布与在途（不重复准备），否则捕获快照 → 工作 → 发布。
static int resolve_candidate(const struct rp_shader_req *q, const struct rp_prog **out, const struct s2a_direct_compile_context *pcp,
                        uint32_t stages, int nst, uint64_t group, struct facts *f, struct gfx_source_proof *proof, struct prog_epoch_diag *diag, int canon) {
    if (proof) proof->epoch = 0;
    struct s2a_direct_compile_context pc = *pcp;
    *out = NULL;
    if (!g_profile.ok || g_profile.session != pc.session || g_profile.generation != pc.generation) {
        sha256(pc.profile_json, pc.profile_bytes, g_profile.sha);
        g_profile.session = pc.session; g_profile.generation = pc.generation; g_profile.ok = 1;
    }
    g_failed_perm = 0;
    const int probe_canon = canon && atomic_load_explicit(&g_canon_pub_n, memory_order_acquire);
    const uint64_t reg = canon ? rp_tex_reg_gen() : 0;
    const uint64_t bad_gen = probe_canon ? atomic_load_explicit(&g_lib_bad_gen, memory_order_acquire) : 0;
    const uint64_t facts_begin = prog_diag_start(diag);
    fill_facts(&rp_S, q, &pc, f, stages, nst, canon, reg);
    prog_diag_end(diag, GPD_FACTS, facts_begin);
    const uint64_t id_begin = prog_diag_start(diag);
    struct s2a_input_identity id; memset(&id, 0, sizeof id);
    id.direct_abi = (int)pc.direct_abi; id.translator_closure = pc.translator_closure; memcpy(id.profile_sha, g_profile.sha, 32);
    id.stage_mask = stages;
    id.requires_linked_varying_interface = s2a_direct_requires_linked_varying_interface(stages);
    unsigned source_count = 0;
    for (int st = 0; st < nst; st++)
        if (stages & (1u << st)) memcpy(id.keys[source_count++], stage_key((unsigned)st), 8);
    if (proof && s2a_source_stamp_read(id.keys, source_count, proof->stamps, &proof->epoch)) {
        nvn_unimpl("shader", "source_snapshot_missing", NULL);
        return -1;
    }
    for (unsigned i = 0; i < source_count; i++) {
        if (proof) {
            memcpy(id.source_sha[i], proof->stamps[i].sha, 32);
            id.source_code_bytes[i] = proof->stamps[i].code_bytes;
            id.source_control_bytes[i] = proof->stamps[i].control_bytes;
        } else if (s2a_source_identity(id.keys[i], id.source_sha[i], &id.source_code_bytes[i], &id.source_control_bytes[i])) {
            nvn_unimpl("shader", "source_snapshot_missing", NULL);
            return -1;
        }
    }
    id.source_present = (uint8_t)((1u << source_count) - 1);
    memcpy(id.ubo_use, f->ubo_use, sizeof id.ubo_use);
    memcpy(id.ubo_bytes, f->ubo_bytes, sizeof f->ubo_bytes);
    id.texture_array_length = (uint32_t)rp_S.tex_pool_n; id.sampler_array_length = (uint32_t)rp_S.samp_pool_n; id.transform_feedback_enabled = rp_S.tf_on;
    id.gfx = &f->gfx; id.textures = f->tex; id.texture_count = f->ntex;
    static uint8_t idbuf[S2A_INPUT_IDENTITY_MAX]; size_t idlen = 0; uint8_t sha[32];
    if (s2a_input_identity_encode(&id, idbuf, sizeof idbuf, &idlen)) { nvn_unimpl("shader", "identity_encode_failed", NULL); return -1; }
    prog_diag_end(diag, GPD_ID, id_begin);
    if (canon > 1) {
        static struct facts ref;
        static uint8_t refbuf[S2A_INPUT_IDENTITY_MAX];
        fill_facts(&rp_S, q, &pc, &ref, stages, nst, 0, 0);
        struct s2a_input_identity ref_id = id;
        memcpy(ref_id.ubo_use, ref.ubo_use, sizeof ref_id.ubo_use);
        memcpy(ref_id.ubo_bytes, ref.ubo_bytes, sizeof ref.ubo_bytes);
        ref_id.gfx = &ref.gfx; ref_id.textures = ref.tex; ref_id.texture_count = ref.ntex;
        size_t ref_len = 0;
        if (s2a_input_identity_encode(&ref_id, refbuf, sizeof refbuf, &ref_len) ||
            ref_len != idlen || memcmp(refbuf, idbuf, idlen) || ref.color_writes != f->color_writes ||
            ref.unused_unaligned_ssbo != f->unused_unaligned_ssbo)
            red1("resolve_fast_path_mismatch", "规范槽位事实与完整快照不一致");
    }
    int e_failed = 0, e_adopted = 0;
    struct nvk_prog_note_proof *memo = NULL;
    struct entry *e = NULL;
    if (probe_canon && proof && !f->unused_unaligned_ssbo) {
        if (diag) diag->v[GPD_CANON_PROBE]++;
        e = canon_find(&pc, idbuf, idlen, proof, reg, bad_gen, sha, &e_adopted, &memo, diag, canon > 1);
        if (diag && e) diag->v[GPD_CANON]++;
    }
    if (!e) {
        const uint64_t hash_begin = prog_diag_start(diag);
        sha256(idbuf, idlen, sha);
        prog_diag_end(diag, GPD_ID, hash_begin);
    }
    idg_note_ident(group, sha);   // 身份粒度诊断：这份身份第一次被用到（group=0 时空转）
    enum nvn_lf_event lf_reason = NVN_LF_CACHE_MISS;
#if NVN_LONGFRAME_DIAG
    if (nvn_longframe_on()) lf_reason = nvn_longframe_identity(stages, id.keys[0], sha);
#endif

    if (f->unused_unaligned_ssbo) {
        *out = nowindow_for_unused_ssbo(&id, sha, nst, proof, diag);
        if (*out) return 0;
    }

    // 1) 已发布：暖索引没有合适候选时，沿用完整身份查询。
    uint64_t lock_begin;
    if (!e) {
        lock_begin = prog_diag_start(diag);
        pthread_mutex_lock(&g_progs_mu);
        prog_diag_end(diag, GPD_LOCK, lock_begin);
        e = progs_get_adopted_locked(sha, &e_failed, &e_adopted);
        pthread_mutex_unlock(&g_progs_mu);
    }
    if (e_adopted) note_warm_adoption(e, sha);   // 预建对象第一次被真实 draw 采用（每份一次）
    if (e && e->prog.lib_bad) e = NULL;   // 绑定核对拒收的出库版：不落命中，下去取现编
    if (e) {
        if (e_failed) { g_failed_perm = 1; return -1; }
        *out = &e->prog;
        if (diag) diag->v[GPD_PUBLISHED]++;
        const uint64_t note_begin = prog_diag_start(diag);
        prog_note_use(sha, stages, nst, &id, idbuf, idlen, e, memo, proof, diag);
        prog_diag_end(diag, GPD_NOTE, note_begin);
        return 0;
    }
    // 1b) 事实复用（#1187）：编译器只读了一部分绑定事实，事实相同的另一份身份可以直接用同一个程序。
    //   别名表与变体表只有提交线程读写（rp_shader_reset 清），不进 g_progs_mu；别名不持有程序，程序只归 g_progs。
    { const struct rp_prog *fa = nvn_hm_get(&g_fact_aliases, sha);
      if (fa && !fa->lib_bad) { *out = fa; return 0; } }
    uint8_t fact_base[32];
    // 基键能算就可复用；形状只约束位置掩码变体（探查变体不看形状，见 nvk_shader_fact_cache.h）。
    const int shape_ok = fact_cache_shape(&id);
    const int reusable = fact_cache_hash(&id, NULL, fact_base);
    if (reusable) fact_warm_drain();   // 预热带发布的程序先登记进变体表（提交线程独占这张表）
    if (reusable && (*out = fact_cache_find(&id, fact_base, shape_ok)) && !(*out)->lib_bad) {
        nvn_hm_put(&g_fact_aliases, sha, (void *)*out);
        atomic_fetch_add_explicit(&g_n_fact, 1, memory_order_relaxed);
        return 0;
    }
    *out = NULL;   // lib_bad 命中不算：落到取库 / 现编链
    // 1c) 结果合并（#1355）：这个身份的缓存文件头里记的结果摘要，已经有常驻程序 → 登记成别名直接用（只读 88 字节头，不读负载、不建后端）。
    if (alias_on()) {
        int a_adopted = 0;
        struct entry *ae = alias_try_fg(sha, &id, nst, &a_adopted);
        if (a_adopted) note_warm_adoption(ae, sha);   // 合并到的正是预热带建的那份：第一次被真实 draw 采用
        if (ae && !ae->prog.lib_bad) {   // 合并到的是绑定核对拒收的出库版：不采用，下去取现编
            *out = &ae->prog;
            // 与下面「正常发布后」同一处登记：合并命中的身份也进事实复用表。否则只靠前台建过的程序登记事实，合并之后前台几乎不建了，
            // 「只差编译器没读的贴图事实」的新身份（盘上没有它的文件）就失去复用、退回现场编（真机一局 3 → 198 次）。
            if (reusable && ae->fact_ok) fact_cache_keep_mask(&id, fact_base, ae->fact_mask, &ae->fact_probes, shape_ok, &ae->prog);
            const uint64_t note_begin = prog_diag_start(diag);
            prog_note_use(sha, stages, nst, &id, idbuf, idlen, ae, NULL, proof, diag);
            prog_diag_end(diag, GPD_NOTE, note_begin);
            prog_tally_log();
            return 0;
        }
    }
    // 2) 同身份在途：等它发布，不重复准备同一份程序。
    struct entry *win = NULL;
    lock_begin = prog_diag_start(diag);
    int w = await_inflight(sha, &win);
    prog_diag_end(diag, GPD_LOCK, lock_begin);
    if (w < 0) return -1;
    if (w > 0 && !(win && win->prog.lib_bad)) {   // 发布的是绑定核对拒收的出库版：不用它，下去认领现编
        if (win->failed) { g_failed_perm = 1; return -1; }
        *out = &win->prog;   // 预建对象的采用计数在 await_inflight 的锁内记（每份一次）
        // 同一处的 c1 记账（原因见 prog_note_use）：预建对象里有 c1 就记进清单。
        const uint64_t note_begin = prog_diag_start(diag);
        { struct nvk_prog_rec rec; memset(&rec, 0, sizeof rec); memcpy(rec.identity, sha, 32); rec.stage_mask = stages;
          rec.input = idbuf; rec.input_len = (uint32_t)idlen;
          libpack_note_state(&rec, libpack_state_for_gate(libpack_gate_mask(&f->gfx), stages, id.transform_feedback_enabled), &win->prog);
          for (int st = 0; st < nst; st++)
              if (stages & (1u << st)) memcpy(rec.keys[st], id.keys[identity_stage_index(stages, st)], 8);
          for (int st = 0; st < nst; st++)
              if (win->prog.c1_ok & (1u << st)) (void)rec_c1_put(&rec, st, win->prog.c1[st], win->prog.c1_len[st]);
          prog_warm_note(&rec, &win->prog); }
        prog_diag_end(diag, GPD_NOTE, note_begin);
        return 0;
    }
    // 3) 本线程接手：认领在途 → 捕获快照（读 rp_S 只在这里）→ 工作 → 发布。
    uint64_t epoch;
    lock_begin = prog_diag_start(diag);
    pthread_mutex_lock(&g_progs_mu);
    prog_diag_end(diag, GPD_LOCK, lock_begin);
    int claim = inflight_claim_locked(sha, 0);
    epoch = g_progs_epoch;
    pthread_mutex_unlock(&g_progs_mu);
    if (claim == 0) {   // 竞态：刚好有人认领了同一身份，回头等它
        for (int attempt = 0; attempt < 3; attempt++) {
            lock_begin = prog_diag_start(diag);
            w = await_inflight(sha, &win);
            prog_diag_end(diag, GPD_LOCK, lock_begin);
            if (w < 0) return -1;                    // 停局
            if (w > 0) {
                if (win && win->prog.lib_bad) { /* 对方发布的是被拒收的出库版：下去认领现编，不返回它 */ }
                else if (win && !win->failed) { *out = &win->prog; return 0; }
                else { g_failed_perm = win && win->failed; return -1; }   // 对方给的是失败项：与本线程自己失败同义
            }
            // 对方撤销了认领却没发布（快照失败 / 停局前中止）：重试认领，认领成功就自己同步做这一笔。
            lock_begin = prog_diag_start(diag);
            pthread_mutex_lock(&g_progs_mu);
            prog_diag_end(diag, GPD_LOCK, lock_begin);
            claim = inflight_claim_locked(sha, 0);
            epoch = g_progs_epoch;
            pthread_mutex_unlock(&g_progs_mu);
            if (claim != 0) break;                   // 1 = 认领成功；-1 = 表满/停局（照旧不认领也做）
        }
        if (claim == 0) return -1;                   // 连续被抢：本笔取不到（与旧行为同义，不跳过语义）
    }
    if (claim < 0 && shader_stopped()) return -1;   // 停局：本笔照旧取不到（不编、不发布）
    int claimed = claim > 0;   // claim < 0 且没停局 = 在途表满：不认领照样做（只丢一次去重机会，不丢绘制）
    // 清单里有这个身份、本局却要自己同步准备：这就是「预热没被采用」的证据（不在清单里的新程序不算）。
    if (nvk_prog_warm_contains(sha)) nvk_prog_warm_stat_draw_miss();
    if (g_texpool_diag) g_pool_programs++;
    struct nvk_prog_rec rec;
    memset(&rec, 0, sizeof rec);
    memcpy(rec.identity, sha, 32);
    rec.stage_mask = stages;
    rec.input = idbuf; rec.input_len = (uint32_t)idlen;
    for (int st = 0; st < nst; st++)
        if (stages & (1u << st)) memcpy(rec.keys[st], id.keys[identity_stage_index(stages, st)], 8);
    struct entry *ne = NULL;
    const uint64_t dg_c0 = atomic_load(&g_n_compiled);
    struct work_snap *snap = snap_capture(f, &id, sha, &pc, stages, nst);
    if (snap) snap->epoch = epoch;
#ifdef S2A_ANDROID_DEBUG_ENV
    if (snap && nvk_warm_capture_enabled()) {
        snap->preimage = malloc(idlen);
        if (snap->preimage) {
            memcpy(snap->preimage, idbuf, idlen);
            snap->preimage_len = idlen;
        } else nvn_plat_log(NVN_PLAT_LOG_RED, "warm", "非窗口采集失败：无法保存身份原文");
    }
#endif
    g_ubo_learned = 0;
    const uint64_t fg0 = snap ? now_ns() : 0;
    if (snap) ne = work_run(snap, lf_reason, diag, WR_FG);
    if (snap) {   // 逐项耗时：提交线程自己取的一份（成败都算）。12-17 trMx2 一次提交 98.6 秒里约 44 秒不在建管线上，拆它
        const uint64_t d = now_ns() - fg0;
        atomic_fetch_add_explicit(&g_fu_fg_n, 1, memory_order_relaxed); atomic_fetch_add_explicit(&g_fu_fg_ns, d, memory_order_relaxed); fu_max(&g_fu_fg_max_ns, d);
        fu_par_note(0);
    }
    if (!snap || !ne) {
        snap_free(snap);
        if (claimed) inflight_abort(sha);
        return -1;
    }
    idg_work(group, atomic_load(&g_n_compiled) > dg_c0);   // 身份粒度诊断：这份身份是现场编出来的还是读盘/离线库拿到的
    idg_log();
    snap_free(snap);
    struct entry *have = NULL;
    int failed = 0;
    int pr = progs_publish(sha, ne, NULL, epoch, &have, &failed);   // 认领在发布里结束（含被拒路径）
    if (pr < 0) { entry_free(ne); return -1; }   // 停局 / 换代：丢弃（发布前后都校验过）
    struct entry *use = pr > 0 ? ne : have;
    if (pr == 0) entry_free(ne);
    // 失败标志在发布锁内读好带出来：发布之后 entry 已归缓存，会话收尾（rp_shader_reset）可能回收它。
    if (failed) {
        // 编译器报缺的是用户常量缓冲里的句柄事实、且刚学到这个坐标：带上它当场重建请求（身份随事实变，不撞上面这份失败项）。
        // 每轮至少多学一个坐标、每份着色器至多 UBO_NEED_COORDS 个，深度有界（facts 是静态的，递归不占大栈）；同一笔绘制就能画出来，不必等下一帧。
        static int depth;
        if (!g_ubo_learned || depth >= UBO_NEED_COORDS) { g_failed_perm = 1; return -1; }
        g_ubo_learned = 0; depth++;
        int rc = resolve_slow(q, out, pcp, stages, nst, group, proof, diag, canon);
        depth--;
        return rc;
    }
    *out = &use->prog;
    if (reusable && use->fact_ok) fact_cache_keep_mask(&id, fact_base, use->fact_mask, &use->fact_probes, shape_ok, &use->prog);
    // c1 整段从发布出去的程序对象抄（它就是按这次快照建的，逐字节一致；对象归缓存、活到会话收尾，快照已经放了）：
    //   预热产品必须与这次真实解析的程序逐位一致（rp_draw 对 c1 不齐直接跳过绘制）。
    const uint64_t note_begin = prog_diag_start(diag);
    for (int st = 0; st < nst; st++)
        if (use->prog.c1_ok & (1u << st)) (void)rec_c1_put(&rec, st, use->prog.c1[st], use->prog.c1_len[st]);
    libpack_note_state(&rec, libpack_state_for_gate(libpack_gate_mask(&f->gfx), stages, id.transform_feedback_enabled), &use->prog);
    prog_warm_note(&rec, &use->prog);   // 真实 resolve 成功：记身份 + uses（含 c1 整段）
    prog_diag_end(diag, GPD_NOTE, note_begin);
    prog_tally_log();
    return 0;
}

static void lib_entry_retire(const struct rp_prog *p) {
    pthread_mutex_lock(&g_progs_mu);
    ((struct rp_prog *)p)->lib_bad = 1;
    g_retired[atomic_load_explicit(&g_lib_bad_gen, memory_order_relaxed) & (LAST_RETIRED - 1)] = p;
    atomic_fetch_add_explicit(&g_lib_bad_gen, 1, memory_order_release);
    pthread_mutex_unlock(&g_progs_mu);
}

// 预热清单没有实绑颜色附件。按实际绘制重取前，只淘汰预热建成的默认模块。
static int resolve_slow(const struct rp_shader_req *q, const struct rp_prog **out, const struct s2a_direct_compile_context *pc,
                        uint32_t stages, int nst, uint64_t group, struct gfx_source_proof *proof, struct prog_epoch_diag *diag, int canon) {
    static struct facts f;   // 提交线程独占；结构大，不放栈上
    int rc = resolve_candidate(q, out, pc, stages, nst, group, &f, proof, diag, canon);
    if (rc || !(*out)->lib_sourced) return rc;
    // entry 的首成员是其拥有的 rp_prog。库件不参与结果别名；事实复用只登记前台取库并核过的库件（fact_cache_mask_lib），
    //   命中后照样在这里按本次事实重核输出（写掩码不在事实复用基键里）。
    struct entry *e = (struct entry *)*out;
    const int retry_warm = e->warm && atomic_load_explicit(&g_libpack_fout_adapt, memory_order_relaxed);
    const int outputs_ok = lib_outputs_ok(e, &f, !retry_warm);
    if (outputs_ok && lib_sampled_numeric_ok(e, &f)) return 0;
    if (!outputs_ok && retry_warm) lib_entry_retire(*out);
    else rp_shader_lib_reject(*out);
    *out = NULL;
    rc = resolve_candidate(q, out, pc, stages, nst, group, &f, proof, diag, canon);
    if (!rc && (*out)->lib_sourced) {
        e = (struct entry *)*out;
        if (lib_outputs_ok(e, &f, 1) && lib_sampled_numeric_ok(e, &f)) return 0;
        rp_shader_lib_reject(*out);
        *out = NULL;
        return -1;
    }
    return rc;
}

// ---------- 计算程序 ----------
// 输入的构造与身份用旧层留下的零件（nvn_vk_compute_request.c：只做输入，不碰设备），结果解析用 nvn_vk_program_parse_compute。
// 存储缓冲三种来源：NVN 存储槽（SBUFP）、别名某个用户 UBO 槽的本体（map 2 / UBOP）、
// 用户 UBO 里 8 字节裸指针（map 3 / UBOA，带字节偏移）。图像、间接派发：记账、取不到。
static struct entry *build_compute_table(const uint8_t *bytes, size_t len, const struct s2a_source_entry_view *src,
                                         const uint8_t identity[32], const uint8_t key[8], int lib, enum nvk_storage_table table) {
    struct entry *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    e->prog.is_compute = 1;
    memcpy(e->prog.identity, identity, 32);
    static _Thread_local struct nvn_vk_compute_program cp; char why[192] = "";
    memset(&cp, 0, sizeof cp);
    int parsed = nvn_vk_program_parse_compute_table(bytes, len, table, &cp, why, sizeof why);
    if (parsed) {
        char note[256]; with_program_key(note, sizeof note, why, key);
        if (parsed == NVK_PROGRAM_ARRAY_UNSUPPORTED) array_unsupported(note); else red1("compute_program_parse_failed", note);
        if (table != NVK_TABLE_CS && parsed != NVK_PROGRAM_ARRAY_UNSUPPORTED) e->transient_fail = 1;
        e->failed = 1; return e;
    }
    e->prog.support_bytes = cp.support_bytes; e->prog.spill_bytes = cp.spill_bytes;
    // 普通 CS 在窄子组上可退回现编。TS/MS 由后端一次判定宽度与改写能力，
    // UNSUPPORTED 经 mesh_load_retry 作为永久拒收发布，OOM 仍可重试。
    const uint32_t host_lanes = table == NVK_TABLE_CS && nvn_vk_subgroup_size ? nvn_vk_subgroup_size() : 0;
    if (host_lanes && host_lanes < 32 && nvn_vk_spirv_native_lanes(cp.stage.spirv, cp.stage.spirv_bytes)) {
        if (lib) e->failed = 1;   // 便携库件按 32 道编、在窄子组上算错：不用，改由本机翻译器按本机宽度编（那边会模拟 32 道）
        else warp_narrow_note(bytes, len, identity, "计算");
    }
    for (int i = 0; i < cp.binding_count && !e->failed; i++) {
        const struct fd_binding *b = &cp.bindings[i];
        if (e->prog.nent[0] == RP_PROG_ENT_MAX) { red1("too_many_bindings", "cs"); e->failed = 1; break; }
        nvn_gpu_layout_ent *le = &e->prog.ent[0][e->prog.nent[0]]; int ok = 0;
        if (binding_over_16bit(b, src && src->key ? src->key : identity, "cs")) { e->failed = 1; break; }
        if (b->kind == 1) {
            const struct nvn_vk_compute_storage *sg = &cp.storage[i];
            if (sg->index < 16) {
                memset(le, 0, sizeof *le); le->set = (uint8_t)b->set; le->binding = (uint16_t)b->binding; le->count = 1;
                le->cls = NVN_GPU_RES_SSBO; le->access = sg->writable ? NVN_GPU_ACC_RW : NVN_GPU_ACC_R;
                if (sg->mapping == NVK_STORAGE_GMEM) {
                    le->src_kind = NVN_RB_GMEM; le->access = NVN_GPU_ACC_RW; ok = 1;
                } else if (sg->mapping == NVK_STORAGE_GMEM_LOG) {
                    le->src_kind = NVN_RB_GMEML; le->access = NVN_GPU_ACC_RW; ok = 1;
                } else if (sg->mapping == NVK_STORAGE_NVN && !sg->offset) {
                    // NVN 存储槽：按槽取地址（核心按 NVN 阶段 5 的存储槽绑定解析）
                    le->src_kind = NVN_RB_SBUFP; le->src_reg = (uint16_t)sg->index; ok = 1;
                } else if (sg->mapping == NVK_STORAGE_UBO_PTR && !sg->offset) {
                    // map 2：这条存储绑定别名「用户 UBO 槽 r 的缓冲本体」，核心按 UBO 槽的地址与长度当 SSBO 绑
                    le->src_kind = NVN_RB_UBOP; le->src_reg = (uint16_t)sg->index; ok = 1;
                } else if (sg->mapping == NVK_STORAGE_UBO_ADDRESS) {
                    // map 3：UBO 槽 r 内偏移 off 处只放一个 8 字节 guest 裸指针；偏移的合法性在绑定侧按 UBO 实际长度核
                    le->src_kind = NVN_RB_UBOA; le->src_reg = (uint16_t)sg->index; le->src_off = sg->offset; ok = 1;
                } else if (sg->mapping == NVK_STORAGE_PUSH && sg->index < NVN2_PUSH_SLOTS && sg->offset + 8 <= NVN2_PUSH_BYTES) {
                    // NVN2 推常量槽 index 内 offset 处的 {地址, 大小}（c[24 + index]，同图形 storage_kind 4）
                    le->src_kind = NVN_RB_SBUFQ; le->src_reg = (uint16_t)sg->index; le->src_off = sg->offset; ok = 1;
                }
            }
        } else ok = layout_ent(b, le);
        if (!ok) { char nm[56], wy[80]; const uint8_t *k = src && src->key ? src->key : identity;
            snprintf(nm, sizeof nm, "compute_binding_kind_%d_slot_%d_map_%d", b->kind, b->slot, b->kind == 1 ? (int)cp.storage[i].mapping : 0);
            with_program_key(wy, sizeof wy, "cs", k);
            red1(nm, wy); e->failed = 1; break; }
        // 贴图字在游戏用户常量缓冲里的类型 3 句柄（#1594 片 10）：同图形阶段，贴图字所在的常量槽 / 偏移和常量采样器来源进程序的 usrc 表（src_reg2 = 表下标），
        //   回放派发时从计算阶段绑的常量缓冲读贴图字（rp_draw.c rp_dispatch）
        if ((le->src_kind == NVN_RB_TEXU || le->src_kind == NVN_RB_TBUFU) && !usrc_put(&e->prog, b, le)) { red1("too_many_uniform_handles", "cs"); e->failed = 1; break; }
        if (le->cls == NVN_GPU_RES_TBUF && le->src_kind != NVN_RB_TBUF && le->src_kind != NVN_RB_TBUFU && !(le->src_kind == NVN_RB_TEXP && le->count > 1)) { red1("texture_buffer_replay_unsupported", "cs"); e->failed = 1; break; }
        le->stages = 1u << NVN_GPU_SH_CS;
        if (b->kind == 2 || b->kind == 3) sampled_decl(&cp.stage, (uint32_t)b->set, (uint32_t)b->binding,   // 3 = 存储图像：数值类与声明格式给回放选视图格式
            &e->prog.dtt[0][e->prog.nent[0]], &e->prog.dcls[0][e->prog.nent[0]], &e->prog.difmt[0][e->prog.nent[0]]);
        if (le->cls == NVN_GPU_RES_TBUF && e->prog.dtt[0][e->prog.nent[0]] != NVN_TEXTURE_TARGET_BUFFER + 1) {
            red1("tbuf_shader_type_unproven", "cs"); e->failed = 1; break;
        }
        if (le->cls == NVN_GPU_RES_IMAGE_TBUF && e->prog.dtt[0][e->prog.nent[0]] != NVN_TEXTURE_TARGET_BUFFER + 1) {
            red1("image_tbuf_shader_type_unproven", "cs"); e->failed = 1; break;
        }
        if (le->src_kind == NVN_RB_TEX && le->src_reg >= 32 && le->src_reg < 40 &&
            le->src_reg2 == UINT16_MAX && le->cls == NVN_GPU_RES_TEX_SAMP && le->count == 1)
            e->prog.sampler_unused[0][e->prog.nent[0]] = (uint8_t)s2a_spirv_sampler_unused(
                (const uint32_t *)cp.stage.spirv, cp.stage.spirv_bytes, (unsigned)b->set, (unsigned)b->binding);
        e->prog.nent[0]++;
    }
    if (!e->failed && table != NVK_TABLE_CS && !mesh_xo_add(&e->prog, NVN_GPU_SH_CS)) {
        red1("mesh_xo_binding", "cs"); e->failed = 1;
    }
    if (!e->failed && !cp.stage.present) { red1("stage_missing_in_result", "cs"); e->failed = 1; }
    if (!e->failed && !t_cs_refl) {   // 只要反射时不装着色器（t_cs_refl）
        nvn_gpu_layout L = {0}; L.ent = e->prog.ent[0]; L.nent = e->prog.nent[0]; L.support_bytes = cp.support_bytes; L.id_src = "s2a-direct-program-v1";
        nvn_gpu_shader_src ss = {0}; ss.stage = NVN_GPU_SH_CS; ss.kind = NVN_GPU_BLOB_SPIRV; ss.blob = cp.stage.spirv; ss.bytes = cp.stage.spirv_bytes; ss.entry = "main"; ss.layout = &L;
        ss.precompiled = (uint8_t)lib;
        ss.mesh_wrapped = table != NVK_TABLE_CS;
        if (key) memcpy(ss.key, key, 8);
        nvn_gpu_err err = {0};
        nvn_gpu_rc lr = nvn_gpu_shader_load(&ss, &e->prog.sh[0], &err);
        if (!nvn_gpu_ok(lr)) {
            red_load(lr, &ss, "compute_shader_load_failed", err.why);
            if (table != NVK_TABLE_CS) e->transient_fail = mesh_load_retry(lr);
            e->failed = 1;
        }
        prog_c1_take(&e->prog, 0, src->c1, src->c1_bytes);
    }
    if (table != NVK_TABLE_CS && cp.stage.images_oom) e->transient_fail = 1;
    nvn_vk_program_free_compute(&cp);
    if (!e->failed && rp_prog_read_mask_update) rp_prog_read_mask_update(&e->prog);   // 布局定了：计算读扫描的位图在这里算一次
    return e;
}

static struct entry *build_compute(const uint8_t *bytes, size_t len, const struct s2a_source_entry_view *src,
                                   const uint8_t identity[32], const uint8_t key[8], int lib) {
    return build_compute_table(bytes, len, src, identity, key, lib, NVK_TABLE_CS);
}

// 计算程序的快路：与图形那条（input_sig + g_last_tab）同一套做法——先算「编译请求的全部输入」的摘要，命中就直接返回上次的 rp_prog*。
// 为什么值得：一款每帧 20 多个计算派发（GPU 剔除 / 后处理）的游戏，每次派发都走完整请求——32 + 128 个组合贴图槽逐槽取快照、
// 建编译请求（含整份 profile 的 JSON 解析与 SHA-256）、算身份、查表，真机上约 130 微秒 / 次、一帧 2.5 毫秒。
// 摘要 = 编译请求真正读的那些输入：来源代际、阶段键、用户常量缓冲「有没有」（掩码）与绑定字节数（不含地址）、存储缓冲地址是否未对齐、
// 贴图池与采样器池的起点与容量、32 个组合槽与 128 个分离槽的编译事实摘要（格式 / 目标 / 深度，不含句柄本身）。
// 之前的键带着每次派发都不同的地址和句柄，再加每帧都推进的贴图登记代号，等于从不命中。
// 摘要只含「会进请求」的输入，所以同一个着色器换了绑定地址、换了同样格式的贴图，请求与身份逐字节不变，直接复用。
// 计算与图形共用 g_last_tab：摘要首项是计算专用的域标记，两边的摘要不会碰；rp_shader_reset 一并释放。
static uint64_t compute_input_sig(const struct rp_state *S, const struct s2a_direct_compile_context *pc) {   // S：回放状态 rp_S，或推演自己那份
    uint64_t h = 1469598103934665603ull;
    #define MIX(v) do { h ^= (uint64_t)(v); h *= 1099511628211ull; } while (0)
    MIX(0xC5C5C5C5C5C5C5C5ull); MIX(s2a_source_epoch());   // 来源登记冲突会毒化短键并推进代际；命中快表前也必须失效。
    { uint64_t k; memcpy(&k, S->skey[5], 8); MIX(k); }
    { uint32_t m = 0; const uint16_t lm = ubo_len_mask(S, 5); for (int i = 0; i < 16; i++) if (S->ubo[5][i].size) {
        m |= 1u << i;
        if (lm >> i & 1u) MIX(ubo_len_bytes(S, 5, i));   // 同图形：只有学过的槽（见 ubo_len_mask）
    } MIX(m); }
    { int un = 0; for (int i = 0; i < 16; i++) if (S->ssbo[5][i].addr && pc->storage_buffer_offset_alignment && S->ssbo[5][i].addr % pc->storage_buffer_offset_alignment) un = 1; MIX(un); MIX(pc->storage_buffer_offset_alignment); }
    MIX(S->tex_pool_n); MIX(S->samp_pool_n); MIX(S->tex_base);
    MIX(combined_fact_sig(S, 5)); MIX(sep_fact_sig(S, 5));
    { uint32_t m = 0; for (int i = 0; i < 8; i++) if (S->img[5][i]) m |= 1u << i; MIX(m); MIX(rp_tex_fact_sig(S->img[5], 8, S->tex_base, S->tex_pool_n)); }   // 图像事实（同请求：只出已绑的槽）
    if (g_ubo_need_n) MIX(ubo_fact_sig(S, 5));   // 句柄在用户常量缓冲里的贴图（见 ubo_need_learn）：学过坐标的计算着色器，句柄指向的贴图换了事实就要换键；没学过任何坐标时一步不多走
    #undef MIX
    return h;
}
static int resolve_compute_slow(const struct rp_prog **out, const struct s2a_direct_compile_context *pcp);
// 慢路最近一次成功取到的计算程序的规范输入原文（请求结构在慢路末尾就释放了；提交线程独占）。快路不带原文：那份程序慢路时已记进清单。
static uint8_t g_cs_input[S2A_INPUT_IDENTITY_MAX];
static size_t g_cs_input_len;
// 记录实际计算程序；按与 libpack 同一口径保留存储缓冲对齐事实。input：规范输入原文（快路 NULL）。
static void compute_warm_note(const struct rp_prog *p, const struct s2a_direct_compile_context *pc, const uint8_t *input, size_t input_len) {
    if (!nvn_plat_flag("nvk_compute_warm", 1)) return;
    struct nvk_prog_rec rec = {0};
    memcpy(rec.identity, p->identity, 32); rec.stage_mask = 32;
    rec.input = input; rec.input_len = (uint32_t)input_len;
    memcpy(rec.keys[0], rp_S.skey[5], 8);
    if (p->c1_ok & 1) (void)rec_c1_put(&rec, 0, p->c1[0], p->c1_len[0]);
    int unaligned = 0;
    for (int i = 0; i < 16; i++)
        if (rp_S.ssbo[5][i].addr && pc->storage_buffer_offset_alignment &&
            rp_S.ssbo[5][i].addr % pc->storage_buffer_offset_alignment) unaligned = 1;
    libpack_note_state(&rec, unaligned ? LIBPACK_SSBO_WINDOW : LIBPACK_ALIGNED, p);
    prog_warm_note(&rec, p);
}
static int shader_resolve_compute(const struct rp_prog **out) {   // 快路在内层；外层 rp_shader_resolve_compute 做停局准入登记（#907）
    *out = NULL;
    if (!(rp_S.skey_ok >> 5 & 1)) { nvn_unimpl("shader", "compute_stage_key_missing", NULL); return -1; }
    if (!shader_texture_pool_ready()) return -1;
    struct s2a_direct_compile_context pc; memset(&pc, 0, sizeof pc);
    if (s2a_direct_provider_compile_context(&pc) || !pc.profile_json || !pc.profile_bytes) { nvn_unimpl("shader", "no_compile_context", NULL); return -1; }
    const int logging = cache_log_on();
    const uint64_t t0 = logging ? now_ns() : 0;
    const uint64_t key = compute_input_sig(&rp_S, &pc);
    static int check = -1, fast = -1;   // 两个调试开关只读一次（平台开关在进程内不变）：nvk_resolve_check 命中时再走慢路对账；nvk_cs_fast=0 关掉快路（真机 A/B 的「对照臂」，缺省开）
    if (check < 0) { check = nvn_plat_flag("nvk_resolve_check", 0); fast = nvn_plat_flag("nvk_cs_fast", 1) != 0; }
    const uint64_t bad_gen = fast ? atomic_load_explicit(&g_lib_bad_gen, memory_order_acquire) : 0;
    const struct rp_prog *hit = fast ? last_find(key, pc.session, pc.generation, bad_gen) : NULL;
    if (hit == &g_prog_failed_mark) {   // 已知失败项：本次取不到（与慢路命中失败项同义）
        if (check) { const struct rp_prog *chk = NULL; if (!resolve_compute_slow(&chk, &pc)) red1("resolve_fast_path_mismatch", "快路径记的失败项，慢路径取到了程序"); }
        g_cs_hits++;
        if (logging) { g_cs_hit_ns += now_ns() - t0; if (!((g_cs_hits + g_cs_misses) & 255)) cs_cache_log(); }
        return -1;
    }
    if (hit) {   // 不清任何状态：调用方只用 *out
        *out = hit;
        compute_warm_note(*out, &pc, NULL, 0);
        if (check) { const struct rp_prog *chk = NULL; int rc = resolve_compute_slow(&chk, &pc); if (rc || chk != hit) red1("resolve_fast_path_mismatch", "快路径给的程序与慢路径不一致"); }
        g_cs_hits++;
        if (logging) { g_cs_hit_ns += now_ns() - t0; if (!((g_cs_hits + g_cs_misses) & 255)) cs_cache_log(); }
        return 0;
    }
    const uint64_t slow0 = rp_lf_prog_add ? now_ns() : 0;   // 同图形：长帧拆账「取程序」只记慢路
    int rc = resolve_compute_slow(out, &pc);
    if (rp_lf_prog_add) rp_lf_prog_add(now_ns() - slow0);
    if (!rc && fast) last_put(key, pc.session, pc.generation, bad_gen, *out);
    else if (rc && fast && g_failed_perm) last_put(key, pc.session, pc.generation, bad_gen, &g_prog_failed_mark);
    if (!rc && *out) compute_warm_note(*out, &pc, g_cs_input_len ? g_cs_input : NULL, g_cs_input_len);
    g_cs_misses++;
    if (logging) { g_cs_miss_ns += now_ns() - t0; if (!((g_cs_hits + g_cs_misses) & 255)) cs_cache_log(); }
    return rc;
}
// 计算请求（resolve_compute_slow 与推演 rp_shader_peek_compute 共用）：状态 S 下这次派发的编译请求（事实 → 规范输入 → 身份）。
//   b：调用方给的存放处（请求里的贴图事实指向它）；rq 用完 nvk_compute_request_release。只读 S 与贴图登记，不记任何读数。0 = 建成
enum { CS_TEX_N = 168 + UBO_NEED_COORDS };   // 168 = 32 组合 + 128 分离 + 8 图像；再留 UBO_NEED_COORDS 项给句柄在用户常量缓冲里的贴图（ubo_need_learn 学到的坐标，每份着色器至多 UBO_NEED_COORDS 个）
struct cs_req_buf { struct s2a_record_dispatch_state st; struct s2a_compile_texture_src tex[CS_TEX_N]; char tfmt[CS_TEX_N][S2A_TEX_FORMAT_MAX], tsmp[CS_TEX_N][S2A_TEX_SAMPLER_MAX]; int ntex; };
static int cs_unaligned(const struct rp_state *S, const struct s2a_direct_compile_context *pc) {
    for (int i = 0; i < 16; i++) if (S->ssbo[5][i].addr && pc->storage_buffer_offset_alignment && S->ssbo[5][i].addr % pc->storage_buffer_offset_alignment) return 1;
    return 0;
}
static int cs_request_build(const struct rp_state *S, const struct s2a_direct_compile_context *pc, struct cs_req_buf *b, struct nvk_compute_request *rq, char *rwhy, size_t nwhy) {
    struct s2a_record_dispatch_state *const st_ = &b->st; memset(st_, 0, sizeof *st_);
    memcpy(st_->keys[0], S->skey[5], 8); st_->stages = 32;
    { uint32_t m = 0; const uint16_t lm = ubo_len_mask(S, 5); for (int i = 0; i < 16; i++) {
        if (!S->ubo[5][i].size) continue;
        m |= 1u << i;
        if (lm >> i & 1u) st_->ubo_bytes[i] = ubo_len_bytes(S, 5, i);   // 同图形：只有学过的槽（见 ubo_len_mask）
    } st_->ubo_use[5] = m << 3; }   // 用户常量缓冲从 c3 起
    st_->tex_pool_n = (uint32_t)S->tex_pool_n; st_->samp_pool_n = (uint32_t)S->samp_pool_n; st_->tex_pool_seen = S->tex_pool_n > 0; st_->samp_pool_seen = S->samp_pool_n > 0; st_->tex_pool_base = S->tex_base;
    // 贴图事实：计算阶段的 32 个组合槽，取法同图形（没绑过的槽读作池里的第 0 项）
    // 168 = 32 组合 + 128 分离 + 8 图像；再留 UBO_NEED_COORDS 项给句柄在用户常量缓冲里的贴图（ubo_need_learn 学到的坐标，每份着色器至多 UBO_NEED_COORDS 个）
    struct s2a_compile_texture_src *const tex = b->tex; char (*const tfmt)[S2A_TEX_FORMAT_MAX] = b->tfmt, (*const tsmp)[S2A_TEX_SAMPLER_MAX] = b->tsmp; int ntex = 0;
    for (int slot = 0; slot < 32; slot++) {
        uint64_t h = S->tex[5][slot]; long id = h ? (long)(h & 0xFFFFF) : (long)S->tex_base;
        tex_t t; view_t tv; int has_tv = 0; struct s2a_nvn_texture_fact nf; char why[96];
        if (rp_tex_snap_by_id((int)id, &t, &tv, &has_tv)) {
            if (request_texture_fact((uint32_t)(has_tv && tv.set_format ? tv.format : t.d.format), (uint32_t)(has_tv && tv.set_target ? tv.target : t.d.target), t.d.depth, &nf, why, sizeof why)) continue;
        } else s2a_nvn_default_texture_fact(id, S->tex_base, (uint32_t)S->tex_pool_n, &nf);
        memcpy(tfmt[ntex], nf.format, sizeof tfmt[ntex]); memcpy(tsmp[ntex], nf.sampler_type, sizeof tsmp[ntex]);
        tex[ntex] = (struct s2a_compile_texture_src){"cs", (uint32_t)(8 + 2 * slot), -1, tsmp[ntex], tfmt[ntex], nf.is_buffer, nf.normalized, 0, nf.array_length};
        ntex++;
    }
    for (int slot = 0; slot < 128; slot++) {
        uint64_t h = S->tex[5][128 + slot]; long id = h ? (long)(h & 0xFFFFF) : (long)S->tex_base;
        tex_t t; view_t tv; int has_tv = 0; struct s2a_nvn_texture_fact nf; char why[96];
        if (!rp_tex_snap_by_id((int)id, &t, &tv, &has_tv)) continue;
        if (request_texture_fact((uint32_t)(has_tv && tv.set_format ? tv.format : t.d.format),
                (uint32_t)(has_tv && tv.set_target ? tv.target : t.d.target), t.d.depth, &nf, why, sizeof why)) continue;
        memcpy(tfmt[ntex], nf.format, sizeof tfmt[ntex]); memcpy(tsmp[ntex], nf.sampler_type, sizeof tsmp[ntex]);
        tex[ntex] = (struct s2a_compile_texture_src){"cs", (uint32_t)(90 + 2 * slot), 2, tsmp[ntex], tfmt[ntex], nf.is_buffer, nf.normalized, 1, nf.array_length};
        ntex++;
    }
    // 图像事实：c2 图像句柄表 8 槽（字节 0x120 + 8k = 字 72 + 2k，同解析器的 72..86 与 iOS C2_IMG），句柄 = 贴图号（BindImages 已按池基址挪过）。
    //   着色器用立即句柄（cbufSlot −1）或从 c2 读（cbufSlot 2，编译器回落到 −1 的同字事实）取图像时，编译器要这一格的类型与格式（空轨 2nd 9000：cs handle 72）。
    //   没绑的槽、登记表里没有、格式表达不了的都不出事实：编译器如实报缺，不猜。
    for (int slot = 0; slot < 8; slot++) {
        uint64_t h = S->img[5][slot];
        tex_t t; view_t tv; int has_tv = 0; struct s2a_nvn_texture_fact nf; char why[96];
        if (!h || !rp_tex_snap_by_id((int)(h & 0xFFFFF), &t, &tv, &has_tv)) continue;
        if (request_texture_fact((uint32_t)(has_tv && tv.set_format ? tv.format : t.d.format),
                (uint32_t)(has_tv && tv.set_target ? tv.target : t.d.target), t.d.depth, &nf, why, sizeof why)) continue;
        memcpy(tfmt[ntex], nf.format, sizeof tfmt[ntex]); memcpy(tsmp[ntex], nf.sampler_type, sizeof tsmp[ntex]);
        tex[ntex] = (struct s2a_compile_texture_src){"cs", (uint32_t)(72 + 2 * slot), -1, tsmp[ntex], tfmt[ntex], nf.is_buffer, nf.normalized, 0, nf.array_length};
        ntex++;
    }
    // 句柄在用户常量缓冲里的贴图（cbufSlot 3..18）：按编译器上一次报缺的坐标学（ubo_need_learn，cs 也认），之后这份着色器每次建请求都读那个字、按登记快照给事实。
    //   没学过任何坐标时（绝大多数计算着色器）不走这一步。读不到 / 没登记照图形口径处理（具名报告 / 默认事实），不猜类型。
    if (g_ubo_need_n) ntex = ubo_facts_into(S, 5, tex, tfmt, tsmp, ntex, CS_TEX_N, NULL);
    struct nvk_compute_texture_facts tf = {tex, ntex, 1};
    b->ntex = ntex;
    char ident[24]; { int o = 0; for (int k = 0; k < 8; k++) o += snprintf(ident + o, sizeof ident - (size_t)o, "%02x", S->skey[5][k]); }
    return nvk_compute_request_prepare(st_, pc, &tf, 1, cs_unaligned(S, pc), ident, rq, rwhy, nwhy);
}
static int resolve_compute_slow(const struct rp_prog **out, const struct s2a_direct_compile_context *pcp) {
    struct s2a_direct_compile_context pc = *pcp;
    *out = NULL;
    g_failed_perm = 0;
    static struct cs_req_buf rb;
    static struct nvk_compute_request rq; memset(&rq, 0, sizeof rq); char why[256] = "";
    const int unaligned = cs_unaligned(&rp_S, &pc);
    struct s2a_compile_texture_src *const tex = rb.tex; int ntex = 0;
    if (cs_request_build(&rp_S, &pc, &rb, &rq, why, sizeof why)) {
        red1("compute_request_failed", why);
        g_pool_request_rejected++;
        if (!strcmp(why, "missing or out-of-range descriptor-pool facts")) g_pool_request_facts++;
        else g_pool_request_other++;
        pool_reject_tick();
        return -1;
    }
    ntex = rb.ntex;
    enum nvn_lf_event lf_reason = NVN_LF_CACHE_MISS;
#if NVN_LONGFRAME_DIAG
    if (nvn_longframe_on()) lf_reason = nvn_longframe_identity(1u << NVN_GPU_SH_CS, rp_S.skey[5], rq.identity);
#endif
    pthread_mutex_lock(&g_progs_mu);
    struct entry *e = progs_get_locked(rq.identity);
    pthread_mutex_unlock(&g_progs_mu);
    if (!e) {   // 推演取库线程正在取 / 编同一身份（rp_shader_peek_compute）：等它发布，不在提交线程重编一遍（同图形 await_inflight，卡死阀 fu_unsafe_ms）
        struct entry *win = NULL;
        const int w = await_inflight(rq.identity, &win);
        if (w < 0) { nvk_compute_request_release(&rq); return -1; }
        if (w == 1) e = win;
    }
    if (e && e->prog.lib_bad) e = NULL;   // 绑定核对拒收的出库版：不落命中，下去取现编
    // 只要反射：已发布的失败项是「本设备执行不了」（现编被拒 / 建不出），不是「没有绑定表」。张量网络层带 HMMA、现编必拒，
    //   推演取库线程或真派发先编过一遍就会留下失败项；接着用它就再也走不到下面按「只要绑定表」取库（#3130：0.8.4 起推演线程抢先，网络层全不写、出黑图）
    if (e && e->failed && t_cs_refl) e = NULL;
    // 出库版的采样数值类要与本次贴图事实相符（图形同款，见 resolve_slow）：库按出包期的事实编，纹素缓冲实绑整数、库里声明浮点时，
    //   派发处（rp_draw.c tbuf_prepare）只能整笔跳过——靠计算写出的光照 / 剔除结果全空、场景全黑。证出不符就退役，下去取缓存或现编；
    //   证不出的照用（计算阶段没登记的槽本来就不出事实）。预热建成的在这里核，本次从库里取的在下面核
    if (e && !lib_sampled_numeric(e, tex, ntex)) { rp_shader_lib_reject(&e->prog); e = NULL; }
    if (!e && t_cs_refl && (e = (struct entry *)nvn_hm_get(&g_refl, rq.identity))) { nvk_compute_request_release(&rq); *out = &e->prog; return 0; }   // 只要反射：取过的
    // 事实复用（图形同款，见 1b）：身份里有一百多个贴图槽，编译器只查其中几个；别的槽换了贴图，身份变、程序不变。
    //   不复用的话，同一份着色器每换一次无关贴图就当场重编一次（真机 01002B00111A2000：每几秒一帧 1.5 秒）。
    static struct s2a_input_identity_decoded fid; uint8_t fact_base[32]; int reusable = 0;   // 只有提交线程进这里
    if (!e) {
        const struct rp_prog *fa = nvn_hm_get(&g_fact_aliases, rq.identity);
        if (!fa) {
            reusable = !s2a_input_identity_decode(rq.canonical, rq.canonical_bytes, &fid, NULL, 0) && fact_cache_hash(&fid.id, NULL, fact_base);
            if (reusable) {
                fact_warm_drain();
                fa = fact_cache_find(&fid.id, fact_base, 0);
                if (fa && !fa->lib_bad) {
                    nvn_hm_put(&g_fact_aliases, rq.identity, (void *)fa);
                    atomic_fetch_add_explicit(&g_n_fact, 1, memory_order_relaxed);
                }
            }
        }
        if (fa && !fa->lib_bad) {
            g_cs_input_len = 0;   // 清单记的是 fa 自己的身份，本次请求的原文不是它的
            nvk_compute_request_release(&rq);
            *out = fa;
            return 0;
        }
    }
    if (!e) {
        if (g_texpool_diag) g_pool_programs++;
        uint8_t *bytes = NULL; size_t len = 0;
        const char *root = getenv("S2A_SHADER_REVISION_ROOT"), *cdir = getenv("S2A_DIRECT_CACHE_DIR");
        if (root && pc.profile_hash && pc.profile_hash[0] && !nvn_plat_flag("no_offline", 0)) {
            struct s2a_offline_request oq = {0}; memcpy(oq.identity, rq.identity, 32); oq.direct_abi = pc.direct_abi; oq.profile_hash = pc.profile_hash; oq.profile_declared = pc.offline_profile_available;
            struct s2a_offline_program op = {0};
            if (s2a_offline_library_fetch(root, &oq, &op, why, sizeof why) == S2A_OFFLINE_HIT) { bytes = op.bytes; len = op.len; atomic_fetch_add_explicit(&g_n_offline, 1, memory_order_relaxed); }
        }
        if (!bytes && cdir && !nvn_plat_flag("no_disk_cache", 0) && s2a_program_cache_load(cdir, rq.identity, &bytes, &len, NULL, why, sizeof why) == 0) atomic_fetch_add_explicit(&g_n_cache, 1, memory_order_relaxed);
        // 出包预编库：口径同图形那条（跨局缓存之后、现编之前；同一句柄、同一张不可用表）。键 = 计算阶段 8 字节控制键 rp_S.skey[5]
        struct entry *lpe = NULL;
        if (!bytes && libpack_fetch(rq.identity, NULL, 0, rp_S.skey[5], unaligned ? LIBPACK_SSBO_WINDOW : LIBPACK_ALIGNED, NULL, 0, 0, &pc, &bytes, &len,
                                    (uint32_t)rp_S.tex_pool_n, (uint32_t)rp_S.samp_pool_n, NULL)) {
            lpe = build_compute(bytes, len, &rq.source, rq.identity, rp_S.skey[5], 1);
            free(bytes); bytes = NULL; len = 0;
            if (lpe) lpe->prog.lib_sourced = 1;
            if (lpe && !lpe->failed && lib_sampled_numeric(lpe, tex, ntex)) { libpack_note_hit(rq.identity, "cs", unaligned ? LIBPACK_SSBO_WINDOW : LIBPACK_ALIGNED); }
            else { entry_free(lpe); lpe = NULL; libpack_mark_bad(rq.identity, rp_S.skey[5]); }
        }
        if (!bytes && !lpe && t_cs_refl) { nvk_compute_request_release(&rq); return -1; }   // 只要反射：在手的来源里没有，不现编
        if (!bytes && !lpe) {
            if (rp_peek_on_shader_miss) rp_peek_on_shader_miss();   // 计算前台即将现编：提前触发推演并行后续程序与管线
            struct s2a_compile_outcome oc; memset(&oc, 0, sizeof oc);
            const uint64_t tc0 = now_ns();
            enum live_status status = live_compile(rq.session, rq.generation, rq.json, rq.json_bytes, rq.identity, 32u, &oc, lf_reason, 0);
            atomic_fetch_add_explicit(&g_live_ns, now_ns() - tc0, memory_order_relaxed);
            if (status == LIVE_ABORT) {
                s2a_compile_outcome_free(&oc);
                nvk_compute_request_release(&rq);
                return -1;
            }
            if (status == LIVE_REJECTED) {
                atomic_fetch_add_explicit(&g_n_failed, 1, memory_order_relaxed);
                // 编译器报缺的是计算阶段用户常量缓冲里的句柄事实、且学到了新坐标：这次拒绝是学习的一步，下面带上它当场重建请求
                // （身份随事实变，不撞这份失败项），不记成「未接 compute_compile_failed」。学不到 / 重编到上限仍失败的，照常报红。
                const int learned = ubo_need_learn(oc.summary, (const uint8_t (*)[8])rp_S.skey, 6, 1u << 5);
                if (!learned) red1("compute_compile_failed", oc.summary);
                compiler_rejected(oc.summary, NULL);
                s2a_compile_outcome_free(&oc);
                e = calloc(1, sizeof *e);
                if (e) {
                    e->failed = 1; memcpy(e->prog.identity, rq.identity, 32);
                    pthread_mutex_lock(&g_progs_mu);
                    struct entry *have0 = progs_get_locked(rq.identity);
                    if (!have0) (void)nvn_hm_put(&g_progs, rq.identity, e);
                    pthread_mutex_unlock(&g_progs_mu);
                    if (have0) free(e);
                }
                nvk_compute_request_release(&rq);
                static int depth;   // 只提交线程进这里；每轮至少多学一个坐标、每份着色器至多 UBO_NEED_COORDS 个，深度有界（图形那条同款）
                if (!learned || depth >= UBO_NEED_COORDS) { g_failed_perm = 1; return -1; }
                depth++;
                const int rc = resolve_compute_slow(out, pcp);
                depth--;
                return rc;
            }
            bytes = oc.bytes; len = oc.bytes_len; oc.bytes = NULL; s2a_compile_outcome_free(&oc);
            atomic_fetch_add_explicit(&g_n_compiled, 1, memory_order_relaxed);
            if (g_texpool_diag) { g_pool_compiled++; if (g_pool_attempts == 1 || !(g_pool_attempts % 50)) pool_stats("progress"); }
            if (cdir && !nvn_plat_flag("no_disk_cache", 0)) s2a_program_cache_store_async(cdir, rq.identity, bytes, len);
        }
        if (lpe) e = lpe;
        else {
            e = build_compute(bytes, len, &rq.source, rq.identity, rp_S.skey[5], 0);
            if (reusable && e && !e->failed) e->fact_ok = (uint8_t)fact_cache_mask(bytes, len, &e->prog, e->fact_mask, &e->fact_probes);
            free(bytes);
        }
        if (t_cs_refl) {   // 只要反射：只有绑定、没有着色器，不发布进 g_progs，自己一张表（rp_shader_reset 放）
            if (e && !e->failed) (void)nvn_hm_put(&g_refl, rq.identity, e);
            else { entry_free(e); e = NULL; }
            nvk_compute_request_release(&rq);
            if (!e) return -1;
            *out = &e->prog;
            return 0;
        }
        pthread_mutex_lock(&g_progs_mu);
        struct entry *have = progs_get_locked(rq.identity);
        if (have && have->prog.lib_bad) { orphan_note(have); have = NULL; }   // 拒收旧项被现编版顶替：转孤儿表（借用方持有的指针仍有效），put 覆盖登记
        if (!have && e) (void)nvn_hm_put(&g_progs, rq.identity, e);
        pthread_mutex_unlock(&g_progs_mu);
        if (have) { entry_free(e); e = have; }
        if (reusable && e && !e->failed && e->fact_ok) fact_cache_keep_mask(&fid.id, fact_base, e->fact_mask, &e->fact_probes, 0, &e->prog);
    }
    if (!e) { nvk_compute_request_release(&rq); return -1; }
    memcpy(g_cs_input, rq.canonical, rq.canonical_bytes); g_cs_input_len = rq.canonical_bytes;   // 释放前留一份原文给清单（compute_warm_note）
    nvk_compute_request_release(&rq);
    if (e->failed) { g_failed_perm = 1; return -1; }
    *out = &e->prog;
    return 0;
}

// NVN2 在宿主的 3/4 槽绑定 TS/MS（nvn2_stage_host）。不能按细分、残留 VS 或普通
// 图形程序的快表/预热身份查找。提交线程取全套源快照，整份成功后才在 g_progs 发布。
enum { MESH_FS = 1, MESH_TS = 3, MESH_MS = 4 };
static int mesh_identity(const struct s2a_direct_compile_context *pc, const struct facts *f,
                         const struct s2a_source_entry_view *v, const struct s2a_mesh_control *control,
                         uint32_t stages, enum libpack_state state, uint8_t identity[32]) {
    struct s2a_input_identity id = {
        .direct_abi = (int)pc->direct_abi, .translator_closure = pc->translator_closure, .stage_mask = stages,
        .transform_feedback_enabled = rp_S.tf_on,
        .texture_array_length = (uint32_t)rp_S.tex_pool_n, .sampler_array_length = (uint32_t)rp_S.samp_pool_n,
        .gfx = &f->gfx, .textures = f->tex, .texture_count = f->ntex,
    };
    sha256(pc->profile_json, pc->profile_bytes, id.profile_sha);
    memcpy(id.ubo_use, f->ubo_use, sizeof f->ubo_use);
    memcpy(id.ubo_bytes, f->ubo_bytes, sizeof f->ubo_bytes);
    s2a_sha256 h;
    s2a_sha256_init(&h);
    s2a_sha256_update(&h, "NVN2-mesh-v2", sizeof "NVN2-mesh-v2");
    s2a_sha256_update(&h, &state, sizeof state);
    s2a_sha256_update(&h, &f->color_writes, sizeof f->color_writes);
    unsigned i = 0;
    for (unsigned st = 0; st < RP_PROG_STAGES; st++) {
        if (!(stages & (1u << st))) continue;
        id.source_present |= 1u << i;
        memcpy(id.keys[i], v[st].key, 8);
        memcpy(id.source_sha[i], v[st].content_sha, 32);
        id.source_code_bytes[i] = v[st].code_bytes;
        id.source_control_bytes[i++] = v[st].control_bytes;
        // content_sha 和短键都只含前 0x48 字节；只补入与固定源冲突判据相同的事实。
        if (st != MESH_FS) s2a_sha256_update(&h, &control[st], sizeof control[st]);
    }
    uint8_t buf[S2A_INPUT_IDENTITY_MAX];
    size_t n;
    if (s2a_input_identity_encode(&id, buf, sizeof buf, &n)) return -1;
    s2a_sha256_update(&h, buf, n);
    s2a_sha256_final(&h, identity);
    return 0;
}

static int mesh_fetch(struct s2a_libpack_mesh *pack, const struct s2a_source_entry_view *v,
                      const struct s2a_direct_compile_context *pc, const struct facts *f, enum libpack_state state) {
    const char *root = getenv("S2A_SHADER_REVISION_ROOT");
    if (!root || !*root || nvn_plat_flag("no_libpack", 0)) return S2A_LIBPACK_RETRY;
    struct nvk_compute_profile_facts profile;
    char why[192] = "";
    if (nvk_compute_profile_parse(pc, &profile, why, sizeof why)) { red1("mesh_profile", why); return S2A_LIBPACK_RETRY; }
    struct nvk_warm_draw d = libpack_draw(f);
    struct s2a_libpack_color_outputs color = {f->color_writes, d.uint_slots, d.sint_slots, d.unknown_slots};
    nvn_gpu_caps caps = {0};
    nvn_gpu_caps_get(&caps);
    const struct s2a_libpack_gfx gfx = {
        .topology = f->gfx.topology, .profile_json = pc->profile_json, .profile_bytes = pc->profile_bytes,
        .storage_alignment = caps.min_ssbo_align, .require_ssbo_window = lp_state_window(state),
        .zremap = lp_state_zremap(state), .static_c0_reads = atomic_load(&g_libpack_c0_reads) != 0,
        .color_outputs = atomic_load(&g_libpack_fout_adapt) ? &color : NULL,
        .texture_array_length = (uint32_t)rp_S.tex_pool_n, .sampler_array_length = (uint32_t)rp_S.samp_pool_n,
    };
    struct s2a_mesh_source ts = {v[MESH_TS].key, v[MESH_TS].control, v[MESH_TS].control_bytes, NULL, 0};
    struct s2a_mesh_source ms = {v[MESH_MS].key, v[MESH_MS].control, v[MESH_MS].control_bytes,
                                 v[MESH_MS].code, v[MESH_MS].code_bytes};
    pthread_mutex_lock(&g_lp_mu);
    struct s2a_libpack *lp = libpack_for_locked(root);
    int rc = lp ? s2a_libpack_mesh_v1(lp, ts.key ? &ts : NULL, &ms, v[MESH_FS].key, &gfx, pc->direct_abi,
                                      pc->profile_hash, pc->translator_closure, profile.max_shared, pack, why, sizeof why)
                : S2A_LIBPACK_RETRY;
    pthread_mutex_unlock(&g_lp_mu);
    if (rc) red1(rc == S2A_LIBPACK_MISS ? "mesh_libpack_miss" : "mesh_libpack_refused", why);
    return rc;
}

static int mesh_compute(struct entry **out, const struct s2a_mesh_module *module, const struct s2a_source_entry_view *v,
                        const uint8_t identity[32], int slot, const struct facts *f) {
    // 同一网格程序里的两份计算管线必须能以 rp_prog.identity 区分。
    uint8_t stage_key[33], child[32];
    memcpy(stage_key, identity, 32);
    stage_key[32] = (uint8_t)slot;
    sha256(stage_key, sizeof stage_key, child);
    struct entry *e = build_compute_table(module->json, module->len, &v[slot], child, v[slot].key, 1,
                                          slot == MESH_TS ? NVK_TABLE_TS : NVK_TABLE_MS);
    *out = e;
    if (!e) return S2A_LIBPACK_RETRY;
    if (e->failed) return e->transient_fail ? S2A_LIBPACK_RETRY : S2A_LIBPACK_REJECT;
    e->prog.lib_sourced = 1;
    int numeric = lib_sampled_numeric_stage(e, f->tex, f->ntex, slot);
    if (numeric == 1) return 0;
    if (numeric < 0) nvn_unimpl("shader", "lib_sampled_numeric_unproven", NULL);
    return numeric < 0 && e->transient_fail ? S2A_LIBPACK_RETRY : S2A_LIBPACK_REJECT;
}

static struct entry *mesh_build(const struct s2a_source_entry_view *v, const struct s2a_direct_compile_context *pc,
                                const struct facts *f, const uint8_t identity[32], enum libpack_state state, int *permanent) {
    struct mesh_owner *owner = calloc(1, sizeof *owner);
    if (!owner) return NULL;
    struct s2a_libpack_mesh *p = &owner->pack;
    int rc = mesh_fetch(p, v, pc, f, state);
    if (!rc && p->ms.has_task) rc = mesh_compute(&owner->task, &p->task, v, identity, MESH_TS, f);
    if (!rc) rc = mesh_compute(&owner->mesh, &p->mesh, v, identity, MESH_MS, f);
    if (rc) {
        *permanent = rc == S2A_LIBPACK_MISS || rc == S2A_LIBPACK_REJECT;
        mesh_free(&owner->rp);
        return NULL;
    }
    // 0 槽刻意留空：拉取 VS 没有客体 C1、阶段键或调试替换。原片元沿用图形建程序路径。
    struct lp_build_options opt = {.mesh_pull = 1, .c0_bound = nvn_plat_flag("nvk_c0_bound", 1) != 0,
                                   .fu_reflection = atomic_load(&g_fu_reflection)};
    struct entry *e = build_graphics(p->graphics.json, p->graphics.len, v, 3, identity, LP_BUILD_FG, &opt);
    if (!e || e->failed) {
        *permanent = e && !e->transient_fail && !opt.canon_oom;
        entry_free(e);
        mesh_free(&owner->rp);
        return NULL;
    }
    owner->rp = (struct rp_mesh){
        .ts_prog = owner->task ? &owner->task->prog : NULL, .ms_prog = &owner->mesh->prog,
        .ts_sh = owner->task ? owner->task->prog.sh[0] : NULL, .ms_sh = owner->mesh->prog.sh[0],
        .ts = owner->task ? &p->ts : NULL, .ms = &p->ms,
        .slice_words = p->ms.slice_words, .task_slice_words = p->ts.slice_words, .has_prim_attrs = !!p->ms.np,
    };
    // 只保留反射和后端句柄，避免缓存再持有三份 base64 文档。
    free(p->task.json); free(p->mesh.json); free(p->graphics.json);
    p->task = p->mesh = p->graphics = (struct s2a_mesh_module){0};
    e->prog.mesh = &owner->rp;
    e->prog.lib_sourced = 1;
    e->prog.z_raw = !lp_state_zremap(state);
    if (!lib_outputs_ok(e, f, 1)) {
        // 整数输出适配遇到 OOM 会保留原模块，单凭适配后的不符无法确认是永久错误。
        struct nvk_warm_draw d = libpack_draw(f);
        *permanent = !e->outputs_unknown && !(atomic_load(&g_libpack_fout_adapt) && (d.uint_slots || d.sint_slots));
        entry_free(e);
        return NULL;
    }
    int numeric = lib_sampled_numeric(e, f->tex, f->ntex);
    if (numeric != 1) {
        if (numeric < 0) nvn_unimpl("shader", "lib_sampled_numeric_unproven", NULL);
        // 贴图事实随 mesh_identity 进入键。新登记会换键，同一键证不出不必逐笔重装。
        *permanent = numeric == 0 || !e->transient_fail;
        entry_free(e);
        return NULL;
    }
    return e;
}

static int shader_resolve_mesh(const struct rp_shader_req *q, const struct rp_prog **out) {
    *out = NULL;
    struct s2a_direct_compile_context pc = {0};
    if (!shader_texture_pool_ready()) return -1;
    if (s2a_direct_provider_compile_context(&pc) || !pc.profile_json || !pc.profile_bytes) {
        nvn_unimpl("shader", "no_compile_context", NULL); return -1;
    }
    struct s2a_source_entry_view v[RP_PROG_STAGES] = {0};
    struct s2a_mesh_control control[RP_PROG_STAGES];
    uint32_t stages = (1u << MESH_MS) | (1u << MESH_FS);
    int rc = -1;
    for (int st = MESH_MS; st >= MESH_FS; --st) {
        if (!(stages & (1u << st))) continue;
        uint8_t key[8];
        if (!rp_shader_stage_key(st, key) || !s2a_source_acquire(key, &v[st]) || !v[st].complete ||
            (st != MESH_FS && (s2a_control_parse_mesh(v[st].control, v[st].control_bytes, &control[st]) ||
                               !nvn2_ctl(v[st].control) || control[st].stage != (st == MESH_MS ? 7u : 6u)))) {
            red1("mesh_source_missing", st == MESH_TS ? "ts" : st == MESH_MS ? "ms" : "fs"); goto done;
        }
        if (st == MESH_MS && control[st].has_task) stages |= 1u << MESH_TS;
    }
    static struct facts f;   // 仅提交线程。没有 VS；不把旧顶点输入或无关 SSBO 的对齐带进身份。
    struct rp_shader_req tri = *q;
    tri.prim = NVN_DRAW_PRIMITIVE_TRIANGLES;
    fill_facts(&rp_S, &tri, &pc, &f, stages, RP_PROG_STAGES, 0, 0);
    for (int i = 0; i < 32; i++) f.gfx.attribute_types[i] = "Float";
    f.gfx.has_unaligned_ssbo = 1;
    f.gfx.unaligned_ssbo = 0;
    for (unsigned st = 0; st < RP_PROG_STAGES; st++) if (stages & (1u << st)) {
        for (unsigned i = 0; i < 16; i++) {
            uint64_t addr = rp_S.ssbo[st][i].addr;
            if (addr && (!pc.storage_buffer_offset_alignment || ssbo_unaligned(addr, pc.storage_buffer_offset_alignment)))
                f.gfx.unaligned_ssbo = 1;
        }
    }
    enum libpack_state state = libpack_state_for_gate(libpack_gate_mask(&f.gfx), 3, rp_S.tf_on);
    if (lp_state_window(state) && !nvn_plat_flag("nvk_libpack_ssbo_window", 1)) state = LIBPACK_OTHER_STATE;
    uint8_t identity[32];
    if (mesh_identity(&pc, &f, v, control, stages, state, identity)) { red1("mesh_identity", "网格源身份编码失败"); goto done; }
    pthread_mutex_lock(&g_progs_mu);
    uint64_t epoch = g_progs_epoch;
    struct entry *e = progs_get_locked(identity);
    pthread_mutex_unlock(&g_progs_mu);
    if (!e) {
        int permanent = state == LIBPACK_OTHER_STATE;
        if (permanent) red1("mesh_libpack_state", "网格程序缺少该图形状态的预编变体");
        else {
            e = mesh_build(v, &pc, &f, identity, state, &permanent);
            if (!e) red1("mesh_build_failed", "未能完整装载网格程序");
        }
        if (!e) {
            // 与现编拒收共用按会话代际发布的失败项。失败时不保留 owner 或任何着色器。
            if (!permanent) goto done;
            e = calloc(1, sizeof *e);
            if (!e) goto done;
            e->failed = 1;
            memcpy(e->prog.identity, identity, 32);
        }
        struct entry *have = NULL;
        int pr = progs_publish(identity, e, NULL, epoch, &have, NULL);
        if (pr <= 0) { entry_free(e); e = have; }
        else if (!e->failed) libpack_note_hit(identity, "mesh", state);
    }
    if (e && !e->failed && !e->prog.lib_bad && e->prog.mesh) { *out = &e->prog; rc = 0; }
done:
    for (int st = 0; st < RP_PROG_STAGES; st++) if (v[st].ref) s2a_source_release(v[st].ref);
    return rc;
}

int rp_shader_resolve(const struct rp_shader_req *q, const struct rp_prog **out) {
    pool_log_flush();
    if (shader_enter()) { *out = NULL; nvn_unimpl("shader", "compile_stopped", NULL); return -1; }
    int rc = q->prim == DM_PRIM_MESH_TASKS ? shader_resolve_mesh(q, out) : shader_resolve_graphics(q, out);
    shader_leave(); return rc;
}
int rp_shader_resolve_compute(const struct rp_prog **out) {
    if (shader_enter()) { *out = NULL; nvn_unimpl("shader", "compile_stopped", NULL); return -1; }
    int rc = shader_resolve_compute(out); shader_leave(); return rc;
}

// 推演（rp_shader.h rp_shader_peek）：状态 S 下这笔会取到的程序，只认已经在手的，走与 shader_resolve_graphics / resolve_candidate 同一个先后：
//   快表 → 已采用的非窗口种子 → 已发布 → 事实复用别名 / 变体。全程只读（不采用、不记清单、不写快表与回放摘要备忘、不打日志），
//   结果合并（读缓存文件头）、在途、离线库、现编一律不做：缺的就是缺（返回 1），由 rp_shader_peek_fetch 交给后台取库。
// 推演的身份：同 resolve_candidate 前半（事实 → 规范输入 → SHA-256），只读。f / idbuf 是调用方给的存放处（id 里的指针指向它们）
static int peek_identity(const struct rp_state *S, const struct rp_shader_req *q, const struct s2a_direct_compile_context *pc,
                         uint32_t stages, int nst, struct facts *f, struct s2a_input_identity *id, uint8_t *idbuf, size_t *idlen, uint8_t sha[32]) {
    if (!g_profile.ok || g_profile.session != pc->session || g_profile.generation != pc->generation) return 1;   // 本局还没解析过一份程序：身份算不出，也不会有已发布的
    fill_facts(S, q, pc, f, stages, nst, 0, 0);
    memset(id, 0, sizeof *id);
    id->direct_abi = (int)pc->direct_abi; id->translator_closure = pc->translator_closure; memcpy(id->profile_sha, g_profile.sha, 32);
    id->stage_mask = stages;
    id->requires_linked_varying_interface = s2a_direct_requires_linked_varying_interface(stages);
    for (int st = 0; st < nst; st++) {
        memcpy(id->keys[st], stage_key_of(S, (unsigned)st), 8);
        if (s2a_source_identity(id->keys[st], id->source_sha[st], &id->source_code_bytes[st], &id->source_control_bytes[st])) return 1;
        id->source_present |= (uint8_t)(1u << st);
    }
    memcpy(id->ubo_use, f->ubo_use, sizeof id->ubo_use);
    memcpy(id->ubo_bytes, f->ubo_bytes, sizeof f->ubo_bytes);   // 源是 [RP_PROG_STAGES][16]，比身份里的 [6][16] 少一行：按源的大小拷（同 resolve_candidate），多拷会把 f->img 读进身份
    id->texture_array_length = (uint32_t)S->tex_pool_n; id->sampler_array_length = (uint32_t)S->samp_pool_n; id->transform_feedback_enabled = S->tf_on;
    id->gfx = &f->gfx; id->textures = f->tex; id->texture_count = f->ntex;
    if (s2a_input_identity_encode(id, idbuf, S2A_INPUT_IDENTITY_MAX, idlen)) return -1;
    sha256(idbuf, *idlen, sha);
    return 0;
}
// 推演的阶段与上下文：同 shader_resolve_graphics 的入口判据（只读、不记未接）。0 = 可以往下取
static int peek_stages(const struct rp_state *S, const struct rp_shader_req *q, struct s2a_direct_compile_context *pc, uint32_t *stages, int *nst) {
    if (q->prim == DM_PRIM_MESH_TASKS) return -1;   // 不按残留的 VS/细分阶段推演网格程序
    *stages = rp_shader_graphics_stages_of(S);
    if (*stages != 7u && *stages != 3u && *stages != 1u) return -1;
    *nst = *stages == 7u ? 3 : *stages == 3u ? 2 : 1;
    if (*nst == 3 && q->prim != 0 && q->prim != 1 && q->prim != 4) return -1;
    for (uint32_t st = 0; st < 5; st++) if ((*stages >> st & 1) && !rp_shader_stage_key_of(S, st, NULL)) return -1;
    if (S->tex_pool_n <= 0 || S->tex_pool_n > 1048576) return -1;
    memset(pc, 0, sizeof *pc);
    if (s2a_direct_provider_compile_context(pc) || !pc->profile_json || !pc->profile_bytes) return -1;
    return 0;
}
static struct facts g_peek_f;                              // 提交线程独占（同 resolve_slow 那份）；推演另用一份，不覆盖回放正在用的
static uint8_t g_peek_idbuf[S2A_INPUT_IDENTITY_MAX];
// 提交线程最近一次 rp_shader_peek 返回 1（不在手）的身份缓存：紧接着的 rp_shader_peek_fetch 直接复用，省去重复 fill_facts + encode + sha256。
static struct {
    int valid;
    const struct rp_state *S;
    struct rp_shader_req q;
    struct s2a_direct_compile_context pc;
    uint32_t stages;
    int nst;
    struct s2a_input_identity id;
    uint8_t sha[32];
} g_peek_miss;
static int shader_peek_graphics(const struct rp_state *S, const struct rp_shader_req *q, const struct rp_prog **out) {
    *out = NULL;
    g_peek_miss.valid = 0;
    uint32_t stages; int nst; struct s2a_direct_compile_context pc;
    if (peek_stages(S, q, &pc, &stages, &nst)) return -1;
    uint64_t stage_keys[RP_PROG_STAGES];
    for (uint32_t st = 0; st < (uint32_t)nst; st++) memcpy(&stage_keys[st], stage_key_of(S, st), 8);
    const int canon = atomic_load_explicit(&g_prog_canon_key, memory_order_relaxed);
    const uint64_t bad_gen = atomic_load_explicit(&g_lib_bad_gen, memory_order_acquire);
    const struct rp_prog *hit = last_find(input_sig(S, q, &pc, stages, stage_keys, 1, canon), pc.session, pc.generation, bad_gen);
    if (hit == &g_prog_failed_mark) return -1;   // 快表记的已知失败项：同回放口径取不到
    if (hit && !hit->lib_bad) { *out = hit; return 0; }
    struct s2a_input_identity id; size_t idlen = 0; uint8_t sha[32];
    const int ir = peek_identity(S, q, &pc, stages, nst, &g_peek_f, &id, g_peek_idbuf, &idlen, sha);
    if (ir) return ir;
    const struct facts *f = &g_peek_f;
    pthread_mutex_lock(&g_progs_mu);
    if (f->unused_unaligned_ssbo) {   // 同 nowindow_for_unused_ssbo：已经采用过的旧种优先（没采用过的要核 c1、要改采用状态，推演不做）
        struct s2a_compile_graphics_src gfx = f->gfx; gfx.unaligned_ssbo = 1;
        struct s2a_input_identity old = id; old.gfx = &gfx;
        static uint8_t oldbuf[S2A_INPUT_IDENTITY_MAX]; size_t olen; uint8_t old_sha[32];
        if (!s2a_input_identity_encode(&old, oldbuf, sizeof oldbuf, &olen)) {
            sha256(oldbuf, olen, old_sha);
            const struct entry *seed = progs_get_locked(old_sha);
            if (seed && seed->nowindow_reused && !seed->failed && !seed->prog.lib_bad) { *out = &seed->prog; pthread_mutex_unlock(&g_progs_mu); return 0; }
        }
    }
    const struct entry *e = progs_get_locked(sha);
    if (e && !e->failed && !e->prog.lib_bad) *out = &e->prog;
    pthread_mutex_unlock(&g_progs_mu);
    if (e && !*out) {
        if (e->failed) return -1;
        if (S != &rp_S) { g_peek_miss.valid = 1; g_peek_miss.S = S; g_peek_miss.q = *q; g_peek_miss.pc = pc; g_peek_miss.stages = stages; g_peek_miss.nst = nst; g_peek_miss.id = id; memcpy(g_peek_miss.sha, sha, 32); }
        return 1;
    }
    if (*out) return 0;
    const struct rp_prog *fa = nvn_hm_get(&g_fact_aliases, sha);
    if (fa && !fa->lib_bad) { *out = fa; return 0; }
    uint8_t fact_base[32];
    const int shape_ok = fact_cache_shape(&id);
    if (shape_ok && fact_cache_hash(&id, NULL, fact_base) && (fa = fact_cache_find(&id, fact_base, shape_ok)) && !fa->lib_bad) { *out = fa; return 0; }
    if (S != &rp_S) { g_peek_miss.valid = 1; g_peek_miss.S = S; g_peek_miss.q = *q; g_peek_miss.pc = pc; g_peek_miss.stages = stages; g_peek_miss.nst = nst; g_peek_miss.id = id; memcpy(g_peek_miss.sha, sha, 32); }
    return 1;
}
int rp_shader_peek(const struct rp_state *S, const struct rp_shader_req *q, const struct rp_prog **out) {
    *out = NULL;
    if (!S || !q || shader_enter()) return -1;
    const int rc = shader_peek_graphics(S, q, out); shader_leave();
    return rc;
}

// ---- 推演取库（rp_shader.h rp_shader_peek_fetch）----
// 推演遇到「程序不在手」（本局第一次出现的程序）：提交线程只捕获快照（事实 + 身份 + 源快照钉住，同 resolve_candidate 的第 3 段），
//   交给一条后台线程按 work_run 同一先后取结果字节——离线库 → 跨局缓存 → 出包预编库，**不现编**（fetch_only）——建好按身份发布进 g_progs，
//   再在后台线程上回调推演（done），推演借着程序算配方、踢给后台建管线。取不到就回调 NULL。真回放到这笔时按已发布命中，不再自己取。
// 生命周期：认领走在途表的后台位（同预热：nvk_shader_warm_quiesce 等它归零；静默后认领失败，不再发布），建 / 发布期间登记「会话在工作」；
//   回调时持程序借用。会话换代（g_progs_epoch 变了）后还排着的作业不取，直接回调 NULL。
// 取库的线程安全同预热带（nvk_prog_warm_build → warm_work_run：库容器在 g_lp_mu 下、build 只建本条对象、发布在 g_progs_mu 下）。
struct peek_fetch_job { struct work_snap *snap; struct nvk_prog_rec *crec; struct nvk_compute_request *crq; uint64_t epoch; int qslot; void (*done)(void *, const struct rp_prog *); void *ctx; };   // snap：图形；crec：计算（rp_shader_peek_compute，带 c1 副本，一块 malloc）
struct peek_notify_job { uint8_t identity[32]; uint64_t epoch; int has_prog; void (*done)(void *, const struct rp_prog *); void *ctx; };
static struct peek_fetch_job g_pf_q[PEEK_FETCH_Q]; static int g_pf_head, g_pf_n, g_pf_started;
static struct peek_notify_job g_pf_nq[PEEK_NOTIFY_Q]; static int g_pf_nhead, g_pf_nn;
// 两个队列只在 g_pf_mu 下改。回调只关心有无后续工作，不读取队列内容，也不计已经出队的任务。
// 会话换代时排队的旧任务仍由取库线程出队并回调 NULL，不能提前清空待办数。
static _Atomic int g_pf_pending;
static void pf_pending_locked(void) {
    atomic_store_explicit(&g_pf_pending, g_pf_n + g_pf_nn, memory_order_relaxed);
}
int rp_shader_peek_fetch_busy(void) {
    return atomic_load_explicit(&g_pf_pending, memory_order_relaxed) != 0;
}
static int pf_push(struct peek_fetch_job j, _Atomic uint64_t *full);
static int pf_notify_push(const uint8_t identity[32], uint64_t epoch, int has_prog, void (*done)(void *, const struct rp_prog *), void *ctx);
static int peek_prog_borrow_epoch(const uint8_t identity[32], uint64_t epoch, const struct rp_prog **out);
static const struct rp_prog *peek_compute_one(const struct nvk_prog_rec *rec, const struct nvk_compute_request *crq, uint64_t epoch);
static pthread_mutex_t g_pf_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_pf_cv = PTHREAD_COND_INITIALIZER;
static _Atomic uint64_t g_pf_got, g_pf_miss, g_pf_full;
static const struct rp_prog *peek_fetch_one(const struct work_snap *s, uint64_t epoch, int qslot,
                                            void (*done)(void *, const struct rp_prog *), void *ctx, int *handed_off) {
    *handed_off = 0;
    struct peek_sub detached[PEEK_SUB_MAX]; int n_det = 0; int det_ok = 0; uint64_t cur_ep = 0;
    pthread_mutex_lock(&g_progs_mu);
    pf_queued_drop_locked(qslot, s->identity, epoch);
    struct entry *have = progs_get_locked(s->identity);
    cur_ep = g_progs_epoch;
    const int stale = epoch != cur_ep;
    const int inf = inflight_find_locked(s->identity) != NULL;
    if (have) {
        det_ok = !have->failed && !have->prog.lib_bad;
        if (!inf && pf_queued_find_locked(s->identity, cur_ep) < 0) n_det = peek_subs_detach_locked(s->identity, detached, PEEK_SUB_MAX);
        pthread_mutex_unlock(&g_progs_mu);
        if (n_det) peek_subs_dispatch(detached, n_det, det_ok, cur_ep);
        return det_ok ? &have->prog : NULL;   // 前面一条作业（或真回放）已经取到 / 建过
    }
    if (!stale && inf) {
        if (!peek_sub_add_locked(s->identity, epoch, done, ctx)) *handed_off = 1;
        pthread_mutex_unlock(&g_progs_mu);
        return NULL;   // 已在途（真回放或另一线程正在编）：挂为订阅者，完成后再回调踢 PSO
    }
    int claim = stale ? 0 : inflight_claim_locked(s->identity, 1);
    if (claim <= 0 && pf_queued_find_locked(s->identity, cur_ep) < 0)
        n_det = peek_subs_detach_locked(s->identity, detached, PEEK_SUB_MAX);
    pthread_mutex_unlock(&g_progs_mu);
    if (n_det) peek_subs_dispatch(detached, n_det, 0, cur_ep);
    if (claim <= 0) return NULL;   // 换代 / 静默 / 表满
    if (shader_enter()) { inflight_abort(s->identity); return NULL; }
    struct entry *e = work_run(s, NVN_LF_CACHE_MISS, NULL, peek_live() ? WR_BG_LIVE : WR_BG_LIB);   // 库取不到就在本线程现编（nvk_peek_live=0：只取库）
    shader_leave();
    if (!e || e->failed) { if (e) entry_free(e); inflight_abort(s->identity); return NULL; }
    struct entry *used = NULL; int failed = 1;
    const int pr = progs_publish(s->identity, e, NULL, epoch, &used, &failed);
    if (pr < 0) { entry_free(e); return NULL; }
    if (pr == 0) { entry_free(e); return failed || !used ? NULL : &used->prog; }
    return failed ? NULL : &e->prog;
}
// 计算版（rp_shader_peek_compute 交来的）：已发布的直接给；没有的按预热同一条取法（warm_work_run：离线库 → 跨局缓存 → 出包预编库）取，
//   库里取不到、带着请求（crq，nvk_peek_live 开）就在本线程现编（同图形 WR_BG_LIVE）；被拒不发布，交回提交线程自己编、自己学坐标
static _Atomic uint64_t g_pfc_got, g_pfc_miss, g_pfc_full;
static const struct rp_prog *peek_compute_one(const struct nvk_prog_rec *rec, const struct nvk_compute_request *crq, uint64_t epoch) {
    pthread_mutex_lock(&g_progs_mu);
    struct entry *have = progs_get_locked(rec->identity);
    const int stale = epoch != g_progs_epoch;
    int claim = stale || have || inflight_find_locked(rec->identity) ? 0 : inflight_claim_locked(rec->identity, 1);
    pthread_mutex_unlock(&g_progs_mu);
    if (stale) return NULL;
    if (have) return have->failed || have->prog.lib_bad ? NULL : &have->prog;
    if (claim <= 0) return NULL;
    if (shader_enter()) { inflight_abort(rec->identity); return NULL; }
    struct entry *e = warm_work_run(rec, 1);
    if (!e && crq && crq->json) {
        struct s2a_compile_outcome oc; memset(&oc, 0, sizeof oc);
        const uint64_t tc0 = now_ns();
        const enum live_status status = live_compile(crq->session, crq->generation, crq->json, crq->json_bytes, rec->identity, 32u, &oc, NVN_LF_CACHE_MISS, 1);
        const uint64_t tc = now_ns() - tc0;
        atomic_fetch_add_explicit(&g_live_ns, tc, memory_order_relaxed);
        fu_bg_compiled(tc);   // 「首遇并行」行的后台现编（成败都算）
        // 被拒：编译器报缺事实（MISSING_FACT）的交回提交线程——它学坐标后带上重建请求（身份随之变），这一步只有它做；
        //   别的拒绝（12-17 vivo trMx5p：10 份全是 TRANSLATION_DIAGNOSTIC「经内存池表、追不到存储缓冲」）同一身份 = 同一份请求原文，
        //   提交线程再编一遍结局相同（resolve_compute_slow：learned=0 → 失败项、g_failed_perm），这里直接发布失败项，省掉提交线程上那一遍。
        if (status == LIVE_REJECTED && strstr(oc.summary, "\"code\":\"MISSING_FACT\""))
            atomic_fetch_add_explicit(&g_fu_bg_rejected, 1, memory_order_relaxed);
        else if (status == LIVE_REJECTED && (e = calloc(1, sizeof *e))) {
            e->failed = 1; memcpy(e->prog.identity, rec->identity, 32);
            atomic_fetch_add_explicit(&g_n_failed, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&g_fu_bg_final, 1, memory_order_relaxed);
        }
        if (status == LIVE_OK && oc.bytes) {
            uint8_t *bytes = oc.bytes; const size_t len = oc.bytes_len; oc.bytes = NULL;
            atomic_fetch_add_explicit(&g_n_compiled, 1, memory_order_relaxed);
            const char *cdir = getenv("S2A_DIRECT_CACHE_DIR");
            if (cdir && !nvn_plat_flag("no_disk_cache", 0)) s2a_program_cache_store_async(cdir, rec->identity, bytes, len);
            e = build_compute(bytes, len, &crq->source, rec->identity, rec->keys[0], 0);
            if (e && !e->failed) e->fact_ok = (uint8_t)fact_cache_mask(bytes, len, &e->prog, e->fact_mask, &e->fact_probes);
            free(bytes);
        }
        s2a_compile_outcome_free(&oc);
    }
    shader_leave();
    int need_c1 = 0;   // 同预热：程序带 C1 绑定、请求里却没捕获到整段 c1 的不发布（发布了真派发会整笔跳过），留给真派发自己取
    if (e && !e->failed && !(e->prog.c1_ok & 1u))
        for (uint32_t i = 0; i < e->prog.nent[0] && i < RP_PROG_ENT_MAX && !need_c1; i++) need_c1 = rp_prog_ent(&e->prog, 0)[i].src_kind == NVN_RB_C1;
    const int final_fail = e && e->failed && crq && !need_c1;   // 上面定性被拒的失败项：发布（仅它；warm_work_run 的失败照旧不发布）
    if (!e || (e->failed && !final_fail) || need_c1) { if (e) entry_free(e); inflight_abort(rec->identity); return NULL; }
    struct entry *used = NULL; int failed = 1;
    const int pr = progs_publish(rec->identity, e, NULL, epoch, &used, &failed);
    if (pr < 0) { entry_free(e); return NULL; }
    if (pr == 0) { entry_free(e); return failed || !used ? NULL : &used->prog; }
    return failed ? NULL : &e->prog;
}
void s2a_capacity_child(void) __attribute__((weak));   // capacity_affinity.cpp；鸿蒙 / 宿主用例不链它
static void *peek_fetch_main(void *arg) {
    (void)arg;
    // 推演从收窄过的角色线程发起，新线程继承它的窄掩码（12-16 vivo：2,3,4,5 四核，和游戏线程挤）；先放回宽掩码再干活
    if (s2a_capacity_child) s2a_capacity_child();
#if defined(__linux__)
    // prctl 而不是 pthread_setname_np：后者 glibc 要 _GNU_SOURCE 才声明（Linux 宿主夹具 -Werror 编不过），安卓 / glibc 都认 prctl
    (void)prctl(PR_SET_NAME, "nvk-peek-fetch", 0, 0, 0);
#endif
    for (;;) {
        pthread_mutex_lock(&g_pf_mu);
        while (!g_pf_n && !g_pf_nn) pthread_cond_wait(&g_pf_cv, &g_pf_mu);
        int is_notify = 0;
        struct peek_notify_job nj = {0};
        struct peek_fetch_job j = {0};
        if (g_pf_nn) {
            is_notify = 1;
            nj = g_pf_nq[g_pf_nhead]; g_pf_nhead = (g_pf_nhead + 1) % PEEK_NOTIFY_Q; g_pf_nn--;
        } else {
            j = g_pf_q[g_pf_head]; g_pf_head = (g_pf_head + 1) % PEEK_FETCH_Q; g_pf_n--;
        }
        pf_pending_locked();
        pthread_mutex_unlock(&g_pf_mu);
        if (is_notify) {
            const struct rp_prog *bp = NULL;
            if (nj.has_prog && peek_prog_borrow_epoch(nj.identity, nj.epoch, &bp) != 1) bp = NULL;
            atomic_fetch_add_explicit(bp ? &g_pf_got : &g_pf_miss, 1, memory_order_relaxed);
            nj.done(nj.ctx, bp);
            if (bp) rp_shader_prog_return(nj.identity);
            continue;
        }
        int handed_off = 0;
        const struct rp_prog *p = j.crec ? peek_compute_one(j.crec, j.crq, j.epoch) : peek_fetch_one(j.snap, j.epoch, j.qslot, j.done, j.ctx, &handed_off);
        uint8_t ident[32]; const struct rp_prog *bp = NULL;
        if (!handed_off && p) { memcpy(ident, j.crec ? j.crec->identity : j.snap->identity, 32); if (peek_prog_borrow_epoch(ident, j.epoch, &bp) != 1) bp = NULL; }
        snap_free(j.snap); free(j.crec);
        if (j.crq) { nvk_compute_request_release(j.crq); free(j.crq); }
        if (handed_off) continue;
        if (j.crec) atomic_fetch_add_explicit(bp ? &g_pfc_got : &g_pfc_miss, 1, memory_order_relaxed);
        else atomic_fetch_add_explicit(bp ? &g_pf_got : &g_pf_miss, 1, memory_order_relaxed);
        j.done(j.ctx, bp);
        if (bp) rp_shader_prog_return(ident);
    }
    return NULL;
}
int rp_shader_peek_fetch(const struct rp_state *S, const struct rp_shader_req *q, void (*done)(void *ctx, const struct rp_prog *p), void *ctx) {
    if (!S || !q || !done || shader_enter()) return -1;
    uint32_t stages; int nst; struct s2a_direct_compile_context pc; int rc = -1;
    struct s2a_input_identity id; size_t idlen = 0; uint8_t sha[32]; struct work_snap *snap = NULL;
    const int cache_hit = S != &rp_S && g_peek_miss.valid && g_peek_miss.S == S &&
                          g_peek_miss.q.prim == q->prim && g_peek_miss.q.rt_count == q->rt_count &&
                          !memcmp(g_peek_miss.q.rt_format, q->rt_format, sizeof q->rt_format);
    g_peek_miss.valid = 0;
    if (cache_hit) {
        pc = g_peek_miss.pc; stages = g_peek_miss.stages; nst = g_peek_miss.nst; id = g_peek_miss.id;
        memcpy(sha, g_peek_miss.sha, 32);
    } else if (peek_stages(S, q, &pc, &stages, &nst) || peek_identity(S, q, &pc, stages, nst, &g_peek_f, &id, g_peek_idbuf, &idlen, sha)) {
        goto out;
    }
    pthread_mutex_lock(&g_progs_mu);
    const struct entry *have0 = progs_get_locked(sha);
    const uint64_t epoch = g_progs_epoch;
    if (have0) {
        const int ok = !have0->failed && !have0->prog.lib_bad;
        pthread_mutex_unlock(&g_progs_mu);
        if (ok && !pf_notify_push(sha, epoch, 1, done, ctx)) rc = 0;
        goto out;
    }
    if (inflight_find_locked(sha) || pf_queued_find_locked(sha, epoch) >= 0) {
        if (!peek_sub_add_locked(sha, epoch, done, ctx)) rc = 0;
        else atomic_fetch_add_explicit(&g_pf_full, 1, memory_order_relaxed);
        pthread_mutex_unlock(&g_progs_mu);
        goto out;
    }
    pthread_mutex_unlock(&g_progs_mu);
    if (!(snap = snap_capture(&g_peek_f, &id, sha, &pc, stages, nst))) goto out;
    snap->epoch = epoch;
    pthread_mutex_lock(&g_progs_mu);
    if (epoch != g_progs_epoch) { pthread_mutex_unlock(&g_progs_mu); goto out; }
    const struct entry *have1 = progs_get_locked(sha);
    if (have1) {
        const int ok = !have1->failed && !have1->prog.lib_bad;
        pthread_mutex_unlock(&g_progs_mu);
        if (ok && !pf_notify_push(sha, epoch, 1, done, ctx)) rc = 0;
        goto out;
    }
    if (inflight_find_locked(sha) || pf_queued_find_locked(sha, epoch) >= 0) {
        if (!peek_sub_add_locked(sha, epoch, done, ctx)) rc = 0;
        else atomic_fetch_add_explicit(&g_pf_full, 1, memory_order_relaxed);
        pthread_mutex_unlock(&g_progs_mu);
        goto out;
    }
    const int qslot = pf_queued_add_locked(sha, epoch);
    pthread_mutex_unlock(&g_progs_mu);
    if (qslot < 0) { atomic_fetch_add_explicit(&g_pf_full, 1, memory_order_relaxed); goto out; }
    if (!pf_push((struct peek_fetch_job){snap, NULL, NULL, epoch, qslot, done, ctx}, &g_pf_full)) { snap = NULL; rc = 0; }
    else {
        struct peek_sub detached[PEEK_SUB_MAX]; int n_det = 0; uint64_t cur_ep = 0;
        pthread_mutex_lock(&g_progs_mu);
        pf_queued_drop_locked(qslot, sha, epoch);
        cur_ep = g_progs_epoch;
        if (!inflight_find_locked(sha)) n_det = peek_subs_detach_locked(sha, detached, PEEK_SUB_MAX);
        pthread_mutex_unlock(&g_progs_mu);
        if (n_det) peek_subs_dispatch(detached, n_det, 0, cur_ep);
    }
out:
    snap_free(snap);
    shader_leave();
    return rc;
}
static int pf_ensure_started_locked(void) {
    if (g_pf_started) return 0;
    const unsigned want = peek_threads_want();
    unsigned made = 0;
    for (unsigned i = 0; i < want; i++) {
        pthread_t t;
        // 取到程序后 pk_fetch_done / pk_cs_done 在本线程建管线，驱动编译器递归可超安卓缺省栈：
        // 12-20 vivo Adreno 830 首遇进 3D 场景 nvk-peek-fetch 栈溢出（libllvm-qgl.so 同帧递归 512 帧，SEGV_ACCERR）
        if (nvk_driver_thread_create(&t, peek_fetch_main, NULL, 1)) break;
        made++;
    }
    if (!made) return -1;
    atomic_store_explicit(&g_pf_threads, made, memory_order_relaxed);
    g_pf_started = 1;
    return 0;
}
// 交给推演取库线程（第一次交时起线程）。0 = 交上；队满计 full
static int pf_push(struct peek_fetch_job j, _Atomic uint64_t *full) {
    pthread_mutex_lock(&g_pf_mu);
    if (pf_ensure_started_locked()) { pthread_mutex_unlock(&g_pf_mu); return -1; }
    if (g_pf_n == PEEK_FETCH_Q) { pthread_mutex_unlock(&g_pf_mu); atomic_fetch_add_explicit(full, 1, memory_order_relaxed); return -1; }
    g_pf_q[(g_pf_head + g_pf_n) % PEEK_FETCH_Q] = j;
    g_pf_n++;
    pf_pending_locked();
    pthread_cond_signal(&g_pf_cv);
    pthread_mutex_unlock(&g_pf_mu);
    return 0;
}
static int pf_notify_push(const uint8_t identity[32], uint64_t epoch, int has_prog, void (*done)(void *, const struct rp_prog *), void *ctx) {
    pthread_mutex_lock(&g_pf_mu);
    if (pf_ensure_started_locked()) { pthread_mutex_unlock(&g_pf_mu); return -1; }
    if (g_pf_nn == PEEK_NOTIFY_Q) { pthread_mutex_unlock(&g_pf_mu); return -1; }
    struct peek_notify_job nj = {.epoch = epoch, .has_prog = has_prog, .done = done, .ctx = ctx};
    memcpy(nj.identity, identity, 32);
    g_pf_nq[(g_pf_nhead + g_pf_nn) % PEEK_NOTIFY_Q] = nj;
    g_pf_nn++;
    pf_pending_locked();
    pthread_cond_signal(&g_pf_cv);
    pthread_mutex_unlock(&g_pf_mu);
    return 0;
}
static void peek_subs_dispatch(const struct peek_sub *subs, int n, int ok, uint64_t cur_epoch) {
    int queued = 0;
    for (int i = 0; i < n; i++) {
        if (ok && subs[i].epoch == cur_epoch && !pf_notify_push(subs[i].identity, subs[i].epoch, 1, subs[i].done, subs[i].ctx)) {
            queued++;
            continue;
        }
        atomic_fetch_add_explicit(&g_pf_miss, 1, memory_order_relaxed);
        subs[i].done(subs[i].ctx, NULL);
    }
    if (queued > 1) {
        pthread_mutex_lock(&g_pf_mu);
        pthread_cond_broadcast(&g_pf_cv);
        pthread_mutex_unlock(&g_pf_mu);
    }
}
// 推演（计算，rp_shader.h rp_shader_peek_compute）：状态 S 下这次派发会取到的计算程序，与 shader_resolve_compute 同一先后：快表 → 已发布 → 事实复用。
//   全程只读（不采用、不记清单、不写快表、不学坐标、不打日志、不记读数）。在手的、不在手的都交推演取库线程（身份 + c1 副本）：
//   不在手的那边按预热取法取库、取不到就地现编（nvk_peek_live，同图形）后发布，然后在那条线程上把程序借给 done（rp_peek.inc 在那里建计算管线）。
//   0 = 交上；-1 = 没交（状态不全 / 请求建不出 / 已知失败 / 停局 / 队满）
static struct cs_req_buf g_peek_crb;   // 提交线程独占（推演在回放线程上，与 resolve_compute_slow 的那份分开）
int rp_shader_peek_compute(const struct rp_state *S, void (*done)(void *ctx, const struct rp_prog *p), void *ctx,
                           rp_cs_claim_fn claim) {
    if (!S || !done || !(S->skey_ok >> 5 & 1) || S->tex_pool_n <= 0 || shader_enter()) return -1;
    int rc = -1, have_rq = 0; struct nvk_prog_rec *rec = NULL;
    static struct nvk_compute_request rq;
    struct s2a_direct_compile_context pc; memset(&pc, 0, sizeof pc);
    if (s2a_direct_provider_compile_context(&pc) || !pc.profile_json || !pc.profile_bytes) goto out;
    const uint64_t bad_gen = atomic_load_explicit(&g_lib_bad_gen, memory_order_acquire);
    const struct rp_prog *hit = last_find(compute_input_sig(S, &pc), pc.session, pc.generation, bad_gen);
    if (hit == &g_prog_failed_mark) goto out;
    uint8_t ident[32]; const uint8_t *c1 = NULL; uint32_t c1n = 0;
    if (hit) memcpy(ident, hit->identity, 32);
    else {
        char why[256];
        memset(&rq, 0, sizeof rq);
        if (cs_request_build(S, &pc, &g_peek_crb, &rq, why, sizeof why)) goto out;
        have_rq = 1; memcpy(ident, rq.identity, 32);
        if (rq.source.c1 && rq.source.c1_bytes >= NVK_PROG_REC_C1_MIN && rq.source.c1_bytes <= NVK_PROG_REC_C1_MAX) { c1 = rq.source.c1; c1n = rq.source.c1_bytes; }
        const struct rp_prog *fa = nvn_hm_get(&g_fact_aliases, ident);   // 事实复用别名：在手（真派发不取库），交它自己的身份
        if (fa && !fa->lib_bad) { memcpy(ident, fa->identity, 32); c1 = NULL; c1n = 0; }
    }
    pthread_mutex_lock(&g_progs_mu);
    const struct entry *e = progs_get_locked(ident);
    const int failed = e && (e->failed || e->prog.lib_bad);
    const uint64_t epoch = g_progs_epoch;
    pthread_mutex_unlock(&g_progs_mu);
    // 快表先按 compute_input_sig 过滤，未命中才构造规范请求。C1 由控制段和代码切出，
    // 这两段的完整摘要与各自长度都进了请求身份。别名按实际借用的身份判重。
    if (failed || (claim && !claim(ctx, ident))) goto out;
    if (!(rec = calloc(1, sizeof *rec + c1n))) goto out;
    memcpy(rec->identity, ident, 32); rec->stage_mask = 32u; memcpy(rec->keys[0], S->skey[5], 8);
    if (c1n) { memcpy(rec + 1, c1, c1n); (void)rec_c1_put(rec, 0, (const uint8_t *)(rec + 1), c1n); }
    { const int un = cs_unaligned(S, &pc); rec->lp_ok = 2; rec->lp_ssbo_window = (uint8_t)un; }   // 同真派发取库的状态（对齐 / 窗口补偿）
    rec->texture_array_length = (uint32_t)S->tex_pool_n; rec->sampler_array_length = (uint32_t)S->samp_pool_n;
    struct nvk_compute_request *crq = NULL;   // 程序不在手：请求（源快照钉 + 请求原文）整份交给后台，库里取不到就在那边现编（nvk_peek_live，同图形）
    if (have_rq && !e && peek_live() && (crq = malloc(sizeof *crq))) { memcpy(crq, &rq, sizeof rq); memset(&rq, 0, sizeof rq); have_rq = 0; }
    if (!pf_push((struct peek_fetch_job){NULL, rec, crq, epoch, -1, done, ctx}, &g_pfc_full)) { rec = NULL; crq = NULL; rc = 0; }
    if (crq) { nvk_compute_request_release(crq); free(crq); }
out:
    if (have_rq) nvk_compute_request_release(&rq);
    free(rec);
    shader_leave();
    return rc;
}
void rp_shader_peek_compute_stats(uint64_t *got, uint64_t *miss, uint64_t *full) {
    if (got) *got = atomic_load_explicit(&g_pfc_got, memory_order_relaxed);
    if (miss) *miss = atomic_load_explicit(&g_pfc_miss, memory_order_relaxed);
    if (full) *full = atomic_load_explicit(&g_pfc_full, memory_order_relaxed);
}
// 「首遇并行」读数行：有新动静时最多每 5 秒一行（后台线程 / 提交线程都可能触发，按时刻抢一次），换局（rp_shader_reset）强制一行
uint64_t rp_fu_foreign_count(void) __attribute__((weak));   // rp_draw.c：首遇队列交回的管线不是按本笔程序着色器建的、被拒用的次数；隔离宿主用例不链它
static void fu_par_note(int force) {
    const uint64_t now = mono_ms(), last = atomic_load_explicit(&g_fu_note_ms, memory_order_relaxed);
    if (!force && (now - last < 5000 || !atomic_compare_exchange_strong_explicit(&g_fu_note_ms, &(uint64_t){last}, now, memory_order_relaxed, memory_order_relaxed))) return;
    if (force) atomic_store_explicit(&g_fu_note_ms, now, memory_order_relaxed);
    const uint64_t bn = atomic_load(&g_fu_bg_n), wn = atomic_load(&g_fu_wait_n);
    if (!bn && !wn && !atomic_load(&g_fu_fg_n) && !atomic_load(&g_pf_got) && !atomic_load(&g_pf_miss)) return;
    char b[640];
    snprintf(b, sizeof b, "首遇并行：推演取库线程 %u 条（库取不到%s）；后台现编 %llu 份 合计 %llu 毫秒、最长一份 %llu 毫秒、被拒交回提交线程 %llu 份、定性失败直接发布 %llu 份；"
             "推演取库 取到 %llu / 没取到 %llu / 队满 %llu；提交线程等在途 %llu 次 合计 %llu 毫秒、最长一次 %llu 毫秒、等满 %u 毫秒放弃 %llu 次；"
             "提交线程自取程序 %llu 份 合计 %llu 毫秒（其中现编 %llu 毫秒）、最长一份 %llu 毫秒；队列交回非本程序管线被拒 %llu 次",
             atomic_load(&g_pf_threads), peek_live() ? "就地现编" : "不现编（nvk_peek_live=0）",
             (unsigned long long)bn, (unsigned long long)(atomic_load(&g_fu_bg_ns) / 1000000ull), (unsigned long long)(atomic_load(&g_fu_bg_max_ns) / 1000000ull),
             (unsigned long long)atomic_load(&g_fu_bg_rejected), (unsigned long long)atomic_load(&g_fu_bg_final),
             (unsigned long long)atomic_load(&g_pf_got), (unsigned long long)atomic_load(&g_pf_miss), (unsigned long long)atomic_load(&g_pf_full),
             (unsigned long long)wn, (unsigned long long)(atomic_load(&g_fu_wait_ns) / 1000000ull), (unsigned long long)(atomic_load(&g_fu_wait_max_ns) / 1000000ull),
             (unsigned)fu_wait_cap_ms(), (unsigned long long)atomic_load(&g_fu_wait_cap),
             (unsigned long long)atomic_load(&g_fu_fg_n), (unsigned long long)(atomic_load(&g_fu_fg_ns) / 1000000ull),
             (unsigned long long)(atomic_load(&g_fu_fg_live_ns) / 1000000ull), (unsigned long long)(atomic_load(&g_fu_fg_max_ns) / 1000000ull),
             (unsigned long long)(rp_fu_foreign_count ? rp_fu_foreign_count() : 0));
    nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", b);
}
void rp_shader_peek_fetch_stats(uint64_t *got, uint64_t *miss, uint64_t *full) {
    if (got) *got = atomic_load_explicit(&g_pf_got, memory_order_relaxed);
    if (miss) *miss = atomic_load_explicit(&g_pf_miss, memory_order_relaxed);
    if (full) *full = atomic_load_explicit(&g_pf_full, memory_order_relaxed);
}
// 张量核超分网络（rp_shader.h）：源快照里的游戏原始代码区按 tensor_rules.h 认。源快照要 acquire 着读（借用视图在别的线程 keep 时会失效）
int rp_shader_cs_tensor(const uint8_t key[8], unsigned cls[3]) {
    struct s2a_source_entry_view v;
    if (!key || !s2a_source_acquire(key, &v)) return 0;
    const int ok = v.complete && v.code && v.code_bytes && v.control && v.control_bytes >= 8 && nvn2_ctl(v.control);   // HMMA 只有 Switch 2 的程序有
    if (ok) { const s2a_tensor_class k = s2a_tensor_classify(v.code, v.code_bytes); cls[0] = k.hmma; cls[1] = k.hsq; cls[2] = k.srgb; }
    s2a_source_release(v.ref);
    return ok;
}
int rp_shader_reflect_compute(const struct rp_prog **out) {
    *out = NULL;
    if (shader_enter()) { nvn_unimpl("shader", "compile_stopped", NULL); return -1; }
    int rc = -1;
    struct s2a_direct_compile_context pc; memset(&pc, 0, sizeof pc);
    if ((rp_S.skey_ok >> 5 & 1) && shader_texture_pool_ready() && !s2a_direct_provider_compile_context(&pc) && pc.profile_json && pc.profile_bytes) {
        t_cs_refl = 1; rc = resolve_compute_slow(out, &pc); t_cs_refl = 0;
    }
    shader_leave();
    return rc;
}

static _Atomic uint64_t g_n_lib_reject;
// 绑定核对回退（rp_shader.h）：出库程序的声明在绑定期被发现与实际绑定不符——身份打进出库坏表
// （此后 libpack_fetch 一律 miss），并把已发布项标 lib_bad：各命中路径（发布项 / 事实复用 / 结果合并 /
// 在途等待 / 快路）统一绕过它，同身份的下一笔解析落到现编。标记过的对象可能仍被后台借用：
// 不在这里释放，由收尾的借用判据统一回收。
int rp_shader_lib_reject(const struct rp_prog *p) {
    if (!p || !p->lib_sourced) return 0;
    libpack_mark_bad(p->identity, NULL);
    lib_entry_retire(p);
    uint64_t n = atomic_fetch_add(&g_n_lib_reject, 1) + 1;
    if (n <= 4 || !(n & 63)) { char b[160]; snprintf(b, sizeof b, "出库程序绑定核对拒收、退回现编（第 %llu 个，身份 %02x%02x%02x%02x…）", (unsigned long long)n,
        p->identity[0], p->identity[1], p->identity[2], p->identity[3]); nvn_plat_log(NVN_PLAT_LOG_INFO, "shader", b); }
    return 1;
}
unsigned rp_shader_fact_entries(void) { return g_fact_aliases.n + g_fact_variants.n; }   // 只有提交线程读写，同别名表
void rp_shader_reset(void) {
    fact_warm_drop_all();
    fact_cache_reset();
    if (g_pool_programs || g_pool_request_rejected) pool_stats("reset");
    fu_par_note(1);   // 首遇并行本局收尾一行（逐项耗时读数）
    // 后台预热一律不得越过这一步进会话收尾：先有界静默（置位后后台不再发布），再释放。
    // Lead 的调度器在 Stop 时已经调过一次 nvk_shader_warm_quiesce（幂等）；这里再调是为了不依赖调用顺序。
    // 静默判据现在同时含「程序借用」：借用方手里还握着 rp_prog*，这一步释放 entry 就是 UAF。
    if (nvk_shader_warm_quiesce(200)) nvn_plat_log(NVN_PLAT_LOG_RED, "warm", "【红】着色器收尾：预热带后台工作 / 程序借用没在预算内静默（迟到结果按代际丢弃；程序记录按下面的借用判据处理）");
    lp_diag_end(nvk_shader_inflight());
    nvk_prog_warm_reset();
    pthread_mutex_lock(&g_progs_mu);
    // 收尾读数先取快照（正常收尾成功后计数清零，读数还得记在本局名下）。
    struct borrow_snap bs;
    bs.borrowed = g_borrowed; bs.peak = g_borrow_peak; bs.rejected = g_borrow_rejected;
    bs.unmatched = g_borrow_unmatched; bs.retained = g_retained_progs;
    g_progs_epoch++;   // 换代：之后任何在途构建都不得再发布（预热带会释放自己那份 entry）
    {   // 结果合并：同一个 entry 可能挂在多个身份键下（别名）。拥有者只留第一次见到的那一格，其余格置空——下面按格释放 / 计数时每个 entry 只算一次
        for (uint32_t i = 0; i < g_progs.cap; i++) { struct entry *e = (struct entry *)nvn_hm_val_at(&g_progs, i); if (e) e->seen = 1; }
        for (uint32_t i = 0; i < g_progs.cap; i++) {
            struct entry *e = (struct entry *)nvn_hm_val_at(&g_progs, i);
            if (!e) continue;
            if (e->seen) e->seen = 0; else nvn_hm_val_set(&g_progs, i, NULL);
        }
    }
    if (bs.borrowed) {
        // 借用没归零：这些 entry 不能释放——借用方手里的 rp_prog* 指向它们，归还前仍要能读。
        // 表结构照样换成空表：旧 entry 的 nvn_gpu_shader 属于本世代设备，下一局按身份命中它就是悬垂句柄。
        // 旧 entry 整份泄漏到进程结束（只有「借用超时未归」这条异常路径会泄漏，每次收尾至多一批）；
        // 宁可泄漏，也不 UAF——归还之后这里也不再回收，因为迟到归还与回收之间没有可证明的顺序。
        uint64_t held = 0;
        for (uint32_t i = 0; i < g_progs.cap; i++) if (nvn_hm_val_at(&g_progs, i)) held++;
        g_retained_progs += held;
        bs.retained = g_retained_progs;
    } else {
        for (uint32_t i = 0; i < g_progs.cap; i++) entry_free((struct entry *)nvn_hm_val_at(&g_progs, i));
        for (unsigned i = 0; i < g_n_orphan; i++) entry_free(g_orphan[i]);   // lib_bad 顶替下来的孤儿项：借用已归零，这里统一回收
        g_n_orphan = 0;
        g_borrow_peak = 0; g_borrow_rejected = 0; g_borrow_unmatched = 0;
        g_borrow_full_said = g_borrow_unmatched_said = 0;
    }
    for (uint32_t i = 0; i < g_canon_pub.cap; i++) {
        struct canon_pub *pub = nvn_hm_val_at(&g_canon_pub, i);
        while (pub) {
            struct canon_pub *next = pub->next;
            free((void *)pub->input);
            free(pub);
            pub = next;
        }
    }
    atomic_store_explicit(&g_canon_pub_n, 0, memory_order_release);
    free(g_canon_pub.slots); nvn_hm_init(&g_canon_pub, sizeof(uint64_t));
    free(g_progs.slots); nvn_hm_init(&g_progs, 32);
    for (uint32_t i = 0; i < g_refl.cap; i++) entry_free((struct entry *)nvn_hm_val_at(&g_refl, i));   // 只要反射的程序：没有借用方（只有提交线程的 rp_tensor.inc 用，收尾前已清）
    free(g_refl.slots); nvn_hm_init(&g_refl, 32);
    for (uint32_t i = 0; i < g_warm_rep.cap; i++) free(nvn_hm_val_at(&g_warm_rep, i));
    free(g_warm_rep.slots); nvn_hm_init(&g_warm_rep, WARM_REP_KEY_BYTES);
    free(g_res_tab.slots); nvn_hm_init(&g_res_tab, 32);   // 结果表只借用 entry，随上面的释放一起清
    atomic_store_explicit(&g_res_ready, 0, memory_order_release);
    memset(g_inflight, 0, sizeof g_inflight);
    memset(g_pf_used, 0, sizeof g_pf_used);
    struct peek_sub reset_subs[PEEK_SUB_MAX];
    const int n_reset_subs = peek_subs_detach_all_locked(reset_subs, PEEK_SUB_MAX);
    g_inflight_n = g_inflight_bg = 0;
    g_warm_quiesced = 0;   // 下一局重新允许（open 也会清）
    pthread_mutex_unlock(&g_progs_mu);
    for (int i = 0; i < n_reset_subs; i++) reset_subs[i].done(reset_subs[i].ctx, NULL);
    g_peek_miss.valid = 0;
    lp_prepared_reset();
    g_profile.ok = 0;
    // 快路的表随会话释放：里面存的是 rp_prog*，跨会话留着就是悬空指针。计算程序的快路也存在这张表里
    // （摘要首项是计算专用的域标记），这一次释放一并带走；下一次存项时再按需分配。
    last_tab_free(g_last_tab); g_last_tab = NULL;
    g_prog_epoch_reval = -1;
    if (g_prog_hitch > 0) {
        nvn_hm_clear(&g_prog_diag_seen, NULL);
        nvk_prog_epoch_hitch_take(NULL, 0);
    }
    g_prog_hitch = -1;
    memset(g_comb_sig, 0, sizeof g_comb_sig);
    memset(g_high_sig, 0, sizeof g_high_sig);
    memset(g_peek_comb, 0, sizeof g_peek_comb); memset(g_peek_sep, 0, sizeof g_peek_sep); memset(g_peek_high, 0, sizeof g_peek_high);
    g_high_zero_sig.ok = 0;
    memset(g_slot_fact, 0, sizeof g_slot_fact);
    free(g_sbu); g_sbu = NULL; g_sbu_cap = g_sbu_n = 0; g_sbu_on = -1;   // 「阶段键 → 用到的存储缓冲槽」缓存：随库走，换局 / 换库根不留旧答案；开关下一局重读
    memset(g_ubo_need, 0, sizeof g_ubo_need); g_ubo_need_n = 0; g_ubo_learned = 0; atomic_store(&g_ubo_default_fact, 0);
    memset(g_ubo_seed_seen, 0, sizeof g_ubo_seed_seen); atomic_store(&g_ubo_seeded, 0); atomic_store(&g_ubo_learnt, 0); g_ubo_cache_loaded = 0;   // 照库种坐标的「查过」表随坐标表一起清
    memset(g_idg, 0, sizeof g_idg); memset(g_idg_set, 0, sizeof g_idg_set);
    g_idg_groups = g_idg_idents = g_idg_resolves = g_idg_compiles = g_idg_loads = g_idg_multi = 0; g_idg_last_ns = 0;
    g_cs_hits = g_cs_misses = g_cs_hit_ns = g_cs_miss_ns = 0; g_mark_cs_hits = g_mark_cs_misses = g_mark_cs_hit_ns = g_mark_cs_miss_ns = 0;
    g_cache_calls = g_cache_hits = g_cache_misses = g_cache_hit_ns = g_cache_miss_ns = 0; g_sig_recomp = 0;
    g_mark_calls = g_mark_hits = g_mark_misses = g_mark_hit_ns = g_mark_miss_ns = g_mark_sig = 0;
    g_texpool_logged = g_texpool_last_over_limit = g_texpool_diag = 0; g_pool_log_ms = 0; g_pool_log_dirty = 0;
    g_pool_programs = g_pool_attempts = g_pool_compiled = g_pool_rejected = g_pool_unsupported = 0;
    g_pool_request_rejected = g_pool_request_facts = g_pool_request_other = 0;
    g_pool_reason_count = 0; memset(g_pool_reasons, 0, sizeof g_pool_reasons);
    g_reject_lines = g_img_reject_lines = g_reject_total = g_img_reject_total = 0;
    // 收尾读数：被拒绝时 RED（未静默状态留在读数里），正常收尾 INFO（借用 0 也打，证明判据看过借用）。
    borrow_log(bs.borrowed ? NVN_PLAT_LOG_RED : NVN_PLAT_LOG_INFO, "reset", &bs);
}

// ---------- 对预热/管线配方的只读接口（rp_shader.h）----------
int rp_shader_prog_identity(const struct rp_prog *p, uint8_t out[32]) {
    if (!p || !out) return 0;
    uint8_t acc = 0;
    for (int i = 0; i < 32; i++) acc |= p->identity[i];
    if (!acc) return 0;   // 全 0 = 没有身份（失败项 / 还没算出来）：这种程序不进任何清单
    memcpy(out, prog_warm_identity(p), 32);   // 管线配方清单记代表身份：同一组句柄的管线只记一条
    return 1;
}
int rp_shader_prog_by_identity(const uint8_t identity[32], const struct rp_prog **out) {
    if (!identity || !out) return 0;
    *out = NULL;
    pthread_mutex_lock(&g_progs_mu);
    struct entry *e = progs_get_locked(identity);
    if (e && !e->failed) *out = &e->prog;
    pthread_mutex_unlock(&g_progs_mu);
    return *out ? 1 : 0;
}
// 借用：把「这个身份正在被用」登记进 g_progs_mu 下的借用表。借到的 rp_prog* 在归还前不会被
// rp_shader_reset 释放（收尾先等借用归零，超时就把记录改成进程级泄漏，见 rp_shader_reset）。
//   1 = 借到（*out 有效，跨线程只读；必须配一次 rp_shader_prog_return 同一个身份）
//   0 = 这个身份还没发布（含解析失败项：失败项不是可用程序，口径同 rp_shader_prog_by_identity）
//  -1 = 会话已停 / 参数错 / 借用表满（表满如实失败并计数，绝不静默降级成裸指针）
static int peek_prog_borrow_epoch(const uint8_t identity[32], uint64_t epoch, const struct rp_prog **out) {
    if (out) *out = NULL;
    if (!identity || !out) return -1;
    pthread_mutex_lock(&g_progs_mu);
    if (shader_stopped() || epoch != g_progs_epoch) { pthread_mutex_unlock(&g_progs_mu); return 0; }
    struct entry *e = progs_get_locked(identity);
    if (!e || e->failed || e->prog.lib_bad) { pthread_mutex_unlock(&g_progs_mu); return 0; }
    struct borrow_ent *slot = NULL;
    for (unsigned i = 0; i < BORROW_SLOTS && !slot; i++)
        if (g_borrow[i].n && !memcmp(g_borrow[i].identity, identity, 32)) slot = &g_borrow[i];
    if (!slot) for (unsigned i = 0; i < BORROW_SLOTS; i++)
        if (!g_borrow[i].n) { memset(&g_borrow[i], 0, sizeof g_borrow[i]); memcpy(g_borrow[i].identity, identity, 32); slot = &g_borrow[i]; break; }
    if (!slot) {
        g_borrow_rejected++;
        int said = g_borrow_full_said; g_borrow_full_said = 1;
        pthread_mutex_unlock(&g_progs_mu);
        if (!said) nvn_plat_log(NVN_PLAT_LOG_RED, "shader", "【红】程序借用表满（256 格）：这次不交给调用方裸指针，按取不到处理（读数里记「拒绝」）");
        return -1;
    }
    slot->n++;
    g_borrowed++;
    if (g_borrowed > g_borrow_peak) g_borrow_peak = g_borrowed;
    *out = &e->prog;
    pthread_mutex_unlock(&g_progs_mu);
    return 1;
}
int rp_shader_prog_borrow(const uint8_t identity[32], const struct rp_prog **out) {
    if (out) *out = NULL;
    if (!identity || !out) {
        pthread_mutex_lock(&g_progs_mu); g_borrow_rejected++; pthread_mutex_unlock(&g_progs_mu);
        return -1;
    }
    pthread_mutex_lock(&g_progs_mu);
    if (shader_stopped()) { g_borrow_rejected++; pthread_mutex_unlock(&g_progs_mu); return -1; }
    struct entry *e = progs_get_locked(identity);
    // 撤下的出库版（lib_bad：绑定核对拒收 / 输出核对撤下）不再借出：同一身份的现编版发布前，身份表里还挂着它，借给后台建管线就是按错的着色器建
    if (!e || e->failed || e->prog.lib_bad) { pthread_mutex_unlock(&g_progs_mu); return 0; }
    struct borrow_ent *slot = NULL;
    for (unsigned i = 0; i < BORROW_SLOTS && !slot; i++)
        if (g_borrow[i].n && !memcmp(g_borrow[i].identity, identity, 32)) slot = &g_borrow[i];
    if (!slot) for (unsigned i = 0; i < BORROW_SLOTS; i++)
        if (!g_borrow[i].n) { memset(&g_borrow[i], 0, sizeof g_borrow[i]); memcpy(g_borrow[i].identity, identity, 32); slot = &g_borrow[i]; break; }
    if (!slot) {
        g_borrow_rejected++;
        int said = g_borrow_full_said; g_borrow_full_said = 1;
        pthread_mutex_unlock(&g_progs_mu);
        if (!said) nvn_plat_log(NVN_PLAT_LOG_RED, "shader", "【红】程序借用表满（256 格）：这次不交给调用方裸指针，按取不到处理（读数里记「拒绝」）");
        return -1;
    }
    slot->n++;
    g_borrowed++;
    if (g_borrowed > g_borrow_peak) g_borrow_peak = g_borrowed;
    *out = &e->prog;
    pthread_mutex_unlock(&g_progs_mu);
    return 1;
}
// 归还：与一次成功的借用一一对应（参数是同一个身份）。归零时广播：预热静默 / 收尾正在
// g_progs_cv 上等「后台在途 + 借用」。没有对应借用的归还是调用方 bug：计数 + 报一次红，表不动。
void rp_shader_prog_return(const uint8_t identity[32]) {
    pthread_mutex_lock(&g_progs_mu);
    struct borrow_ent *slot = NULL;
    if (identity) for (unsigned i = 0; i < BORROW_SLOTS; i++)
        if (g_borrow[i].n && !memcmp(g_borrow[i].identity, identity, 32)) { slot = &g_borrow[i]; break; }
    if (!slot) {
        g_borrow_unmatched++;
        int said = g_borrow_unmatched_said; g_borrow_unmatched_said = 1;
        pthread_mutex_unlock(&g_progs_mu);
        if (!said) nvn_plat_log(NVN_PLAT_LOG_RED, "shader", "【红】程序借用：归还了一个没有对应借用的身份（调用方 bug，已计数；借用表不变）");
        return;
    }
    slot->n--;
    if (g_borrowed) g_borrowed--;
    if (!slot->n) memset(slot, 0, sizeof *slot);   // 空槽：身份不作数，下次借用整格重写
    // 归零这一下就是静默 / 收尾等的那个点；广播是幂等的，多叫醒几次无妨。
    pthread_cond_broadcast(&g_progs_cv);
    pthread_mutex_unlock(&g_progs_mu);
}
// 当前未归还借用数：[任意线程]。管线预热侧用它判断「现在收尾会不会被拒绝」。
int rp_shader_prog_borrowed(void) {
    pthread_mutex_lock(&g_progs_mu);
    int n = (int)g_borrowed;
    pthread_mutex_unlock(&g_progs_mu);
    return n;
}

// ---------- 预热：按跨会话清单重建成已发布的程序对象 ----------
// [后台]（Lead 的 nvn_warm.c 单线程调用）。语义：
//   0 = 已发布到 g_progs（同身份早已发布也算 0）；
//   1 = 该身份已被真实 draw 在途构建（同一张在途表）——立即返回，不占预热线程等编译；
//  -1 = 失败（跨局缓存/离线库里没有这份身份的结果字节，或 parse/建对象失败；已计数，本局不再重试）。
// 只按内容身份读盘 + parse + 建对象：清单里没有编译事实，预热不重建编译请求、不启动编译 worker；
// 现编请求只能由真实 draw/dispatch 捕获，预热读不到结果时让真实首用走需求路径。
static int nvk_gpl_warm_retain_pair(nvn_gpu_shader vs, nvn_gpu_shader fs);
static void nvk_gpl_warm_enqueue_retained(nvn_gpu_shader sh_vs, nvn_gpu_shader sh_fs, int clip_neg1, int padded);

int nvk_prog_warm_build(const struct nvk_prog_rec *rec) {
    if (!rec) return -1;
    int nst = stage_nst(rec->stage_mask);
    if (!nst) { warm_diag("程序预热：阶段掩码 %#x 不是 VS/FS/GS 组合，整条跳过", (unsigned)rec->stage_mask); nvk_prog_warm_stat_build(-1); return -1; }
    if (shader_stopped()) { warm_diag("程序预热：会话已置停局位，预热停止发布"); nvk_prog_warm_stat_build(-1); return -1; }   // 发布前校验：停局后不再建对象
    if (rec->stage_mask != 32u && alias_on()) {   // 结果合并目前只覆盖图形程序
        struct alias_key ak; memset(&ak, 0, sizeof ak);
        ak.nst = nst; ak.c1_ok = (uint8_t)(rec->c1_ok & (uint8_t)((1u << nst) - 1u));
        for (int st = 0; st < nst; st++) { ak.c1[st] = rec->c1[st]; ak.c1_len[st] = rec->c1_len[st]; }
        if (alias_try(rec->identity, 1, &ak, NULL)) { nvk_prog_warm_stat_build(0); return 0; }
    }
    uint64_t epoch;
    pthread_mutex_lock(&g_progs_mu);
    struct entry *have = progs_get_locked(rec->identity);
    if (have) {
        int failed = have->failed;
        nvn_gpu_shader h_vs = NULL, h_fs = NULL;
        int h_cn1 = 0, h_pad = 0;
        if (!failed && !have->prog.lib_bad && !shader_stopped() && !g_warm_quiesced) {
            canon_publish_locked(rec->identity, have);
            if (rec->stage_mask == 3u && nvk_gpl_warm_retain_pair(have->prog.sh[0], have->prog.sh[1])) {
                h_vs = have->prog.sh[0]; h_fs = have->prog.sh[1];
                h_cn1 = (have->prog.z_raw && rec->depth_neg1) ? 1 : 0;
                h_pad = have->link_padded ? 1 : 0;
            }
        }
        pthread_mutex_unlock(&g_progs_mu);
        if (h_vs && h_fs) nvk_gpl_warm_enqueue_retained(h_vs, h_fs, h_cn1, h_pad);
        nvk_prog_warm_stat_build(failed ? -1 : 0);
        return failed ? -1 : 0;
    }
    if (inflight_find_locked(rec->identity)) {
        pthread_mutex_unlock(&g_progs_mu);
        nvk_prog_warm_stat_build(1);   // 真实 draw 正在构建同一身份：稍后重试，别在这里等
        return 1;
    }
    int claim = inflight_claim_locked(rec->identity, 1);
    epoch = g_progs_epoch;
    pthread_mutex_unlock(&g_progs_mu);
    if (claim < 0) { warm_diag("程序预热：认领失败（停局 / 预热已静默 / 在途表满）"); nvk_prog_warm_stat_build(-1); return -1; }
    // 建后端着色器 / 发布这段按「会话在工作」计数：停局会等它（有界），停局后不再开新的。
    // shader_enter 返回 0 = 已登记（与 rp_shader_resolve 的用法同一口径：非 0 才是停局拒绝）。
    // 这里曾经写成 !shader_enter()，等于「登记成功就中止」——真机上表现为预热 2727 条全部失败、建 0。
    if (shader_enter()) { warm_diag("程序预热：会话已置停局位，预热停止建设备对象"); inflight_abort(rec->identity); nvk_prog_warm_stat_build(-1); return -1; }
    struct entry *e = warm_work_run(rec, nst);
    shader_leave();
    // 清单记录缺 c1，但这份程序真的带 C1 绑定（BRX 跳表着色器：火把/粒子等）：**不能发布**。
    // 发布出去的程序 c1_ok=0，rp_draw 会把所有带 C1 绑定的绘制跳过（"c1_segment_not_captured"）——画面直接缺光/发黑。
    // 这里如实拒绝（计 retried），留给真实 draw 用源快照现场编：那次会把 c1 一起记进清单，下一局这条就修好了。
    if (e && !e->failed) {
        int need = 0;
        for (int st = 0; st < nst && st < RP_PROG_STAGES; st++) {
            if (e->prog.c1_ok & (1u << st)) continue;
            for (uint32_t i = 0; i < e->prog.nent[st] && i < RP_PROG_ENT_MAX; i++)
                if (rp_prog_ent(&e->prog, st)[i].src_kind == NVN_RB_C1) { need = 1; break; }
            if (need) break;
        }
        if (need) {
            static _Atomic unsigned n;
            unsigned k = atomic_fetch_add(&n, 1);
            if (k < 4) {
                char b[176];
                snprintf(b, sizeof b, "程序预热：清单 c1_ok=%#x 缺 C1 绑定所需的常量段，拒绝发布（留现场编，本次第 %u 条）",
                         (unsigned)rec->c1_ok, k + 1);
                nvn_plat_log(NVN_PLAT_LOG_INFO, "warm", b);
            }
            entry_free(e);
            inflight_abort(rec->identity);
            nvk_prog_warm_stat_build(-1);
            return -1;   // 本局不再重试（重试也没用，清单要等真实 draw 把 c1 记回去）；真实 draw 会自己备出来
        }
    }
    if (!e) {   // 缓存/离线库里没有这份身份的结果字节：正常分支（不是 bug），真实 draw 到时发需求编译
        inflight_abort(rec->identity);
        nvk_prog_warm_stat_build(-1);
        return -1;
    }
    struct entry *used = NULL;
    int failed = 1;
    // GPL warm 成对数据源：在 progs_publish 移交 e 所有权前 retain (sh[VS], sh[FS])，零二次解析/合成，
    // 严格配对 release（发布成功移交后台队列，失败或取消立即释放）。
    nvn_gpu_shader gpl_vs = NULL, gpl_fs = NULL;
    int gpl_cn1 = 0, gpl_pad = 0;
    if (rec->stage_mask == 3u && !e->failed && !e->prog.lib_bad && nvk_gpl_warm_retain_pair(e->prog.sh[0], e->prog.sh[1])) {
        gpl_vs = e->prog.sh[0];
        gpl_fs = e->prog.sh[1];
        gpl_cn1 = (e->prog.z_raw && rec->depth_neg1) ? 1 : 0;
        gpl_pad = e->link_padded ? 1 : 0;
    }
    struct fact_warm_pend *fwp = fact_warm_prepare(rec->identity, e);   // 发布前备好（见 fact_warm_prepare）
    int pr = progs_publish(rec->identity, e, rec, epoch, &used, &failed);
    if (pr == 1 && !failed) fact_warm_push(fwp, epoch); else free(fwp);   // 只登记本线程发布成功的那份
    if (pr < 0) {
        if (gpl_vs) nvn_gpu_shader_release(gpl_vs);
        if (gpl_fs) nvn_gpu_shader_release(gpl_fs);
        warm_diag("程序预热：发布被拒（停局 / 换代 / 预热已静默）"); entry_free(e); nvk_prog_warm_stat_build(-1); return -1;
    }   // 停局 / 换代 / 已静默：丢弃
    if (pr == 0) entry_free(e);   // 首次结果为准（同身份早已发布，含失败项）
    if (gpl_vs && gpl_fs) {
        if (!failed) nvk_gpl_warm_enqueue_retained(gpl_vs, gpl_fs, gpl_cn1, gpl_pad);
        else { nvn_gpu_shader_release(gpl_vs); nvn_gpu_shader_release(gpl_fs); }
    }
    int rc = failed ? -1 : 0;     // 失败标志在发布锁内读好带出来（发布后 entry 归缓存，不能再碰）
    nvk_prog_warm_stat_build(rc);
    return rc;
}

// [收尾线程] 预热线程退出后收拢后台在途构建：置静默（此后预热带一律不得发布），并最多等 budget_ms。
// 返回 0 = 已静；1 = 预算内没静（如实返回，调用方按保留会话处理）。有界：绝不等编译服务。
// 「静默」= 程序构建在途（g_inflight_bg）归零 **且** 程序借用归零：
//   · 前者只说明没有后台构建还在发布（迟到结果由代际 / 静默位丢弃）；
//   · 后者才说明没有消费者还握着 rp_prog*（rp_shader_reset 释放 entry 的前提）。
// 只等前者就是这条 P1：管线预热在用程序时 quiesce 返回 0，随后 reset 释放 entry → UAF。
int nvk_shader_warm_quiesce(uint32_t budget_ms) {
    uint64_t deadline = mono_ms() + budget_ms;
    pthread_mutex_lock(&g_progs_mu);
    g_warm_quiesced = 1;
    while (g_inflight_bg > 0 || g_borrowed > 0) {
        uint64_t now = mono_ms();
        if (now >= deadline) break;
        uint64_t left = deadline - now;
        uint32_t slice = left > 20 ? 20u : (uint32_t)left;
        struct timespec dl;
        clock_gettime(CLOCK_MONOTONIC, &dl);
        dl.tv_nsec += (long)slice * 1000000L;
        while (dl.tv_nsec >= 1000000000L) { dl.tv_sec++; dl.tv_nsec -= 1000000000L; }
        (void)s2a_cond_wait_mono(&g_progs_cv, &g_progs_mu, &dl);
    }
    int busy = (int)(g_inflight_bg + g_borrowed);
    pthread_mutex_unlock(&g_progs_mu);
    return busy == 0 ? 0 : 1;
}

static void lp_warm_marker(char dir[512], uint8_t mark[32], const char *root,
                           const char *subdir, const char *domain,
                           const struct nvk_driver_cache_status *cache,
                           const struct s2a_direct_compile_context *pc) {
    const char *name = strrchr(root, '/');
    const char *state = getenv("S2A_DIRECT_CACHE_DIR");
    if (!state || !state[0] || !cache->persistent || !name || strncmp(name, "/sha256-", 8) ||
        strlen(name + 8) != 64 || strspn(name + 8, "0123456789abcdef") != 64)
        return;
    const int n = snprintf(dir, 512, "%s/%s", state, subdir);
    if (n < 0 || n >= 512) { dir[0] = 0; return; }
    // 安装时用清单摘要命名不可变版本。
    s2a_sha256 sha;
    s2a_sha256_init(&sha);
    s2a_sha256_update(&sha, domain, strlen(domain) + 1);
    if (nvk_gpl_dynrender_on() || nvk_gpl_eds_on()) {
        const int sets = nvk_gpl_stage_sets_on();
        const char *tag = (nvk_gpl_dynrender_on() && nvk_gpl_eds_on())
                              ? (sets ? "gpl-dr-eds-v3" : "gpl-dr-eds-s0-v3")
                          : nvk_gpl_dynrender_on()
                              ? (sets ? "gpl-dr-v1" : "gpl-dr-s0-v1")
                              : (sets ? "gpl-eds-v3" : "gpl-eds-s0-v3");
        s2a_sha256_update(&sha, tag, strlen(tag) + 1);
    } else if (nvk_gpl_stage_sets_on())
        s2a_sha256_update(&sha, "gpl-sets-v2", sizeof "gpl-sets-v2");
    else if (nvk_lp_dynset_limit() > 0)
        s2a_sha256_update(&sha, "dynset-v1", sizeof "dynset-v1");
    s2a_sha256_update(&sha, name + 8, 64);
    s2a_sha256_update(&sha, cache->uuid, sizeof cache->uuid);
    s2a_sha256_update(&sha, pc->profile_hash, strlen(pc->profile_hash) + 1);
    s2a_sha256_update(&sha, pc->translator_closure, strlen(pc->translator_closure) + 1);
    s2a_sha256_update(&sha, &pc->direct_abi, sizeof pc->direct_abi);
    s2a_sha256_final(&sha, mark);
}

struct lp_warm_attested {
    char dir[512];
    uint8_t key[32], digest[32];
    uint64_t epoch, generation;
};

// Completion publication and writer renewal share one owner. Neither takes the
// backend cache lock across file I/O. Entries own their paths beyond plan teardown.
static pthread_mutex_t g_lp_warm_marks_mu = PTHREAD_MUTEX_INITIALIZER;
static struct lp_warm_attested g_lp_warm_mark;
static struct lp_warm_attested g_lp_warm_mark_gpl;
static uint64_t g_lp_warm_broken_epoch;

static struct lp_warm_attested *lp_warm_mark_slot_locked(const char *dir) {
    const char *name = strrchr(dir, '/');
    if (name && !strcmp(name + 1, "libpack-gpl-warm")) return &g_lp_warm_mark_gpl;
    return &g_lp_warm_mark;
}

static void lp_warm_remember_locked(const char *dir,
                                    const uint8_t key[32], const struct nvk_driver_cache_status *cache,
                                    uint64_t generation) {
    struct lp_warm_attested *m = lp_warm_mark_slot_locked(dir);
    memcpy(m->key, key, sizeof m->key);
    memcpy(m->digest, cache->saved_digest, sizeof m->digest);
    snprintf(m->dir, sizeof m->dir, "%s", dir);
    m->epoch = cache->epoch;
    m->generation = generation;
}

static int lp_warm_mark_hit(const char *dir,
                            const uint8_t mark[32], const struct nvk_driver_cache_status *before) {
    if (!dir[0] || !nvk_driver_cache_loaded_complete(before)) return 0;
    pthread_mutex_lock(&g_lp_warm_marks_mu);
    struct nvk_driver_cache_status current = {0};
    uint8_t *payload = NULL;
    size_t n = 0;
    const int same = before->epoch != g_lp_warm_broken_epoch &&
        nvn_gpu_vk_pipe_cache_status(&current, 0) && current.epoch == before->epoch &&
        nvk_driver_cache_loaded_complete(&current) &&
        !s2a_program_cache_load(dir, mark, &payload, &n, NULL, NULL, 0) &&
        n == sizeof current.saved_digest && !memcmp(payload, current.saved_digest, n);
    if (same) lp_warm_remember_locked(dir, mark, &current, 0);
    free(payload);
    pthread_mutex_unlock(&g_lp_warm_marks_mu);
    return same;
}

static int lp_warm_receipt_covers(const struct nvk_driver_cache_status *cache, uint64_t epoch,
                                  uint64_t generation) {
    return cache->epoch == epoch && !cache->saving && cache->committed >= generation &&
           nvk_driver_cache_blob_complete(cache);
}

// 0 = no receipt yet, 1 = published, -1 = attempted and could not write.
static int lp_warm_mark_store(const char *dir,
                              const uint8_t key[32], uint64_t epoch, uint64_t generation) {
    pthread_mutex_lock(&g_lp_warm_marks_mu);
    int result = 0;
    struct nvk_driver_cache_status cache = {0};
    if (epoch != g_lp_warm_broken_epoch && nvn_gpu_vk_pipe_cache_status(&cache, 0) &&
        lp_warm_receipt_covers(&cache, epoch, generation)) {
        result = s2a_program_cache_store(dir, key, cache.saved_digest, sizeof cache.saved_digest, NULL, 0) ? -1 : 1;
        if (result == 1) lp_warm_remember_locked(dir, key, &cache, generation);
    }
    pthread_mutex_unlock(&g_lp_warm_marks_mu);
    return result;
}

void nvk_shader_driver_cache_saved(uint64_t epoch, uint64_t generation,
                                   const uint8_t previous[32], const uint8_t digest[32], int continued) {
    if (!previous) return;
    unsigned renewed = 0, revoked = 0;
    pthread_mutex_lock(&g_lp_warm_marks_mu);
    if (!continued) g_lp_warm_broken_epoch = epoch;
    struct lp_warm_attested *marks[2] = {&g_lp_warm_mark, &g_lp_warm_mark_gpl};
    for (unsigned i = 0; i < 2; ++i) {
        struct lp_warm_attested *m = marks[i];
        if (m->epoch != epoch) continue;
        if (!continued) {
            // A later save can reproduce an older SHA even after continuity broke.
            const uint8_t no_receipt[32] = {0};
            if (s2a_program_cache_store(m->dir, m->key, no_receipt, sizeof no_receipt, NULL, 0))
                nvn_plat_log(NVN_PLAT_LOG_WARN, "warm", "libpack warm: marker revocation write failed");
            else revoked = 1;
            m->epoch = 0;
        } else if (generation >= m->generation && !memcmp(m->digest, previous, sizeof m->digest)) {
            if (s2a_program_cache_store(m->dir, m->key, digest, sizeof m->digest, NULL, 0)) {
                m->epoch = 0;
                nvn_plat_log(NVN_PLAT_LOG_WARN, "warm", "libpack warm: marker renewal write failed");
            } else {
                memcpy(m->digest, digest, sizeof m->digest);
                renewed = 1;
            }
        }
    }
    pthread_mutex_unlock(&g_lp_warm_marks_mu);
    if (renewed || revoked) {
        char log[112];
        snprintf(log, sizeof log, "libpack warm: driver_cache_receipts renewed=%u revoked=%u generation=%llu",
                 renewed, revoked, (unsigned long long)generation);
        nvn_plat_log(NVN_PLAT_LOG_INFO, "warm", log);
    }
}

#include "nvk_gfx_canon_warm.inc"
#include "nvk_gpl_warm.inc"
