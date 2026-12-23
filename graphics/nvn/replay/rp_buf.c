// 内存池在后端的镜像缓冲，与缓冲类命令。
// iOS 上内存池就是零拷贝的 MTLBuffer（nvn_mtl.m pool_add @556），GPU 直接读游戏内存。Vulkan 没有通用的等价物，这里的做法是：
//   · 游戏内存是唯一真值；每个被当缓冲用到的池在后端有一份等大的镜像，按页同步；
//   · 同步点 = 每次使用点（绘制 / 派发 / 拷贝取这段地址时）：自上次同步后被写过的页，在当前段的 GPU 顺序里重传；
//   · 所以按 GPU 顺序生效的 CPU 数据写（OP_UPDATE_UB / OP_COPY_B2B / OP_CLEAR_BUF）只需要改游戏内存：
//     排在它前面的使用点已经带着旧内容同步过，排在它后面的使用点会看到页脏了再同步新内容。
// GPU 往池里写（贴图拷回缓冲、计算着色器写存储缓冲、变换反馈）要反方向回写游戏内存，随那几条命令一起接。
// 平台有零拷贝后备（安卓 AHB）时镜像与同步都可以省掉，那是平台接口「内存池后备」一组，接它不改这里的对外形状。
#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1   // process_vm_readv
#endif
#include "rp_exec.h"
#include "rp_cpu_peek.h"
#include "rp_res.h"
#include "rp_gw_cover.h"
#include "rp_rscale.h"
// 内部分辨率（rp_rscale.h）：这些入口在 rp_res.c / rp_pass.c 里；只编回放核一部分的宿主单测不链它们（地址为空），开关关着时也走不到调用
#pragma weak rp_rs_native
#include "nvn_unimpl.h"
#include "nvn_plat.h"
#include "nvn_hmap.h"
#include "nvn_fmt_info.h"
#include "rp_readwait.h"
#include "nvn_mtl.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#pragma weak rp_pass_tex_clear_xfer
static int clear_xfer_buf(uint64_t addr, uint64_t len) {
    return rp_pass_tex_clear_xfer &&
           rp_pass_tex_clear_xfer(NULL, &(struct rp_tex_clear_access){.addr = addr, .len = len});
}
#pragma weak rp_tex_clear_active
#pragma weak rp_pass_tex_clear_before_buf

// 一份镜像。synced[i]：第 i 页上次同步取的脏页代号，0 = 从没同步；sub[i]：那次同步所在的提交序号；
// checked[i]：第 i 页上次逐页核对时的全局写代号（代号没动 = 那之后游戏没写过任何被跟踪的页，这一页不用再核）。
// use_sub / use_fence 记最近一次用到这份镜像的提交；prev_fence 记再前一次的栅栏值——
// 它做完了，显卡就不再读这份镜像里的旧内容，这次提交第一次同步的页可以直接写。
// path：这份镜像走哪条核对路（建镜像时定，之后不变）：MP_LOG = 脏页追加日志（缺省，开关 nvk_buf_dirtylog=0 可关）；MP_PLAIN = 逐页（日志不可用时的退回路径）。
// 脏页追加日志（#1501 A②）：stale 每页一位 =「这份镜像里这页是旧的」，stale_sum 每位汇总 stale 的一个字（一位管 64 页，一个字管 4096 页）；
// log_cur / log_id：这份镜像在池的追加日志里读到哪（nvn_dirty_log_*）。两份镜像各有一套，互不影响。
enum { MP_PLAIN = 0, MP_LOG = 2, EXACT_RANGES = 64, EXACT_HIST = 8 };
// 本次提交读过的页：按起点排好、互不相交也不相邻的页区间 [lo, hi]（含）。精确记录，不取包络（见 mirror_note_read）。
struct read_set { uint64_t sub; uint32_t n, cap; uint8_t all; struct { uint64_t lo, hi; } *r; };
struct byte_range { uint64_t lo, hi; };        // 镜像内半开区间 [lo, hi)
// 精确区间（nvk_mirror_disjoint / nvk_mirror_direct_exact 开时记）：sub / fence / ranges = 当前这次提交里 GPU 对这份镜像读写过的字节区间
//   （n > EXACT_RANGES = 溢出，当整份都碰过）。hist：之前几次提交的区间表，按栅栏值判它们做没做完（直写证明用，见 mirror_direct_ok）；
//   lost_fence：挤出 hist 的那些里最大的栅栏值——它做完之前证明一律不成立。
struct exact_set { uint64_t sub, fence; unsigned n; struct byte_range ranges[EXACT_RANGES]; };
struct mirror_exact { uint64_t sub, fence; unsigned n; struct byte_range ranges[EXACT_RANGES]; struct exact_set hist[EXACT_HIST]; unsigned hn; uint64_t lost_fence; };
struct buf_limbo { struct buf_limbo *next; nvn_gpu_buf buf; };
struct mirror { nvn_gpu_buf buf; struct buf_limbo *lnode; /* 放 buf 时进待放链的节点：和 buf 同时备好，放出路径不分配 */ uint64_t *synced, *sub, *checked; uint64_t seen_map; uint8_t seen_ok, path; uint64_t use_sub, use_fence, prev_fence;
                uint64_t *stale, *stale_sum; uint64_t log_cur, log_id, alias_sub; uint64_t rd_ser, rd_k;   // rd_*：读数（nvk_draw_same 比对档）：上次读这份镜像日志时的日志序号 / 第几次读
                uint64_t rd_clean_ser, rd_clean_map; uint8_t rd_clean_ok;
                uint64_t xs_ser;   // 从游戏内存同步进这份镜像的次数（sync_cpu_run 加一）：跨对象拷贝的备忘按它判「拷过之后又被同步盖过没有」   // 成功读日志之前取到的已发布序号 / 映射代号
                struct read_set reads; struct mirror_exact *exact; };
// 每个池最多两份镜像。正常只建第 0 份。小池第一次绑定时，若要改写上一提交仍在用的已初始化页，才换到空闲的另一份。
// 两份各记各的页代号。一个提交内用同一份，GPU 写的登记从录制一直留到落地完成。
// landing：正在锁外把 GPU 写回的内容拷进游戏内存（拷贝是 13 MB/帧量级，压在全局锁里会把提交线程挡住 11–21 毫秒/帧）。
// 池销毁时须等拷贝完成再返回：调用方可能在返回后立即解除游戏内存的映射。
// landing/nlr：有多段「显卡写回」正在锁外拷进游戏内存。拷贝期间**只**禁止对这些区间做「直接写镜像」——
// 以前按整份池禁止，走路时剔除数据每帧都在落地，于是几乎每次解析都退回「录成 GPU 拷贝 + 全屏障」，
// 真机表现为走路一顿一顿（池镜像同步 4.2 MB/帧、其中直接写只剩 0.2 MB，见坑记录续 33）。
struct land_rng { uint64_t off, len; };
struct shadow { const uint8_t *mem; uint64_t size; struct mirror m[2]; uint64_t npages; uintptr_t page0; struct gpu_write *gw; int ngw, cgw; int landing;
                uint64_t chosen_sub;
                uint8_t chosen, page_shift;
                int log_on;
                int untracked;      // 整个池不在写跟踪里（nvn_dirty_span 取不到）：没有页代号可比，页新旧靠「本次提交里同步过」加「回放自己登记的写」判，见 page_fresh
                const void *span;   // log_on 时：整个池在写跟踪里的范围句柄（日志按它读）
                int failed;   // 第一份镜像建不出来：记住，之后这个池直接按未接返回，不再每笔重建（池释放时随表项删掉，重建池会重试）
                struct land_rng lr[16]; int nlr;
                int act;   // 在 g_act 里的下标 + 1；0 = 不在（没有未落地的 GPU 写）
                uint32_t lgen; };   // 这个池开始落地的次数（nvk_land_check 用来区分「游戏写的」和「别的回写盖的」）
static int g_mirror_cur;   // 兼容档按帧交替的下标；提交锁内改（Finish 与提交互斥）
static int g_mirror2_cap = -1;   // 会话第一次取镜像时读；0 = 显式使用旧交替策略
static pthread_mutex_t g_bmu = PTHREAD_MUTEX_INITIALIZER;
static void buf_lock(void) {
    pthread_mutex_lock(&g_bmu);
    rp_rw_locked(1);
}
static void buf_unlock(void) {
    pthread_mutex_unlock(&g_bmu);
    rp_rw_locked(-1);
}
static pthread_cond_t g_land_cv = PTHREAD_COND_INITIALIZER;
static nvn_hmap g_shadow = {.klen = 8};   // 池起点 → struct shadow *
// 和 g_shadow 共用 g_bmu；只有已建好第一份镜像的条目可以进入这里。
struct shadow_ic_entry { const uint8_t *mem; struct shadow *s; };
_Alignas(64) static struct shadow_ic_entry g_shadow_ic[64];
_Static_assert(sizeof g_shadow_ic == 1024, "shadow cache must occupy 1 KiB");

static inline struct shadow_ic_entry *shadow_ic_slot(const void *mem) {
    return &g_shadow_ic[((uintptr_t)mem * 0x9E3779B97F4A7C15ull) >> 58];
}
static __attribute__((noinline)) struct shadow *shadow_lookup_slow(const uint8_t *mem) {
    const uint64_t key = (uintptr_t)mem;
    struct shadow *s = nvn_hm_get(&g_shadow, &key);
    if (s && !s->failed) *shadow_ic_slot(mem) = (struct shadow_ic_entry){mem, s};
    return s;   // 只读调用方沿用原表结果，包括失败条目。
}
static inline struct shadow *shadow_lookup_locked(const uint8_t *mem) {
    const struct shadow_ic_entry *e = shadow_ic_slot(mem);
    if (e->mem == mem) return e->s;
    return shadow_lookup_slow(mem);
}
static uint64_t g_sync_bytes, g_sync_runs;
// 最近一段同步的起点与长度（游戏地址）。和上两个一样只在持 g_bmu 时写，但用原子存：rp_buf_progress 不取锁读它们——
//   回放线程卡在同步里时多半正持着 g_bmu，取锁去读的读数会把调用方（异步回放的跑空等待，持着提交锁）一起卡住。
static uint64_t g_sync_last_a, g_sync_last_n;
static nvn_gpu_buf g_null_storage;
_Alignas(64) static int g_gw_live;   // 所有池的未落地登记数（含正在落地的项）
static uint64_t g_gw_ep;   // GPU 写登记代号（g_bmu）：每登记一次加一，跨对象拷贝的备忘按它作废（xo_resolve）
// 有未落地 GPU 写的池（ngw > 0；正在落地的项也在 ngw 里）。rp_buf_gpu_pending 每个常量缓冲问一次、一帧上万次，
// 绝大多数所在的池根本没有未落地的写：先比这几个池的范围，都不相交就不必找池、查镜像表。持 g_bmu 读写。
static struct shadow **g_act; static int g_nact, g_cact, g_act_all;   // g_act_all：表长不了（内存不足），之后一律走完整判定
// 上表的无锁快照（开关 nvk_gwp_seq，安卓缺省开，其余平台缺省关，局内可切）：rp_buf_gpu_pending 第一段原本每次锁 g_bmu，
//   回放线程上这把锁的加解锁约占 4%。写者都已持 g_bmu：每次改表后按序号锁（seqlock）发布一份 [起点, 长度] 表；
//   读者不加锁读，读前读后序号相同且为偶数才用，否则回落锁内原判定。表满（> ACTR_N）或 g_act_all 时发布「一律走完整判定」。
#define ACTR_N 64
struct actr_range { uint64_t lo, sz; };
static struct {
    unsigned seq;
    int n;   // -1 = 一律相交
    uint64_t min_lo, max_last;
    int writer_alias;   // 任一活跃写池可能碰到虚拟别名包络（含无法证明的范围）
    _Alignas(64) struct actr_range ranges[ACTR_N];
} g_actr;
#if defined(__aarch64__) && defined(__clang__)
#if !__has_feature(thread_sanitizer) && !__has_feature(address_sanitizer)
#define ACTR_PAIR_LOAD 1
#endif
#endif
static inline struct actr_range actr_load(const struct actr_range *r) {
    struct actr_range out;
#ifdef ACTR_PAIR_LOAD
    // 两次对齐的 64 位读可由 ldp 一起发出。两半来自同一版由调用方的序号前后验保证。
    __asm__ volatile("ldp %0, %1, %2" : "=&r"(out.lo), "=&r"(out.sz) : "Q"(*r) : "memory");
#else
    // 保留可移植的原子读，让消毒器看得到快照的访问。
    out.lo = __atomic_load_n(&r->lo, __ATOMIC_RELAXED);
    out.sz = __atomic_load_n(&r->sz, __ATOMIC_RELAXED);
#endif
    return out;
}
static inline int alias_intersects(uint64_t addr, uint64_t len, uint64_t min, uint64_t max) {
    return addr < max && (addr >= min || min - addr < len);
}
static uint64_t g_alias_min, g_alias_max;
static void actr_pub(void) {   // 持 g_bmu
    const int n = g_act_all || g_nact > ACTR_N ? -1 : g_nact;
    struct actr_range ranges[ACTR_N];
    const uint64_t min = __atomic_load_n(&g_alias_min, __ATOMIC_RELAXED);
    const uint64_t max = __atomic_load_n(&g_alias_max, __ATOMIC_RELAXED);
    int writer_alias = n < 0;
    uint64_t max_last = 0;
    for (int i = 0; i < n; i++) {
        const struct actr_range r = {(uint64_t)(uintptr_t)g_act[i]->mem, g_act[i]->size};
        if (!r.sz || r.sz > UINT64_MAX - r.lo || alias_intersects(r.lo, r.sz, min, max)) writer_alias = 1;
        int j = i;
        while (j && ranges[j - 1].lo > r.lo) { ranges[j] = ranges[j - 1]; j--; }
        ranges[j] = r;
        // 活动池至少有一笔写，大小非零。存最后一个字节，允许包络覆盖 UINT64_MAX。
        const uint64_t tail = r.sz - 1;
        const uint64_t last = tail > UINT64_MAX - r.lo ? UINT64_MAX : r.lo + tail;
        if (last > max_last) max_last = last;
    }
    const unsigned q = __atomic_load_n(&g_actr.seq, __ATOMIC_RELAXED);
    __atomic_store_n(&g_actr.seq, q + 1, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    for (int i = 0; i < n; i++) {
        __atomic_store_n(&g_actr.ranges[i].lo, ranges[i].lo, __ATOMIC_RELAXED);
        __atomic_store_n(&g_actr.ranges[i].sz, ranges[i].sz, __ATOMIC_RELAXED);
    }
    __atomic_store_n(&g_actr.min_lo, n > 0 ? ranges[0].lo : 0, __ATOMIC_RELAXED);
    __atomic_store_n(&g_actr.max_last, max_last, __ATOMIC_RELAXED);
    __atomic_store_n(&g_actr.writer_alias, writer_alias, __ATOMIC_RELAXED);
    __atomic_store_n(&g_actr.n, n, __ATOMIC_RELAXED);
    __atomic_store_n(&g_actr.seq, q + 2, __ATOMIC_RELEASE);
}
static void act_add(struct shadow *s) {
    if (s->act) return;
    if (g_nact == g_cact) {
        const int n = g_cact ? g_cact * 2 : 16; struct shadow **q = realloc(g_act, (size_t)n * sizeof *q);
        if (!q) { g_act_all = 1; actr_pub(); return; }
        g_act = q; g_cact = n;
    }
    g_act[g_nact++] = s; s->act = g_nact;
    actr_pub();
}
static void act_del(struct shadow *s) {
    if (!s->act) return;
    struct shadow *t = g_act[--g_nact];
    g_act[s->act - 1] = t; t->act = s->act; s->act = 0;
    actr_pub();
}
static int g_untracked_shadows;   // 不受写跟踪的池里有镜像的个数（原子读写）：为 0（受跟踪的游戏全程如此）时 rp_write_note 不多走一步
static int g_exact_on, g_exact_unknown, g_exact_mode, g_exact_direct;   // g_exact_mode：开关 nvk_mirror_disjoint 的值（2 = 鸿蒙扩展：池里有未落地 GPU 写时按区间判，见 mirror_sync_class）；g_exact_direct：开关 nvk_mirror_direct_exact（见 mirror_direct_ok）   // g_bmu 下，整次提交锁定，拆段不清零
static uint64_t g_exact_gap_fence;   // 区间记不全的提交（没开精确区间 / 碰到未知地址 / 分配失败 / 池映射变了）里最大的栅栏值：它做完之前直写证明一律不成立
static uint64_t g_exact_last_fence, g_exact_last_pool, g_exact_last_mapping;   // 上一次提交收尾时的栅栏值上界与池代号 / 映射代号（代号变了，之前记的区间按旧映射，作废）
static uint64_t g_exact_mapping, g_exact_pool;
static int g_gw_merge_on = -1; static unsigned g_gw_merge_k;   // 开关 nvk_land_merge 的缓存与读取计数（见 rp_buf_gpu_write_note2）
// 诊断（debug.s2a.nvk_land_check，缺省 0）：GPU 写回落地前查「登记之后游戏有没有写过这一段」——有就是回写盖掉了游戏的新数据（RM-22）。
//   开着时登记那刻给这一段加写保护、取代号（游戏之后写必然缺页记脏），落地前 nvn_dirty_since；会多出缺页和镜像同步，只做测量。
//   =2 另加保护（RM-22 试验档）：命中的段按页落，游戏在登记后写过的页不落（游戏的新数据优先，同真机「GPU 先写完、游戏后写」的先后）。
//   g_lc[]：0 查过 1 不在跟踪里 2 命中 3 命中且登记后本池没有别的落地（确定是游戏写的）4 命中且是晚落地（放行之后才落）5 晚落地且确定 6 按页落的段 7 跳过的页 8 段内整页被写过 9 其中确定 10 确定且晚落地
static int g_land_chk = -1; static uint64_t g_lc[11];
uint64_t rp_buf_land_check_stat(int i) { return i >= 0 && i < 11 ? __atomic_load_n(&g_lc[i], __ATOMIC_RELAXED) : 0; }
static int g_land_noresync = -1;   // g_bmu 内按会话锁定
static int land_noresync_on(void) {
    if (g_land_noresync < 0) {
        g_land_noresync = nvn_plat_flag("nvk_land_noresync", 1) != 0;
        nvn_plat_log(NVN_PLAT_LOG_INFO, "buf", g_land_noresync ?
                     "在途整页免同步（debug.s2a.nvk_land_noresync）=1" :
                     "在途整页免同步（debug.s2a.nvk_land_noresync）=0");
    }
    return g_land_noresync;
}
#ifdef S2A_GPU_LAND_TEST
int rp_test_gw_live(void) { return __atomic_load_n(&g_gw_live, __ATOMIC_ACQUIRE); }
void rp_test_gw_merge_reload(void) { __atomic_store_n(&g_gw_merge_on, -1, __ATOMIC_RELAXED); }   // 单测换开关值后让下一次登记立刻重读
int rp_test_gw_get(uint64_t pool_key, int i, uint64_t *off, uint64_t *len) {   // 这个池登记表第 i 条的区间；返回表里的条数（池没有镜像 = -1）
    buf_lock();
    struct shadow *s = shadow_lookup_locked((const uint8_t *)(uintptr_t)pool_key); int n = s ? s->ngw : -1;
    if (s && i >= 0 && i < s->ngw) { if (off) *off = s->gw[i].off; if (len) *len = s->gw[i].len; }
    buf_unlock();
    return n;
}
#endif

int rp_pool_find(uint64_t addr, uint64_t len, const uint8_t **mem, uint64_t *size);   // rp_entry.c
// 只链接镜像的后端夹具可能没有回放通道或池表。缺少任一证明时保留原同步顺序。
int rp_pass_is_open(void) __attribute__((weak));
uint64_t rp_pool_mirror_epoch(const uint8_t *mem, uint64_t size) __attribute__((weak));

// ---------- 回放窗口：别的线程销毁池时，回放手里的镜像缓冲不能当场放 ----------
// 一次提交的回放（rp_exec.c nvn_be_sub_begin → nvn_be_sub_commit）里，回放线程从 rp_buf_resolve 取到镜像缓冲句柄，到后端 cmd_ref 登记它之间没有任何锁护着；
// 游戏的别的线程这时销毁池（MapVirtual 合并 / 拆分 run 时对被动到的 run 先 pool_del 再 pool_add，或 MemoryPoolFinalize），镜像缓冲当场 release，
// 回放线程随后录制它 = 后端「release 之后仍在使用句柄」契约违规：整段提交失败，时间线进失败终态，恢复只能重开会话。
// 窗口开着、销毁来自别的线程：池表项与影子照常撤（之后的解析看不到这个池），镜像缓冲进待放列表，窗口收尾（rp_buf_hold_end）时一并 release；
// 命令已经 cmd_ref 的缓冲由后端引用计数保活到段完成。窗口外、或销毁来自开窗口的那个线程（同线程不会在回放中途销毁池）：原样当场放。
// 窗口只记「开了没有」不计层数：漏了配对的 end 时，下一次完整的 begin / end 自愈。
static int g_hold; static pthread_t g_hold_tid;   // 开着的回放窗口及开它的线程（持 g_bmu 读写）
// 待放链的节点随镜像缓冲预备（mirror_make 建不出节点就当建失败），放出路径只挂链、不分配：
//   不会因为内存不足当场放一个回放线程可能还拿着的缓冲（同 rp_res.c 贴图那份，#205 审查）。
static struct buf_limbo *g_limbo; static uint64_t g_limbo_total;   // 待放的镜像缓冲（链）、累计延后放掉的个数（日志限流用）
static void limbo_drain(struct buf_limbo *n) {
    while (n) { struct buf_limbo *nx = n->next; nvn_gpu_buf_release(n->buf, NULL, NULL); free(n); n = nx; }
}
static void mirror_free(struct mirror *m, int defer) {   // 调用方持 g_bmu
    if (m->buf && defer && m->lnode) { m->lnode->buf = m->buf; m->lnode->next = g_limbo; g_limbo = m->lnode; m->lnode = NULL; m->buf = NULL; }
    if (m->buf) nvn_gpu_buf_release(m->buf, NULL, NULL);
    free(m->lnode);
    free(m->synced); free(m->sub); free(m->checked); free(m->stale); free(m->stale_sum); free(m->exact); free(m->reads.r); memset(m, 0, sizeof *m);
}
static void shadow_free(struct shadow *s, int defer) { act_del(s); if (s->ngw) __atomic_sub_fetch(&g_gw_live, s->ngw, __ATOMIC_RELEASE); if (s->untracked) __atomic_sub_fetch(&g_untracked_shadows, 1, __ATOMIC_RELEASE);
                                                       mirror_free(&s->m[0], defer); mirror_free(&s->m[1], defer); free(s->gw); free(s); }
// 镜像映射代号：新建镜像、换镜像都会让「同一段地址解析出的 (缓冲, 偏移)」变掉。回放核心的解析结果缓存按它作废。

// ---------- 脏页追加日志（nvk_buf_dirtylog，#1501 A②）----------
// 解析一段时不按范围逐页比代号，只做两件事：把池日志里本镜像游标之后的事件灌进本镜像的「旧页」位图（O(新事件数)），
// 再在位图里取 [p, q] 内的置位页同步（O(范围 / 4096 + 旧页数)）。间接带索引绘制「索引地址到池尾」二十多万页的范围也是这个价。
// 一页只在「加保护之后、此刻只读」时才清位：加保护被并发的解保护挡住的页（nvn_dirty_page_armed 为 0）留着，下次再同步。
// 日志不可用（环绕、跟踪不可靠、换底、与别的池重叠）时按逐页代号重建一次位图（先起游标、后读代号），重建不了就整份镜像退回逐页路径。
static uint64_t g_buf_ep = 1;   // 解析结果的代号（rp_buf_epoch）：同一段地址解析出的 (缓冲, 偏移, 要不要同步) 可能变了就加一；改的人持 g_bmu
static void ep_bump(void) { __atomic_add_fetch(&g_buf_ep, 1, __ATOMIC_RELEASE); }
uint64_t rp_buf_epoch(void) { return __atomic_load_n(&g_buf_ep, __ATOMIC_ACQUIRE); }
// 与解析代号分开：MapVirtual 先推解析代号，之后才发布别名。所有发布入口持 g_bmu，
// 用同一次序包住副本交换、发布钩子和代际更新；奇数表示仍在发布。
static uint64_t g_alias_seq;
static void alias_seq_step(void) { __atomic_add_fetch(&g_alias_seq, 1, __ATOMIC_SEQ_CST); }
uint64_t rp_buf_alias_seq(void) { return __atomic_load_n(&g_alias_seq, __ATOMIC_SEQ_CST); }
static _Thread_local uint64_t g_tl_sync, g_tl_sync_at, g_tl_logev, g_tl_rebuild, g_tl_evin, g_tl_ev_a, g_tl_ev_b, g_tl_cur0, g_tl_cur1, g_tl_prev_ser, g_tl_prev_gap, g_tl_ev_ser; static _Thread_local int g_tl_sync_how;   // g_tl_ev_ser：这一轮读到事件的那几次读，读的时候日志序号最大是多少
static uint64_t g_rdk;   // 读数：镜像日志被读的总次数（持 g_bmu 加）
uint64_t nvn_dirty_log_serial(int *settled) __attribute__((weak));   // + 本线程从脏页日志读到的事件数 / 日志读失败重建次数   // 本线程真同步的次数 / 最近一次的游戏地址（比对档只认本线程：别的线程的同步不是这一笔的）
uint64_t rp_buf_thread_syncs(uint64_t *last_addr) { if (last_addr) *last_addr = g_tl_sync_at; return g_tl_sync; }
int rp_buf_thread_sync_how(void) { return g_tl_sync_how; }
void rp_buf_thread_log(uint64_t *ev, uint64_t *rebuild) { *ev = g_tl_logev; *rebuild = g_tl_rebuild; }
void rp_buf_thread_log_mark(void) { g_tl_evin = 0; g_tl_ev_ser = 0; }
uint64_t rp_buf_thread_ev_ser(void) { return g_tl_ev_ser; }
void rp_buf_thread_log3(uint64_t *prev_ser, uint64_t *gap) { *prev_ser = g_tl_prev_ser; *gap = g_tl_prev_gap; }   // 最近一次读到事件的那份镜像：它上一次读日志时的序号、两次读之间隔了多少次（全部镜像合计）
void rp_buf_thread_log2(uint64_t *evin, uint64_t *a, uint64_t *b, uint64_t *cur0, uint64_t *cur1) { *evin = g_tl_evin; *a = g_tl_ev_a; *b = g_tl_ev_b; *cur0 = g_tl_cur0; *cur1 = g_tl_cur1; }   // 落在本池的事件数 / 本线程首条（每次判定前清）/ 最近一次读到事件时游标前后   // 最近一次同步：1 = 日志路，2 = 不受写跟踪的池
// 现在能不能拿上一笔的解析结果当这一笔的：前移档（nvk_mirror_disjoint）开着就不能（每次解析都要登记读范围）。
//   只开直写证明（nvk_mirror_direct_exact）时可以：两条复用快路（rp_draw.c ib_reuse_hit、rp_draw_same.inc）都要求提交序号与当初解析时相同，
//   当初那次解析已在本提交的区间表里登记过这些字节，复用不会漏登记。
int rp_buf_reuse_ok(void) { return !(__atomic_load_n(&g_exact_on, __ATOMIC_RELAXED) && __atomic_load_n(&g_exact_mode, __ATOMIC_RELAXED)); }
// 可复用证书（rp_exec.h）：只认本窗口里持 g_bmu 完成的解析，历史未证明的不补发。
enum { CERT_REJ_N = 8 };
static _Thread_local struct { uint8_t on, bad, diag, nrej; struct rp_buf_cert_rej rej[CERT_REJ_N]; } g_tl_cert;
void rp_buf_cert_open(int diag) { g_tl_cert.on = 1; g_tl_cert.bad = 0; g_tl_cert.diag = (uint8_t)(diag != 0); g_tl_cert.nrej = 0; }
int rp_buf_cert_close(void) { const int ok = g_tl_cert.on && !g_tl_cert.bad; g_tl_cert.on = 0; return ok; }
int rp_buf_cert_rejects(struct rp_buf_cert_rej *out, int n) {
    const int k = g_tl_cert.nrej < n ? g_tl_cert.nrej : n;
    memcpy(out, g_tl_cert.rej, (size_t)k * sizeof *out);
    return k;
}
static __attribute__((noinline, cold)) void cert_reject_slow(const void *m, uint64_t page, int why) {
    g_tl_cert.bad = 1;
    if (!g_tl_cert.diag) return;
    for (unsigned i = 0; i < g_tl_cert.nrej; i++) if (g_tl_cert.rej[i].mirror == m) return;   // 每份镜像只记第一次
    if (g_tl_cert.nrej < CERT_REJ_N) g_tl_cert.rej[g_tl_cert.nrej++] = (struct rp_buf_cert_rej){m, page, why};
}
static inline void cert_reject(const void *m, uint64_t page, int why) { if (g_tl_cert.on) cert_reject_slow(m, page, why); }
static void stale_set(struct mirror *m, uint64_t p, uint64_t q) {   // [p, q]（含）置旧
    for (uint64_t w = p >> 6; w <= q >> 6; w++) {
        const uint64_t lo = w == p >> 6 ? (p & 63) : 0, hi = w == q >> 6 ? (q & 63) : 63;
        m->stale[w] |= (hi - lo == 63 ? ~0ull : ((1ull << (hi - lo + 1)) - 1) << lo);
        m->stale_sum[w >> 6] |= 1ull << (w & 63);
    }
}
static void stale_clear(struct mirror *m, uint64_t k) {
    const uint64_t w = k >> 6;
    m->stale[w] &= ~(1ull << (k & 63));
    if (!m->stale[w]) m->stale_sum[w >> 6] &= ~(1ull << (w & 63));
}
static void stale_clear_range(struct mirror *m, uint64_t p, uint64_t q) {
    for (uint64_t w = p >> 6; w <= q >> 6; w++) {
        const uint64_t lo = w == (p >> 6) ? (p & 63) : 0;
        const uint64_t hi = w == (q >> 6) ? (q & 63) : 63;
        const uint64_t mask = hi - lo == 63 ? ~0ull : ((1ull << (hi - lo + 1)) - 1) << lo;
        m->stale[w] &= ~mask;
        if (!m->stale[w]) m->stale_sum[w >> 6] &= ~(1ull << (w & 63));
    }
}
int nvn_dirty_protect_armed(const void *addr, size_t len) __attribute__((weak));
static int g_dirty_fast_clear = -1;
static unsigned g_dirty_fast_clear_k;
static int dirty_fast_clear_on(void) {
    int on = __atomic_load_n(&g_dirty_fast_clear, __ATOMIC_RELAXED);
    if (on >= 0) {
        const unsigned k = __atomic_load_n(&g_dirty_fast_clear_k, __ATOMIC_RELAXED) + 1;
        __atomic_store_n(&g_dirty_fast_clear_k, k, __ATOMIC_RELAXED);
        if (k & 255) return on;
    }
    on = nvn_plat_flag("nvk_dirty_fast_clear", 1) != 0;
    __atomic_store_n(&g_dirty_fast_clear, on, __ATOMIC_RELAXED);
    return on;
}
#ifdef S2A_DIRTY_FAST_CLEAR_TEST
static void rp_buf_dirty_fast_clear_reset_for_test(void) {
    __atomic_store_n(&g_dirty_fast_clear, -1, __ATOMIC_RELAXED);
    __atomic_store_n(&g_dirty_fast_clear_k, 0, __ATOMIC_RELAXED);
}
#endif
int rp_hitch_mp_line(char *b, size_t n, uint64_t calls, uint64_t pages, uint64_t ns) {
    if (!b || !n) return 0;
    return snprintf(b, n, "长帧写保护：mp_n=%llu mp_pg=%llu mp_ms=%.2f",
                    (unsigned long long)calls, (unsigned long long)pages, (double)ns / 1e6);
}
struct log_fill { struct shadow *s; struct mirror *m; uint64_t n; };
static void log_event(void *user, uintptr_t a, uintptr_t b) {   // 事件 [a, b)：宿主页对齐地址，裁到这个池
    struct log_fill *f = user; struct shadow *s = f->s; const size_t ps = nvn_dirty_page_size();
    const uintptr_t lo = s->page0, hi = s->page0 + (uintptr_t)(s->npages * ps);
    f->n++;
    if (b <= lo || a >= hi) return;
    if (!g_tl_evin++) { g_tl_ev_a = a; g_tl_ev_b = b; }   // 读数：落在本池的事件（首条区间）
    if (a < lo) a = lo;
    if (b > hi) b = hi;
    stale_set(f->m, (a - lo) / ps, (b - 1 - lo) / ps);
}
// 重建：先起游标（之后的写都会进日志），再按逐页代号标旧（这一刻之前的写），两者合起来不漏。整池 O(页数)，只在日志不可用时付一次。
static int log_rebuild(struct shadow *s, struct mirror *m) {
    m->rd_clean_ok = 0;
    if (!nvn_dirty_log_open(s->span, &m->log_id, &m->log_cur)) return 0;
    const size_t ps = nvn_dirty_page_size();
    enum { CH = 4096 };
    uint64_t gens[CH];
    for (uint64_t p = 0; p < s->npages; p += CH) {
        const uint64_t n = s->npages - p < CH ? s->npages - p : CH;
        uintptr_t a = s->page0 + (uintptr_t)(p * ps), e = s->page0 + (uintptr_t)((p + n) * ps);
        if (a < (uintptr_t)s->mem) a = (uintptr_t)s->mem;
        if (e > (uintptr_t)s->mem + s->size) e = (uintptr_t)s->mem + s->size;
        if (nvn_dirty_page_gens(s->span, (const void *)a, e - a, gens, CH) != (long)n) return 0;
        for (uint64_t k = 0; k < n; k++) if (!m->synced[p + k] || gens[k] > m->synced[p + k]) stale_set(m, p + k, p + k);
    }
    rp_perf_add(RP_PERF_BUF_LOG_REBUILD, 1);
    return 1;
}
// 新镜像：一页都没同步过，整份置旧；游标从现在起。
static int log_arm(struct shadow *s, struct mirror *m) {
    m->rd_clean_ok = 0;
    const uint64_t words = (s->npages + 63) / 64, sums = (words + 63) / 64;
    m->stale = calloc(words ? (size_t)words : 1, sizeof *m->stale);
    m->stale_sum = calloc(sums ? (size_t)sums : 1, sizeof *m->stale_sum);
    if (!m->stale || !m->stale_sum || !nvn_dirty_log_open(s->span, &m->log_id, &m->log_cur)) {
        free(m->stale); free(m->stale_sum); m->stale = m->stale_sum = NULL; return 0;
    }
    if (s->npages) stale_set(m, 0, s->npages - 1);
    return 1;
}
// 日志不可用且重建不了：这份镜像改走逐页路径（synced 一直按同步时刻记着，逐页路径接得上；checked 没维护，关掉它的快路一次）
static void log_drop(struct mirror *m) { free(m->stale); free(m->stale_sum); m->stale = m->stale_sum = NULL; m->path = MP_PLAIN; m->seen_ok = 0; m->rd_clean_ok = 0; }
void nvn_gpu_buf_mirror_track(nvn_gpu_buf b, nvn_gpu_mirror_snapshot_fn snapshot, const void *user) __attribute__((weak));
int nvn_gpu_buf_mirror_upload(nvn_gpu_buf b, uint64_t off, const void *src, uint64_t bytes) __attribute__((weak));
static int mirror_snapshot(nvn_gpu_buf b, const void *pool, uint64_t off, uint64_t bytes, void *dst);
void nvn_vk_cold_mirror_track(nvn_gpu_buf) __attribute__((weak));
void nvn_vk_cold_mirror_host_write(nvn_gpu_buf, uint64_t, uint64_t) __attribute__((weak));
#if defined(__ANDROID__) || defined(S2A_ANDROID_VK_BACKEND_NVN_VK)
nvn_gpu_rc nvn_vk_buf_pre_mirror_create(const void *, uint64_t, uint64_t *, nvn_gpu_buf *, nvn_gpu_err *) __attribute__((weak));
void nvn_vk_buf_pre_used(const void *, uint64_t) __attribute__((weak));
#endif

// 大池首份镜像：安卓后端有大池预分配（backend_vulkan_buf_pre.inc）时先领后台建好的那份；proof 回「这次冷建可作跨局证据」的票号
static nvn_gpu_rc mirror_create(const struct shadow *s, uint64_t *proof, nvn_gpu_buf *out, nvn_gpu_err *err) {
#if defined(__ANDROID__) || defined(S2A_ANDROID_VK_BACKEND_NVN_VK)
    if (proof && nvn_vk_buf_pre_mirror_create && s->size > 4 * 1024 * 1024)
        return nvn_vk_buf_pre_mirror_create(s->mem, s->size, proof, out, err);
#else
    (void)proof;
#endif
    return nvn_gpu_buf_create(s->size, NVN_GPU_MEM_SHARED, NULL, out, err);
}

static int mirror_make(struct shadow *s, int i, uint64_t *proof) {
    struct mirror *m = &s->m[i];
    nvn_gpu_buf b = NULL; nvn_gpu_err err = {0};
    if (!nvn_gpu_ok(mirror_create(s, proof, &b, &err))) {
        // 完整原因：池大小、申请字节、单次分配上限、SSBO 范围上限、错误码、后端原文。按池大小去重（同一池每笔都会走到这里）。
        nvn_gpu_caps cp; nvn_gpu_caps_get(&cp);
        static uint64_t said_size[8]; static int nsaid;
        int dup = 0; for (int k = 0; k < nsaid; k++) if (said_size[k] == s->size) dup = 1;
        if (!dup && nsaid < 8) { said_size[nsaid++] = s->size;
            char t[200]; snprintf(t, sizeof t, "池镜像（第 %d 份）建不出来：池 %p+%llu 字节，申请 %llu，分配上限 %llu，SSBO 范围上限 %llu，错误 %d：%s",
                                  i, (const void *)s->mem, (unsigned long long)s->size, (unsigned long long)s->size,
                                  (unsigned long long)cp.max_buf_bytes, (unsigned long long)cp.max_ssbo_range, (int)err.rc.code, err.why);
            nvn_plat_log(NVN_PLAT_LOG_RED, "gpu", t); }
        return 0; }
    struct buf_limbo *ln = calloc(1, sizeof *ln);
    if (!ln) { nvn_gpu_buf_release(b, NULL, NULL); return 0; }   // 缓冲还没发布：当场放
    m->buf = b; m->lnode = ln;
    if (nvn_gpu_buf_mirror_track && nvn_gpu_buf_mirror_upload)
        nvn_gpu_buf_mirror_track(b, mirror_snapshot, s->mem);
    if (nvn_vk_cold_mirror_track) nvn_vk_cold_mirror_track(b);
    rp_perf_add(RP_PERF_MIRROR_N, 1);
    m->synced = calloc(s->npages ? s->npages : 1, sizeof *m->synced);
    m->sub = calloc(s->npages ? s->npages : 1, sizeof *m->sub);
    m->checked = calloc(s->npages ? s->npages : 1, sizeof *m->checked);
    if (!m->synced || !m->sub || !m->checked) { mirror_free(m, 0); return 0; }   // 页表没分出来：不留半份镜像（之后每次使用都会读它）
    if (s->log_on && log_arm(s, m)) m->path = MP_LOG;   // 起不了日志就沿用逐页路径
    return 1;
}
static __attribute__((noinline)) struct shadow *shadow_make(const uint8_t *mem, uint64_t size, uint64_t *proof) {
    uint64_t k = (uint64_t)(uintptr_t)mem;
    size_t ps = nvn_dirty_page_size();
    struct shadow *s = calloc(1, sizeof *s);
    if (!s) { nvn_unimpl("gpu", "pool_mirror_alloc_failed", mem); return NULL; }
    s->mem = mem; s->size = size;
    if (g_land_chk < 0) g_land_chk = nvn_plat_flag("nvk_land_check", 0);   // 在建池镜像时读（不在上屏路径上第一次读新开关，见测试方法坑 4）
    // 页表和 page0 在这份镜像的整个生命期内使用相同的宿主页粒度（2 的幂）。
    s->page_shift = (uint8_t)__builtin_ctzll(ps);
    s->page0 = (uintptr_t)mem & ~(uintptr_t)(ps - 1);
    s->npages = ((uintptr_t)mem + size - s->page0 + ps - 1) / ps;
    s->untracked = nvn_dirty_span(mem, (size_t)size) == NULL;   // 池登记时就定了（写跟踪在登记池的同一刻起区间），之后不变
    // 脏页追加日志：开关开着、写跟踪给这个池起了日志（nvk_session 在登记任何池之前配置）才用；整池的范围句柄在这里取一次
    if (nvn_plat_flag("nvk_buf_dirtylog", 1) && (s->span = nvn_dirty_span(mem, (size_t)size))) { uint64_t id, cur; s->log_on = nvn_dirty_log_open(s->span, &id, &cur); }
    if (!mirror_make(s, 0, proof)) { s->failed = 1; s->untracked = 0; nvn_hm_put(&g_shadow, &k, s); nvn_unimpl("gpu", "buf_create_pool_mirror", mem); return NULL; }
    if (s->untracked) __atomic_add_fetch(&g_untracked_shadows, 1, __ATOMIC_RELEASE);
    nvn_hm_put(&g_shadow, &k, s);
    *shadow_ic_slot(mem) = (struct shadow_ic_entry){mem, s};
    return s;
}
static __attribute__((noinline)) struct shadow *shadow_get_slow(const uint8_t *mem, uint64_t size) {
    uint64_t k = (uint64_t)(uintptr_t)mem;
    struct shadow *s = nvn_hm_get(&g_shadow, &k);
    if (s) {
        if (s->failed) { nvn_unimpl("gpu", "buf_create_pool_mirror", mem); return NULL; }
        *shadow_ic_slot(mem) = (struct shadow_ic_entry){mem, s};
        return s;
    }
    uint64_t proof = 0;   // GPU 写先建也接管同一张预分配票；单纯登记写入不训练跨局清单（只有解析冷建记证据，见 resolve_cold_locked）
    return shadow_make(mem, size, &proof);
}
static __attribute__((noinline)) struct shadow *shadow_get(const uint8_t *mem, uint64_t size) {
    const struct shadow_ic_entry *e = shadow_ic_slot(mem);
    if (e->mem == mem) return e->s;
    return shadow_get_slow(mem, size);
}
// 锁内：GPU 写登记（含合并）和解析使用同一份。默认档在未落地写存在时
// 不改变 chosen，禁止让两份镜像各持有还未落地的区间。
static int mirror_slot(const struct shadow *s, uint64_t off, uint64_t len) {
    if (g_mirror2_cap < 0) {
        g_mirror2_cap = nvn_plat_flag("nvk_mirror2_max_mb", 1);
        if (g_mirror2_cap < 0) g_mirror2_cap = 1;
    }
    if (g_mirror2_cap) return s->chosen;
    for (int k = 0; k < s->ngw; k++)
        if (s->gw[k].off < off + len && off < s->gw[k].off + s->gw[k].len) return s->gw[k].mi;
    return g_mirror_cur;
}

// 只看本次实际请求的已初始化页。初次触达、跟踪缺失和映射变化
// 都不证明 CPU 改写；仍交现有同步路径保护页并按序传输。
static int mirror_dirty_initialized(const struct shadow *s, const struct mirror *m, uint64_t off, uint64_t len) {
    if (s->untracked || !len || off > s->size || len > s->size - off ||
        nvn_dirty_tracking_unreliable()) return 0;
    const uint8_t *addr = s->mem + off;
    const size_t ps = nvn_dirty_page_size();
    const uint64_t p = ((uintptr_t)addr - s->page0) / ps;
    const uint64_t q = ((uintptr_t)addr + len - 1 - s->page0) / ps;
    uint64_t gens[257];   // 缺省 1 MiB 与未对齐池首；更宽的显式覆盖可先短范围绑定
    const uint64_t n = q - p + 1;
    if (n > sizeof gens / sizeof gens[0]) return 0;
    int initialized = 0;
    for (uint64_t i = p; i <= q; i++) if (m->synced[i]) { initialized = 1; break; }
    if (!initialized) return 0;
    const uint64_t map = nvn_dirty_mapping_generation();
    if (nvn_dirty_page_gens(nvn_dirty_span(addr, (size_t)len), addr, (size_t)len,
                            gens, sizeof gens / sizeof gens[0]) != (long)n ||
        map != nvn_dirty_mapping_generation() || nvn_dirty_tracking_unreliable()) return 0;
    for (uint64_t i = p; i <= q; i++)
        if (m->synced[i] && gens[i - p] > m->synced[i]) return 1;
    return 0;
}

static int mirror_has_alias(const struct shadow *s);

static struct mirror *mirror_pick(struct shadow *s, uint64_t off, uint64_t len, int resolve_may_switch, int *mi) {
    int i = mirror_slot(s, off, len);
    const uint64_t sub = rp_sub_serial();
    if (!g_mirror2_cap) {
        if (!s->m[i].buf && !mirror_make(s, i, NULL)) i = 0;
    } else if (s->chosen_sub != sub) {
        const int other = i ^ 1;
        // 必须先于本提交交出缓冲句柄。登记不能再次择份；内存不足时沿用原份和有序传输。
        if (resolve_may_switch && s->size <= ((uint64_t)g_mirror2_cap << 20) &&
            !s->ngw && !s->landing && !rp_fence_done(s->m[i].use_fence) &&
            rp_fence_done(s->m[other].use_fence) && !mirror_has_alias(s) && mirror_dirty_initialized(s, &s->m[i], off, len) &&
            (s->m[other].buf || mirror_make(s, other, NULL))) {
            s->chosen = (uint8_t)other;
            i = other;
            ep_bump();
        }
        s->chosen_sub = sub;
    }
    struct mirror *m = &s->m[i];
    if (m->use_sub != sub) { m->prev_fence = m->use_fence; m->use_sub = sub; m->use_fence = rp_sub_fence(); }
    if (mi) *mi = i;
    return m;
}
void rp_buf_frame_flip(void) { buf_lock(); g_mirror_cur ^= 1; ep_bump(); buf_unlock(); }

// 第 i 页在镜像里还是新的吗（新的 = 这次使用不用再传）。
//   · 受写跟踪的池：同步之后页代号没有超过同步时取的那个值，就是没人写过；
//   · 不受写跟踪的池（整池 nvn_dirty_span 取不到：安卓的虚拟池映射段属于这一类）没有代号可比。以前每次使用都整段重传，
//     而这类池的用法是一笔绘制取三四段、一帧取上千次：同一页一帧被重传几百次，每次再因「同一次提交里的第二次同步」把当前通道切开。
//     现在：本次提交里同步过的页算新的（命令按 NVN 的规矩只读提交那一刻之前写好的内容，提交之后游戏对同一处的改写不归这次提交），
//     回放自己在这次提交中途改了这一页（三条按序写命令、显卡写回落地）由 pages_invalidate_locked 作废。
//   · 受写跟踪的池遇到跟踪不可靠 / 一段页数太多（got != n）：仍然每次都传，行为不变。
static inline int page_fresh(const struct shadow *s, const struct mirror *m, uint64_t i, int tracked, const uint64_t *gens, uint64_t p, uint64_t sub0) {
    if (!m->synced[i]) return 0;
    if (tracked) return gens[i - p] <= m->synced[i];
    return s->untracked && m->sub[i] == sub0;
}
// 将池内偏移 [off, off + len) 覆盖的页置旧，skip_mi 那份除外。日志位图和逐页代号都要作废。
// 保留 sub 记录的提交顺序，重新同步仍由 sync_run 决定是否录成 GPU 上有序的拷贝。
static void pages_invalidate_locked(struct shadow *s, uint64_t off, uint64_t len, int skip_mi) {
    if (!len || off >= s->size) return;
    ep_bump();
    if (len > s->size - off) len = s->size - off;
    const size_t ps = nvn_dirty_page_size();
    const uint64_t a = (uint64_t)(uintptr_t)s->mem + off, p = (a - s->page0) / ps, q = (a + len - 1 - s->page0) / ps;
    for (int i = 0; i < 2; i++) {
        struct mirror *m = &s->m[i];
        if (i == skip_mi || !m->synced) continue;
        if (m->path == MP_LOG) stale_set(m, p, q);
        memset(m->synced + p, 0, (q - p + 1) * sizeof *m->synced);
    }
}
#include "rp_buf_alias.inc"
int rp_buf_has_aliases(void) { return __atomic_load_n(&aliases_live, __ATOMIC_ACQUIRE) != 0; }

// 回放在 CPU 上改了游戏内存 [addr, addr + n)（rp_write_note 调）：落在不受写跟踪的池里就作废镜像里的对应页。
// 受跟踪的池靠写跟踪发现这些写，不需要；没有任何不受跟踪的池时（原子读）一步都不走。
static void buf_invalidate_written(uint64_t addr, uint64_t n) {
    if (!n || (!__atomic_load_n(&g_untracked_shadows, __ATOMIC_ACQUIRE) && !__atomic_load_n(&aliases_live, __ATOMIC_ACQUIRE))) return;
    const uint8_t *mem; uint64_t size;
    if (!rp_pool_find(addr, n, &mem, &size)) return;
    uint64_t k = (uint64_t)(uintptr_t)mem;
    buf_lock();
    struct shadow *s = shadow_lookup_locked(mem);
    if (s && s->untracked) pages_invalidate_locked(s, addr - k, n, -1);
    if (s && alias_count) {
        for (size_t i = 0; i < alias_count; i++) {
            const struct buf_alias *a = &aliases[i];
            if (a->pool == k && a->phys < addr + n && addr < a->phys + (a->hi - a->lo)) {
                for (int mi = 0; mi < 2; mi++) alias_stale(s, &s->m[mi], addr, n);
                break;
            }
        }
    }
    buf_unlock();
}

// 当前镜像的在途登记可以首尾相接；另一份镜像里的字节不能证明本页完整。
static int gw_covers_page(struct gw_cursor *cursor, const struct shadow *s, int mi, uint64_t k, size_t ps, uint64_t *bytes) {
    const uintptr_t base = (uintptr_t)s->mem;
    const uintptr_t page = s->page0 + (uintptr_t)(k * ps);
    const uintptr_t a = page > base ? page : base;
    const uintptr_t end = page + ps < base + s->size ? page + ps : base + s->size;
    *bytes = end - a;
    return gw_covers(cursor, s->gw, s->ngw, mi, a - base, end - base);
}
// 读写在同一份镜像里共用一张表。只并重叠或接邻的区间，保留空隙；溢出则整份镜像退回原顺序。
static inline void mirror_touch(struct mirror *m, uint64_t lo, uint64_t hi) {
    if (!g_exact_on || g_exact_unknown) return;
    const uint64_t sub = rp_sub_serial();
    if (!m->exact) {
        m->exact = calloc(1, sizeof *m->exact);
        if (!m->exact) { g_exact_unknown = 1; return; }
    }
    struct mirror_exact *x = m->exact;
    if (x->sub != sub) {
        if (x->sub && x->n) {   // 上一次提交的区间表进历史（直写证明要看还没做完的提交碰过哪些字节）；槽里挤出的记进 lost_fence
            struct exact_set *h = &x->hist[x->hn++ % EXACT_HIST];
            if (h->sub && h->fence > x->lost_fence) x->lost_fence = h->fence;
            h->sub = x->sub; h->fence = x->fence; h->n = x->n;
            memcpy(h->ranges, x->ranges, sizeof h->ranges[0] * (x->n < EXACT_RANGES ? x->n : EXACT_RANGES));
        }
        x->sub = sub; x->fence = rp_sub_fence(); x->n = 0;
    }
    if (x->n > EXACT_RANGES) return;
    for (unsigned i = 0; i < x->n;) {
        const struct byte_range r = x->ranges[i];
        if (r.lo <= lo && hi <= r.hi) return;
        if (r.hi < lo || hi < r.lo) { i++; continue; }
        if (r.lo < lo) lo = r.lo;
        if (r.hi > hi) hi = r.hi;
        x->ranges[i] = x->ranges[--x->n];
    }
    if (x->n == EXACT_RANGES) { x->n++; return; }
    x->ranges[x->n++] = (struct byte_range){lo, hi};
}

static void mirror_unknown_address(void) {
    buf_lock();
    g_exact_unknown = 1;
    buf_unlock();
}

// 把游戏内存的 [a, b)（池内偏移）传进镜像，绕开 GPU 写过、还没回写落地的那些段：
// 那些字节镜像里的才是新的，游戏内存里是旧的（同步按页，一页里别的字节脏了不能连它一起盖回去）。
// 直写被拒且没有传输命令时返回 0，不能把未传完的页记成已同步。
static int sync_write(nvn_gpu_cmd xc, uint8_t *direct, struct shadow *s, struct mirror *m, uint64_t a, uint64_t b,
                      uint64_t *host_bytes) {
    while (a < b) {
        uint64_t stop = b, skip_to = 0;   // 找起点落在 [a, b) 里最靠前的一段；a 本身在某段里就先跳过去
        int inside = 0;
        for (int i = 0; i < s->ngw; i++) { uint64_t g0 = s->gw[i].off, g1 = g0 + s->gw[i].len;
            if (g0 <= a && a < g1) { inside = 1; if (g1 > skip_to) skip_to = g1; }
            else if (g0 > a && g0 < stop) stop = g0; }
        if (inside) { a = skip_to; continue; }
        const uint64_t bytes = stop - a;
        // 与未落地的写同页，连未被 GPU 改写的字节也不能从客体地址取。
        const void *source = rp_rw_ptr(s->mem + a, (size_t)bytes);
        int host_write = direct != NULL;
        if (direct && nvn_gpu_buf_mirror_track && nvn_gpu_buf_mirror_upload) {
            host_write = nvn_gpu_buf_mirror_upload(m->buf, a, source, bytes);
            if (!host_write && !xc) {
                uint64_t last = rp_sub_serial();
                xc = rp_xfer_cmd(&last);
            }
        } else if (direct) memcpy(direct + a, source, (size_t)bytes);
        if (host_write) {
            *host_bytes += bytes;
            if (nvn_vk_cold_mirror_host_write) nvn_vk_cold_mirror_host_write(m->buf, a, bytes);
        } else if (xc) nvn_gpu_buf_write(xc, m->buf, a, source, bytes);
        else return 0;
        mirror_touch(m, a, stop);
        a += bytes;
    }
    return 1;
}

// GPU 往池里写（计算着色器写存储缓冲）。提交线程登记这一段，返回登记号；段完成时 rp_buf_gpu_write_land 把结果拷回游戏内存、撤掉登记。
// pool_key：这段所在池的起点（落地时凭它找镜像：池已经销毁就什么都不做）。0 = 地址不在登记过的池里。
// 同段合并（开关 nvk_land_merge，缺省开）：本次提交里已经登记过、同一份镜像、还没开始落地、区间与这一段相交或首尾相接的那一条，
// 直接扩成并集，不另起一条（merged 非空时才合并；返回已有那条的登记号，*merged 置 1，调用方不要再把它记进本次提交的落地表）。
// 为什么：落地是段完成时按登记逐条把镜像拷回游戏内存，一条登记就是一次整段 memcpy。同一块存储缓冲被多个派发反复绑定写、每次都登记整段绑定范围时，
// 重叠的几条拷的是同一份镜像里同一段字节（段完成时镜像里已是最终内容），拷一次与拷多次结果相同。
// 只并「相交 / 首尾相接」的：并集里没有任何没被写过的字节。中间有空隙的不桥接——空隙里的镜像字节可能比游戏内存里的旧，落地会把新内容盖掉。
static uint64_t gpu_write_note(uint64_t addr, uint64_t len, uint64_t copy_len, uint64_t *pool_key,
                               int *merged, unsigned source, nvn_gpu_buf mirror, uint64_t mirror_off) {
    static uint64_t next_id;
    const uint8_t *mem; uint64_t size;
    if (merged) *merged = 0;
    if (!copy_len || copy_len > len) return 0;
    addr = buf_address(addr, len);
    if (!rp_pool_find(addr, len, &mem, &size)) { mirror_unknown_address(); return 0; }
    if (g_gw_merge_on < 0 || !(++g_gw_merge_k & 255)) g_gw_merge_on = nvn_plat_flag("nvk_land_merge", 1) != 0;   // 开关：每 256 次登记重读一次
    const int merge_on = g_gw_merge_on;
    buf_lock();
    ep_bump();
    g_gw_ep++;   // 跨对象拷贝的备忘随之作废：这一段之后可能又被 GPU 写了
    struct shadow *s = shadow_get(mem, size); uint64_t id = 0;
    if (s) {
        const uint64_t off = addr - (uint64_t)(uintptr_t)mem, sub = rp_sub_serial();
        int compute_only = mirror && mirror_off == off;
        rp_perf_add(RP_PERF_GW_REG_N, 1); rp_perf_add(RP_PERF_GW_REG_KB, len / 1024);
        if (merged && merge_on) {
            const int mi = mirror_slot(s, off, len);
            int merged_compute_only = compute_only && mirror == s->m[mi].buf;
            // 同一份镜像、同一次提交、没开始落地的登记之间两两互不相接（每次登记都经过这里合并），所以与这一段相接的记录只可能直接与这一段相接，单遍扫描即可。
            // 那一份镜像还没建出来 = 不可能有记在它上面的登记，也就没有可并的：走下面的老路（mirror_pick 会建它）。
            int hit = -1; uint64_t lo = off, hi = off + len, copy_hi = off + copy_len, old_sum = 0;   // 并集 [lo, hi)；old_sum = 被并掉的旧记录原长度之和
            for (int k = 0; s->m[mi].buf && k < s->ngw; k++) {
                struct gpu_write *g = &s->gw[k];
                if (k == hit || g->sub != sub || g->mi != mi || g->landing || g->off > hi || lo > g->off + g->len) continue;   // 相交或首尾相接才并
                if (g->off < lo) lo = g->off;
                if (g->off + g->len > hi) hi = g->off + g->len;
                if (g->off + g->copy_len > copy_hi) copy_hi = g->off + g->copy_len;
                if (source) source |= g->sources;
                merged_compute_only &= g->compute_only;
                old_sum += g->len;
                if (hit < 0) { hit = k; id = g->id; }
                else {   // 又一条与并集相接：吸进第一条，自己撤掉（它的登记号还在本次提交的落地表里，迟到的落地按「找不到」忽略）
                    { struct gpu_write *h = &s->gw[hit]; if (!g->st || !h->st) h->st = 0; else if (g->st < h->st) h->st = g->st; if (g->lg < h->lg) h->lg = g->lg; }   // 落地核对：取最早的代号
                    rp_perf_add(RP_PERF_GW_MERGED_N, 1);
                    s->gw[k] = s->gw[--s->ngw]; __atomic_sub_fetch(&g_gw_live, 1, __ATOMIC_RELEASE);
                    if (hit == s->ngw) hit = k;   // 被换走的是最后一条、恰好是 hit：它现在在 k
                    k--;                          // 换过来的那条还没看
                }
            }
            if (hit >= 0) {
                struct gpu_write *g = &s->gw[hit];
                g->off = lo; g->len = hi - lo; g->copy_len = copy_hi - lo;
                if (source) g->sources |= (uint8_t)source;
                g->compute_only = merged_compute_only;
                if (g_land_chk > 0 && g->st) {   // 落地核对：新并进来的这段也要加保护；代号保留最早那条的（宁可多报命中）。新段不在跟踪里就整条按不在跟踪里算
                    if (nvn_dirty_tracked((const void *)(uintptr_t)addr, (size_t)len)) nvn_dirty_protect((const void *)(uintptr_t)addr, (size_t)len); else g->st = 0;
                }
                mirror_touch(&s->m[mi], off, off + len);
                const uint64_t grow = g->len > old_sum ? g->len - old_sum : 0;   // 这一段真正新增的字节；其余是和已登记的重叠（本来要多拷一遍的）
                rp_perf_add(RP_PERF_GW_MERGED_N, 1);
                rp_perf_add(RP_PERF_GW_MERGED_KB, (len > grow ? len - grow : 0) / 1024);
                *pool_key = (uint64_t)(uintptr_t)mem; *merged = 1;
                buf_unlock();
                return id;
            }
        }
        if (s->ngw == s->cgw) { int nc = s->cgw ? s->cgw * 2 : 8; struct gpu_write *n = realloc(s->gw, (size_t)nc * sizeof *n); if (n) { s->gw = n; s->cgw = nc; } }
        if (s->ngw < s->cgw) { int mi = 0; mirror_pick(s, off, len, 0, &mi);   // 和取这段缓冲时（rp_buf_resolve）挑的是同一份
            compute_only &= mirror == s->m[mi].buf;
            uint64_t st = 0; if (g_land_chk > 0 && nvn_dirty_tracked((const void *)(uintptr_t)addr, (size_t)len)) { nvn_dirty_protect((const void *)(uintptr_t)addr, (size_t)len); st = nvn_dirty_now(); if (!st) st = 1; }   // 先保护、再取代号
            id = ++next_id; s->gw[s->ngw++] = (struct gpu_write){.off = off, .len = len, .id = id, .mi = (uint8_t)mi, .landing = 0, .sources = (uint8_t)source, .compute_only = (uint8_t)compute_only, .sub = sub, .copy_len = copy_len, .st = st, .lg = s->lgen}; *pool_key = (uint64_t)(uintptr_t)mem;
            mirror_touch(&s->m[mi], off, off + len);
            act_add(s);
            __atomic_add_fetch(&g_gw_live, 1, __ATOMIC_RELEASE); }
    }
    if (!id) g_exact_unknown = 1;
    buf_unlock();
    return id;
}
uint64_t rp_buf_gpu_write_note_source(uint64_t addr, uint64_t len, uint64_t copy_len,
                                     uint64_t *key, int *merged, unsigned source) {
    return gpu_write_note(addr, len, copy_len, key, merged, source, NULL, 0);
}
uint64_t rp_buf_gpu_write_note_prefix(uint64_t addr, uint64_t len, uint64_t copy_len, uint64_t *key, int *merged) {
    return gpu_write_note(addr, len, copy_len, key, merged, 0, NULL, 0);
}
uint64_t rp_buf_gpu_write_note_ssbo(uint64_t addr, uint64_t len, uint64_t copy_len, uint64_t *key, int *merged,
                                   nvn_gpu_buf mirror, uint64_t mirror_off) {
    return gpu_write_note(addr, len, copy_len, key, merged,
                          copy_len < len ? NVN_GPU_LAND_CS_PREFIX : NVN_GPU_LAND_CS_SSBO, mirror, mirror_off);
}
uint64_t rp_buf_gpu_write_note2(uint64_t addr, uint64_t len, uint64_t *key, int *merged) {
    return rp_buf_gpu_write_note_prefix(addr, len, len, key, merged);
}
uint64_t rp_buf_gpu_write_note(uint64_t addr, uint64_t len, uint64_t *pool_key) { return rp_buf_gpu_write_note2(addr, len, pool_key, NULL); }   // 不合并的老入口（单测与只登记一条的调用方）
// 锁内查落地表。表满时有区间没记下，不能证明不相交。
static int landing_hit(const struct shadow *s, uint64_t lo, uint64_t hi) {
    if (s->landing > s->nlr) return 1;
    for (int i = 0; i < s->nlr; i++)
        if (s->lr[i].off < hi && lo < s->lr[i].off + s->lr[i].len) return 1;
    return 0;
}

static int gpu_write_hit(const struct shadow *s, uint64_t lo, uint64_t hi) {
    for (int i = 0; i < s->ngw; i++)
        if (s->gw[i].off < hi && lo < s->gw[i].off + s->gw[i].len) return 1;
    return 0;
}

// 同一批客体字节只认一个对象（docs/对照_iOS回放层语义.md 4.6）：安卓 / 鸿蒙的虚拟池把物理池的页别名进自己的地址段，
//   每段连续映射另登记成回放池（hle_nvn.c vpool）。绑定整段落在一个物理段里时 buf_address 换成物理池地址，和物理池同一份镜像；
//   跨两段的换不了（字节在物理池里不连续，安卓镜像是拷贝、没有零拷贝视图可拼），只能落到这段映射自己的整池镜像——同一批字节两个对象。
//   规矩按物理地址统一：GPU 写登记在哪个对象上，查询都按物理字节看全部对象；读者镜像缺别的对象上没落地的写时，按 GPU 顺序从写者镜像拷过来。
//   两边都有没落地的写碰同一批字节时先后说不清：不拷、记数（xo[4]）。
// 一段地址拆成物理块：别名表里的部分换成物理地址，其余是它自己的字节（at = 块在这段里的偏移）。块太多返回 -1。
enum { XO_PIECES = 16 };
struct xo_piece { uint64_t phys, n, at; };
// 0 跨段解析（虚拟池映射段自己的镜像被解析）1 跨对象拷贝次数 2 拷贝 KB 3 查询因别的对象上的写判「有」 4 两边都有在途写没拷 5 说不清（块太多 / 活动表不全 / 镜像没建 / 取不到传输段）
static uint64_t g_xo[6];
void rp_buf_xobj_stats(uint64_t out[6]) { for (int i = 0; i < 6; i++) out[i] = __atomic_load_n(&g_xo[i], __ATOMIC_RELAXED); }
static inline void xo_add(int i, uint64_t n) { __atomic_add_fetch(&g_xo[i], n, __ATOMIC_RELAXED); }
static int xo_pieces(uint64_t addr, uint64_t len, struct xo_piece *p) {
    const uint64_t end = addr + len;
    size_t i = alias_count ? alias_lower_bound(addr) : 0;   // 第一个 hi > addr 的段
    int k = 0;
    for (uint64_t cur = addr; cur < end;) {
        if (k == XO_PIECES) return -1;
        if (i < alias_count && aliases[i].lo <= cur) {
            const uint64_t e = aliases[i].hi < end ? aliases[i].hi : end;
            p[k++] = (struct xo_piece){aliases[i].phys + (cur - aliases[i].lo), e - cur, cur - addr};
            cur = e; i++;
        } else {
            const uint64_t e = i < alias_count && aliases[i].lo < end ? aliases[i].lo : end;
            p[k++] = (struct xo_piece){cur, e - cur, cur - addr};
            cur = e;
        }
    }
    return k;
}
// 别的对象（不是 s）上没落地的 GPU 写里，落在 [addr, addr + len) 同一批字节上的段数；-1 = 说不清（调用方按有算）。
//   m 非空（m 是 s 的镜像，addr 在 s 的池里）：每段按 GPU 顺序从写者镜像拷进 m。持 g_bmu。
static int xo_scan(const struct shadow *s, struct mirror *m, uint64_t addr, uint64_t len) {
    if (!alias_count || !g_gw_live) return 0;
    if (g_act_all) { xo_add(5, 1); return -1; }
    const int reader_aliased = !alias_outside(addr, len);
    struct xo_piece r[XO_PIECES], w[XO_PIECES];
    int nr = -2, hits = 0;
    for (int ai = 0; ai < g_nact; ai++) {
        const struct shadow *S = g_act[ai];
        if (S == s || !S->ngw) continue;
        if (!reader_aliased && alias_outside((uint64_t)(uintptr_t)S->mem, S->size)) continue;   // 两边都不碰别名：同一批字节不会在两个对象里
        if (nr == -2 && (nr = xo_pieces(addr, len, r)) < 0) { xo_add(5, 1); return -1; }
        for (int gi = 0; gi < S->ngw; gi++) {
            const struct gpu_write *g = &S->gw[gi];
            const int nw = xo_pieces((uint64_t)(uintptr_t)S->mem + g->off, g->len, w);
            if (nw < 0) { xo_add(5, 1); return -1; }
            for (int a = 0; a < nr; a++) for (int b = 0; b < nw; b++) {
                const uint64_t x0 = r[a].phys > w[b].phys ? r[a].phys : w[b].phys;
                const uint64_t x1 = r[a].phys + r[a].n < w[b].phys + w[b].n ? r[a].phys + r[a].n : w[b].phys + w[b].n;
                if (x0 >= x1) continue;
                hits++;
                if (!m) continue;
                const uint64_t n = x1 - x0, dst = addr - (uint64_t)(uintptr_t)s->mem + r[a].at + (x0 - r[a].phys);
                const uint64_t src = g->off + w[b].at + (x0 - w[b].phys);
                if (gpu_write_hit(s, dst, dst + n)) { xo_add(4, 1); continue; }
                const nvn_gpu_buf sb = S->m[g->mi].buf;
                uint64_t last = rp_sub_serial();   // 排在本次提交已录的命令之后（写者的派发在前）
                const nvn_gpu_cmd xc = sb && m->buf ? rp_xfer_cmd(&last) : NULL;
                if (!xc) { xo_add(5, 1); continue; }
                nvn_gpu_copy_buf(xc, sb, src, m->buf, dst, n);
                const size_t ps = nvn_dirty_page_size();
                const uint64_t sub = rp_sub_serial(), p = ((uintptr_t)s->mem + dst - s->page0) / ps, q = ((uintptr_t)s->mem + dst + n - 1 - s->page0) / ps;
                for (uint64_t k = p; k <= q && k < s->npages; k++) m->sub[k] = sub;   // 这几页本次提交 GPU 写过：之后的同步不能直写
                mirror_touch(m, dst, dst + n);
                xo_add(1, 1); xo_add(2, (n + 1023) / 1024);
            }
        }
    }
    return hits;
}
// 解析后补齐：备忘（同一份镜像、同一段、同一次提交、之后没有新登记也没再同步过）命中就不再扫。持 g_bmu。
struct xo_memo { const struct mirror *m; uint64_t addr, len, sub, ep, ser; };
static struct xo_memo g_xo_memo[64];
static void xo_resolve(const struct shadow *s, struct mirror *m, uint64_t addr, uint64_t len) {
    if (!alias_count) return;
    if (!alias_outside(addr, len)) xo_add(0, 1);
    if (!g_gw_live) return;
    struct xo_memo *e = &g_xo_memo[(addr * 0x9E3779B97F4A7C15ull) >> 58];
    const uint64_t sub = rp_sub_serial();
    if (e->m == m && e->addr == addr && e->len == len && e->sub == sub && e->ep == g_gw_ep && e->ser == m->xs_ser) return;
    if (xo_scan(s, m, addr, len) < 0) { e->m = NULL; return; }
    *e = (struct xo_memo){m, addr, len, sub, g_gw_ep, m->xs_ser};
}
// 查询：别的对象上有没有没落地的写碰这批字节（说不清按有）。持 g_bmu。
static int xo_pending(const struct shadow *s, uint64_t addr, uint64_t len) {
    const int x = xo_scan(s, NULL, addr, len);
    if (x) xo_add(3, 1);
    return x != 0;
}

static int mirror_snapshot(nvn_gpu_buf b, const void *pool, uint64_t off, uint64_t bytes, void *dst) {
    buf_lock();
    // Finalize 可以销毁 shadow、仅将 VkBuffer 延迟释放；同地址复建池时也必须对上原镜像。
    const struct shadow *s = shadow_lookup_locked(pool);
    const int readable = s && (s->m[0].buf == b || s->m[1].buf == b) &&
                         off <= s->size && bytes <= s->size - off &&
                         !gpu_write_hit(s, off, off + bytes) && !landing_hit(s, off, off + bytes) &&
                         !xo_pending(s, (uint64_t)(uintptr_t)s->mem + off, bytes) &&
                         rp_cpu_peek(rp_rw_ptr(s->mem + off, (size_t)bytes), dst, (size_t)bytes);
    buf_unlock();
    return readable;
}

int rp_buf_gpu_write_pending(uint64_t addr, uint64_t len) {
    addr = buf_address(addr, len);
    const uint8_t *mem; uint64_t size;
    if (!len || !rp_pool_find(addr, len, &mem, &size)) return -1;
    const uint64_t off = addr - (uintptr_t)mem;
    int hit = 0;
    buf_lock();
    struct shadow *s = shadow_lookup_locked(mem);
    if (s) hit = gpu_write_hit(s, off, off + len) || landing_hit(s, off, off + len);
    if (!hit) hit = xo_pending(s, addr, len);
    buf_unlock();
    return hit;
}
static int cpu_read_source_locked(uint64_t addr, uint64_t len, const uint8_t **source) {
    const uint8_t *mem;
    if (!len || len > UINT64_MAX - addr || !rp_pool_find(addr, len, &mem, NULL)) return -1;
    // 整段必须在同一份后备里，不能把跨映射的读降成虚拟池字节而漏掉物理池的在途写。
    if (alias_count) {
        const size_t i = alias_lower_bound(addr);
        if (i < alias_count && aliases[i].lo < addr + len) {
            const struct buf_alias *alias = &aliases[i];
            if (addr < alias->lo || len > alias->hi - addr) return -1;
            addr = alias->phys + (addr - alias->lo);
            if (!rp_pool_find(addr, len, &mem, NULL)) return -1;
        }
    }
    const uint64_t off = addr - (uintptr_t)mem;
    const struct shadow *s = shadow_lookup_locked(mem);
    if (s && (gpu_write_hit(s, off, off + len) || landing_hit(s, off, off + len))) return 1;
    if (xo_pending(s, addr, len)) return 1;
    *source = (const uint8_t *)(uintptr_t)addr;
    return 0;
}
int rp_buf_cpu_read_source(uint64_t addr, uint64_t len, const uint8_t **source) {
    buf_lock();
    const int status = cpu_read_source_locked(addr, len, source);
    buf_unlock();
    return status;
}
int rp_buf_cpu_snapshot(uint64_t addr, uint64_t len, void *dst) {
    buf_lock();
    const uint8_t *source;
    int status = cpu_read_source_locked(addr, len, &source);
    if (!status && !rp_cpu_peek(rp_rw_ptr(source, (size_t)len), dst, (size_t)len)) status = -2;
    buf_unlock();
    return status;
}
// 段 [dst, dst+len) 覆盖的页里，登记后被写过的页的位图（第 k 位 = 从 dst 所在页数起第 k 页）。首尾两页只部分属于这段：
// 写跟踪按页记，那里被写可能只是同页的别的数据——落地的 memcpy 只写段内字节，不碰它们。只有整页都在段内的页被写过，才说明游戏写进了这段。
static long written_bits(const uint8_t *dst, uint64_t len, uint64_t st, uint64_t *sb, uint64_t **bits) {
    const size_t ps = nvn_dirty_page_size(); const uintptr_t a = (uintptr_t)dst, pa = a & ~(uintptr_t)(ps - 1);
    const size_t nb = (size_t)((a + len - 1 - pa) / ps + 1);
    *bits = nb <= 64 * 64 ? sb : calloc((nb + 63) / 64, 8);
    if (!*bits) return -1;
    return nvn_dirty_written_pages(NULL, dst, (size_t)len, st, *bits, nb);
}
static int page_interior(const uint8_t *dst, uint64_t len, long k) {   // 第 k 页整页都在段内
    const size_t ps = nvn_dirty_page_size(); const uintptr_t a = (uintptr_t)dst, lo = (a & ~(uintptr_t)(ps - 1)) + (uintptr_t)k * ps;
    return lo >= a && lo + ps <= a + len;
}
// 返回 1 = 有整页在段内的页被写过（游戏写进了这段；按页保护只该跳过这种页）
static int land_check(const uint8_t *mem, uint64_t off, uint64_t len, uint64_t st, int certain, int late) {   // 锁外、拷贝之前
    const uint64_t n = __atomic_add_fetch(&g_lc[0], 1, __ATOMIC_RELAXED);
    if (!(n % 20000)) { char b[400]; snprintf(b, sizeof b, "回写落地核对（累计）：查 %llu 段、不在跟踪里 %llu、登记后所在页被写过 %llu（确定是游戏写的 %llu；晚落地 %llu，确定 %llu）；段内整页被写过 %llu（确定 %llu，确定且晚落地 %llu）", (unsigned long long)n,
        (unsigned long long)g_lc[1], (unsigned long long)g_lc[2], (unsigned long long)g_lc[3], (unsigned long long)g_lc[4], (unsigned long long)g_lc[5], (unsigned long long)g_lc[8], (unsigned long long)g_lc[9], (unsigned long long)g_lc[10]); nvn_plat_log(NVN_PLAT_LOG_INFO, "present", b);
        if (g_land_chk == 2) { snprintf(b, sizeof b, "回写落地保护（累计）：按页落 %llu 段、跳过段内被写过的整页 %llu 页", (unsigned long long)g_lc[6], (unsigned long long)g_lc[7]); nvn_plat_log(NVN_PLAT_LOG_INFO, "present", b); } }
    if (!st) { __atomic_add_fetch(&g_lc[1], 1, __ATOMIC_RELAXED); return 0; }
    if (!nvn_dirty_since(mem + off, (size_t)len, st)) return 0;
    __atomic_add_fetch(&g_lc[2], 1, __ATOMIC_RELAXED);
    if (certain) __atomic_add_fetch(&g_lc[3], 1, __ATOMIC_RELAXED);
    if (late > 0) { __atomic_add_fetch(&g_lc[4], 1, __ATOMIC_RELAXED); if (certain) __atomic_add_fetch(&g_lc[5], 1, __ATOMIC_RELAXED); }
    uint64_t sb[64], *bits = NULL; const long np = written_bits(mem + off, len, st, sb, &bits); long inner = 0;
    for (long k = 0; k < np; k++) if ((bits[k >> 6] >> (k & 63) & 1) && page_interior(mem + off, len, k)) inner++;
    if (bits && bits != sb) free(bits);
    if (np < 0) inner = 1;   // 位图取不到：按写过算（保守）
    if (!inner) return 0;
    const uint64_t h = __atomic_add_fetch(&g_lc[8], 1, __ATOMIC_RELAXED);
    if (certain) { __atomic_add_fetch(&g_lc[9], 1, __ATOMIC_RELAXED); if (late > 0) __atomic_add_fetch(&g_lc[10], 1, __ATOMIC_RELAXED); }
    if (h <= 8) { char b[300]; snprintf(b, sizeof b, "回写落地核对：第 %llu 次段内命中——池 %p 偏移 0x%llx 长 %llu 有 %ld 整页在登记后被写过（%s，%s）", (unsigned long long)h, (const void *)mem,
        (unsigned long long)off, (unsigned long long)len, inner, certain ? "登记后本池没有别的落地" : "期间本池有别的落地", late > 0 ? "晚落地" : late == 0 ? "按时落地" : "未知"); nvn_plat_log(NVN_PLAT_LOG_INFO, "present", b); }
    return 1;
}
// nvk_land_check=2：段内被写过的整页不落，其余照落（首尾部分页照落：那里被写的多半是同页别的数据）。返回 1 = 已按页落完，调用方不再整段拷；0 = 位图取不到，整段落（原行为）。
static int land_guarded(uint8_t *dst, const uint8_t *src, uint64_t len, uint64_t st) {
    const size_t ps = nvn_dirty_page_size(); const uintptr_t a = (uintptr_t)dst, pa = a & ~(uintptr_t)(ps - 1);
    uint64_t sb[64], *bits = NULL; const long np = written_bits(dst, len, st, sb, &bits);
    if (np < 0) { if (bits && bits != sb) free(bits); return 0; }
    uint64_t skipped = 0;
    for (long k = 0; k < np; k++) {
        uintptr_t lo = pa + (uintptr_t)k * ps, hi = lo + ps; if (lo < a) lo = a; if (hi > a + len) hi = a + len;
        if ((bits[k >> 6] >> (k & 63) & 1) && page_interior(dst, len, k)) { skipped++; continue; }
        rp_rw_copy((void *)lo, src + (lo - a), hi - lo);
    }
    if (bits != sb) free(bits);
    __atomic_add_fetch(&g_lc[6], 1, __ATOMIC_RELAXED); __atomic_add_fetch(&g_lc[7], skipped, __ATOMIC_RELAXED);
    return 1;
}
// 在途可以用多个登记的并集盖住一页，撤掉其中任一段就要重新检查。池首尾的半个宿主页也可能在途免同步。
static void land_restale(struct shadow *s, int mi, uint64_t off, uint64_t len) {
    struct mirror *m = &s->m[mi];
    if (!land_noresync_on() || m->path != MP_LOG || !len) return;
    const size_t ps = nvn_dirty_page_size();
    const uint64_t lo = (uintptr_t)(s->mem + off) - s->page0;
    stale_set(m, lo / ps, (lo + len - 1) / ps);
}
// refs 按池和登记号排序。同一池只走一趟账本；已合并撤销的登记留空。
void rp_buf_gpu_write_snapshot_diag(const struct rp_gpu_write_ref *refs, uint32_t count,
                                    nvn_gpu_readback_span *spans, uint8_t *sources) {
    for (uint32_t first = 0; first < count;) {
        const uint64_t key = refs[first].pool_key;
        uint32_t end = first + 1;
        while (end < count && refs[end].pool_key == key) end++;
        buf_lock();
        const struct shadow *s = shadow_lookup_locked((const uint8_t *)(uintptr_t)key);
        for (int i = 0; s && i < s->ngw; i++) {
            const struct gpu_write *w = &s->gw[i];
            if (w->sub != rp_sub_serial() || w->landing) continue;
            uint32_t lo = first, hi = end;
            while (lo < hi) {
                const uint32_t mid = lo + (hi - lo) / 2;
                if (refs[mid].id < w->id) lo = mid + 1;
                else hi = mid;
            }
            if (lo < end && refs[lo].id == w->id) {
                const uint32_t index = refs[lo].index;
                spans[index] = (nvn_gpu_readback_span){
                    .src = s->m[w->mi].buf, .offset = w->off, .bytes = w->copy_len,
                    .readback_offset = UINT64_MAX, .compute_writes_only = w->compute_only,
                };
                if (sources) sources[index] = w->sources;
            }
        }
        buf_unlock();
        first = end;
    }
}
void rp_buf_gpu_write_snapshot(const struct rp_gpu_write_ref *refs, uint32_t count, nvn_gpu_readback_span *spans) {
    rp_buf_gpu_write_snapshot_diag(refs, count, spans, NULL);
}
void rp_buf_gpu_write_land(uint64_t pool_key, uint64_t id, int ok) {
    rp_buf_gpu_write_land_ex2(pool_key, id, ok, NULL, -1);
}
void rp_buf_gpu_write_land_from(uint64_t pool_key, uint64_t id, int ok, const uint8_t *staged) {
    rp_buf_gpu_write_land_ex2(pool_key, id, ok, staged, -1);
}
static void gpu_write_land(uint64_t pool_key, uint64_t id, int ok, const uint8_t *staged,
                           const nvn_gpu_readback_mask *mask, int late);
void rp_buf_gpu_write_land_masked(uint64_t pool_key, uint64_t id, int ok, const uint8_t *staged,
                                  const nvn_gpu_readback_mask *mask) {
    gpu_write_land(pool_key, id, ok, staged, mask, -1);
}
void rp_buf_gpu_write_land_ex(uint64_t pool_key, uint64_t id, int ok, int late) { rp_buf_gpu_write_land_ex2(pool_key, id, ok, NULL, late); }
void rp_buf_gpu_write_land_ex2(uint64_t pool_key, uint64_t id, int ok, const uint8_t *staged, int late) {
    gpu_write_land(pool_key, id, ok, staged, NULL, late);
}
// 线程：[完成回调]；staged：上游读回暂存（非空时从它拷，不读镜像）；mask：只回写掩码里实际写过的页（NULL = 整段 copy_len）；
// late：这次提交是不是在等待放行之后才落地（-1 = 不知道，nvk_land_check 诊断用）
static void gpu_write_land(uint64_t pool_key, uint64_t id, int ok, const uint8_t *staged,
                           const nvn_gpu_readback_mask *mask, int late) {
    // 登记保留到锁外拷贝结束：同步和镜像选择都必须避开尚未完整落地的区间。
    // 锁内只标记正在拷，13 MB 的拷贝放到锁外做：这一段原来持锁拷贝，
    // 与提交线程的缓冲解析抢同一把锁，重叠档实测「锁等待」11.1–21.2 毫秒/帧（见坑记录续 25）。
    const uint8_t *src = NULL, *mem = NULL; uint64_t off = 0, len = 0, copy_len = 0, st = 0; struct shadow *s = NULL; int found = 0, wmi = 0, certain = 0;
    buf_lock();
    s = shadow_lookup_locked((const uint8_t *)(uintptr_t)pool_key);
    if (s) for (int i = 0; i < s->ngw; i++) if (s->gw[i].id == id && !s->gw[i].landing) {
        mem = s->mem; off = s->gw[i].off; len = s->gw[i].len; wmi = s->gw[i].mi; copy_len = s->gw[i].copy_len;
        const uint8_t *mirror = ok && !staged ? nvn_gpu_buf_cpu(s->m[wmi].buf) : NULL;
        if (ok) src = staged ? staged : (mirror ? mirror + off : NULL);
        st = s->gw[i].st; certain = s->gw[i].lg == s->lgen; s->lgen++;
        s->gw[i].landing = 1; found = 1;
        s->landing++;
        if (s->nlr < 16) s->lr[s->nlr++] = (struct land_rng){off, len};   // 锁外拷贝期间要避开的区间
        break; }
    buf_unlock();
    if (!found) return;
    // nvk_land_check：核对整段（诊断）；=2 时逐个回写区间按页保护（跳过登记后游戏写过的整页）
    const int guard = g_land_chk > 0 && src && land_check(mem, off, copy_len, st, certain, late) && g_land_chk == 2;
    uint64_t cursor = 0, begin, end, copied = 0;
    while (src && nvn_gpu_readback_next(mask, copy_len, &cursor, &begin, &end)) {
        void *dst = (void *)(uintptr_t)(mem + off + begin);
        if (guard && land_guarded((uint8_t *)dst, src + begin, end - begin, st)) {   // 已按页落完
            copied += end - begin;
            rp_perf_add(RP_PERF_LAND_N, 1);
            continue;
        }
#ifdef S2A_GPU_LAND_TEST
        extern void rp_test_land_copy(void *, const void *, size_t);
        void *p = rp_rw_ptr(dst, (size_t)(end - begin));
        rp_test_land_copy(p, src + begin, (size_t)(end - begin));
        rp_rw_written(dst, p, (size_t)(end - begin));
#else
        rp_rw_copy(dst, src + begin, (size_t)(end - begin));
#endif
        copied += end - begin;
        rp_perf_add(RP_PERF_LAND_N, 1);
    }
    if (copied) rp_perf_add(RP_PERF_LAND_KB, copied / 1024);
    buf_lock();
    for (int i = 0; i < s->ngw; i++) if (s->gw[i].id == id) { s->gw[i] = s->gw[--s->ngw]; break; }
    ep_bump();
    for (int i = s->nlr - 1; i >= 0; i--) if (s->lr[i].off == off && s->lr[i].len == len) { s->lr[i] = s->lr[--s->nlr]; break; }
    // 在途同步按登记范围跳过字节，可能把不完整的页记成已同步。撤登记时，把实际未回写区间覆盖的页在两份镜像里都置旧，
    // 并在写回成功时作废另一份镜像中的已回写页，避免窗口内已清旧位的另一份镜像漏掉刚落地的 GPU 字节。
    if (ok) pages_invalidate_locked(s, off, len, wmi);
    if (copied < len) {
        uint64_t pos = 0;
        if (copied) {
            cursor = 0;
            while (nvn_gpu_readback_next(mask, copy_len, &cursor, &begin, &end)) {
                if (begin > pos) pages_invalidate_locked(s, off + pos, begin - pos, -1);
                pos = end;
            }
        }
        if (pos < len) pages_invalidate_locked(s, off + pos, len - pos, -1);
    }
    land_restale(s, wmi, off, len);
    s->landing--;
    if (!s->ngw && !s->landing) act_del(s);
    __atomic_sub_fetch(&g_gw_live, 1, __ATOMIC_RELEASE);   // 锁内撤登记与计数保持一致
    if (!s->landing) pthread_cond_broadcast(&g_land_cv);   // 池销毁 / 会话收尾可安全解除目标映射
    buf_unlock();
}

// 本次提交读过哪些页：同一提交即使拆段，也不能直接覆盖先前绘制会读的镜像（读过的页再同步要排进主段，见 sync_cpu_run）。
// 精确区间集合：插入时与重叠或相邻的区间合并，查询二分。原来是 32 个哈希桶、同桶碰撞取包络——一帧几千次解析
// （顶点流按整段绑定范围记，一次 70–1182 页）下包络盖住大半个池，本次提交没读过的页也被判成读过，第一次同步就进主段、
// 切通道加全屏障（实测一款游戏的室内场景每帧 228 次，GPU 忙 45 ms 里约 2/3 在绘制以外）。
// 表长不了（内存不足）时整份镜像按「全读过」算：只会多走有序传输，不会漏。
int rp_test_readset_grow_fail(void) __attribute__((weak));   // 宿主用例的替身钩子（弱符号，生产里没有实现）：非 0 时区间表扩容当作失败
static void mirror_note_read(struct mirror *m, uint64_t lo, uint64_t hi) {
    struct read_set *x = &m->reads; const uint64_t sub = rp_sub_serial();
    if (x->sub != sub) { x->sub = sub; x->n = 0; x->all = 0; }
    if (x->all) return;
    // 连续绑定常重复读最后一段，或向右扩展。起点在末段内就不会改变更早的间隙。
    if (x->n && lo >= x->r[x->n - 1].lo && lo <= x->r[x->n - 1].hi + 1) {
        if (hi > x->r[x->n - 1].hi) x->r[x->n - 1].hi = hi;
        return;
    }
    uint32_t a = 0, b = x->n;   // a：第一个 hi + 1 >= lo 的区间（与 [lo, hi] 重叠或相邻的最左一个）
    while (a < b) { const uint32_t c = (a + b) / 2; if (x->r[c].hi + 1 < lo) a = c + 1; else b = c; }
    uint32_t e = a;             // [a, e)：要并进来的区间
    while (e < x->n && x->r[e].lo <= hi + 1) { if (x->r[e].lo < lo) lo = x->r[e].lo; if (x->r[e].hi > hi) hi = x->r[e].hi; e++; }
    if (e == a) {               // 不和任何区间挨着：在 a 处插一个
        if (x->n == x->cap) {
            const uint32_t cap = x->cap ? x->cap * 2 : 64;
            void *p = rp_test_readset_grow_fail && rp_test_readset_grow_fail() ? NULL : realloc(x->r, (size_t)cap * sizeof *x->r);
            if (!p) { x->all = 1; return; }
            x->r = p; x->cap = cap;
        }
        memmove(&x->r[a + 1], &x->r[a], (size_t)(x->n - a) * sizeof *x->r); x->n++;
    } else if (e > a + 1) {     // 并掉了不止一个：后面的往前挪
        memmove(&x->r[a + 1], &x->r[e], (size_t)(x->n - e) * sizeof *x->r); x->n -= e - a - 1;
    }
    x->r[a].lo = lo; x->r[a].hi = hi;
}
static int mirror_read_hit(struct mirror *m, uint64_t lo, uint64_t hi) {
    const struct read_set *x = &m->reads;
    if (x->sub != rp_sub_serial() || (!x->n && !x->all)) return 0;
    if (x->all) return 1;
    uint32_t a = 0, b = x->n;   // 第一个 hi >= lo 的区间
    while (a < b) { const uint32_t c = (a + b) / 2; if (x->r[c].hi < lo) a = c + 1; else b = c; }
    return a < x->n && x->r[a].lo <= hi;
}

// 退回原序的原因分账（nvk_mirror_disjoint 开时每次判定记一笔；rp_buf_mirror_hoist_report 在上屏时打）：
//   0 区间证明不全（未知地址 / 本提交还没记过 / 区间表溢出）1 池里有未落地 GPU 写 2 正在落地 3 不受写跟踪 / 脏页跟踪不可靠 / 映射代变 4 池代号变
//   5 模式 2 放行的「有未落地 GPU 写但与本次传输不相交」
static uint64_t g_mh_why[6];
static int mh_fb(int why) { g_mh_why[why]++; return RP_PERF_MIRROR_FALLBACK; }   // g_bmu 下
// 模式 2（鸿蒙扩展，缺省不开）：跨帧重叠（nvk_sync_lag=6）让池里常年挂着上一帧没落地的 GPU 写，原判定一见 ngw 就退回原序。
// 这些段 sync_write 本来就绕开（镜像里的才是新的），而上一次提交的 GPU 写在队列次序上一定排在本次前置段之前；
// 所以只要本次传输区间与每一段未落地写都不相交，前移就不改变任何字节的先后。本提交自己登记的 GPU 写已经记在区间表里（mirror_touch）。
static int gw_disjoint(const struct shadow *s, uint64_t lo, uint64_t hi) {
    for (int k = 0; k < s->ngw; k++) if (s->gw[k].off < hi && lo < s->gw[k].off + s->gw[k].len) return 0;
    return 1;
}
static int mirror_sync_class(const struct shadow *s, const struct mirror *m, uint64_t lo, uint64_t hi) {
    const struct mirror_exact *x = m->exact;
    if (g_exact_unknown || !x || x->sub != rp_sub_serial() || x->n > EXACT_RANGES) return mh_fb(0);
    if (s->ngw && !(g_exact_mode == 2 && gw_disjoint(s, lo, hi))) return mh_fb(1);
    if (s->landing) return mh_fb(2);
    if (s->untracked || nvn_dirty_tracking_unreliable() || g_exact_mapping != nvn_dirty_mapping_generation()) return mh_fb(3);
    if (!g_exact_pool || g_exact_pool != rp_pool_mirror_epoch(s->mem, s->size)) return mh_fb(4);
    if (s->ngw) g_mh_why[5]++;
    for (unsigned i = 0; i < x->n; i++) {
        const struct byte_range r = x->ranges[i];
        if (r.lo < hi && lo < r.hi) return RP_PERF_MIRROR_OVERLAP;
    }
    return RP_PERF_MIRROR_HOIST;
}

// 直写证明（开关 debug.s2a.nvk_mirror_direct_exact，缺省 1 开，=0 关）：镜像同步原本因「本提交已用过这几页」或「上一次用它的提交没做完」
//   录成 GPU 上的拷贝（每组前一道 ALL_COMMANDS 全屏障；12-10 MateBook 抓帧：56 次拷贝只搬 0.06 MB，却占 GPU 周期 22%）。
//   CPU 现在写镜像，只会被「还没做完的 GPU 活」看见；所以只要 [lo, hi) 与本提交、以及每一次还没做完的提交碰过的字节都不相交，
//   现在写与按序拷的结果逐字节相同。区间记不全（溢出 / 未知地址 / 没开记录的提交 / 历史挤出）就不成立，照旧录拷贝。
//   返回 0 成立；否则是 RP_PERF_BUF_DX_* 里的原因。g_bmu 下调用。
static int exact_set_hits(const struct byte_range *r, unsigned n, uint64_t lo, uint64_t hi) {
    if (n > EXACT_RANGES) return 1;
    for (unsigned i = 0; i < n; i++) if (r[i].lo < hi && lo < r[i].hi) return 1;
    return 0;
}
static int mirror_direct_ok(const struct mirror *m, uint64_t lo, uint64_t hi) {
    const struct mirror_exact *x = m->exact;
    if (!g_exact_on || g_exact_unknown || !rp_fence_done(g_exact_gap_fence)) return RP_PERF_BUF_DX_GAP;
    if (nvn_dirty_tracking_unreliable() || g_exact_mapping != nvn_dirty_mapping_generation() || !rp_pool_mirror_epoch || g_exact_pool != rp_pool_mirror_epoch(NULL, 0)) return RP_PERF_BUF_DX_GAP;
    if (!x) return 0;   // 开着记录以来没有任何提交碰过这份镜像
    if (!rp_fence_done(x->lost_fence)) return RP_PERF_BUF_DX_LOST;
    const uint64_t sub = rp_sub_serial();
    if (x->sub == sub ? exact_set_hits(x->ranges, x->n, lo, hi) : (!rp_fence_done(x->fence) && exact_set_hits(x->ranges, x->n, lo, hi)))
        return x->sub == sub ? RP_PERF_BUF_DX_CUR : RP_PERF_BUF_DX_FLIGHT;
    for (unsigned k = 0; k < EXACT_HIST; k++) {
        const struct exact_set *h = &x->hist[k];
        if (h->sub && !rp_fence_done(h->fence) && exact_set_hits(h->ranges, h->n, lo, hi)) return RP_PERF_BUF_DX_FLIGHT;
    }
    return 0;
}

// 锁内版：调用方已持有 g_bmu，mem/size 是调用方查好的池。一笔绘制常要解析 3~4 段（顶点流 + 存储缓冲），
// 逐段各抢一次全局锁时「找池取镜像」在重叠档读到 13.7–16.6 毫秒/帧（5627 次、每次约 2.4 微秒）——
// 大头是这把锁与完成线程（落地 GPU 写）互抢，所以另给批量入口，一笔绘制只抢一次。
// 把第 i..j 页（池内页号，含）这一串从游戏内存同步进镜像：先取代号、保护、再读；记下同步代号与所在提交（两条核对路共用）。
int rp_rec_want(void) __attribute__((weak));               // 逐帧记录（rp_draw.c）：本笔要不要逐页记同步判定；只编回放核一部分的单测不链它
void rp_rec_note(const char *line) __attribute__((weak));
static void rec_page(const char *what, const struct shadow *s, const struct mirror *m, uint64_t i, uint64_t j, int extra) {
    if (!rp_rec_want || !rp_rec_note || !rp_rec_want()) return;
    char b[200]; snprintf(b, sizeof b, "PAGE\t%s\t页 %llx..%llx\t镜像 %d\t附 %d", what, (unsigned long long)((s->page0 >> 12) + i * (nvn_dirty_page_size() >> 12)),
                          (unsigned long long)((s->page0 >> 12) + j * (nvn_dirty_page_size() >> 12)), (int)(m - s->m), extra);
    rp_rec_note(b);
}
// 拷贝前逐页证明 [i, j] 此刻只读（PG_PROT 且跟踪可靠）：之后的写必然缺页进日志 / 推代号。必须在读游戏内存之前调用。
//   已证的页当场处置（日志路清旧位、逐页路记同步代号 st），没证的页记 0、旧位留着，下次重传；返回是否全部已证。
//   逐页路（没开日志）没有记范围句柄：按 [a, b) 现取。
static int run_ro_mark(const struct shadow *s, struct mirror *m, uintptr_t a, uintptr_t b, uint64_t i, uint64_t j, uint64_t st) {
    const void *span = s->span ? s->span : nvn_dirty_span((const void *)a, b - a);
    int all = 1;
    for (uint64_t k = i; k <= j; k++) {
        const int ok = span && nvn_dirty_page_armed(span, (const void *)(s->page0 + ((uintptr_t)k << s->page_shift)));
        if (ok && m->path == MP_LOG) stale_clear(m, k);
        m->synced[k] = ok ? st : 0;
        all &= ok;
    }
    return all;
}
static inline void sync_cpu_run(struct shadow *s, struct mirror *m, const uint8_t *mem, uint64_t size, uint64_t i, uint64_t j) {
        const size_t ps = nvn_dirty_page_size();
        uintptr_t a = s->page0 + (uintptr_t)(i * ps), b = s->page0 + (uintptr_t)((j + 1) * ps);   // 这一串脏页，裁到池的范围
        if (a < (uintptr_t)mem) a = (uintptr_t)mem;
        if (b > (uintptr_t)mem + size) b = (uintptr_t)mem + size;
        // 保护期间已有页可能被写线程解保护并推进代号，实际存储晚于拷贝。同步代号不能包含这次写。
        uint64_t st = nvn_dirty_now(); if (!st) st = 1;
        int armed = 0;
        if (dirty_fast_clear_on() && nvn_dirty_protect_armed) {
            armed = nvn_dirty_protect_armed((const void *)a, b - a);
        } else {
            nvn_dirty_protect((const void *)a, b - a);
        }
        const int marked = !armed && !s->untracked;
        if (marked) armed = run_ro_mark(s, m, a, b, i, j, st);   // 读之前逐页确认已只读；事后才只读的页不算（另一线程 NONE→BUSY 未落 mprotect 时客体可无缺页写入）
        // 正在拷回的段数多于登记数（表满 16 段没记上）→ 说不清哪段在拷，按原口径整池退回录拷贝
        const uint64_t lo = a - (uintptr_t)mem, hi = b - (uintptr_t)mem;
        const int landing = landing_hit(s, lo, hi);   // 这一段里有没有正在锁外拷回的区间与 [a,b) 相交（表满说不清按有算）：有就只能退回录拷贝
        const int cleared = clear_xfer_buf(a, b - a);
        uint64_t last = 0;
        for (uint64_t k = i; k <= j; k++) if (m->sub[k] > last) last = m->sub[k];
        if (cleared || mirror_read_hit(m, i, j)) last = rp_sub_serial();   // 干净读取也属于本次提交，不得在 GPU 读之前直写镜像
        // 诊断开关 nvk_mirror_no_direct=1（缺省关）：不直写镜像，一律录成 GPU 上按序的拷贝——量「直写时 GPU 还在读这份镜像」类竞争
        static int no_direct = -1; if (no_direct < 0) no_direct = nvn_plat_flag("nvk_mirror_no_direct", 0) != 0;
        const int used_here = last == rp_sub_serial(), prev_done = rp_fence_done(m->prev_fence);
        uint8_t *d = !no_direct && !used_here && prev_done && !landing ? nvn_gpu_buf_cpu(m->buf) : NULL;
        if (!d && !no_direct && !landing && !cleared && g_exact_direct) {   // 直写证明（nvk_mirror_direct_exact）：碰到的字节都没有还在跑的 GPU 活在用
            const int why = mirror_direct_ok(m, lo, hi);
            rp_perf_add(why ? why : RP_PERF_BUF_DX_OK, 1);
            if (!why) d = nvn_gpu_buf_cpu(m->buf);   // 下面照直写走：写完记本提交用过这几页
        }
        if (!d && !no_direct) {   // 读数：没能直写的原因（12-10 抓帧：这些拷贝每组前一道全屏障，占 GPU 22%）
            rp_perf_add(landing ? RP_PERF_BUF_CP_LAND : cleared ? RP_PERF_BUF_CP_CLR : used_here && !prev_done ? RP_PERF_BUF_CP_BOTH
                        : used_here ? RP_PERF_BUF_CP_SUB : RP_PERF_BUF_CP_FENCE, 1);
            rp_perf_add(RP_PERF_BUF_CP_KB, (b - a) / 1024);
        }
        rec_page(d ? "直写" : "录拷贝", s, m, i, j, d ? 0 : (last == rp_sub_serial() ? 2 : 1));   // 录拷贝 附 2 = 主段（本次提交用过），1 = 前置段
        uint64_t host_bytes = 0;
        int uploaded;
        if (d) {
            uploaded = sync_write(NULL, d, s, m, lo, hi, &host_bytes);
            last = rp_sub_serial();
            rp_perf_add(RP_PERF_BUF_SYNC_DIRECT_KB, host_bytes / 1024);
        } else {
            // 证明针对实际写入的整组裁剪页，不能只看当前绑定请求的字节。
            const int classify = g_exact_on && g_exact_mode && last == rp_sub_serial() && rp_pass_is_open();   // 前移只归 nvk_mirror_disjoint；只开直写证明时不前移
            int result = classify ? mirror_sync_class(s, m, lo, hi) : RP_PERF_MIRROR_FALLBACK;
            if (result == RP_PERF_MIRROR_HOIST) last = 0;   // 仍走 GPU 传输，只移到前置段
            nvn_gpu_cmd xc = rp_xfer_cmd(&last);
            uploaded = xc && sync_write(xc, NULL, s, m, lo, hi, &host_bytes);
            if (classify) {
                if (result == RP_PERF_MIRROR_HOIST && !rp_pass_is_open()) {
                    rp_perf_add(RP_PERF_P_CUT_XFER, 1);   // 前置段分配失败，主段仍然收了通道
                    result = RP_PERF_MIRROR_FALLBACK;
                }
                rp_perf_add(result, 1);
            }
        }
        // GPU 写可把一个日志段切成多个 CPU 子段。各段按拷贝前的证明独立清位，传输未完成时留旧；
        // 写回窗口内已录拷贝不再整段置旧，避免窗口内每次解析重复同步（写回完成由撤登记作废另一份镜像）。
        if (m->path == MP_LOG) {
            if (!uploaded) stale_set(m, i, j);
            else if (armed && !marked) stale_clear_range(m, i, j);
        }
        if (!uploaded) armed = 0;
        for (uint64_t k = i; k <= j; k++) {
            if (!uploaded) m->synced[k] = 0;
            else if (!marked) m->synced[k] = st;
            m->sub[k] = last;
        }
        if (!armed && !s->untracked) ep_bump();   // 解析结果不给下一笔沿用（nvk_draw_same）
        if (!armed) cert_reject(m, i, RP_CERT_UNPROVEN);
        m->xs_ser++;
        __atomic_store_n(&g_sync_bytes, g_sync_bytes + (b - a), __ATOMIC_RELAXED); __atomic_store_n(&g_sync_runs, g_sync_runs + 1, __ATOMIC_RELAXED);
        __atomic_store_n(&g_sync_last_a, (uint64_t)a, __ATOMIC_RELAXED); __atomic_store_n(&g_sync_last_n, (uint64_t)(b - a), __ATOMIC_RELAXED);
        rp_perf_add(RP_PERF_BUF_SYNC_KB, (b - a) / 1024);
        g_tl_sync++; g_tl_sync_at = a; g_tl_sync_how = (m->path == MP_LOG ? 1 : 0) | (s->untracked ? 2 : 0);
}
static inline void sync_run(struct gw_cursor *cursor, struct shadow *s, struct mirror *m, const uint8_t *mem, uint64_t size, uint64_t i, uint64_t j) {
    if (!s->ngw || !land_noresync_on()) {
        sync_cpu_run(s, m, mem, size, i, j);
        return;
    }
    const size_t ps = nvn_dirty_page_size();
    const int mi = (int)(m - s->m);
    uint64_t skipped = 0;
    for (uint64_t k = i; k <= j;) {
        uint64_t bytes;
        if (gw_covers_page(cursor, s, mi, k, ps, &bytes)) {
            // 没有 CPU 字节要搬，避免布防、取传输段和切通道。撤登记后恢复同步。
            if (m->path == MP_LOG) stale_clear(m, k);
            else m->synced[k] = 0;   // 逐页快路不能把此页当成已同步
            skipped += bytes;
            k++;
            continue;
        }
        const uint64_t first = k++;
        while (k <= j && !gw_covers_page(cursor, s, mi, k, ps, &bytes)) k++;
        sync_cpu_run(s, m, mem, size, first, k - 1);
    }
    if (skipped) rp_perf_add(RP_PERF_BUF_SYNC_GW_KB, skipped / 1024);
}
// 收日志事件和重建只在序号缓存未命中时发生；回放的旧页位图独立于日志游标。
static _Atomic uint64_t g_lser_env_moved;   // rp_lser_env_moved（rp_res.h）的缓冲镜像计数
static __attribute__((noinline)) int log_read_events(struct shadow *s, struct mirror *m, uint64_t prev_ser, uint64_t prev_k) {
    int settled = 0;
    const uint64_t rser = nvn_dirty_log_serial ? nvn_dirty_log_serial(&settled) : 0, rmap = nvn_dirty_mapping_generation();
    struct log_fill f = {s, m, 0};
    const uint64_t cur0 = m->log_cur;
    const int read = nvn_dirty_log_read(s->span, m->log_id, &m->log_cur, log_event, &f);
    rp_perf_add(RP_PERF_BUF_LOG_EV, f.n); g_tl_logev += f.n;
    if (!read) {
        g_tl_rebuild++;
        return log_rebuild(s, m);
    }
    m->rd_clean_ok = (uint8_t)(settled != 0);
    m->rd_clean_ser = rser; m->rd_clean_map = rmap;
    if (f.n) {
        g_tl_cur0 = cur0; g_tl_cur1 = m->log_cur; g_tl_prev_ser = prev_ser;
        g_tl_prev_gap = m->rd_k - prev_k;
        if (m->rd_ser > g_tl_ev_ser) g_tl_ev_ser = m->rd_ser;
    }
    return 1;
}
enum { RP_BUF_LOG_RUN_MAX_PAGES = 4096u };   // 单次跨字合并上限（4 KiB 页 = 16 MiB，16 KiB 页 = 64 MiB）：把大池首次/整段同步从 ~1000 次独立 mprotect + g_submit_mu 压成少量整段，同时防单段过大或算术溢出
static void resolve_log_flush_run(struct gw_cursor *cursor, struct shadow *s, struct mirror *m,
                                  const uint8_t *mem, uint64_t size,
                                  uint64_t run_lo, uint64_t run_hi, uint64_t *pages) {
    sync_run(cursor, s, m, mem, size, run_lo, run_hi);
    *pages += run_hi - run_lo + 1;
}
// 脏页追加日志这条路的解析（见 log_arm 一节）：不逐页比代号，只灌新事件、在旧页位图里求交。
// 返回 0 时日志已失效，调用方用同一份镜像、同一个页范围逐页复核。
static int resolve_log(struct shadow *s, struct mirror *m, const uint8_t *mem, uint64_t size,
                       uint64_t p, uint64_t q) {
    const uint64_t rser = nvn_dirty_log_serial ? nvn_dirty_log_serial(NULL) : 0;
    const uint64_t prev_ser = m->rd_ser, prev_k = m->rd_k;
    m->rd_ser = rser; m->rd_k = ++g_rdk;
    // 缓存的号已发布，之后若有未发布的写者，也会先推进 ser。
    if (!(m->rd_clean_ok && rser == m->rd_clean_ser && !rp_lser_env_moved(m->rd_clean_map, &g_lser_env_moved, "缓冲镜像")) && !log_read_events(s, m, prev_ser, prev_k)) {
        log_drop(m);
        return 0;
    }
    // 此次范围外的旧位仍然有效，即使日志的游标已经赶上。
    const uint64_t w_lo = p >> 6, w_hi = q >> 6;
    struct gw_cursor cursor = {0};
    uint64_t words = 0, pages = 0;
    int has_run = 0;
    uint64_t run_lo = 0, run_hi = 0;
    for (uint64_t w = w_lo; w <= w_hi;) {   // 每次跳到下一个非零字：汇总字为 0 的整 4096 页一步跨过
        const uint64_t sw = w >> 6, sbits = m->stale_sum[sw] >> (w & 63);
        words++;
        if (!sbits) {
            if (has_run) { resolve_log_flush_run(&cursor, s, m, mem, size, run_lo, run_hi, &pages); has_run = 0; }
            w = (sw + 1) << 6;
            continue;
        }
        const uint64_t skip = (uint64_t)__builtin_ctzll(sbits);
        if (skip) {
            if (has_run) { resolve_log_flush_run(&cursor, s, m, mem, size, run_lo, run_hi, &pages); has_run = 0; }
            w += skip;
            if (w > w_hi) break;
        }
        uint64_t bits = m->stale[w];
        if (w == w_lo) bits &= ~0ull << (p & 63);
        if (w == w_hi && (q & 63) != 63) bits &= (1ull << ((q & 63) + 1)) - 1;
        if (!bits) {
            if (has_run) { resolve_log_flush_run(&cursor, s, m, mem, size, run_lo, run_hi, &pages); has_run = 0; }
            w++;
            continue;
        }
        while (bits) {   // 跨 64 页字合并连续脏区间，把逐字拆碎的 mprotect / 镜像同步并成整段
            const unsigned lo_bit = (unsigned)__builtin_ctzll(bits);
            const uint64_t shifted = bits >> lo_bit;
            const unsigned run_len = shifted == ~0ull ? 64u : (unsigned)__builtin_ctzll(~shifted);
            const uint64_t i = (w << 6) + lo_bit, j = i + run_len - 1;
            bits &= run_len == 64u ? 0ull : ~(((1ull << run_len) - 1) << lo_bit);
            if (has_run && i == run_hi + 1) {
                const uint64_t cap_hi = run_lo + RP_BUF_LOG_RUN_MAX_PAGES - 1;
                if (j <= cap_hi) {
                    run_hi = j;
                } else {
                    resolve_log_flush_run(&cursor, s, m, mem, size, run_lo, cap_hi, &pages);
                    run_lo = cap_hi + 1;
                    run_hi = j;
                }
            } else {
                if (has_run) resolve_log_flush_run(&cursor, s, m, mem, size, run_lo, run_hi, &pages);
                run_lo = i; run_hi = j; has_run = 1;
            }
            if (run_hi - run_lo + 1 >= RP_BUF_LOG_RUN_MAX_PAGES) {
                resolve_log_flush_run(&cursor, s, m, mem, size, run_lo, run_hi, &pages);
                has_run = 0;
            }
        }
        w++;
    }
    if (has_run) resolve_log_flush_run(&cursor, s, m, mem, size, run_lo, run_hi, &pages);
    rp_perf_add(RP_PERF_BUF_LOG_WORDS, words);
    if (pages) { rp_perf_add(RP_PERF_BUF_SLOW_N, 1); rp_perf_add(RP_PERF_BUF_PAGES_N, pages); } else rp_perf_add(RP_PERF_BUF_FAST_N, 1);
    return 1;
}
static _Atomic int g_res_tm = -1;
static _Atomic unsigned g_res_tmk;
static int res_tm_on(void) {
    // 两条解析路径共用进程级缓存，批量路径在拿 g_bmu 之前也要读。
    int enabled = atomic_load_explicit(&g_res_tm, memory_order_relaxed);
    if (enabled >= 0) {
        // 仅用于抽样重读，允许并发重叠，无需原子加。
        const unsigned k = atomic_load_explicit(&g_res_tmk, memory_order_relaxed) + 1;
        atomic_store_explicit(&g_res_tmk, k, memory_order_relaxed);
        if (k & 255) return enabled;
    }
    enabled = nvn_plat_flag("nvk_res_tm", 0) != 0;
    atomic_store_explicit(&g_res_tm, enabled, memory_order_relaxed);
    return enabled;
}
static uint64_t res_now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec; }
static int mirror_has_alias(const struct shadow *s) {
    for (size_t i = 0; i < alias_count; i++)
        if (aliases[i].pool == (uintptr_t)s->mem) return 1;
    return 0;
}

static void resolve_part_locked(uint64_t addr, uint64_t len, const uint8_t *mem, uint64_t size,
                                struct shadow *s, struct mirror *m, uint64_t p, uint64_t q) {
    const uint64_t q0 = res_tm_on() ? res_now() : 0;
    const uint64_t n = q - p + 1;
    uint64_t now0 = nvn_dirty_now();
    uint64_t map0 = nvn_dirty_mapping_generation();   // 跟踪的区间有增减 / 换底：代际变，快路径作废
    if (m->seen_ok && m->seen_map == map0 && !nvn_dirty_tracking_unreliable()) {
        // 快路径：要用的每一页都在「全局写代号 = 现在这个值」时核对过（核对过 = 当时是干净的或当场同步了），之后没有任何写。
        // 必须按页记：只记「镜像上次核对时的代号」不够——上次核对的是别的页，这几页可能在那之前就脏了（11-11 真机：镜头一动几何全碎）
        int all = 1; for (uint64_t i = p; i <= q; i++) if (!m->synced[i] || m->checked[i] != now0) { all = 0; break; }
        if (all) { rp_perf_add(RP_PERF_BUF_FAST_N, 1); if (q0) rp_perf_add(RP_PERF_RES_FIND_NS, res_now() - q0); return; }
    }
    uint64_t stack[256], *gens = n <= 256 ? stack : malloc((size_t)n * sizeof *gens);
    long got = gens ? nvn_dirty_page_gens(nvn_dirty_span((const void *)(uintptr_t)addr, (size_t)len), (const void *)(uintptr_t)addr, (size_t)len, gens, (size_t)n) : -1;
    int tracked = got == (long)n;   // 没被写跟踪的池：见 page_fresh
    if (tracked) { rp_perf_add(RP_PERF_BUF_SLOW_N, 1); rp_perf_add(RP_PERF_BUF_PAGES_N, n); } else rp_perf_add(RP_PERF_BUF_NOSPAN_N, 1);
    struct gw_cursor cursor = {0};
    const uint64_t sub0 = rp_sub_serial(); uint64_t synced_pages = 0;
    for (uint64_t i = p; i <= q;) {
        if (page_fresh(s, m, i, tracked, gens, p, sub0)) { rec_page("新的免传", s, m, i, i, tracked); i++; continue; }
        uint64_t j = i; while (j + 1 <= q && !page_fresh(s, m, j + 1, tracked, gens, p, sub0)) j++;
        sync_run(&cursor, s, m, mem, size, i, j);
        synced_pages += j - i + 1;
        i = j + 1;
    }
    if (!tracked && s->untracked && !synced_pages) rp_perf_add(RP_PERF_BUF_NOSPAN_FRESH_N, 1);   // 不受写跟踪、这一段本次提交里都同步过：免传
    if (gens != stack) free(gens);
    m->seen_ok = (uint8_t)tracked; m->seen_map = map0;
    for (uint64_t i = p; i <= q; i++) m->checked[i] = now0;   // now0 取在读各页代号之前：这之后才写的页，代号已经不等于 now0
    if (q0) rp_perf_add(RP_PERF_RES_LA_NS, res_now() - q0);
}
// 返回这一段用的镜像（就是刚同步过的那一份），解析不出来返回 NULL。调用方直接用它，不再各查一次池镜像表、各挑一次镜像。
static struct mirror *resolve_shadow_locked(uint64_t addr, uint64_t len, const uint8_t *mem, uint64_t size,
                                            struct shadow *s) {
    if (!s || s->failed) {
        if (s) nvn_unimpl("gpu", "buf_create_pool_mirror", mem);
        g_exact_unknown = 1;
        cert_reject(NULL, 0, RP_CERT_FAIL);
        return NULL;
    }
    // 整段先选一次镜像：未落地的 GPU 写可能只覆盖其中一个摘要块。
    struct mirror *m = mirror_pick(s, addr - (uint64_t)(uintptr_t)mem, len, 1, NULL);
    // 虚拟地址上的 CPU 写不经过物理地址的页保护。提交内首次访问这份镜像时
    // 将对应物理页置旧，按实际绑定范围按需同步，其余页沿用物理池的脏页日志。
    if (alias_count && m->alias_sub != rp_sub_serial()) {
        for (size_t i = 0; i < alias_count; i++) {
            const struct buf_alias *a = &aliases[i];
            if (a->pool == (uintptr_t)mem) alias_stale(s, m, a->phys, a->hi - a->lo);
        }
        m->alias_sub = rp_sub_serial();
    }
    // 同一笔解析里的页界只由宿主页大小和镜像基址决定；写代号、映射和日志仍逐笔复核。
    const uint64_t lo = ((uintptr_t)addr - s->page0) >> s->page_shift;
    const uint64_t hi = ((uintptr_t)addr + len - 1 - s->page0) >> s->page_shift;
    rec_page(m->path == MP_LOG ? "解析·日志路" : "解析·逐页路", s, m, lo, hi, (int)(len > 0xffffff ? 0xffffff : len));
    rp_perf_add(RP_PERF_RES_N, 1);
    if (m->path != MP_LOG || !resolve_log(s, m, mem, size, lo, hi))
        resolve_part_locked(addr, len, mem, size, s, m, lo, hi);
    mirror_note_read(m, lo, hi);
    // 按整个绑定范围记读，着色器实际用了其中哪些字节不用猜。
    const uint64_t off = addr - (uintptr_t)mem;
    mirror_touch(m, off, off + len);
    xo_resolve(s, m, addr, len);   // 同一批字节在别的对象上有没落地的写：按 GPU 顺序拷进这份
    // 别名只拒「本段在虚拟包络里」或「本池是某段别名的物理后备」：两者都不成立时，别的池上的在途 GPU 写落不到这批字节
    //   （xo_scan 按物理字节也找不到它）；之后新登记推 ep、别名表变推 alias_seq，都在开 / 合 / 命中的双读里。
    if (g_tl_cert.on) {
        const int why = m->path != MP_LOG ? RP_CERT_PLAIN : s->ngw || s->landing ? RP_CERT_GW
                      : alias_count && (!alias_outside(addr, len) || mirror_has_alias(s)) ? RP_CERT_ALIAS
                      : m->reads.all ? RP_CERT_READS : 0;
        if (why) cert_reject(m, lo, why);
    }
    return m;
}
// 池第一次被解析（没有镜像）：建首份镜像，建成且这一段用的就是它时把预分配票号报回去，作跨局清单的证据（nvn_vk_buf_pre_used）
static __attribute__((noinline)) struct mirror *resolve_cold_locked(uint64_t addr, uint64_t len,
        const uint8_t *mem, uint64_t size) {
    uint64_t proof = 0;
    struct shadow *s = shadow_make(mem, size, &proof);
    struct mirror *m = resolve_shadow_locked(addr, len, mem, size, s);
#if defined(__ANDROID__) || defined(S2A_ANDROID_VK_BACKEND_NVN_VK)
    if (s && m == &s->m[0] && proof && nvn_vk_buf_pre_used) nvn_vk_buf_pre_used(mem, proof);
#endif
    return m;
}
static struct mirror *resolve_locked(uint64_t addr, uint64_t len, const uint8_t *mem, uint64_t size) {
    const struct shadow_ic_entry *e = shadow_ic_slot(mem);
    if (e->mem == mem) return resolve_shadow_locked(addr, len, mem, size, e->s);
    uint64_t k = (uint64_t)(uintptr_t)mem;
    struct shadow *s = nvn_hm_get(&g_shadow, &k);
    if (!s) return resolve_cold_locked(addr, len, mem, size);
    if (!s->failed) *shadow_ic_slot(mem) = (struct shadow_ic_entry){mem, s};
    return resolve_shadow_locked(addr, len, mem, size, s);
}
// 宿主用例的替身钩子（弱符号，生产里没有实现）：返回非 0 时解析一律失败，
// 用来构造「准备阶段给不出镜像」这条只能靠故障注入覆盖的路径。
int rp_test_buf_resolve_block(void) __attribute__((weak));

int rp_buf_resolve(nvn_gpu_cmd c, uint64_t addr, uint64_t len, nvn_gpu_buf *buf, uint64_t *off) {
    if (rp_test_buf_resolve_block && rp_test_buf_resolve_block()) { mirror_unknown_address(); cert_reject(NULL, 0, RP_CERT_FAIL); return 0; }
    addr = buf_address(addr, len);
    if (&rp_tex_clear_active && rp_tex_clear_active && rp_pass_tex_clear_before_buf)
        rp_pass_tex_clear_before_buf(c, addr, len);
    const uint8_t *mem; uint64_t size;
    if (!len || !rp_pool_find(addr, len, &mem, &size)) {
        static unsigned said;   // 前 6 次带细节：起点在不在池里、池还剩多少（判是「整段不在池」还是「长度伸出池尾」）
        if (said < 6) { said++; const uint8_t *m1 = NULL; uint64_t s1 = 0; int in = len && rp_pool_find(addr, 1, &m1, &s1); char d[200];
            snprintf(d, sizeof d, "地址不在池里：addr=%#llx len=%llu；起点%s池里%s", (unsigned long long)addr, (unsigned long long)len, in ? "在" : "不在", in ? "" : "（整段不在）");
            if (in) { size_t o = strlen(d); snprintf(d + o, sizeof d - o, "，池 %#llx+%llu，起点到池尾还剩 %llu", (unsigned long long)(uintptr_t)m1, (unsigned long long)s1, (unsigned long long)(s1 - (addr - (uint64_t)(uintptr_t)m1))); }
            nvn_plat_log(NVN_PLAT_LOG_INFO, "buf", d); }
        if (len) mirror_unknown_address();
        cert_reject(NULL, 0, RP_CERT_FAIL);
        nvn_unimpl("buf", "address_outside_pools", (const void *)(uintptr_t)addr); return 0; }
    buf_lock();
    const struct mirror *m = resolve_locked(addr, len, mem, size);
    if (m) {
        if (buf) *buf = m->buf;
        if (off) *off = addr - (uint64_t)(uintptr_t)mem;
    }
    buf_unlock();
    return m != NULL;
}
// 批量：一次抢锁解析多段（顶点流 / 存储缓冲），成功写 1、失败写 0。
static void resolve_multi_chunk(int n, const uint64_t *guest, const uint64_t *len, nvn_gpu_buf *buf, uint64_t *off, unsigned char *ok) {
    uint64_t addr[16];
    for (int i = 0; i < n; i++) addr[i] = buf_address(guest[i], len[i]);
    const uint8_t *mem[16]; uint64_t size[16];
    for (int i = 0; i < n; i++) { mem[i] = NULL; size[i] = 0; ok[i] = 0; if (len[i]) rp_pool_find(addr[i], len[i], &mem[i], &size[i]); }
    if (&rp_tex_clear_active && rp_tex_clear_active && rp_pass_tex_clear_before_buf)
        for (int i = 0; i < n; i++)
            if (mem[i]) rp_pass_tex_clear_before_buf(NULL, addr[i], len[i]);
    const uint64_t w0 = res_tm_on() ? res_now() : 0;
    buf_lock();
    if (w0) rp_perf_add(RP_PERF_RES_LW_NS, res_now() - w0);
    for (int i = 0; i < n; i++) {
        if (!mem[i]) { if (len[i]) { g_exact_unknown = 1; cert_reject(NULL, 0, RP_CERT_FAIL); } continue; }
        const struct mirror *m = resolve_locked(addr[i], len[i], mem[i], size[i]);
        if (!m) continue;
        buf[i] = m->buf; off[i] = addr[i] - (uint64_t)(uintptr_t)mem[i]; ok[i] = 1;
    }
    buf_unlock();
}
int rp_buf_resolve_multi(int n, const uint64_t *addr, const uint64_t *len, nvn_gpu_buf *buf, uint64_t *off, unsigned char *ok) {
    // Storage bindings can exceed the 16 vertex streams. Resolve every item;
    // the fixed scratch arrays bound each lock acquisition, not the request.
    while (n > 0) {
        int count = n < 16 ? n : 16;
        resolve_multi_chunk(count, addr, len, buf, off, ok);
        n -= count; addr += count; len += count; buf += count; off += count; ok += count;
    }
    return 1;
}

void rp_buf_pool_gone(const void *mem) {
    uint64_t k = (uint64_t)(uintptr_t)mem;
    char said[192]; said[0] = 0;
    buf_lock();
    size_t kept = 0;
    for (size_t i = 0; i < alias_count; i++)
        if (aliases[i].pool != k) aliases[kept++] = aliases[i];
    if (kept != alias_count) {
        alias_count = kept;
        alias_seq_step();
        alias_pub();
        alias_seq_step();
    }
    struct shadow *s = nvn_hm_del(&g_shadow, &k);
    struct shadow_ic_entry *e = shadow_ic_slot(mem);
    if (e->mem == mem) *e = (struct shadow_ic_entry){0};
#ifdef S2A_GPU_LAND_TEST
    extern void rp_test_pool_gone(void);
    rp_test_pool_gone();
#endif
    if (s) {
        while (s->landing) pthread_cond_wait(&g_land_cv, &g_bmu);   // 等待不持锁，允许落地完成；返回后调用方才可解除映射
        // 等待之后再判窗口：等的时候窗口可能已经收了。镜像缓冲是后端自己的存储（不是游戏内存的别名），晚放不碍调用方解除映射
        const int defer = g_hold && !pthread_equal(g_hold_tid, pthread_self());
        const int nb = (s->m[0].buf != NULL) + (s->m[1].buf != NULL);
        shadow_free(s, defer);
        if (defer && nb) {   // 只记前几次和 2 的幂次的累计数：真机上这条每次都意味着一次本来会撞契约违规的销毁
            const uint64_t n = (g_limbo_total += (uint64_t)nb);
            if (n <= 8 || !(n & (n - 1))) snprintf(said, sizeof said, "池销毁撞上回放窗口：池 %p 的 %d 份镜像缓冲延到提交收尾再放（累计 %llu 份）", mem, nb, (unsigned long long)n);
        }
    }
    buf_unlock();
    if (said[0]) nvn_plat_log(NVN_PLAT_LOG_INFO, "buf", said);
}
void rp_buf_hold_begin(void) {
    const int mode = (int)nvn_plat_flag("nvk_mirror_disjoint", 0);
    const int direct = nvn_plat_flag("nvk_mirror_direct_exact", 1) != 0;   // 缺省开（12-10：lavapipe 同步校验 + 负对照 + MateBook 同位截图）
    const int exact = rp_pass_is_open && rp_pool_mirror_epoch && (mode != 0 || direct);
    buf_lock();
    alias_reap();
    g_hold = 1; g_hold_tid = pthread_self();
    g_exact_on = exact; g_exact_mode = mode; g_exact_unknown = 0; g_exact_direct = exact && direct;
    if (exact) {
        g_exact_pool = rp_pool_mirror_epoch(NULL, 0);
        g_exact_mapping = nvn_dirty_mapping_generation();
        // 池代号 / 映射代号自上次提交以来变了：之前各次提交记的区间是旧映射下的，还在跑的那些一律当记不全
        if ((g_exact_last_pool && g_exact_last_pool != g_exact_pool) || (g_exact_last_mapping && g_exact_last_mapping != g_exact_mapping))
            if (g_exact_last_fence > g_exact_gap_fence) g_exact_gap_fence = g_exact_last_fence;
    }
    buf_unlock();
}
void rp_buf_hold_end(void) {
    buf_lock();
    { const uint64_t f = rp_sub_fence();   // 本次提交的栅栏值上界（已交时 g_fence 已推进，取值偏大只会让证明多等，不会错）
      if ((!g_exact_on || g_exact_unknown) && f > g_exact_gap_fence) g_exact_gap_fence = f;   // 这次提交区间记不全
      if (g_exact_on) { g_exact_last_pool = g_exact_pool; g_exact_last_mapping = g_exact_mapping; }
      g_exact_last_fence = f; }
    g_hold = 0; g_exact_on = 0;
    struct buf_limbo *take = g_limbo; g_limbo = NULL;
    buf_unlock();
    limbo_drain(take);   // 后端按引用计数退役：已被命令登记的缓冲留到段完成
}
nvn_gpu_buf rp_buf_for_null_storage(void) {
    buf_lock();
    if (!g_null_storage) {
        // 对齐 Ryujinx DescriptorSetUpdater：不支持 nullDescriptor 时，未使用的缓冲绑定用 64 KiB 物理对象。
        // 只初始化一次；着色器写入后不承诺内容仍为零，也不把写入落到任何 guest 地址。
        void *zero = calloc(1, 0x10000);
        nvn_gpu_err err = {0};
        if (!zero || !nvn_gpu_ok(nvn_gpu_buf_create(0x10000, NVN_GPU_MEM_SHARED, zero, &g_null_storage, &err))) {
            g_null_storage = NULL;
            if (nvn_unimpl("gpu", "null_storage_create", NULL) == 1 && err.why[0]) nvn_plat_log(NVN_PLAT_LOG_RED, "gpu", err.why);
        }
        free(zero);
    }
    nvn_gpu_buf result = g_null_storage;
    buf_unlock(); return result;
}

void rp_buf_reset(void) {
    __atomic_add_fetch(&g_buf_ep, 1, __ATOMIC_RELEASE);
    buf_lock();
    // 收尾也不能释放正在被锁外拷贝引用的镜像；等待期间表可能变化，醒来重新扫描。
    for (;;) {
        int landing = 0;
        for (uint32_t i = 0; i < g_shadow.cap; i++) { struct shadow *s = nvn_hm_val_at(&g_shadow, i); if (s && s->landing) { landing = 1; break; } }
        if (!landing) break;
        pthread_cond_wait(&g_land_cv, &g_bmu);
    }
    memset(g_shadow_ic, 0, sizeof g_shadow_ic);
    for (uint32_t i = 0; i < g_shadow.cap; i++) { struct shadow *s = nvn_hm_val_at(&g_shadow, i); if (s) shadow_free(s, 0); }
    limbo_drain(g_limbo); g_limbo = NULL; g_hold = 0; g_exact_on = 0;   // 收尾：没配上 end 的窗口里延后的缓冲也放掉
    if (g_null_storage) nvn_gpu_buf_release(g_null_storage, NULL, NULL);
    g_null_storage = NULL;
    free(aliases); aliases = NULL; alias_count = alias_cap = 0;
    free(g_act); g_act = NULL; g_nact = g_cact = g_act_all = 0;
    alias_seq_step();
    alias_pub_reset();
    alias_seq_step();
    free(g_shadow.slots); nvn_hm_init(&g_shadow, 8); g_mirror_cur = 0;
    g_land_noresync = -1;
    g_mirror2_cap = -1;
    buf_unlock();
}
void rp_buf_stats(uint64_t *bytes, uint64_t *runs) { buf_lock(); if (bytes) *bytes = g_sync_bytes; if (runs) *runs = g_sync_runs; buf_unlock(); }
// 不取锁的同步进度（累计字节 / 段数 / 最近一段的游戏地址与长度）：给「回放一次提交好几秒不出来」时的读数用，隔一会儿读两次看涨没涨。
//   四个数各自原子读，彼此之间不保证是同一刻的（读数够用：要的是「在不在涨、涨多快、是不是老在同一段」）。
void rp_buf_progress(uint64_t *bytes, uint64_t *runs, uint64_t *last_addr, uint64_t *last_len) {
    if (bytes) *bytes = __atomic_load_n(&g_sync_bytes, __ATOMIC_RELAXED);
    if (runs) *runs = __atomic_load_n(&g_sync_runs, __ATOMIC_RELAXED);
    if (last_addr) *last_addr = __atomic_load_n(&g_sync_last_a, __ATOMIC_RELAXED);
    if (last_len) *last_len = __atomic_load_n(&g_sync_last_n, __ATOMIC_RELAXED);
}
int rp_buf_mirrors(void) { buf_lock(); int n = (int)g_shadow.n; buf_unlock(); return n; }

// ---------- 缓冲类命令：只改游戏内存（见文件头）----------
static int in_pool(uint64_t a, uint64_t n) { return n && rp_pool_find(a, n, NULL, NULL); }
// 回放时在 CPU 上改游戏缓冲内容的三个命令：改一次代号加一（rp_draw 的段内常量缓冲切片按它失效）
uint64_t rp_cpu_write_gen;
// 写入区间日志（开关 nvk_slc_gen 用）：只记这三个命令改写过的 [a, b)，给「暂存片还能不能用」逐区间判定。
// 用全局写代号判会让所有区间一起作废；按区间判的话，每帧固定的那几块常量缓冲（内容没变）就能一直用同一片暂存。
enum { WL_N = 128 };
static struct wl_ent { uint64_t seq, a, b; } g_wl[WL_N];
static uint64_t g_wl_seq, g_wl_put;
uint64_t rp_write_mark(void) { return g_wl_seq; }
void rp_write_note(uint64_t a, uint64_t n) {
    a = buf_address(a, n);
    g_wl[g_wl_put].seq = ++g_wl_seq; g_wl[g_wl_put].a = a; g_wl[g_wl_put].b = a + n; g_wl_put = (g_wl_put + 1) % WL_N;
    buf_invalidate_written(a, n);   // 不受写跟踪的池靠这条知道「回放自己改了哪几页」（受跟踪的池由写跟踪看到）
}
// mark 之后有没有人写过和 [a, a+n) 重叠的区间。只顺着记号扫「mark 之后的那几条」——
// 一帧要问 8000 次左右，扫满 128 条就是一百万次比较（实测这样做的缓存反而更慢）。
// 日志绕一圈（mark 太旧、记录已被覆盖）时保守当作写过。
int rp_write_touched(uint64_t mark, uint64_t a, uint64_t n) {
    const uint64_t seq = __atomic_load_n(&g_wl_seq, __ATOMIC_RELAXED);
    if (mark == seq) return 0;
    if (seq - mark > WL_N) return 1;
    a = buf_address(a, n);
    const uint64_t b = a + n;
    for (uint64_t s = mark + 1; s <= seq; s++) {   // 第 s 次写入放在下标 (s-1)%WL_N（rp_write_note 的写法）
        const struct wl_ent *w = &g_wl[(s - 1) % WL_N];
        if (w->seq == s && w->a < b && a < w->b) return 1;
    }
    return 0;
}
// [addr, addr+len) 与还没落地的 GPU 写相交吗（登记着的、正在锁外拷回的；表满说不清的按相交算）。线程：[提交]
// 帧录诊断：所有池里还没落地的 GPU 写登记数（这些缓冲内容此刻只在 GPU 上）
int rp_buf_gpu_unlanded(void) { buf_lock(); const int n = g_gw_live; buf_unlock(); return n; }
#if defined(__ANDROID__)
#define NVK_GWP_SEQ_DEFAULT 1
#else
#define NVK_GWP_SEQ_DEFAULT 0
#endif
enum { GWP_SEQ = 1, GWP_ALIAS_FAST = 2, GWP_ALIAS_LOG = 4 };
static _Atomic int g_gwp_seq = -1;
_Alignas(64) static unsigned g_gwp_k;   // 每 4096 次重读开关，频繁写的计数与快照分开
_Alignas(64) uint64_t rp_gwp_seq_hits;   // 无锁快照答出的次数（单测用）
void rp_gwp_seq_test_reset(void) { atomic_store_explicit(&g_gwp_seq, -1, memory_order_relaxed); }
static int gwp_options(void) {
    const unsigned k = __atomic_load_n(&g_gwp_k, __ATOMIC_RELAXED); __atomic_store_n(&g_gwp_k, k + 1, __ATOMIC_RELAXED);   // 只作抽样重读，丢几次计数无妨，不用原子加
    int enabled = atomic_load_explicit(&g_gwp_seq, memory_order_relaxed);
    if (enabled < 0 || !(k & 4095)) {
        enabled = nvn_plat_flag("nvk_gwp_seq", NVK_GWP_SEQ_DEFAULT) ? GWP_SEQ : 0;
        if (nvn_plat_flag("nvk_buf_alias_fast", 1)) enabled |= GWP_ALIAS_FAST;
        if (nvn_plat_flag("nvk_buf_alias_fast_log", 0)) enabled |= GWP_ALIAS_LOG;
        atomic_store_explicit(&g_gwp_seq, enabled, memory_order_relaxed);
    }
    return enabled;
}
// 只计旧路径要查池的请求。高位为总数，低位为拒绝数，满一窗一起清零，避免并发采样串窗。
static void alias_fast_count(int reject) {
    static _Atomic uint64_t counts;
    const uint64_t step = (UINT64_C(1) << 32) + (unsigned)reject;
    uint64_t old = atomic_load_explicit(&counts, memory_order_relaxed), next;
    do {
        next = old + step;
    } while (!atomic_compare_exchange_weak_explicit(&counts, &old, next >> 32 == 65536 ? 0 : next,
                                                   memory_order_relaxed, memory_order_relaxed));
    if (next >> 32 == 65536) {
        const unsigned hit = (unsigned)next;
        char line[128];
        snprintf(line, sizeof line, "nvk_buf_alias_fast hit=%u fallback=%u total=65536", hit, 65536 - hit);
        nvn_plat_log(NVN_PLAT_LOG_INFO, "buf", line);
    }
}
// 1 可能相交（包含表满），0 无相交，-1 由调用方按原路径持锁初筛。
// alias_clear 仅在同一偶数快照中确认读区间与各池都不相交时才可用。
static int actr_any(uint64_t addr, uint64_t len, int enabled, int *alias_clear) {
    if (!enabled) return -1;
    const unsigned q = __atomic_load_n(&g_actr.seq, __ATOMIC_ACQUIRE);
    if (q & 1) return -1;
    const int n = __atomic_load_n(&g_actr.n, __ATOMIC_RELAXED);
    int any = n < 0;
    if (n > 0) {
        const uint64_t min_lo = __atomic_load_n(&g_actr.min_lo, __ATOMIC_RELAXED);
        const uint64_t max_last = __atomic_load_n(&g_actr.max_last, __ATOMIC_RELAXED);
        if (addr <= max_last && (addr >= min_lo || min_lo - addr < len)) {
            for (int i = 0; i < n; i++) {
#ifdef S2A_TEST_ACTR_SCAN
                void rp_test_actr_visit(void);
                rp_test_actr_visit();
#endif
                const struct actr_range r = actr_load(&g_actr.ranges[i]);
                if (addr < r.lo) { any = r.lo - addr < len; break; }   // 后续池起点只会更大
                if (addr - r.lo < r.sz) { any = 1; break; }
            }
        }
    }
    // 调用方在整个读区间外再验 alias_seq，包络和写侧摘要都在本次栅栏之前读。
    const int clear = !any && !__atomic_load_n(&g_actr.writer_alias, __ATOMIC_RELAXED) &&
        len <= UINT64_MAX - addr && !alias_intersects(addr, len, __atomic_load_n(&g_alias_min, __ATOMIC_RELAXED),
                                                    __atomic_load_n(&g_alias_max, __ATOMIC_RELAXED));
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (__atomic_load_n(&g_actr.seq, __ATOMIC_RELAXED) != q) return -1;
    *alias_clear = clear;
    __atomic_store_n(&rp_gwp_seq_hits, __atomic_load_n(&rp_gwp_seq_hits, __ATOMIC_RELAXED) + 1, __ATOMIC_RELAXED);   // 单测读数，不用原子加
    return any;
}
int rp_buf_gpu_pending(uint64_t addr, uint64_t len) {
    if (!len || !__atomic_load_n(&g_gw_live, __ATOMIC_ACQUIRE)) return 0;
    const int opt = gwp_options();
    const uint64_t guest = addr, before = rp_buf_alias_seq();
    addr = buf_address(addr, len);
#ifdef S2A_TEST_ACTR_SCAN
    void rp_test_normalized(void);
    rp_test_normalized();
#endif
    const int live = __atomic_load_n(&aliases_live, __ATOMIC_ACQUIRE);
    int alias_clear = 0;
    int any = actr_any(addr, len, opt & GWP_SEQ, &alias_clear);
    if (any < 0) {
        buf_lock();
        any = g_act_all;
        for (int i = 0; i < g_nact && !any; i++) {
            const uint64_t lo = (uint64_t)(uintptr_t)g_act[i]->mem;
            any = addr >= lo ? addr - lo < g_act[i]->size : lo - addr < len;
        }
        buf_unlock();
    }
    // xo_scan 的双侧排除：虚拟跨段读、虚拟跨段写都可能与另一池的物理地址重叠。
    // actr_any 的 acquire 栅栏覆盖此前的归一化。别名发布包住包络和 actr_pub；
    // 若在读期间换表，旧物理地址连精确查池也不能用。
    int reject = 0;
    if ((before & 1) || before != rp_buf_alias_seq()) {
        buf_lock();
        struct alias_memo_ent entry = {0};
        addr = alias_resolve(aliases, alias_count, guest, len, &entry);
        buf_unlock();
    } else if (!any) {
        if (!live) return 0;
        reject = (opt & GWP_ALIAS_FAST) && alias_clear;
    }
    if (opt & GWP_ALIAS_LOG) alias_fast_count(reject);
    if (reject) return 0;
    const uint8_t *mem; uint64_t size;
    if (!rp_pool_find(addr, len, &mem, &size)) return 0;
    uint64_t k = (uint64_t)(uintptr_t)mem, a = addr - k, b = a + len; int hit = 0;
    buf_lock();
    struct shadow *s = shadow_lookup_locked(mem);
    if (s) {
        for (int i = 0; i < s->ngw && !hit; i++) hit = s->gw[i].off < b && a < s->gw[i].off + s->gw[i].len;
        if (!hit) hit = s->landing > s->nlr;
        for (int i = 0; i < s->nlr && !hit; i++) hit = s->lr[i].off < b && a < s->lr[i].off + s->lr[i].len;
    }
    if (!hit) hit = xo_pending(s, addr, len);
    buf_unlock();
    return hit;
}

// 三条 CPU 改游戏内存的命令遇到还没落地的 GPU 写（#1022、#697）：CPU 现在读写游戏内存，读到的是 GPU 写之前的旧内容；写进去的又会被稍后的落地盖掉。
// 这时改在 GPU 上按提交顺序做（照 iOS mtl_sub_copy / mtl_sub_fill）：在镜像里拷 / 填 / 写，目标登记成本次提交的 GPU 写——镜像同步跳过它、段完成时落回游戏内存；
// 常量缓冲绑到这段时直接绑镜像（rp_draw.c）。不相交就返回 0，调用方照旧在 CPU 上做（绝大多数情况，零额外开销）。
static int gpu_dst_done(uint64_t d, uint64_t n, const char *what, const void *rec) {
    if (!rp_post_gpu_write(d, n)) nvn_unimpl("buf", what, rec);   // 登记不上：结果留在镜像里、落不回游戏内存（记账，不静默）
    rp_cpu_write_gen++; rp_write_note(d, n); rp_gpu_wr_gen++;   // 目标内容变了（游戏内存要到落地才变）：段内切片表、整组沿用、base instance 批量表按它作废
    rp_perf_add(RP_PERF_BUF_GPU_ORDER_N, 1);
    return 1;
}
// GPU 顺序的缓冲操作只按它读写的游戏内存区间落地挂起清除（rp_pass_flush_for，nvk_park_byres）：
//   区间与挂起目标的存储相交（或目标内存身份拿不到）才落地；原址与别名换算后的地址各算一段，任一相交都算。
static void buf_flush_spans(nvn_gpu_cmd c, uint64_t a0, uint64_t n0, uint64_t a1, uint64_t n1) {
    uint64_t sp[8]; int k = 0;
    const uint64_t a[2] = {a0, a1}, n[2] = {n0, n1};
    for (int i = 0; i < 2; i++) {
        if (!n[i]) continue;
        const uint64_t m = buf_address(a[i], n[i]);
        sp[2 * k] = a[i]; sp[2 * k + 1] = a[i] + n[i]; k++;
        if (m != a[i]) { sp[2 * k] = m; sp[2 * k + 1] = m + n[i]; k++; }
    }
    rp_pass_flush_for(c, NULL, 0, sp, k, NULL, 0);
}
int rp_op_update_ub_gpu(nvn_gpu_cmd c, const void *a, const void *rec) {
    uint64_t d, n; memcpy(&d, a, 8); memcpy(&n, (const uint8_t *)a + 8, 8);
    if (!c || !n || !in_pool(d, n) || !rp_buf_gpu_pending(d, n)) return 0;
    buf_flush_spans(c, d, n, 0, 0);
    nvn_gpu_buf db; uint64_t off;
    if (!rp_buf_resolve(c, d, n, &db, &off)) return 0;
    nvn_gpu_buf_write(c, db, off, (const uint8_t *)a + 16, n);
    return gpu_dst_done(d, n, "update_gpu_write_note_failed", rec);
}
int rp_op_copy_b2b_gpu(nvn_gpu_cmd c, const void *a, const void *rec) {
    uint64_t s, d, n; memcpy(&s, a, 8); memcpy(&d, (const uint8_t *)a + 8, 8); memcpy(&n, (const uint8_t *)a + 16, 8);
    if (!c || !n || !in_pool(s, n) || !in_pool(d, n) || (!rp_buf_gpu_pending(s, n) && !rp_buf_gpu_pending(d, n))) return 0;
    const uint64_t s0 = s, d0 = d;
    s = buf_address(s, n); d = buf_address(d, n);
    if (s < d + n && d < s + n) { nvn_unimpl("buf", "copy_overlap_gpu_pending", rec); return 0; }   // 源目标重叠（GPU 拷贝不许）：照旧 CPU 做，记账
    buf_flush_spans(c, s0, n, d0, n);
    nvn_gpu_buf sb, db; uint64_t so, doff;
    if (!rp_buf_resolve(c, s, n, &sb, &so) || !rp_buf_resolve(c, d, n, &db, &doff)) return 0;
    nvn_gpu_copy_buf(c, sb, so, db, doff, n);
    return gpu_dst_done(d, n, "copy_gpu_write_note_failed", rec);
}
int rp_op_clear_buf_gpu(nvn_gpu_cmd c, const p_clear_buf *cb, const void *rec) {
    if (!c || !cb->size || !in_pool(cb->addr, cb->size) || !rp_buf_gpu_pending(cb->addr, cb->size)) return 0;
    if ((cb->addr | cb->size) & 3) { nvn_unimpl("buf", "clear_unaligned_gpu_pending", rec); return 0; }   // GPU 填充要 4 字节对齐：照旧 CPU 做，记账
    buf_flush_spans(c, cb->addr, cb->size, 0, 0);
    nvn_gpu_buf db; uint64_t off;
    if (!rp_buf_resolve(c, cb->addr, cb->size, &db, &off)) return 0;
    nvn_gpu_fill_buf(c, db, off, cb->size, cb->value);
    return gpu_dst_done(cb->addr, cb->size, "clear_gpu_write_note_failed", rec);
}
void rp_op_update_ub(const void *a, const void *rec) {
    uint64_t d, n; memcpy(&d, a, 8); memcpy(&n, (const uint8_t *)a + 8, 8);
    if (!n) return;
    if (!in_pool(d, n)) { nvn_unimpl("buf", "update_outside_pools", rec); return; }
    const uint8_t *src_ = (const uint8_t *)a + 16;
    if (!__atomic_load_n(&g_untracked_shadows, __ATOMIC_ACQUIRE) && memcmp((const void *)(uintptr_t)d, src_, (size_t)n) == 0) return;
    rp_ub_fill_fence(d, n); memcpy((void *)(uintptr_t)d, src_, (size_t)n); rp_cpu_write_gen++; rp_write_note(d, n);
}
void rp_op_copy_b2b(const void *a, const void *rec) {
    uint64_t s, d, n; memcpy(&s, a, 8); memcpy(&d, (const uint8_t *)a + 8, 8); memcpy(&n, (const uint8_t *)a + 16, 8);
    if (!n) return;
    if (!in_pool(s, n) || !in_pool(d, n)) { nvn_unimpl("buf", "copy_outside_pools", rec); return; }
    rp_ub_fill_fence(d, n); memmove((void *)(uintptr_t)d, (const void *)(uintptr_t)s, (size_t)n); rp_cpu_write_gen++; rp_write_note(d, n);
}
void rp_op_clear_buf(const p_clear_buf *cb, const void *rec) {   // 32 位样式填充（不是按字节）
    if (!cb->size) return;
    if (!in_pool(cb->addr, cb->size)) { nvn_unimpl("buf", "clear_outside_pools", rec); return; }
    rp_ub_fill_fence(cb->addr, cb->size); uint8_t *p = (uint8_t *)(uintptr_t)cb->addr; uint64_t n = cb->size, i = 0; rp_cpu_write_gen++; rp_write_note(cb->addr, cb->size);
    for (; i + 4 <= n; i += 4) memcpy(p + i, &cb->value, 4);
    if (i < n) memcpy(p + i, &cb->value, (size_t)(n - i));
}

// 缓冲到贴图：未落地的 GPU 写在池镜像中，纯 CPU 源仍走上传入口（含格式转换）。
#pragma weak rp_tex_backend_by_serial
static void clear_xfer_tex(nvn_gpu_cmd c, const tex_t *t, uint32_t level) {
    if (!rp_pass_tex_clear_xfer || !(&rp_tex_clear_active && rp_tex_clear_active)) return;
    nvn_gpu_tex g = rp_tex_backend_by_serial ? rp_tex_backend_by_serial(t->serial) : NULL;
    rp_pass_tex_clear_xfer(c, &(struct rp_tex_clear_access){
        .tex = t, .image = g, .level = level, .has_level = level < (t->d.levels ? t->d.levels : 1u),
    });
}

void rp_op_copy_b2t(nvn_gpu_cmd c, const p_copy_b2t *o, const void *rec) {
    const tex_t *t = o->tex;
    if (!t || !c) return;
    nvn_fmt_info fi;
    if (!nvn_fmt_info_of(t->d.format, &fi) || o->r.width <= 0 || o->r.height <= 0 || o->r.depth < 0) {
        nvn_unimpl("tex", "b2t_bad_format_or_region", rec); return;
    }
    uint32_t level = o->has_view && o->view.set_levels ? o->view.base_level : 0;
    int is3d = t->d.target == NVN_TEXTURE_TARGET_3D;
    uint32_t layer0 = !is3d && o->has_view && o->view.set_layers ? o->view.min_layer : 0;
    uint32_t nz = o->r.depth ? (uint32_t)o->r.depth : 1;
    if (level >= (t->d.levels ? t->d.levels : 1u) || level >= 32) {
        nvn_unimpl("tex", "b2t_bounds", rec); return;
    }
    uint32_t w = t->d.width >> level, h = t->d.height >> level;
    if (!w) w = 1;
    if (!h || rp_fold_1d_target(t->d.target) != t->d.target) h = 1;
    uint32_t layers = is3d ? t->d.depth >> level : rp_tex_layer_count(t);
    if (is3d && !layers) layers = 1;
    uint64_t end_x = (uint64_t)(uint32_t)o->r.xoffset + (uint32_t)o->r.width;
    uint64_t end_y = (uint64_t)(uint32_t)o->r.yoffset + (uint32_t)o->r.height;
    if (o->r.xoffset < 0 || o->r.yoffset < 0 || o->r.zoffset < 0 ||
        end_x > w || end_y > h || (uint64_t)layer0 + (uint32_t)o->r.zoffset + nz > layers ||
        o->r.xoffset % fi.bw || o->r.yoffset % fi.bh ||
        (o->r.width % fi.bw && end_x != w) || (o->r.height % fi.bh && end_y != h)) {
        nvn_unimpl("tex", "b2t_bounds", rec); return;
    }
    uint64_t bytes = (((uint64_t)o->r.width + fi.bw - 1) / fi.bw) * fi.bytes;
    uint64_t rows = ((uint64_t)o->r.height + fi.bh - 1) / fi.bh;
    uint64_t row = o->row_stride ? o->row_stride : bytes;
    if (row < bytes || (!fi.expand && row % fi.bytes) ||
        row / fi.bytes > UINT32_MAX / fi.bw || row > UINT64_MAX / rows) {
        nvn_unimpl("tex", "b2t_bad_stride", rec); return;
    }
    uint64_t img = o->image_stride ? o->image_stride : row * rows;
    if (img < row * rows || img / row > UINT32_MAX / fi.bh || img > (UINT64_MAX - o->src) / nz) {
        nvn_unimpl("tex", "b2t_bad_stride", rec); return;
    }
    uint64_t total = img * nz;
    if (!in_pool(o->src, total)) { nvn_unimpl("buf", "b2t_source_outside_pools", rec); return; }
    if (rp_rs_on()) rp_rs_native(c, t, "缓冲拷进贴图（写）");   // 内部分辨率：区域按游戏坐标写，缩放存储先换回原尺寸（通道已由回放循环收掉；关着时一句返回）
    clear_xfer_tex(c, t, level);
    if (&rp_tex_clear_active && rp_tex_clear_active) {
        const uint64_t canonical = buf_address(o->src, total);
        clear_xfer_buf(o->src, total);
        if (canonical != o->src) clear_xfer_buf(canonical, total);
    }
    nvn_gpu_buf source = NULL;
    uint64_t off = 0;
    if (rp_buf_gpu_pending(o->src, total)) {
        // 上传入口要在 CPU 上展开 / 转深度或拆深度模板面，不能拿旧客体字节做转换。
        if (fi.expand || (fi.depth && fi.stencil) || (rp_fmt_caps(t->d.format) & NVN_GPU_FMT_SUBST)) {
            nvn_unimpl("tex", "b2t_gpu_source_requires_conversion", rec); return;
        }
        if (!rp_buf_resolve(c, o->src, total, &source, &off)) {
            nvn_unimpl("buf", "b2t_pending_source_unavailable", rec); return;
        }
        if ((off & 3) || off % fi.bytes || (nz > 1 && ((img & 3) || img % fi.bytes))) {
            nvn_unimpl("tex", "b2t_gpu_source_alignment", rec); return;
        }
    }
    nvn_gpu_tex g = rp_tex_resolve_plain(t, c);
    if (!g) return;
    if (t->d.target == NVN_TEXTURE_TARGET_3D && nvn_plat_flag("nvk_drawlog", 0)) {   // 调试开关下：三维贴图的每次上传打一行
        char b[200]; snprintf(b, sizeof b, "三维贴图上传 #%llu 格式 %#x 尺寸 %dx%dx%d 级 %u：区域 %d,%d,%d %dx%dx%d 行距 %llu 片距 %llu（记录里 行 %llu 片 %llu）块 %dx%d 每块 %d 字节",
                             (unsigned long long)t->serial, (unsigned)t->d.format, t->d.width, t->d.height, t->d.depth, level, o->r.xoffset, o->r.yoffset, o->r.zoffset, o->r.width, o->r.height, o->r.depth,
                             (unsigned long long)row, (unsigned long long)img, (unsigned long long)o->row_stride, (unsigned long long)o->image_stride, fi.bw, fi.bh, fi.bytes);
        nvn_plat_log(NVN_PLAT_LOG_INFO, "tex", b);
    }
    for (uint32_t z = 0; z < nz; z++) {
        NVNcopyRegion r = o->r; r.depth = 1;
        // 第几层 / 第几片都经 layer 交给后端（三维贴图的 layer 就是深度方向的片号；视图的起始层只对分层贴图有意义）
        uint32_t layer = (uint32_t)o->r.zoffset + z + (t->d.target == NVN_TEXTURE_TARGET_3D ? 0 : layer0);
        r.zoffset = 0;
        if (source) nvn_gpu_copy_buf_tex(c, source, off + z * img, row, img, g, level, layer, &r);
        else nvn_gpu_tex_upload(c, g, level, layer, &r, (const void *)(uintptr_t)(o->src + z * img), row, img);
    }
    rp_tex_mark_gpu_written(t);   // 这张贴图的内容从此不再从它自己的存储重传
}

#pragma weak nvn_gpu_blit_msaa_color

// 贴图 → 贴图的拷贝（nvn_mtl.m copy_t2t_ @14049）。源 / 目标各按自己视图的级与起始层；同尺寸、同格式、不镜像的逐层直接拷（三维的一次拷若干片）；
// 降采样记录（DM_COPY_RESOLVE）单独处理。普通二维颜色拷贝的缩放、换格式、镜像由后端执行，多重采样颜色源先逐纹素平均。
void rp_op_copy_t2t(nvn_gpu_cmd c, const p_copy_t2t *o, const void *rec) {
    const tex_t *s = o->src, *d = o->dst; if (!s || !d || !c) return;
    // 内部分辨率（rp_rscale.h）：S1 不做两边比例不同的缩放拷贝，碰到缩放存储先把它换回原尺寸（通道已由回放循环收掉；关着时一句返回）
    if (rp_rs_on()) {
        rp_rs_native(c, s, (o->flags & DM_COPY_RESOLVE) ? "多重采样解析 / 降采样拷贝的源" : "贴图拷贝的源");
        rp_rs_native(c, d, (o->flags & DM_COPY_RESOLVE) ? "多重采样解析 / 降采样拷贝的目标" : "贴图拷贝的目标");
    }
    uint32_t sl = o->has_sv && o->sv.set_levels ? o->sv.base_level : 0, dl = o->has_dv && o->dv.set_levels ? o->dv.base_level : 0;
    clear_xfer_tex(c, s, sl);
    clear_xfer_tex(c, d, dl);
    uint32_t sz0 = o->has_sv && o->sv.set_layers ? o->sv.min_layer : 0, dz0 = o->has_dv && o->dv.set_layers ? o->dv.min_layer : 0;
    int sfmt = o->has_sv && o->sv.set_format ? o->sv.format : s->d.format, dfmt = o->has_dv && o->dv.set_format ? o->dv.format : d->d.format;
    int s3 = s->d.target == NVN_TEXTURE_TARGET_3D, d3 = d->d.target == NVN_TEXTURE_TARGET_3D;
    NVNcopyRegion sr = o->sr, dr = o->dr;
    if (nvn_plat_flag("nvk_drawlog", 0)) { static int said; if (said < 8) { said++; char b[260];
        snprintf(b, sizeof b, "贴图拷贝 #%llu(%#x %dx%d 采样 %d 级 %u 层 %u) %d,%d %dx%dx%d → #%llu(%#x %dx%d 采样 %d 级 %u 层 %u) %d,%d %dx%dx%d 标志 %#x", (unsigned long long)s->serial, (unsigned)sfmt, s->d.width, s->d.height, s->d.samples, sl, sz0,
                 sr.xoffset, sr.yoffset, sr.width, sr.height, sr.depth, (unsigned long long)d->serial, (unsigned)dfmt, d->d.width, d->d.height, d->d.samples, dl, dz0, dr.xoffset, dr.yoffset, dr.width, dr.height, dr.depth, (unsigned)o->flags);
        nvn_plat_log(NVN_PLAT_LOG_INFO, "copy", b); } }
    if (o->flags & DM_COPY_RESOLVE) {
        int ss = s->d.samples > 1 ? s->d.samples : 1, ds = d->d.samples > 1 ? d->d.samples : 1;
        uint32_t sw = (uint32_t)s->d.width >> sl, sh = (uint32_t)s->d.height >> sl; if (!sw) sw = 1; if (!sh) sh = 1;
        uint32_t dw = (uint32_t)d->d.width >> dl, dh = (uint32_t)d->d.height >> dl; if (!dw) dw = 1; if (!dh) dh = 1;
        if (ss > 1 && ds == 1 && sfmt == dfmt && sfmt == s->d.format && dfmt == d->d.format &&
            dw <= sw && dh <= sh && !s3 && !d3 && sl == 0 && dl == 0) {
            nvn_fmt_info f;
            int color_ok = nvn_fmt_info_of((uint32_t)sfmt, &f) && !f.depth && !f.stencil &&
                           f.kind != NVN_FMT_UINT && f.kind != NVN_FMT_SINT && f.bw == 1 && f.bh == 1;
            int depth_ok = nvn_fmt_info_of((uint32_t)sfmt, &f) && f.depth && !f.stencil &&
                           (sfmt == NVN_FORMAT_DEPTH32F || sfmt == NVN_FORMAT_DEPTH16 || sfmt == NVN_FORMAT_DEPTH24);
            if (!color_ok && !depth_ok) {
                nvn_unimpl("tex", "t2t_multisample_resolve", rec); return;
            }
            view_t vs = {0}, vd = {0};
            vs.set_levels = vd.set_levels = 1; vs.nlevels = vd.nlevels = 1;
            vs.set_layers = vd.set_layers = 1; vs.min_layer = (int)sz0; vd.min_layer = (int)dz0; vs.nlayers = vd.nlayers = 1;
            rp_view_pin_begin();   // 连取两个视图：取第二个时不能把第一个轮转放掉
            nvn_gpu_view gv = rp_view_for_plain(s, &vs, c), hv = rp_view_for_plain(d, &vd, c);
            if (!gv || !hv) { rp_view_pin_end(); return; }
            uint32_t rx = 0, ry = 0;
            if (dw < sw || dh < sh) {
                rx = sr.xoffset > 0 ? (uint32_t)sr.xoffset : 0; if (rx > sw - dw) rx = sw - dw;
                ry = sr.yoffset > 0 ? (uint32_t)sr.yoffset : 0; if (ry > sh - dh) ry = sh - dh;
            }
            NVNcopyRegion ra = {(int)rx, (int)ry, 0, (int)dw, (int)dh, 1}, rb = {0, 0, 0, (int)dw, (int)dh, 1};
            nvn_gpu_blit(c, gv, &ra, hv, &rb, 0);
            rp_view_pin_end();
            rp_tex_mark_gpu_written(d);
            return;
        }
        // 1x -> 1x 换格式或异尺寸 Downsample（对照 nvn_mtl.m #751 RGBA8->BGRA8 等）：复用原生颜色 blit，不静默丢弃。
        if (ss == 1 && ds == 1 && (sfmt != dfmt || sw != dw || sh != dh)) {
            nvn_fmt_info fa, fb;
            int color_ok = !s3 && !d3 && sfmt == s->d.format && dfmt == d->d.format &&
                           nvn_fmt_info_of((uint32_t)sfmt, &fa) && nvn_fmt_info_of((uint32_t)dfmt, &fb) &&
                           !fa.depth && !fa.stencil && fa.kind != NVN_FMT_UINT && fa.kind != NVN_FMT_SINT && fa.bw == 1 && fa.bh == 1 &&
                           !fb.depth && !fb.stencil && fb.kind != NVN_FMT_UINT && fb.kind != NVN_FMT_SINT && fb.bw == 1 && fb.bh == 1;
            nvn_gpu_caps caps; nvn_gpu_caps_get(&caps);
            if (!color_ok || !(caps.caps & NVN_GPU_CAP_BLIT_SCALED)) {
                nvn_unimpl("tex", "t2t_downsample_case", rec); return;
            }
            view_t vs = {0}, vd = {0};
            vs.set_levels = 1; vs.base_level = (int)sl; vs.nlevels = 1; vs.set_layers = 1; vs.min_layer = (int)sz0; vs.nlayers = 1;
            vd.set_levels = 1; vd.base_level = (int)dl; vd.nlevels = 1; vd.set_layers = 1; vd.min_layer = (int)dz0; vd.nlayers = 1;
            rp_view_pin_begin();
            nvn_gpu_view gv = rp_view_for_plain(s, &vs, c), hv = rp_view_for_plain(d, &vd, c);
            if (!gv || !hv) { rp_view_pin_end(); return; }
            NVNcopyRegion ra = {0, 0, 0, (int)sw, (int)sh, 1}, rb = {0, 0, 0, (int)dw, (int)dh, 1};
            nvn_gpu_blit(c, gv, &ra, hv, &rb, sw != dw || sh != dh);
            rp_view_pin_end();
            rp_tex_mark_gpu_written(d);
            return;
        }
        if (ss != ds || sfmt != dfmt || sw != dw || sh != dh) { nvn_unimpl("tex", ss > 1 && ds == 1 ? "t2t_multisample_resolve" : "t2t_downsample_case", rec); return; }
        sr = (NVNcopyRegion){0, 0, 0, (int)sw, (int)sh, 1}; dr = sr;
    } else {
        int nz = sr.depth > 0 ? sr.depth : 1, dnz = dr.depth > 0 ? dr.depth : 1;
        int mirror = o->flags & (NVN_COPY_FLAGS_MIRROR_X_BIT | NVN_COPY_FLAGS_MIRROR_Y_BIT);
        if ((o->flags & NVN_COPY_FLAGS_MIRROR_Z_BIT) || (mirror && s->serial == d->serial)) { nvn_unimpl("tex", "t2t_mirror", rec); return; }
        if (mirror || sr.width != dr.width || sr.height != dr.height || sfmt != dfmt) {
            // 缩放 / 换格式：二维、单层。单采样颜色走原生 blit，多采样颜色源走辅助绘制。
            // 同格式 D24S8 / D32FS8 / D32F / D16 最近点缩放由后端深度绘制拷贝（能力位 BLIT_DEPTH_STENCIL 声明）。
            nvn_fmt_info fa = {0}, fb = {0}; int ia = !nvn_fmt_info_of((uint32_t)sfmt, &fa) || fa.kind == NVN_FMT_UINT || fa.kind == NVN_FMT_SINT || fa.depth || fa.stencil;
            int ib = !nvn_fmt_info_of((uint32_t)dfmt, &fb) || fb.kind == NVN_FMT_UINT || fb.kind == NVN_FMT_SINT || fb.depth || fb.stencil;
            int depth_pair = sfmt == dfmt && sfmt == s->d.format && dfmt == d->d.format &&
                (sfmt == NVN_FORMAT_DEPTH24_STENCIL8 || sfmt == NVN_FORMAT_DEPTH32F_STENCIL8 ||
                 sfmt == NVN_FORMAT_DEPTH32F || sfmt == NVN_FORMAT_DEPTH16) && !mirror && !(o->flags & NVN_COPY_FLAGS_LINEAR_FILTER_BIT);
            const int msaa_color = s->d.samples > 1 && d->d.samples <= 1 && !ia && !ib &&
                fa.bw == 1 && fa.bh == 1 && fb.bw == 1 && fb.bh == 1 &&
                sfmt == s->d.format && dfmt == d->d.format;
            if (s3 || d3 || nz != 1 || dnz != 1 || (s->d.samples > 1 && (!msaa_color || !nvn_gpu_blit_msaa_color)) ||
                d->d.samples > 1 || ((ia || ib) && !depth_pair)) {
                nvn_unimpl("tex", mirror ? "t2t_mirror" : sfmt != dfmt ? "t2t_format_change" : "t2t_scaled", rec);
                return;
            }
            if (msaa_color && (sr.zoffset < 0 || dr.zoffset < 0 || sr.depth < 0 || dr.depth < 0 ||
                (uint64_t)sz0 + (uint32_t)sr.zoffset > INT32_MAX ||
                (uint64_t)dz0 + (uint32_t)dr.zoffset > INT32_MAX)) {
                nvn_unimpl("tex", "t2t_msaa_layer", rec);
                return;
            }
            nvn_gpu_caps caps; nvn_gpu_caps_get(&caps);
            if (depth_pair ? !(caps.caps & NVN_GPU_CAP_BLIT_DEPTH_STENCIL) : !(caps.caps & NVN_GPU_CAP_BLIT_SCALED)) {
                nvn_unimpl("tex", mirror ? "t2t_mirror" : depth_pair ? "t2t_scaled" : "t2t_scaled_no_native_blit", rec); return;
            }
            // NVN 区域仍为正尺寸；先防止反向端点的有符号加法溢出。
            if (mirror && (sr.width <= 0 || sr.height <= 0 || dr.width <= 0 || dr.height <= 0 ||
                sr.xoffset < 0 || sr.yoffset < 0 || (int64_t)sr.xoffset + sr.width > INT32_MAX ||
                (int64_t)sr.yoffset + sr.height > INT32_MAX)) { nvn_unimpl("tex", "t2t_mirror", rec); return; }
            // 视图只取级与层：拷贝按存储的格式做
            view_t vs, vd; memset(&vs, 0, sizeof vs); memset(&vd, 0, sizeof vd);
            vs.set_levels = 1; vs.base_level = (int)sl; vs.nlevels = 1; vs.set_layers = 1; vs.min_layer = (int)(sz0 + (uint32_t)sr.zoffset); vs.nlayers = 1;
            vd.set_levels = 1; vd.base_level = (int)dl; vd.nlevels = 1; vd.set_layers = 1; vd.min_layer = (int)(dz0 + (uint32_t)dr.zoffset); vd.nlayers = 1;
            // 一次取源 / 目标两个视图再 blit：同一段取用窗口，第二个不许把第一个轮转淘汰（#699）。
            // 两笔连续取用本身最多推进一次轮转，但要和 pass 内多附件守同一条不变量。
            rp_view_pin_begin();
            nvn_gpu_view gv = rp_view_for_plain(s, &vs, c), hv = rp_view_for_plain(d, &vd, c);
            if (!gv || !hv) { rp_view_pin_end(); return; }
            NVNcopyRegion a = sr, b = dr; a.zoffset = b.zoffset = 0; a.depth = b.depth = 1;
            // Ryujinx ExtentsToOffset3D 同样保留两端次序：镜像沿源矩形反向行走。
            if (mirror & NVN_COPY_FLAGS_MIRROR_X_BIT) { a.xoffset += a.width; a.width = -a.width; }
            if (mirror & NVN_COPY_FLAGS_MIRROR_Y_BIT) { a.yoffset += a.height; a.height = -a.height; }
            int written = 1;
            if (msaa_color)
                written = nvn_gpu_blit_msaa_color(c, gv, &a, hv, &b);
            else
                nvn_gpu_blit(c, gv, &a, hv, &b, (o->flags & NVN_COPY_FLAGS_LINEAR_FILTER_BIT) != 0);
            rp_view_pin_end();
            if (written) rp_tex_mark_gpu_written(d);
            return;
        }
        if (nz != dnz) { nvn_unimpl("tex", "t2t_scaled", rec); return; }
        if (s3 != d3) { nvn_unimpl("tex", "t2t_3d_mismatch", rec); return; }
    }
    if (sr.width <= 0 || sr.height <= 0) return;
    nvn_gpu_tex gs = rp_tex_resolve_plain(s, c), gd = rp_tex_resolve_plain(d, c);
    if (!gs || !gd) return;
    int nz = sr.depth > 0 ? sr.depth : 1;
    if (s3) nvn_gpu_copy_tex(c, gs, sl, 0, &sr, gd, dl, 0, &dr);   // 三维：片在区域的深度方向上，一次拷完
    else for (int z = 0; z < nz; z++) {
        NVNcopyRegion a = sr, b = dr; a.zoffset = b.zoffset = 0; a.depth = b.depth = 1;
        nvn_gpu_copy_tex(c, gs, sl, sz0 + (uint32_t)sr.zoffset + (uint32_t)z, &a, gd, dl, dz0 + (uint32_t)dr.zoffset + (uint32_t)z, &b);
    }
    rp_tex_mark_gpu_written(d);   // 目标的内容从此以 GPU 为准
}

// 上屏时打一行（nvk_mirror_disjoint 开时）：镜像同步前移的退回原因，按窗口差值
void rp_buf_mirror_hoist_report(char *b, size_t n) {
    static uint64_t prev[6]; uint64_t d[6];
    buf_lock();
    for (int i = 0; i < 6; i++) { d[i] = g_mh_why[i] - prev[i]; prev[i] = g_mh_why[i]; }
    const int mode = g_exact_mode;
    buf_unlock();
    snprintf(b, n, "镜像同步前移（nvk_mirror_disjoint=%d）退回原序的原因（本窗口次数）：区间证明不全 %llu、池里有未落地 GPU 写 %llu、正在落地 %llu、跟踪不可靠 %llu、池代号变 %llu；模式 2 放行（有未落地写但不相交）%llu",
             mode, (unsigned long long)d[0], (unsigned long long)d[1], (unsigned long long)d[2], (unsigned long long)d[3], (unsigned long long)d[4], (unsigned long long)d[5]);
}
