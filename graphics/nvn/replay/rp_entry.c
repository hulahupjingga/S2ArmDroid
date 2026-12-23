// 前端调用的其余入口（上沿 nvn_be_*，声明在 nvn_mtl.h / nvn_obj.h）。
// 有真实语义而新层还没接的入口，一律经 nvn_unimpl("be", 名字) 记账后返回「没有 / 没做」，不返回假成功；
// 只是 Metal 侧诊断读数的入口返回 0。接上一个就把对应的 nvn_unimpl 换成实现，并在单测里加用例。
#include "rp_exec.h"
#include "rp_shader.h"
#include "rp_state.h"
#include "rp_res.h"
#include "nvn_deswizzle.h"
#include "nvn_unimpl.h"
#include "nvn_plat.h"
#include "nvn_backend.h"
#include "nvn_mtl.h"
#include "nvn_hmap.h"

void rp_res_tex_gone(uint64_t serial);   // rp_res.c
void rp_res_reset(void);
void rp_buf_pool_gone(const void *mem);   // rp_buf.c
void rp_buf_reset(void);
void rp_shader_reset(void);            // 着色器来源（核心外）
#include <pthread.h>
#include <stdatomic.h>
#include <sys/mman.h>   // mincore：池尾之后那段在不在映射里（nvn_be_pool_cover）
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define UN(name) nvn_unimpl("be", name, __builtin_return_address(0))

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;

void mtl_init(void) {}

// ---------- 内存池登记：按地址判断「这段在不在某个池里」----------
// 池表按需增长（锁内翻倍 realloc）：原先固定 4096 项，真机走开阔地约 5 分钟池数就过 4096，之后新池不登记、落在里面的顶点 / 常量 / 存储缓冲
//   绘制全被丢（S2Harmony 1b91dea4c 读数）。读写这张表的只有锁内路径（pool_find_locked、加池 / 删池 / 扩池）；无锁快路与线程备忘只读自己记下的副本，
//   从不解引用表本身，所以锁内换数组是安全的。
typedef struct { const uint8_t *mem; uint64_t size; const void *own; } pool_ent;   // own：登记它的游戏池对象（nvnMemoryPoolInitialize，按对象注销）；NULL = 宿主自己登记的（虚拟池段、视频池、帧录），按起点注销
static pool_ent *g_pool;
static uint64_t *g_pool_maxend;   // prefix max of pool end addresses (ranges may nest; prunes the walk-back)
// 同一片客体内存只认一个池（与 Metal 端「同一片只建一个缓冲对象」同一条规矩，docs/对照_iOS回放层语义.md 4.6）：
//   整段落在别的池里的池（嵌套）记为内层，查找跳过它，落在里面的访问一律解析到外层池——镜像、GPU 写登记、落地查询都在同一个 shadow 上。
//   原先取「起点最大、能整段盖住」的池：同一段字节按访问长度落进内层或外层两份镜像，GPU 写只登记在其中一份，
//   经内层写、经外层读（间接绘制参数）在落地前读到旧值（#2696 同类）；内层那份整池镜像也是重复占用。
//   部分重叠（互不包含）的池先计数（g_pool_ov），怎么处理按读数再定：两个外层池都盖住时仍取起点最大的那个。
static uint8_t *g_pool_inner;     // 1 = 内层池（被别的池整段包住），查找不认
static struct { uint64_t nest_n, nest_b, part_n, part_b; } g_pool_ov;   // caller holds g_mu：当前池表里嵌套 / 部分重叠的池数与字节
static _Atomic uint64_t g_pool_redirect, g_pool_part_hit;   // 锁内查找：内层池也盖住、改答外层池的次数；两个外层池都盖住的次数
static int g_npool, g_pool_cap;
static int pool_reserve_locked(void) {   // caller holds g_mu：保证还能再放一项；分配失败返回 0（两块分开放大，前一块成功后一块失败也不丢已有内容）
    if (g_npool < g_pool_cap) return 1;
    const int cap = g_pool_cap ? g_pool_cap * 2 : 1024;
    pool_ent *p = realloc(g_pool, (size_t)cap * sizeof *p); if (!p) return 0; g_pool = p;
    uint64_t *m = realloc(g_pool_maxend, (size_t)cap * sizeof *m); if (!m) return 0; g_pool_maxend = m;
    uint8_t *in = realloc(g_pool_inner, (size_t)cap); if (!in) return 0; g_pool_inner = in;
    g_pool_cap = cap; return 1;
}
// 池表按起点升序（插入时挪位）。查找走二分 + 「上次命中的池」快路：
// 原来三条查找都是「抢全局锁 + 线性扫 4096 项」，而每笔绘制的顶点流解析要调两次；真机（重叠档）读到
// 「找池取镜像」每帧 20.6–23.0 毫秒 / 5619 次调用（≈4 微秒一次），就是这把锁与这张线性表。
// 备忘只在「池表代际没变」时生效：加池 / 删池都会推进代际，之后重新走锁内二分，不会读到销毁的池。
static volatile uint64_t g_pool_epoch = 1;
// 线程内备忘（#974 问 3，维护者答「做」）：一笔绘制要在顶点池 / 常量缓冲池 / 索引池之间来回，全局只记一格「上次命中的池」
// 几乎总被别的池占着（真机取样：rp_pool_find 占回放线程 2.6%，每帧约 4500 段）。每个线程记 16 个池，命中时不抢锁、不碰任何共享的缓存行。
// 原先还有一格全局无锁快路（seqlock 发布最近一次锁内查找），排在备忘之后：同一次锁内查找也写进本线程备忘，备忘开着时快路能答的
// 地址备忘都先答掉，真机读数恒 0（12-18 删）；备忘关着时（诊断开关 nvk_pool_memo=0）查找一律走锁内。
// Each entry answers addresses below lim (the next pool start, UINT64_MAX for the last pool) whose access fits [a, a+n).
// No lower bound beyond the fit check: an outer pool the binary search passes over starts at or after a and does not
// cover the access, so it would end inside [a, a+n) and be an inner pool — impossible; the answer pool's own start is
// the only lower bound, and `addr - a` (unsigned) already rejects addresses below it. lim still matters: a later outer
// pool that partly overlaps [a, a+n) answers the overlap (greatest start that covers).
// 命中后「装不装得下」用与锁内二分逐字相同的算术判，装不下就不算命中、照旧走锁内——答案与锁内二分逐位一致，不改任何返回值。
// 代际：与上面同一个 g_pool_epoch（加池 / 删池都会推进）；记录发生在锁内，读到的代际与表同时成立；代际一变整张作废。
typedef struct { uint64_t a, n, lim, epoch; } pool_memo;   // 低于 lim、装得下的请求可由起点 a、长 n 的池回答
enum { POOL_MEMO_N = 16 };   // 2 的幂
// 前置直接映射（按地址高位散列）：先 1 次探测，命中就不扫 16 格 MRU。目标设备分时里
// rp_pool_find 的自耗大头是 16 格线性扫描本身（数万次/帧 × 约 30 ns），慢路只占很小一部分；
// 把常用的那批地址各记一格，直接把线性扫描绕开。格数取 512：一帧反复查的池 / 地址是
// 几十个量级，256 格也够，512 给散列碰撞留余量。
enum { POOL_MEMO_L2 = 512 };   // 2 的幂
static unsigned pool_l2_slot(uint64_t addr) { return (unsigned)(((addr >> 12) * UINT64_C(0x9E3779B97F4A7C15)) >> 55) & (POOL_MEMO_L2 - 1); }
// 一个线程一份、整块放进同一个 _Thread_local 对象：每个 _Thread_local 变量在动态装载的 .so 里（安卓 dlopen 进来的游戏库）每次取址都要
// 调一次 TLS 描述符的解析函数（linker64 里，约几十条指令、还要查 DTV 代际）。原先 memo 数组 / put / mru / hits / lookups / tick 是六个独立变量，
// rp_pool_find 每次调用要解析五六次（真机取样 linker64 占回放线程 1.4%，样本全落在 rp_entry.c 取这几个变量的行上）；合成一个对象后每次调用只解析一次。
typedef struct {
    pool_memo last;   // 本线程上一次答出的池：最常见的同池连查 1 次比较就答
    unsigned tick, mru, put;
    uint64_t hits, lookups;
    uint64_t l2_hits;
    pool_memo l2[POOL_MEMO_L2];   // 第二级：按查询地址散列的直接映射，单格不中时 1 次探测，命中不再扫 16 格 MRU
    pool_memo memo[POOL_MEMO_N];
} pool_tls;
static _Thread_local pool_tls g_pool_tls;
static pool_tls g_pool_own;   // nvk_hot_cheap：回放主线程用的这一份，不经 TLS（见 rp_exec.c rp_hot_own）
int rp_hot_own(void);
// 直接用 ?: 选地址时，Clang/arm64 会先无条件解析 TLS 再用 csel 选主线程备忘。
// 把取 TLS 留在非主线程分支里，不让它进入条件选择的两个操作数。
static __attribute__((noinline)) pool_tls *pool_tls_local(void) { return &g_pool_tls; }
static pool_tls *pool_tls_cur(void) { return rp_hot_own() ? &g_pool_own : pool_tls_local(); }
static int g_pool_memo_on = -1;   // nvn_plat_flag("nvk_pool_memo", 1)：缺省开；每 4096 次查找重读一次（release 包里直接是缺省）
void rp_pool_memo_stats(uint64_t *hits, uint64_t *lookups) { const pool_tls *t = pool_tls_cur(); *hits = t->hits; *lookups = t->lookups; }   // 调用线程自己的累计
uint64_t rp_pool_l2_hits(void) { return pool_tls_cur()->l2_hits; }   // 直接映射命中的累计（用例 / 读数）
static inline __attribute__((always_inline)) int pool_find_memo_ready(pool_tls *const t, uint64_t addr, uint64_t len, const uint8_t **mem, uint64_t *size) {
    t->lookups++;
    const uint64_t ep = __atomic_load_n(&g_pool_epoch, __ATOMIC_ACQUIRE);
    const pool_memo *last = &t->last;
    if (last->epoch == ep && addr < last->lim &&
        addr - last->a <= last->n && len <= last->n - (addr - last->a)) {
        t->hits++;
        if (mem) *mem = (const uint8_t *)(uintptr_t)last->a;
        if (size) *size = last->n;
        return 1;
    }
    const pool_memo *const d = &t->l2[pool_l2_slot(addr)];
    if (d->epoch == ep && addr < d->lim &&
        addr - d->a <= d->n && len <= d->n - (addr - d->a)) {   // 1 次探测就答，绕开 16 格线性扫描
        t->hits++; t->l2_hits++;
        if (mem) *mem = (const uint8_t *)(uintptr_t)d->a;
        if (size) *size = d->n;
        t->last = *d;
        return 1;
    }
    for (unsigned j = 0; j < POOL_MEMO_N; j++) {
        const unsigned i = (t->mru + j) & (POOL_MEMO_N - 1);   // 先看上次命中的那一项：相邻两次查找多半在同一个池
        const pool_memo *m = &t->memo[i];
        if (m->epoch != ep || addr >= m->lim) continue;
        if (addr - m->a > m->n || len > m->n - (addr - m->a)) continue;   // 区间内但装不下：池可能嵌套，看后面的记录，都不行再落回锁内
        t->mru = i; t->hits++;
        t->l2[pool_l2_slot(addr)] = *m;   // 这次命中的池也写进前置直接映射：下一次同址 1 次探测就返回
        if (mem) *mem = (const uint8_t *)(uintptr_t)m->a;
        if (size) *size = m->n;
        t->last = *m;
        return 1;
    }
    return 0;
}
// 属性只在首次及每 4096 次读取。常规查找无需为这次调用建栈。
static __attribute__((noinline, cold)) int pool_find_memo_refresh(pool_tls *const t, uint64_t addr, uint64_t len, const uint8_t **mem, uint64_t *size) {
    const int on = nvn_plat_flag("nvk_pool_memo", 1) != 0;
    __atomic_store_n(&g_pool_memo_on, on, __ATOMIC_RELAXED);
    return on ? pool_find_memo_ready(t, addr, len, mem, size) : 0;
}
static int pool_find_memo(pool_tls *const t, uint64_t addr, uint64_t len, const uint8_t **mem, uint64_t *size) {
    const int on = __atomic_load_n(&g_pool_memo_on, __ATOMIC_RELAXED);
    if (on < 0 || !(++t->tick & 4095)) return pool_find_memo_refresh(t, addr, len, mem, size);
    if (!on) return 0;
    return pool_find_memo_ready(t, addr, len, mem, size);
}
static void pool_maxend_recompute(void) {   // caller holds g_mu; O(n) on add/del (pool count is in the hundreds, adds are rare)
    uint64_t m = 0, before = 0;   // before = 起点严格小于当前池的那些池的最大终点
    int run = 0;                  // 当前同起点一组的第一项
    g_pool_ov.nest_n = g_pool_ov.nest_b = g_pool_ov.part_n = g_pool_ov.part_b = 0;
    for (int i = 0; i < g_npool; i++) {
        const uint64_t b = (uint64_t)(uintptr_t)g_pool[i].mem, e = b + g_pool[i].size;
        if (i == 0 || (uint64_t)(uintptr_t)g_pool[i - 1].mem != b) { run = i; before = i ? g_pool_maxend[i - 1] : 0; }
        // 内层 = 有别的池整段包住它：起点更小、终点不早于它；或同起点、终点更远；同起点同终点的重复登记只认最后一条
        int inner = before >= e;
        for (int k = run; !inner && k < g_npool && (uint64_t)(uintptr_t)g_pool[k].mem == b; k++) {
            const uint64_t ke = b + g_pool[k].size;
            if (k != i && (ke > e || (ke == e && k > i))) inner = 1;
        }
        g_pool_inner[i] = (uint8_t)inner;
        if (inner) { g_pool_ov.nest_n++; g_pool_ov.nest_b += g_pool[i].size; }
        else if (before > b) { g_pool_ov.part_n++; g_pool_ov.part_b += before - b; }   // 与起点更小的池交叠、又没被它包住
        if (e > m) m = e;
        g_pool_maxend[i] = m;
    }
}
// 池表里嵌套 / 部分重叠的池数与字节，和两项查找计数（读数用；单测按自己登记的池现算比对）
void rp_pool_overlap_stats(uint64_t out[6]) {
    pthread_mutex_lock(&g_mu);
    out[0] = g_pool_ov.nest_n; out[1] = g_pool_ov.nest_b; out[2] = g_pool_ov.part_n; out[3] = g_pool_ov.part_b;
    pthread_mutex_unlock(&g_mu);
    out[4] = atomic_load_explicit(&g_pool_redirect, memory_order_relaxed);
    out[5] = atomic_load_explicit(&g_pool_part_hit, memory_order_relaxed);
}
// 池表变化后：嵌套 / 部分重叠池数到了新高（前 8 次与 2 的幂）就打一行，局里不开任何开关也能看到（caller 不持 g_mu）
static void pool_overlap_report(uint64_t nest_n, uint64_t nest_b, uint64_t part_n, uint64_t part_b, const pool_ent *in, const pool_ent *out) {
    static uint64_t peak_nest, peak_part;
    static pthread_mutex_t rmu = PTHREAD_MUTEX_INITIALIZER;
    int say = 0;
    pthread_mutex_lock(&rmu);
    if (nest_n > peak_nest) { peak_nest = nest_n; if (nest_n <= 8 || !(nest_n & (nest_n - 1))) say = 1; }
    if (part_n > peak_part) { peak_part = part_n; if (part_n <= 8 || !(part_n & (part_n - 1))) say = 1; }
    pthread_mutex_unlock(&rmu);
    if (!say) return;
    char b[512];
    int k = snprintf(b, sizeof b, "[池重叠] 嵌套 %llu 个（%llu KB，只认外层池）、部分重叠 %llu 个（交叠 %llu KB）；累计改答外层 %llu 次、两个外层池都盖住 %llu 次",
             (unsigned long long)nest_n, (unsigned long long)(nest_b >> 10), (unsigned long long)part_n, (unsigned long long)(part_b >> 10),
             (unsigned long long)atomic_load_explicit(&g_pool_redirect, memory_order_relaxed),
             (unsigned long long)atomic_load_explicit(&g_pool_part_hit, memory_order_relaxed));
    // 这次登记造成的那一对（内层 / 外层各自的起点、大小、登记它的游戏池对象，0 = 宿主自己登记的）：遗留池盖住新池时据此认出是哪两个
    if (in && out && k > 0 && (size_t)k < sizeof b)
        snprintf(b + k, sizeof b - (size_t)k, "；这次：内层 %p+%#llx（对象 %p）在外层 %p+%#llx（对象 %p）里", (const void *)in->mem, (unsigned long long)in->size, in->own,
                 (const void *)out->mem, (unsigned long long)out->size, out->own);
    nvn_plat_log(NVN_PLAT_LOG_INFO, "pool", b);
}
#define POOL_OV_SNAP(v) const uint64_t v##_nn = g_pool_ov.nest_n, v##_nb = g_pool_ov.nest_b, v##_pn = g_pool_ov.part_n, v##_pb = g_pool_ov.part_b
#define POOL_OV_SAY(v) pool_overlap_report(v##_nn, v##_nb, v##_pn, v##_pb, NULL, NULL)
static int pool_find_locked(uint64_t addr, uint64_t len, const uint8_t **mem, uint64_t *size) {
    int lo = 0, hi = g_npool - 1, cand = -1;
    while (lo <= hi) { int mid = (lo + hi) / 2; if ((uint64_t)(uintptr_t)g_pool[mid].mem <= addr) { cand = mid; lo = mid + 1; } else hi = mid - 1; }
    if (cand < 0) return 0;
    // Ranges may nest: a pool's storage can lie inside another pool's range. Walk back to the greatest start among
    // the outer pools (g_pool_inner == 0) that truly covers [addr, addr+len); an inner pool is never the answer —
    // its outer pool covers every access that fits it, so the same guest bytes always map to one shadow.
    // g_pool_maxend prunes entries that cannot reach addr at all (an inner pool's container has an earlier-or-equal start and reaches further).
    int hit = -1, skipped = 0;
    for (int j = cand; j >= 0; j--) {
        uint64_t jb = (uint64_t)(uintptr_t)g_pool[j].mem, jsz = g_pool[j].size;
        if (addr - jb <= jsz && len <= jsz - (addr - jb)) {
            if (!g_pool_inner[j]) { hit = j; break; }
            skipped = 1;
        }
        if (j == 0 || g_pool_maxend[j - 1] <= addr) break;
    }
    if (hit < 0) return 0;
    if (skipped) atomic_fetch_add_explicit(&g_pool_redirect, 1, memory_order_relaxed);
    if (g_pool_ov.part_n) {   // 有部分重叠的池时才多走几步：再往前还有外层池也盖住这一段，就是同一片字节两个池（计数，处理方式按读数再定）
        for (int j = hit - 1; j >= 0; j--) {
            uint64_t jb = (uint64_t)(uintptr_t)g_pool[j].mem, jsz = g_pool[j].size;
            if (!g_pool_inner[j] && addr - jb <= jsz && len <= jsz - (addr - jb)) { atomic_fetch_add_explicit(&g_pool_part_hit, 1, memory_order_relaxed); break; }
            if (j == 0 || g_pool_maxend[j - 1] <= addr) break;
        }
    }
    const int ci = hit;
    uint64_t b = (uint64_t)(uintptr_t)g_pool[ci].mem, sz = g_pool[ci].size;
    // Upper bound lim: where the binary search stops pointing at ci (see pool_memo for why no lower bound is kept).
    uint64_t lim = cand + 1 < g_npool ? (uint64_t)(uintptr_t)g_pool[cand + 1].mem : UINT64_MAX;
    if (mem) *mem = g_pool[ci].mem;
    if (size) *size = sz;
    const uint64_t ep = __atomic_load_n(&g_pool_epoch, __ATOMIC_RELAXED);
    if (__atomic_load_n(&g_pool_memo_on, __ATOMIC_RELAXED) > 0) {   // 备忘开着才记
        pool_tls *const t = pool_tls_cur();
        t->last = (pool_memo){b, sz, lim, ep};
        t->memo[t->put++ & (POOL_MEMO_N - 1)] = t->last;
        t->l2[pool_l2_slot(addr)] = t->last;   // 直接映射按查询地址的散列格记（不同长度 / 嵌套由 epoch + 区间 + 装得下判据兜住）
    }
    return 1;
}
#if defined(__ANDROID__) || defined(S2A_ANDROID_VK_BACKEND_NVN_VK)
int nvn_vk_buf_pre_enabled(void) __attribute__((weak));
void nvn_vk_buf_pre_pool_add(const void *, uint64_t, uint32_t) __attribute__((weak));
void nvn_vk_buf_pre_pool_invalidate(const void *, uint64_t) __attribute__((weak));
void nvn_vk_buf_pre_pool_del(const void *) __attribute__((weak));
#endif

static void pool_add(const void *own, const void *mem, uint64_t size, uint32_t flags, int typed) {
    (void)flags;
    (void)typed;
    if (!mem || !size) return;
    int pin = -1, pout = -1; pool_ent pair[2];
    pthread_mutex_lock(&g_mu);
    if (pool_reserve_locked()) {
        uint64_t b = (uint64_t)(uintptr_t)mem;
        int at = g_npool;
        for (int i = 0; i < g_npool; i++) if ((uint64_t)(uintptr_t)g_pool[i].mem > b) { at = i; break; }
        if (at != g_npool) memmove(&g_pool[at + 1], &g_pool[at], (size_t)(g_npool - at) * sizeof g_pool[0]);
        g_pool[at] = (__typeof__(g_pool[0])){mem, size, own};
        g_npool++;
        pool_maxend_recompute();
        // 新池成了内层（被别的池整段包住），或它包住了别的池：记下这一对，交给 [池重叠] 那行
        for (int j = 0; j < g_npool && pin < 0; j++) {
            if (j == at) continue;
            const uint64_t jb = (uint64_t)(uintptr_t)g_pool[j].mem, je = jb + g_pool[j].size;
            if (g_pool_inner[at] && jb <= b && je >= b + size) { pin = at; pout = j; }
            else if (g_pool_inner[j] && jb >= b && je <= b + size) { pin = j; pout = at; }
        }
        if (pin >= 0) { pair[0] = g_pool[pin]; pair[1] = g_pool[pout]; }
#if defined(__ANDROID__) || defined(S2A_ANDROID_VK_BACKEND_NVN_VK)
        if (nvn_vk_buf_pre_enabled && nvn_vk_buf_pre_enabled()) {
            nvn_vk_buf_pre_pool_invalidate(mem, size);
            if (typed && size > 4 * 1024 * 1024) {
                int overlap = 0;
                for (int i = 0; i < g_npool; ++i) {
                    if (i == at) continue;
                    const uint64_t other = (uintptr_t)g_pool[i].mem;
                    if (other >= b ? other - b < size : b - other < g_pool[i].size) {
                        overlap = 1;
                        break;
                    }
                }
                if (!overlap) nvn_vk_buf_pre_pool_add(mem, size, flags);
            }
        }
#endif
        __atomic_add_fetch(&g_pool_epoch, 1, __ATOMIC_RELEASE);
    }
    else { pthread_mutex_unlock(&g_mu); nvn_unimpl("limit", "pool_table_alloc_failed", mem); return; }
    POOL_OV_SNAP(ov);
    pthread_mutex_unlock(&g_mu);
    pool_overlap_report(ov_nn, ov_nb, ov_pn, ov_pb, pin >= 0 ? &pair[0] : NULL, pin >= 0 ? &pair[1] : NULL);
}
void nvn_be_pool_add(const void *mem, uint64_t size) { pool_add(NULL, mem, size, 0, 0); }
// 游戏的池（nvnMemoryPoolInitialize）按池对象登记、按对象注销（nvn_be_pool_del_obj）：同起点的两个池注销时不会删错那一条
void nvn_be_pool_add_obj(const void *obj, const void *mem, uint64_t size) { pool_add(obj, mem, size, 0, 0); }
#if defined(__ANDROID__) || defined(S2A_ANDROID_VK_BACKEND_NVN_VK)
void nvn_be_pool_add_typed(const void *obj, const void *mem, uint64_t size, uint32_t flags) { pool_add(obj, mem, size, flags, 1); }
#endif

// 池上伸出池尾的缓冲对象（D-6VG6，同 nvn_mtl.m nvn_be_pool_cover）：把这个池在本后端的登记扩到 [mem, mem + need)，越过池尾的访问落在池存储之后同一处内存（真机语义）。
//   原地加长这个池对象登记的那一条（obj 认条目，同起点的别的池不动），不另登记。池尾之后那段须整段映射着（mincore 每页都认），否则不扩、记一笔（读写会 SIGSEGV）
void nvn_be_pool_cover(const void *obj, const void *mem, uint64_t size, uint64_t need) {
    if (!mem || need <= size) return;
    uintptr_t pg = (uintptr_t)getpagesize(), a = ((uintptr_t)mem + size) & ~(pg - 1), e = ((uintptr_t)mem + need + pg - 1) & ~(pg - 1);
    for (uintptr_t p = a; p < e; p += pg) { unsigned char v[1]; if (mincore((void *)p, pg, (void *)v)) { nvn_unimpl("limit", "pool_cover_tail_unmapped", mem); return; } }
    pthread_mutex_lock(&g_mu);
    for (int i = 0; i < g_npool; i++) if (g_pool[i].own == obj && g_pool[i].mem == mem) {
        if (g_pool[i].size < need) {
            g_pool[i].size = need;
            pool_maxend_recompute();
            __atomic_add_fetch(&g_pool_epoch, 1, __ATOMIC_RELEASE);
#if defined(__ANDROID__) || defined(S2A_ANDROID_VK_BACKEND_NVN_VK)
            if (nvn_vk_buf_pre_pool_invalidate) nvn_vk_buf_pre_pool_invalidate(mem, need);
#endif
        }
        break; }
    POOL_OV_SNAP(ov);
    pthread_mutex_unlock(&g_mu);
    POOL_OV_SAY(ov);
}
// 注销：own 非空按池对象认（游戏池），空按起点认宿主自己登记的那条（只在 own 为空的条目里找，不会删到游戏池）
// 镜像 / 别名（rp_buf_pool_gone，安卓还有缓冲预建）按起点记、描述的是这批字节：同起点还有登记、且不比注销的这条短，就不拆
//   （拆早了，还活着的那个池的未落地 GPU 写和别名会跟着丢）。同起点短的那条整段在长的里面，按 4.6 是内层、从不作答，
//   镜像总是按同起点最长的那条开；剩下的最长不短于注销的这条，镜像就没有超出活池的部分。剩下的都更短才拆（留着会越过活池的末尾）。
static void pool_del(const void *own, const void *mem) {
    pthread_mutex_lock(&g_mu);
    int gone = 1, found = 0;
    for (int i = 0; i < g_npool; i++) if (g_pool[i].own == own && g_pool[i].mem == mem) {
        const uint64_t size = g_pool[i].size;
        found = 1;
        for (int k = 0; k < g_npool; k++) if (k != i && g_pool[k].mem == mem && g_pool[k].size >= size) { gone = 0; break; }
        memmove(&g_pool[i], &g_pool[i + 1], (size_t)(g_npool - i - 1) * sizeof g_pool[0]);
        g_npool--;
#if defined(__ANDROID__) || defined(S2A_ANDROID_VK_BACKEND_NVN_VK)
        if (gone && nvn_vk_buf_pre_pool_del) nvn_vk_buf_pre_pool_del(mem);
#endif
        pool_maxend_recompute();
        __atomic_add_fetch(&g_pool_epoch, 1, __ATOMIC_RELEASE);
        break; }
    if (!found) for (int k = 0; k < g_npool; k++) if (g_pool[k].mem == mem) { gone = 0; break; }   // 没登记过的对象注销：同起点还有活登记就不拆它的镜像
    pthread_mutex_unlock(&g_mu);
    if (gone) rp_buf_pool_gone(mem);
}
void nvn_be_pool_del(const void *mem) { pool_del(NULL, mem); }
void nvn_be_pool_del_obj(const void *obj, const void *mem) { pool_del(obj, mem); }
int nvn_be_addr(uint64_t addr, uint64_t len, void **buf, uint64_t *off) {
    const uint8_t *mem = NULL; uint64_t size = 0;
    pool_tls *const t = pool_tls_cur();
    int hit = pool_find_memo(t, addr, len, &mem, &size);
    if (!hit) {
        pthread_mutex_lock(&g_mu);
        hit = pool_find_locked(addr, len, &mem, &size);
        pthread_mutex_unlock(&g_mu);
    }
    if (hit) { if (buf) *buf = (void *)(uintptr_t)mem; if (off) *off = addr - (uint64_t)(uintptr_t)mem; }
    return hit;
}
int rp_pool_find(uint64_t addr, uint64_t len, const uint8_t **mem, uint64_t *size) {
    pool_tls *const t = pool_tls_cur();
    if (pool_find_memo(t, addr, len, mem, size)) return 1;
    pthread_mutex_lock(&g_mu);
    int hit = pool_find_locked(addr, len, mem, size);
    pthread_mutex_unlock(&g_mu);
    return hit;
}
// NULL 取池表代际；非空要求整份镜像的后备恰由一个池登记覆盖，含嵌套、同起点池在内的别名都不作证明。
uint64_t rp_pool_mirror_epoch(const uint8_t *mem, uint64_t size) {
    if (!mem) return __atomic_load_n(&g_pool_epoch, __ATOMIC_ACQUIRE);
    const uint64_t base = (uintptr_t)mem;
    if (size > UINT64_MAX - base || pthread_mutex_trylock(&g_mu)) return 0;
    int lo = 0, hi = g_npool;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if ((uintptr_t)g_pool[mid].mem < base) lo = mid + 1;
        else hi = mid;
    }
    const int unique = lo < g_npool && g_pool[lo].mem == mem && g_pool[lo].size == size &&
                       (lo == 0 || g_pool_maxend[lo - 1] <= base) &&
                       (lo + 1 == g_npool || (uintptr_t)g_pool[lo + 1].mem >= base + size);
    const uint64_t epoch = unique ? __atomic_load_n(&g_pool_epoch, __ATOMIC_RELAXED) : 0;
    pthread_mutex_unlock(&g_mu);
    return epoch;
}
int rp_pool_count(void) { pthread_mutex_lock(&g_mu); int n = g_npool; pthread_mutex_unlock(&g_mu); return n; }
// 前端先登记 CPU 范围再分配 GPU 窗口。取址刷新窗口代际，不改变帧录里 pool_ent 的二进制格式。
// 冷条目只占表项；地址是否真正用过由着色器写的访问位判定，不能靠线程的上一次取址猜。
// 返回非 0 = 这段已覆盖（rp_pool_ranges 每次按全部已登记的池现算），前端按线程记住、同池不再重复报，代际只在新池 / 池变大时动。
static _Atomic uint64_t g_address_epoch = 1;
int nvn_be_pool_addressed(const void *mem, uint64_t size) {
    if (!mem || !size) return 0;
    atomic_fetch_add_explicit(&g_address_epoch, 1, memory_order_release);
    return 1;
}

// ---------- 贴图：初始化只登记序号，建图在首次使用（nvn_mtl.m:2597 / :4113）----------
void rp_tex_pre_reg(const tex_t *t) __attribute__((weak));
static nvn_hmap g_tex_live; static int g_tex_live_inited;
static _Atomic uint64_t g_tex_init_n, g_tex_rel_n;
void nvn_be_tex_init(const tex_t *t) {
    if (!t->serial) return;
    atomic_fetch_add(&g_tex_init_n, 1);
    pthread_mutex_lock(&g_mu);
    if (!g_tex_live_inited) { nvn_hm_init(&g_tex_live, 8); g_tex_live_inited = 1; }
    nvn_hm_put(&g_tex_live, &t->serial, (void *)1);
    pthread_mutex_unlock(&g_mu);
    if (rp_tex_pre_reg) rp_tex_pre_reg(t);
}
void nvn_be_tex_release(tex_t *t) {
    if (!t || !t->serial) return;
    atomic_fetch_add(&g_tex_rel_n, 1);
    pthread_mutex_lock(&g_mu);
    if (g_tex_live_inited) nvn_hm_del(&g_tex_live, &t->serial);
    pthread_mutex_unlock(&g_mu);
    rp_res_tex_gone(t->serial);
}
int rp_tex_is_live(uint64_t serial) {
    if (!serial) return 0;
    pthread_mutex_lock(&g_mu);
    const int live = g_tex_live_inited && nvn_hm_get(&g_tex_live, &serial) != NULL;
    pthread_mutex_unlock(&g_mu);
    return live;
}
int rp_tex_pre_live_and_pool(uint64_t serial, uint64_t addr, uint64_t len) {
    if (!serial || !len) return 0;
    pthread_mutex_lock(&g_mu);
    const int ok = g_tex_live_inited && nvn_hm_get(&g_tex_live, &serial) != NULL &&
                   pool_find_locked(addr, len, NULL, NULL);
    pthread_mutex_unlock(&g_mu);
    return ok;
}
int rp_tex_live_n(void) { pthread_mutex_lock(&g_mu); int n = g_tex_live_inited ? (int)g_tex_live.n : 0; pthread_mutex_unlock(&g_mu); return n; }
void nvn_be_tex_counters(uint64_t *init, uint64_t *rel) { if (init) *init = atomic_load(&g_tex_init_n); if (rel) *rel = atomic_load(&g_tex_rel_n); }
void nvn_be_tex_tick(uint64_t frame) { (void)frame; }
int nvn_be_tex_from_gl(void *t, uint32_t gl_name) { (void)t; (void)gl_name; UN("tex_from_gl"); return 0; }
void nvn_be_xv_window_tex(uint64_t serial) { (void)serial; }   // 跨提交有效性账本随通道规划接

// ---------- 同步读贴图（ReadTexels） ----------
// 对齐 iOS（nvn_mtl.m 的 nvn_be_read_texels）：
// ① 游戏内存里就是内容（随包 / WriteTexels 或刷新写过 / 脏页追踪发现被 CPU 写过）：就地反交织，按调用方给的区域 / 行距 / 片距逐行拷进 dst；
//    不碰 GPU、不建宿主贴图，任何线程都能调。
// ② 内容归 GPU（渲染 / 拷贝 / 计算写过）：rt_gpu 从宿主贴图读回（一维 / 二维及其数组 / 立方体 / 三维，NVN_GPU_FMT_READBACK 的格式）。
// 别的（线性 / 稀疏 / 多重采样 / 缓冲贴图、没人写过的、读回不了的格式）照旧具名记账、不动 dst，不返回假结果。
int nvn_ft_written(const tex_t *t) __attribute__((weak));   // hle_nvn.c：脏页追踪（档案开关在它里面判），命中时它自己记 nvn_be_tex_cpu_written；没有它的构建当「没写过」
static int tex_content_in_guest_memory(const tex_t *t) {
    if (!t->mem) return 0;
    // 已被 GPU 写过：游戏内存里的字节比 GPU 写的旧，读出来是错的，留给读回路径（iOS 没有这条）。排在 nvn_ft_written 之前：它命中会把归属翻回 CPU
    if (nvn_be_tex_gpu_owned(t->serial)) return 0;
    return t->has_layout || rp_tex_cpu_written(t->serial) || (nvn_ft_written && nvn_ft_written(t));
}
#include "rp_read_texels.inc"   // ② 内容归 GPU 的读回（rt_gpu）
// 线性存储（LINEAR / LINEAR_RENDER_TARGET）的读回现在也接游戏线程与诊断读回：单级 2D 线性按行拷（move_linear），
//   GPU 写过的走 rt_gpu 拷出。开关保留为兼容接口，不再改变准入。
void nvn_be_read_texels_linear_gpu(int on) { (void)on; }
void nvn_be_read_texels(const tex_t *t, unsigned level, unsigned layer0, const NVNcopyRegion *r, uint8_t *dst, size_t row, size_t img) {
    if (!t || !r || !dst) { nvn_unimpl("be", "read_texels_bad_args", __builtin_return_address(0)); return; }
    int bw = 1, bh = 1, bpb = nvn_fmt_bpb(t->d.format, &bw, &bh);
    if (!bpb) { nvn_unimpl("fmt", "read_texels_unknown_format", t); return; }
    // 存储不是块线性的：多重采样 / 缓冲贴图 / 稀疏贴图（以及非单级 2D 的线性贴图）读不了，具名拒绝。
    //   单级 2D 的 LINEAR / LINEAR_RENDER_TARGET：内容在游戏内存里时由 nvn_deswizzle 的线性逐行拷贝读；
    //   内容只在 GPU 上时走 rt_gpu（拷出来就是按行排的，不经反交织）。真机 #3240 日志里「未接：be read_texels」就是这一族被整族拒掉。
    const uint32_t levels = t->d.levels ? t->d.levels : 1, layers = t->L.layers ? t->L.layers : 1;
    const int linear = (t->d.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)) != 0;
    const int linear_ok = linear && !(t->d.flags & NVN_TEXTURE_FLAGS_SPARSE) && t->d.target == NVN_TEXTURE_TARGET_2D &&
                          levels == 1 && layers == 1 && t->d.samples <= 1;
    if ((linear && !linear_ok) || (t->d.flags & NVN_TEXTURE_FLAGS_SPARSE) || t->d.samples > 1 || t->d.target == NVN_TEXTURE_TARGET_BUFFER) { UN("read_texels"); return; }
    // 区域按块折算（x / y 按块宽高除，宽高向上取整到块）。级、层、片、区域、行距、片距任一不成立都拒绝：不读存储之外的字节，
    // 也不写互相覆盖的输出（iOS 不查）。这些检查都是纯的，排在可能改归属的 nvn_ft_written 之前
    int is3d = t->d.target == NVN_TEXTURE_TARGET_3D;
    if (level >= levels || level >= 32 || r->xoffset < 0 || r->yoffset < 0 || r->zoffset < 0 || r->width <= 0 || r->height <= 0 || r->depth < 0) { nvn_unimpl("be", "read_texels_bad_region", t); return; }
    uint32_t lw = t->d.width >> level, lh = rp_tex_height(t) >> level, ld = is3d ? t->d.depth >> level : 1;
    if (!lw) lw = 1;
    if (!lh) lh = 1;
    if (!ld) ld = 1;
    // 下面的几何换算都用 64 位无符号算：宽高是调用方给的 int / uint32，加块宽减一不能回绕
    uint64_t lp = ((uint64_t)lw + (uint64_t)bw - 1) / (uint64_t)bw * (uint64_t)bpb, lr = ((uint64_t)lh + (uint64_t)bh - 1) / (uint64_t)bh;   // 这一级一行块的字节数 / 块行数
    uint64_t x0 = (uint64_t)(r->xoffset / bw) * (uint64_t)bpb, y0 = (uint64_t)(r->yoffset / bh);
    uint64_t wb = ((uint64_t)r->width + (uint64_t)bw - 1) / (uint64_t)bw * (uint64_t)bpb, hb = ((uint64_t)r->height + (uint64_t)bh - 1) / (uint64_t)bh;
    uint64_t nz = r->depth ? (uint64_t)r->depth : 1, zoff = (uint64_t)r->zoffset;
    if (x0 + wb > lp || y0 + hb > lr || (is3d ? zoff + nz > ld : (uint64_t)layer0 + zoff + nz > layers)) { nvn_unimpl("be", "read_texels_bad_region", t); return; }
    size_t ext = 0, ext_all = 0;   // 一片 / 全部输出占的字节范围：行距 / 片距得容得下一行 / 一片，且这个范围本身不回绕
    if (row < wb || __builtin_mul_overflow(hb - 1, row, &ext) || __builtin_add_overflow(ext, wb, &ext) ||
        (nz > 1 && (img < ext || __builtin_mul_overflow((size_t)(nz - 1), img, &ext_all) || __builtin_add_overflow(ext_all, ext, &ext_all)))) { nvn_unimpl("be", "read_texels_bad_stride", t); return; }
    if (!tex_content_in_guest_memory(t)) {
        if (nvn_be_tex_gpu_owned(t->serial)) rt_gpu(t, level, is3d ? (uint32_t)zoff : (uint32_t)(layer0 + zoff), (uint32_t)nz, r, wb, hb, bw, bh, lw, lh, dst, row, img);
        else UN("read_texels");   // 游戏内存里没有内容、GPU 也没写过：内容未定义，不猜
        return;
    }
    uint64_t need = 0;   // 一级（三维：整个体积）线性化后的字节数
    if (__builtin_mul_overflow((uint64_t)lp, (uint64_t)lr, &need) || (is3d && __builtin_mul_overflow(need, (uint64_t)ld, &need)) || need > SIZE_MAX) need = 0;
    uint8_t *lin = need ? malloc((size_t)need) : NULL;
    if (!lin) { nvn_unimpl("limit", "read_texels_alloc", t); return; }
    uint8_t *part = NULL; const uint8_t *store = rp_tex_src(t, &part);   // 存储伸出内存池时池外按 0，不越界读（rp_res.c）
    if (!store) { nvn_unimpl("limit", "read_texels_alloc", t); free(lin); return; }
    for (uint64_t z = 0; z < nz; z++) {
        if (!is3d || z == 0) {   // 二维 / 数组：一层一解；三维：一次解整级体积，各片都从这块里取
            if (nvn_deswizzle(&t->d, level, is3d ? 0 : (unsigned)(layer0 + zoff + z), store, lin, (size_t)lp)) { nvn_unimpl("tex", "deswizzle_failed", t); free(lin); free(part); return; }
        }
        const uint8_t *src = lin + (is3d ? (size_t)((zoff + z) * lp * lr) : 0);
        for (uint64_t y = 0; y < hb; y++) memcpy(dst + (size_t)z * img + (size_t)y * row, src + (y0 + y) * lp + x0, (size_t)wb);
    }
    free(lin); free(part);
}

// ---------- 程序（描述符池登记、贴图内容归属在 rp_res.c）----------
void nvn_be_prog_release(prog_t *p) { (void)p; }               // 还没有按程序的管线缓存：没有东西要释放
void nvn_be_shader_prefetch(const uint8_t key[8]) { (void)key; }   // 预取是提速手段，不影响正确性；着色器链接上后再接
// 程序设定阶段（ProgramSetShaders）= 这些阶段的组合快要画了：交给规范预热，把表里这对的配方提到前面建。
//   安卓 / 鸿蒙同库链进 gfx_plat 的强定义（nvk_gfx_canon_warm.inc）；没有规范预热的链接（苹果上的回放单测）用这里的空弱定义。
//   不用「弱声明 + 判空」：Mach-O 链接器对未定义的弱引用照样报 Undefined symbols（门禁 tex_gpu_land_test 12-16）
__attribute__((weak)) void nvk_gfx_canon_hint(const uint8_t (*keys)[8], int n) { (void)keys; (void)n; }
void nvn_be_pair_prefetch(const uint8_t (*keys)[8], int n) { nvk_gfx_canon_hint(keys, n); }
// 1 = 超过 1,024 条的间接计数多绘整段录一条 OP_MULTI_DRAW（rp_multi_draw 一次交后端）；设备没开 drawIndirectCount 时仍逐条录（rp_draw 报名跳过）
int nvn_be_multi_draw_range(void) { nvn_gpu_caps caps; nvn_gpu_caps_get(&caps); return (caps.caps & NVN_GPU_CAP_INDIRECT_COUNT) != 0; }
int nvn_be_buf_extent_consumer(void) { return 0; }             // 新回放按绑定范围和池镜像解析，未查询前端的活缓冲表

// ---------- 全局状态 ----------
static int g_depth_zero, g_origin_ll = 1; static uint64_t g_frame;
void nvn_be_set_depth_zero(int on) { g_depth_zero = on; }
void nvn_be_set_origin_lower_left(int on) { g_origin_ll = on; }
// 上屏翻转按被上屏窗口建时的原点（hle_nvn.c win_t.present_ll，同 nvn_mtl.m g_present_ll）；-1 = 没有窗口说过，跟当前原点
static int g_present_ll = -1;
void nvn_be_set_present_lower_left(int on) { g_present_ll = on; }
int rp_present_lower_left(void) { return g_present_ll >= 0 ? g_present_ll : g_origin_ll; }
// 帧号：游戏线程上屏时写（hle_nvn.c），回放线程交段时读（rp_frame → 逐帧 GPU 时间 rp_gpu_time.h、首用策略 rp_draw.c），relaxed 原子读写（#2348 复审）。
//   只要求读到一个完整的值，不要求和别的写有先后：回放落后于游戏线程时一段会记到下一帧，单帧 @gpu_ms 前后挪，累计值（梯子用的累计差）不受影响
void nvn_be_set_frame(uint64_t f) { __atomic_store_n(&g_frame, f, __ATOMIC_RELAXED); }
int rp_depth_zero(void) { return g_depth_zero; }
int rp_origin_lower_left(void) { return g_origin_ll; }
uint64_t rp_frame(void) { return __atomic_load_n(&g_frame, __ATOMIC_RELAXED); }

// ---------- 事件与跨队列等待见 rp_exec.c 的 rp_xqueue.inc ----------
uint64_t nvn_be_queue_fence(void *q) { (void)q; return nvn_be_last_fence(); }   // 只有一条队列
void nvn_be_xq2_queue_wait_sync(void *q, uint64_t fence) { (void)q; (void)fence; }

// ---------- 等完成 ----------
void nvn_be_finish(void) { uint64_t f = nvn_be_last_fence(); if (f) nvn_be_wait(f, 5000000000ull); }
void nvn_be_drain(void) { nvn_be_finish(); }

// ---------- 显示节拍：未接（上屏本身在 rp_present.c）----------
int nvn_be_link_active(void) { return 0; }
int nvn_be_link_wait_tick(int vsyncs, uint64_t timeout_ns) { (void)vsyncs; (void)timeout_ns; return 0; }
void nvn_be_ub_present(double iv_ms) { (void)iv_ms; }

// ---------- 会话 ----------
void nvn_be_begin_session(void) { (void)rp_draw_prewarm_c1(); }
int nvn_be_request_stop(void) { return 0; }
int nvn_be_drain_session(void) { nvn_be_finish(); return 0; }
void rp_exec_reset(void);
int nvn_be_shutdown_session(void) { rp_pool_stats_end(); rp_exec_reset(); rp_draw_reset(); rp_shader_reset(); rp_pass_reset(); rp_res_reset(); rp_buf_reset(); rp_state_reset(); return 0; }   // 上屏面由平台件摘（rp_present_set_surface）

// 长帧行在呈现线程作差，两个来源都按进程累计，读取不清零。
void nvn_be_create_stats(uint64_t *lib, uint64_t *pso) {
    if (lib) *lib = rp_shader_compiled_programs();
    if (pso) *pso = rp_sync_pipelines_created();
}
// 同一批现编各自花的墙钟（纳秒，进程累计）：程序现编算在 lib，管线建造算在 pso；口径与上面两个计数相同（预热 / 后台建不算）。
void nvn_be_create_ns(uint64_t *lib_ns, uint64_t *pso_ns) {
    if (lib_ns) *lib_ns = rp_shader_compile_ns();
    if (pso_ns) *pso_ns = rp_sync_pipelines_ns();
}
// 贴图上传字节 / 耗时（nvn_be_upload_bytes / nvn_be_upload_ns_take）在 rp_res.c，与上传账本放一起

// 逐帧 GPU 时间（#48 P8）：后端每段首尾时间戳给的时长按帧累计（rp_exec.c / rp_gpu_time.h）。没有读数（这一帧的段没做完、设备不支持时间戳、
//   段失败、没交段）报 -1，不报 0：前端只把 -1 当没有读数，0 会被档位梯子当成「GPU 忙 0%」
double nvn_be_gpu_ms(uint64_t f) { return rp_gpu_frame_ms(f); }

// ---------- Metal 侧诊断读数：新层没有对应账本，报 0 ----------
int nvn_be_gpu_span(uint64_t f, uint64_t *t0, uint64_t *t1) { (void)f; if (t0) *t0 = 0; if (t1) *t1 = 0; return 0; }
// 关键线程上从 MSL 源码现编的库（Metal 辅助着色器 / 直连层，nvn_helper.h）：新层不从 MSL 源码编，恒 0
void nvn_be_src_compile_stats(uint64_t *sub_n, uint64_t *sub_ns, uint64_t *all_n);
void nvn_be_src_compile_stats(uint64_t *sub_n, uint64_t *sub_ns, uint64_t *all_n) { if (sub_n) *sub_n = 0; if (sub_ns) *sub_ns = 0; if (all_n) *all_n = 0; }
void nvn_be_stats(uint64_t *passes, uint64_t *draws) { if (passes) *passes = 0; if (draws) *draws = 0; }
void nvn_be_args_stats(uint64_t *enc, uint64_t *reuse) { if (enc) *enc = 0; if (reuse) *reuse = 0; }
void nvn_be_use_stats(uint64_t *call, uint64_t *skip) { if (call) *call = 0; if (skip) *skip = 0; }
uint64_t nvn_be_ds_omit(void) { return 0; }
uint64_t nvn_be_drawable_ns_take(void) { return 0; }
void nvn_be_bw(uint64_t *load, uint64_t *store, uint64_t *full) { if (load) *load = 0; if (store) *store = 0; if (full) *full = 0; }
uint64_t nvn_be_udc_saved_bytes(void) { return 0; }
uint64_t nvn_be_upload_gpu_ns_take(void) { return 0; }
void nvn_be_vbuf_stats(uint64_t *resolve, uint64_t *reuse, uint64_t *set, uint64_t *skip) { if (resolve) *resolve = 0; if (reuse) *reuse = 0; if (set) *set = 0; if (skip) *skip = 0; }
void mtl_res_counts(uint32_t tick, const char *why) { (void)tick; (void)why; }
void mtl_res_snapshot(mtl_res_count *out) { if (out) memset(out, 0, sizeof *out); }
void bf_want_note(const char *key) { (void)key; }
// 前端每 300 帧交来一次常驻内存读数（hle_nvn.c dump_frame；宿主构建里编进这一段的才会调到）：打一行，别的不做
void nvn_be_mem_stat(unsigned long long frame, unsigned long long rss_mb) {
    char b[96]; snprintf(b, sizeof b, "第 %llu 帧：常驻内存 %llu MB", frame, rss_mb); nvn_plat_log(NVN_PLAT_LOG_INFO, "mem", b);
}

// ---------- 帧率目标、帧录放 ----------
int dm_fps_setting(void) __attribute__((weak));   // 宿主：玩家的帧率设置；宿主没给这个入口时按 60
int nvn_be_fps_target(void) { return dm_fps_setting && dm_fps_setting() == 30 ? 30 : 60; }
// 帧录（nvn_frec_on / nvn_frec_submit / nvn_frec_present）：本文件末尾的 rp_frec.inc

// 帧录对前端 / 运行时的引用都是弱的（只编回放核一部分的宿主单测不链它们，录时缺了报红、不录那一份）：
// 弱引用 s2a_source_pin_key   // rp_frec.inc 载回源快照逐条 pin（#331）；宿主单测不链接 hle 时为空
// 弱引用 s2a_source_pin_key（帧回放载回源快照逐条 pin，rp_frec.inc）
#include "rp_frec.inc"   // 帧录：要读本文件的池表与全局开关

// 窗口表与池表各有一把锁。先拍窗口，再在池锁内取交集；中间有重建则拒绝混用新旧窗口。
// NVN2 的池地址就是后备地址；NVN1 的虚拟池可能横跨多个已登记的物理区间。
int rp_pool_ranges(struct rp_pool_range *out, int cap, uint64_t *epoch) {
    if (!out || cap < 1 || !epoch) return -1;
    uint64_t seen = atomic_load_explicit(&g_address_epoch, memory_order_acquire);
    uint64_t before = __atomic_load_n(&g_pool_epoch, __ATOMIC_ACQUIRE);
    uint64_t *windows = calloc((size_t)cap + 1, 3 * sizeof *windows);
    if (!windows) return -1;
    int nw = nvn_gva_snapshot ? nvn_gva_snapshot(windows, cap + 1) : 0;
    pthread_mutex_lock(&g_mu);
    int count = 0;
    unsigned char *mapped = calloc((size_t)g_npool + 1, 1);
    if (!mapped || nw < 0 || nw > cap || before != __atomic_load_n(&g_pool_epoch, __ATOMIC_ACQUIRE) ||
        seen != atomic_load_explicit(&g_address_epoch, memory_order_acquire)) goto bad;
    for (int s = 0; s < nw; s++) {
        uint64_t g = windows[s*3], a = windows[s*3+1], n = windows[s*3+2];
        if (!a || !n) continue;
        if (n > UINT64_MAX-a || n > UINT64_MAX-g) goto bad;
        int lo = 0, hi = g_npool;
        while (lo < hi) {
            int mid = lo + (hi-lo)/2;
            if (g_pool_maxend[mid] <= a) lo = mid+1; else hi = mid;
        }
        for (int i = lo; i < g_npool && (uintptr_t)g_pool[i].mem < a+n; i++) {
            uint64_t base = (uintptr_t)g_pool[i].mem;
            if (g_pool[i].size > UINT64_MAX-base) goto bad;
            uint64_t x = base > a ? base : a, y = base + g_pool[i].size;
            if (y > a+n) y = a+n;
            if (x >= y) continue;
            if (count == cap) goto bad;
            mapped[i] = 1;
            out[count++] = (struct rp_pool_range){g+(x-a), x, y-x};
        }
    }
    for (int i = 0; i < g_npool; i++) if (!mapped[i]) {
        uint64_t a = (uintptr_t)g_pool[i].mem;
        if (count == cap || g_pool[i].size > UINT64_MAX-a) goto bad;
        out[count++] = (struct rp_pool_range){a, a, g_pool[i].size};
    }
    *epoch = before;
    goto done;
bad:
    count = -1;
done:
    pthread_mutex_unlock(&g_mu);
    free(mapped); free(windows);
    return count;
}
