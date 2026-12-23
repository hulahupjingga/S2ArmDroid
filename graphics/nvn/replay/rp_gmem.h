// SPDX-License-Identifier: Apache-2.0
// 只由 rp_draw.c 包含。NVN_RB_GMEM / GMEML 回放沿用 GlobalToStorage 的二分查表和冷热协议。
// 表、访问位、写日志位、命中的数据在同一个 SSBO 内。差值指向表内偏移，绝不把 CPU 地址当 GPU 指针。
// 共享缓冲按提交轮换，栅栏完成前既不读反馈也不改写。所有状态只在提交线程触碰；唯一例外是写回回调 gm_writeback
// （完成回调线程，在栅栏发布之前跑：这期间 gm_take 不会把本槽交给提交线程改写），它只读槽、计数走原子。
#pragma once

enum {
    GM_ENTRIES = 1 << 13, GM_WORDS = 8, GM_TABLE = GM_ENTRIES * GM_WORDS * 4,
    GM_LOG = GM_TABLE + GM_ENTRIES / 8, GM_LOG_BYTES = GM_ENTRIES / 8,
    GM_HEADER = GM_LOG + GM_LOG_BYTES, GM_PIECE_MAX = 32 << 20, GM_SLOTS = 4, GM_SLOTS_MAX = 8
};
struct gm_piece {
    struct rp_pool_range r;
    uint32_t offset;
    uint8_t unarmed;
    uint8_t refresh;   // MS 预绑定借用的在途片，后继读必须重取，不影响 CPU 写保护判定
    uint8_t inherit;   // 内容已从上一槽按 GPU 拷来（gm_inherit），首次同步按页补脏，不整片重取
    uint64_t seen;
};
struct gm_slot {
    nvn_gpu_buf buf;
    uint64_t capacity, used, fence, sub, epoch, dirty, cpu_gen, buf_gen, mapping, wmark;   // wmark：上次同步完的写入记号（rp_write_mark，只给计数用）
    uint64_t wb_sub;   // 已经给哪一次提交挂过写回回调（同一次提交只挂一条）
    int count, unarmed;
    struct gm_piece *pieces;
};
static struct gm_slot gm_slots[GM_SLOTS_MAX], *gm_current;
static int gm_nslots = GM_SLOTS;   // 在用的槽数：起步 4 个，全被本次提交占着时 gm_grow 加到至多 GM_SLOTS_MAX
static struct gm_piece *gm_history;
static int gm_count;
static uint64_t gm_serial;
// 每次池表同步都要的两块临时内存（池范围清单 192 KB、按段取游戏内存的中转），跨调用复用：
// 这么大的块 malloc / free 每次都直接 mmap / prctl / munmap（Android scudo 大块分配），回放线程上剖面约占 9%。
static struct rp_pool_range *gm_ranges;
static void *gm_tmp;
static size_t gm_tmp_cap;
static void *gm_scratch(size_t n) {
    if (n > gm_tmp_cap) {
        void *p = realloc(gm_tmp, n);
        if (!p) return NULL;
        gm_tmp = p; gm_tmp_cap = n;
    }
    return gm_tmp;
}

static void gm_reset(void) {
    for (int i = 0; i < GM_SLOTS_MAX; i++) {
        if (gm_slots[i].buf) nvn_gpu_buf_release(gm_slots[i].buf, NULL, NULL);
        free(gm_slots[i].pieces);
    }
    memset(gm_slots, 0, sizeof gm_slots); gm_nslots = GM_SLOTS;
    free(gm_history); gm_history = NULL; gm_count = 0; gm_current = NULL; gm_serial = 0;
    free(gm_ranges); gm_ranges = NULL;
    free(gm_tmp); gm_tmp = NULL; gm_tmp_cap = 0;
}

static int gm_order(const void *a, const void *b) {
    const struct rp_pool_range *x = a, *y = b;
    if (x->guest != y->guest) return x->guest < y->guest ? -1 : 1;
    return x->bytes == y->bytes ? 0 : (x->bytes > y->bytes ? -1 : 1);
}
static int gm_same(const struct rp_pool_range *a, const struct rp_pool_range *b) {
    return a->guest == b->guest && a->cpu == b->cpu && a->bytes == b->bytes;
}

// 按实际地址复用热度，不跨池复用数据。大池切开，避免一次标量读取拖进数百 MiB。
// 向量读取最宽 16 字节，只能在自然边界切分；表放不下就增大粒度重算，禁止截断。
// 热数据合在一块共享缓冲里、按一个存储缓冲绑定交给着色器：总量上限就是设备的两条硬上限（描述符范围 maxStorageBufferRange、单次分配
//   maxMemoryAllocationSize，nvn_gpu_caps 的 max_ssbo_range / max_buf_bytes）取小，不另设固定预算。原先另卡 32 MiB（GM_LIMIT）：
//   一款大型 3D 游戏进局热数据 35–65 MB，超了就整笔跳过用裸全局内存的绘制 / 派发（一局 6501 笔，曝光归约、体积雾等输出一直是 0，整屏发白）。
//   GM_PIECE_MAX 只管单块粒度（切块步长上限、写回时单块长度核对），与总量无关
static uint64_t gm_budget(const nvn_gpu_caps *caps) {
    const uint64_t a = caps->max_ssbo_range, b = caps->max_buf_bytes;
    return a && b ? (a < b ? a : b) : a ? a : b;
}
static int gm_plan(struct gm_slot *s, struct rp_pool_range *p, int n, uint64_t limit) {
    qsort(p, (size_t)n, sizeof *p, gm_order);
    for (uint64_t step = 64u << 10; step <= GM_PIECE_MAX; step *= 2) {
        int j = 0, k = 0;
        uint64_t end = 0, used = GM_HEADER;
        for (int i = 0; i < n && j < GM_ENTRIES; i++) {
            uint64_t a = p[i].guest, hi = a + p[i].bytes;
            if (!a || hi < a || (a | p[i].cpu | hi) & 15u) return 0;
            if (a < end) a = end;
            while (a < hi && j < GM_ENTRIES) {
                uint64_t size = hi - a < step ? hi - a : step;
                if (++j == GM_ENTRIES) break;
                struct gm_piece *v = &s->pieces[j];
                *v = (struct gm_piece){.r = {a, p[i].cpu + (a-p[i].guest), size}};
                while (k < gm_count && gm_history[k+1].r.guest < a) k++;
                if (k < gm_count && gm_same(&gm_history[k+1].r, &v->r)) v->seen = gm_history[k+1].seen;
                // 只带着色器实际访问过的块，避免预读无关池或空洞。超过预算不能交一张假装完整的表。
                if (v->seen && gm_serial-v->seen <= 12) {
                    v->offset = (uint32_t)used;
                    used += size;
                }
                a += size;
            }
            end = a;
        }
        if (j < GM_ENTRIES) {
            if (used > limit) return 0;
            s->count = j; s->used = used;
            return 1;
        }
    }
    return 0;
}

static void gm_table(struct gm_slot *s, uint32_t *table) {
    memset(table, 0, GM_HEADER);
    table[4] = GM_TABLE;
    for (int i = 1; i < GM_ENTRIES; i++) {
        uint32_t *b = table + i * GM_WORDS;
        if (i > s->count) { b[0] = b[1] = UINT32_MAX; continue; }
        const struct gm_piece *v = &s->pieces[i];
        uint64_t start = v->r.guest, end = start + v->r.bytes;
        // 冷条目 end=start，差值字段存真实末端。热条目的差值要按无符号 64 位回绕。
        uint64_t stop = v->offset ? end : start, delta = v->offset ? v->offset - start : end;
        memcpy(b, &start, 8); memcpy(b+2, &stop, 8); memcpy(b+4, &delta, 8);
        b[7] = (uint32_t)i;   // 位号加一，0 保留给无效条目。提示为 0 强制走精确二分。
    }
}

// 只消费已完成提交的位图。旧表是不可变快照；同一地址重建池时也只能命中热度，内容总要重新同步。
// avoid：尽量不选它（上一槽，新槽要从它继承内容，原地继承做不到）；别的都不空才退回它。
// 槽全在飞时等谁：只等栅栏小于本次提交栅栏（cur = rp_sub_fence()）的槽里最小的那个——那些已交出去，等得到；
//   栅栏等于 cur 的槽被本次提交占着（本次建的表，或本次从它继承、拷贝要读它：gm_inherit 把上一槽的栅栏改成本次的，提交号却还是旧的），
//   本次没交出去之前等不得（会自锁），所以按栅栏判、不按提交号判。全被本次占着返回 0，由 gm_grow 加槽。
//   vivo 12-21：一次提交换了三回池纪元，本次三槽 + 被继承的上一槽（提交号 47615、栅栏已是本次的）占满四个，按提交号判去等它，等不到、整笔跳过
static uint64_t gm_wait_fence(uint64_t cur) {
    uint64_t f = 0;
    for (int i = 0; i < gm_nslots; i++) {
        const struct gm_slot *s = &gm_slots[i];
        if (s->fence && s->fence < cur && (!f || s->fence < f)) f = s->fence;
    }
    return f;
}
// 加一个槽（全零：没缓冲、没片表，gm_prepare 照首次建）；到 GM_SLOTS_MAX 返回 NULL，照旧具名跳过
static struct gm_slot *gm_grow(void) { return gm_nslots < GM_SLOTS_MAX ? &gm_slots[gm_nslots++] : NULL; }
static struct gm_slot *gm_take(const struct gm_slot *avoid) {
    struct gm_slot *free_slot = NULL, *fallback = NULL;
    for (int i = 0; i < gm_nslots; i++) {
        struct gm_slot *s = &gm_slots[i];
        if (s->fence && !rp_fence_done(s->fence)) continue;
        if (s == avoid) { if (!fallback) fallback = s; }
        else if (!free_slot) free_slot = s;
        if (!s->fence) continue;
        const uint8_t *bits = nvn_gpu_buf_cpu(s->buf) + GM_TABLE;
        int k = 0;
        for (int j = 1; j <= s->count; j++) {
            if (!(bits[(j-1)/8] & (1u << ((j-1)%8)))) continue;
            while (k < gm_count && gm_history[k+1].r.guest < s->pieces[j].r.guest) k++;
            if (k < gm_count && gm_same(&gm_history[k+1].r, &s->pieces[j].r)) gm_history[k+1].seen = gm_serial;
        }
        s->fence = 0;
    }
    return free_slot ? free_slot : fallback;
}

// 计数：每 5 秒一行。整片 = 首次 / 未布防 / 映射变；按页 = 只拷脏页与回放自写的页（并成连续段）；
// 「旧判法会整片拷」= 全局写代号或缓冲代号变了但本片没有脏页 / 自写页，旧代码会整片重拷、现在跳过的片与字节。
enum { GMW_PIECE, GMW_PAGE, GMW_BYTES, GMW_SKIP, GMW_BLIND, GMW_GONE, GMW_N };
static _Atomic uint64_t gmw[GMW_N];   // 写回：片 / 落页 / 落字节 / CPU 写过跳过的页 / 盲拷片 / 池已退役的片（完成回调 gm_writeback 累加，gms_flush 读走）
enum { GMS_CALL, GMS_EVAL, GMS_FULL, GMS_FULL_B, GMS_RUN, GMS_RUN_B, GMS_OLD, GMS_OLD_B, GMS_GPU, GMS_GPU_B,
       GMS_F_FIRST, GMS_F_UNARMED, GMS_F_MAP, GMS_F_UNREL, GMS_INH, GMS_INH_B, GMS_INH_CP, GMS_N };
static uint64_t gms[GMS_N], gms_at;
static void gms_flush(void) {
    const uint64_t now = rp_fu_now();
    if (!gms_at) { gms_at = now; return; }
    if (now - gms_at < 5000000000ull) return;
    char b[480];
    snprintf(b, sizeof b, "池表同步 %.1f 秒：调用 %llu 次、看片 %llu 次；整片拷 %llu 次 %.1f MB，按页拷 %llu 段 %.1f MB；"
             "旧判法会整片拷、现在跳过 %llu 片 %.1f MB；GPU 在途拷 %llu 次 %.1f MB；整片原因 首次 %llu 未布防 %llu 映射变 %llu 跟踪不可靠 %llu；"
             "新槽继承 %llu 片 %.1f MB（%llu 次 GPU 拷）", (double)(now - gms_at) / 1e9,
             (unsigned long long)gms[GMS_CALL], (unsigned long long)gms[GMS_EVAL], (unsigned long long)gms[GMS_FULL], (double)gms[GMS_FULL_B] / 1048576.0,
             (unsigned long long)gms[GMS_RUN], (double)gms[GMS_RUN_B] / 1048576.0, (unsigned long long)gms[GMS_OLD], (double)gms[GMS_OLD_B] / 1048576.0,
             (unsigned long long)gms[GMS_GPU], (double)gms[GMS_GPU_B] / 1048576.0,
             (unsigned long long)gms[GMS_F_FIRST], (unsigned long long)gms[GMS_F_UNARMED], (unsigned long long)gms[GMS_F_MAP], (unsigned long long)gms[GMS_F_UNREL],
             (unsigned long long)gms[GMS_INH], (double)gms[GMS_INH_B] / 1048576.0, (unsigned long long)gms[GMS_INH_CP]);
    nvn_plat_log(NVN_PLAT_LOG_INFO, "draw", b);
    uint64_t w[GMW_N]; int any = 0;
    for (int k = 0; k < GMW_N; k++) { w[k] = atomic_exchange_explicit(&gmw[k], 0, memory_order_relaxed); any |= w[k] != 0; }
    if (any) {
        snprintf(b, sizeof b, "池表写回 %.1f 秒：片 %llu、落 %llu 段 %.1f MB、CPU 同步后写过跳过 %llu 页、未布防整片比对 %llu 片、池已退役 %llu 片",
                 (double)(now - gms_at) / 1e9, (unsigned long long)w[GMW_PIECE], (unsigned long long)w[GMW_PAGE], (double)w[GMW_BYTES] / 1048576.0,
                 (unsigned long long)w[GMW_SKIP], (unsigned long long)w[GMW_BLIND], (unsigned long long)w[GMW_GONE]);
        nvn_plat_log(NVN_PLAT_LOG_INFO, "draw", b);
    }
    memset(gms, 0, sizeof gms); gms_at = now;
}

// 片 [a, a+size) 按页（ps 为 2 的幂）切，dirty(lo, n) 为真的页并成连续段写进 rlo/rhi（首尾页截到片内）。
// 返回段数；超过 max 段返回 -1（调用方退整片）。纯函数，单测 graphics/nvn/tests/gm_dirty_runs_test.py。
typedef int (*gm_dirty_fn)(uint64_t lo, uint64_t n, const void *ctx);
static int gm_dirty_runs(uint64_t a, uint64_t size, uint64_t ps, gm_dirty_fn dirty, const void *ctx, uint64_t *rlo, uint64_t *rhi, int max) {
    const uint64_t end = a + size;
    uint64_t run_lo = 0; int on = 0, nr = 0;
    for (uint64_t pg = a & ~(ps - 1); pg < end; pg += ps) {
        const uint64_t lo = pg < a ? a : pg, hi = pg + ps > end ? end : pg + ps;
        const int d = dirty(lo, hi - lo, ctx) != 0;
        if (d && !on) { run_lo = lo; on = 1; }
        if (on && (!d || hi == end)) {
            if (nr == max) return -1;
            rlo[nr] = run_lo; rhi[nr] = d ? hi : lo; nr++; on = 0;
        }
    }
    return nr;
}
struct gm_dirty_ctx { uint64_t stamp, wmark; };
static int gm_page_dirty(uint64_t lo, uint64_t n, const void *ctx) {
    const struct gm_dirty_ctx *x = ctx;
    return nvn_dirty_since((const void *)(uintptr_t)lo, (size_t)n, x->stamp) || rp_write_touched(x->wmark, lo, n);
}

// 把游戏内存 [lo, hi)（在片 v 内）安全取快照，录成对本片表内偏移的有序更新。
static const char *gm_copy_run(nvn_gpu_cmd c, struct gm_slot *s, const struct gm_piece *v, uint64_t lo, uint64_t hi, int *flushed) {
    const uint64_t n = hi - lo;
    void *tmp = gm_scratch((size_t)n);
    if (!tmp || !rp_cpu_peek((const void *)(uintptr_t)lo, tmp, (size_t)n)) return "pool_map_cpu_unreadable";
    if (!*flushed) { rp_pass_flush(c); *flushed = 1; }
    nvn_gpu_buf_write(c, s->buf, v->offset + (lo - v->r.cpu), tmp, n);
    return NULL;
}

static const char *gm_sync(nvn_gpu_cmd c, struct gm_slot *s, int first) {
    uint64_t dirty = nvn_dirty_now(), mapping = nvn_dirty_mapping_generation();
    uint64_t gen = rp_buf_epoch(), cpu_gen = rp_cpu_write_gen;
    const uint64_t wmark = rp_write_mark();
    gms[GMS_CALL]++; gms_flush();
    if (!first && !s->unarmed && dirty == s->dirty && mapping == s->mapping && gen == s->buf_gen &&
        cpu_gen == s->cpu_gen && !nvn_dirty_tracking_unreliable()) return NULL;
    int unarmed = 0, deferred = 0;
    for (int j = 1; j <= s->count; j++) {
        struct gm_piece *v = &s->pieces[j];
        if (!v->offset) continue;
        uint64_t a = v->r.cpu, size = v->r.bytes;
        if (!rp_pool_find(a, size, NULL, NULL)) return "pool_map_range_retired";
        const void *src = (const void *)(uintptr_t)a;
        // 有未落地的 GPU 写时，从原镜像按命令顺序拷；否则只读这一片，不为裸读取另建整池镜像。
        if (rp_buf_gpu_pending(a, size)) {
            if (!first && !v->unarmed && gen == s->buf_gen && cpu_gen == s->cpu_gen && mapping == s->mapping &&
                !nvn_dirty_since(src, size, s->dirty)) continue;
            gms[GMS_GPU]++; gms[GMS_GPU_B] += size;
            nvn_gpu_buf buf; uint64_t off;
            rp_pass_flush(c);
            if (!rp_buf_resolve(c, a, size, &buf, &off) || (off & 3)) return "pool_map_gpu_unresolved";
            // 预绑定时还没执行 TS，不能把登记时的代号当作已同步。下次使用（含撤销本笔后）重取这一片。
            v->refresh = rp_mesh_defer_copy((nvn_gpu_buf_copy){buf, off, s->buf, v->offset, size});
            if (v->refresh) deferred = 1;
            else nvn_gpu_copy_buf(c, buf, off, s->buf, v->offset, size);
            v->unarmed = 0;
        } else {
            // 游戏内存这一片只有三种来源会变：游戏写（写跟踪）、GPU 写落地（落地的 memcpy 同样触发写跟踪；未跟踪的池
            // 在下面 nvn_dirty_protect_armed 处判成未布防、每次整片取）、回放自己在 CPU 上写（rp_write_note 区间日志）。
            // 所以按页判：只拷脏页和回放自写过的页。全局代号 rp_cpu_write_gen / rp_buf_epoch 任何一处写或换帧都会变，
            // 拿它们判会让每次计算派发都把所有热片整片重拷（安卓提交线程剖面 gm_sync 占 34.65%），这里不再用。
            gms[GMS_EVAL]++;
            // 先定要拷的段，再整片重新布防，最后才读：布防之后的写一定落进下一轮的脏页（与原先「先布防后取快照」同序），
            // 读在布防前会漏掉「已解保护的脏页在读完、布防前又被写」的那一笔。段太多（> GM_RUNS）退整片。
            enum { GM_RUNS = 32 };
            uint64_t rlo[GM_RUNS], rhi[GM_RUNS]; int nr = 0;
            // 继承来的片（gm_inherit）内容是上一槽最后一次同步时的样子、戳也随之继承：按非首次判，只补脏页
            const int pf = first && !v->inherit, unrel = nvn_dirty_tracking_unreliable();
            int full = pf || v->refresh || v->unarmed || mapping != s->mapping || unrel;
            if (full) { gms[GMS_F_FIRST] += pf; gms[GMS_F_UNARMED] += v->unarmed != 0 && !pf; gms[GMS_F_MAP] += mapping != s->mapping && !pf; gms[GMS_F_UNREL] += unrel && !pf; }
            if (!full) {
                const struct gm_dirty_ctx x = {s->dirty, s->wmark};
                nr = gm_dirty_runs(a, size, nvn_dirty_page_size(), gm_page_dirty, &x, rlo, rhi, GM_RUNS);
                if (nr < 0) { full = 1; nr = 0; }
                if (!full && !nr) {
                    if (cpu_gen != s->cpu_gen || gen != s->buf_gen) { gms[GMS_OLD]++; gms[GMS_OLD_B] += size; }
                    continue;   // 本片一页没变：保护仍在，不重新布防
                }
            }
            // 只有重新保护过的页才保证后续写入推进脏页代号。未跟踪、并发解保护或缺少钩子时，
            // 下一笔仍需取新快照，不能因为没有脏页就复用这一片。布防总按整片。
            v->refresh = 0;
            v->unarmed = !nvn_dirty_protect_armed || !nvn_dirty_protect_armed(src, (size_t)size);
            unarmed |= v->unarmed;
            if (pf) {
                gms[GMS_FULL]++; gms[GMS_FULL_B] += size;
                if (!rp_cpu_peek(src, nvn_gpu_buf_cpu(s->buf)+v->offset, size)) return "pool_map_cpu_unreadable";
                continue;
            }
            // 同一提交内已经有命令在读它，不能再直写。先安全取快照，再录有序更新。
            int flushed = 0;
            if (full) { rlo[0] = a; rhi[0] = a + size; nr = 1; gms[GMS_FULL]++; gms[GMS_FULL_B] += size; }
            else for (int k = 0; k < nr; k++) { gms[GMS_RUN]++; gms[GMS_RUN_B] += rhi[k] - rlo[k]; }
            for (int k = 0; k < nr; k++) {
                const char *why = gm_copy_run(c, s, v, rlo[k], rhi[k], &flushed);
                if (why) return why;
            }
        }
    }
    s->unarmed = unarmed; s->dirty = dirty; s->mapping = mapping; s->buf_gen = deferred ? 0 : gen; s->cpu_gen = cpu_gen; s->wmark = wmark;
    return NULL;
}

// 新槽从上一槽继承：两槽里范围相同（guest / cpu / 字节都同）的热片，用 GPU 从上一槽拷到新槽，
// 新槽的戳（脏页 / 写入记号 / 映射 / 代号）取上一槽最后一次同步时的值，首次同步对这些片只补脏页。
// 每换一次提交就把所有热片整片从游戏内存重取一遍，是池表同步剩下的大头。
// 片按地址顺序紧挨着排（gm_plan），两边都连续的继承片并成一次拷贝，少打屏障。片 16 字节对齐，满足 copy_buf 的 4 字节要求。
// 上一槽的栅栏延到本次提交：拷贝在本次提交里，GPU 读完前 gm_take 不能把上一槽拿去 CPU 改写。
static int gm_inherit(nvn_gpu_cmd c, struct gm_slot *s, struct gm_slot *prev) {
    if (!prev || prev == s || !prev->buf || !prev->pieces || !prev->count) return 0;
    int n = 0, k = 1, flushed = 0;
    uint64_t rs = 0, rd = 0, rl = 0;
    for (int j = 1; j <= s->count; j++) {
        struct gm_piece *v = &s->pieces[j];
        if (!v->offset) continue;
        while (k <= prev->count && prev->pieces[k].r.guest < v->r.guest) k++;
        if (k > prev->count) break;
        const struct gm_piece *pv = &prev->pieces[k];
        if (!pv->offset || pv->refresh || !gm_same(&pv->r, &v->r)) continue;
        v->inherit = 1; v->unarmed = pv->unarmed; n++;
        gms[GMS_INH]++; gms[GMS_INH_B] += v->r.bytes;
        if (rl && rs + rl == pv->offset && rd + rl == v->offset) { rl += v->r.bytes; continue; }
        if (rl) { if (!flushed) { rp_pass_flush(c); flushed = 1; } nvn_gpu_copy_buf(c, prev->buf, rs, s->buf, rd, rl); gms[GMS_INH_CP]++; }
        rs = pv->offset; rd = v->offset; rl = v->r.bytes;
    }
    if (rl) { if (!flushed) rp_pass_flush(c); nvn_gpu_copy_buf(c, prev->buf, rs, s->buf, rd, rl); gms[GMS_INH_CP]++; }
    if (n) {
        s->dirty = prev->dirty; s->wmark = prev->wmark; s->mapping = prev->mapping; s->buf_gen = prev->buf_gen; s->cpu_gen = prev->cpu_gen;
        prev->fence = s->fence;
    }
    return n;
}


// 本次提交做完（完成回调线程，栅栏发布之前：gm_take 要等栅栏，回调跑完之前本槽不会被改写）后，按写日志位把 GPU 写过的池片写回游戏内存。
// 写日志是池表 SSBO 里访问位图后的一段位图（绑定偏移 1），每位对应一个片号，由着色器的 Store / 原子置位。
// 写回的目的地是片的宿主地址 r.cpu（同 gm_sync 读的那一处）；r.guest 是 GPU 地址，只用于着色器查表。
// 位只说「这一片 GPU 写过」，不说写了哪几个字节，一片可以有几十 MB。所以按页落：
//   - 同步之后 CPU 没写过的页（脏页戳 s->dirty 之后没脏）：游戏内存这页仍是上传时的内容，和镜像不同的字节只能是 GPU 写的，
//     先比再拷，相同的页不拷（拷了会把整页标脏、下一次同步白传一遍）；
//   - 同步之后 CPU 写过的页：分不出哪些字节是谁写的，整页拷会把游戏刚写的数据倒回旧值。跳过不落，计数并具名打前几条；
//   - 片未布防 / 跟踪不可靠：脏页戳不可信，只能整片比对后拷（计数为盲拷）。
// 读写游戏内存都经 rp_rw 别名：完成回调里同页可能还有别的回写没落地（sub_release 已开 rp_rw_scope）。
int nvn_gpu_buf_invalidate_cpu(nvn_gpu_buf b, uint64_t offset, uint64_t bytes) __attribute__((weak));
static void gm_wb_span(const uint8_t *src, uint64_t lo, uint64_t n) {
    const void *g = rp_rw_ptr((void *)(uintptr_t)lo, (size_t)n);
    if (!memcmp(g, src, (size_t)n)) return;
    rp_rw_copy((void *)(uintptr_t)lo, src, (size_t)n);
    atomic_fetch_add_explicit(&gmw[GMW_PAGE], 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&gmw[GMW_BYTES], n, memory_order_relaxed);
}
static void gm_writeback(void *arg, int ok) {
    struct gm_slot *s = (struct gm_slot *)arg;
    if (!ok || !s || !s->buf || !s->pieces) return;
    if (nvn_gpu_buf_invalidate_cpu && !nvn_gpu_buf_invalidate_cpu(s->buf, 0, s->used)) return;
    const uint8_t *cpu = nvn_gpu_buf_cpu(s->buf);
    if (!cpu) return;
    const uint64_t ps = nvn_dirty_page_size();
    const int unrel = nvn_dirty_tracking_unreliable();
    for (int i = 1; i <= s->count; i++) {
        if (!(cpu[GM_LOG + (i >> 3)] & (1u << (i & 7)))) continue;
        const struct gm_piece *v = &s->pieces[i];
        if (!v->offset || !v->r.bytes || v->r.bytes > GM_PIECE_MAX) continue;
        const uint64_t a = v->r.cpu, end = a + v->r.bytes;
        if (!rp_pool_find(a, v->r.bytes, NULL, NULL)) {   // 池在提交期间退役：不写已还给系统的地址
            atomic_fetch_add_explicit(&gmw[GMW_GONE], 1, memory_order_relaxed);
            continue;
        }
        atomic_fetch_add_explicit(&gmw[GMW_PIECE], 1, memory_order_relaxed);
        const uint8_t *src = cpu + v->offset;
        const int blind = v->unarmed || unrel || !ps || (ps & (ps - 1));
        if (blind) atomic_fetch_add_explicit(&gmw[GMW_BLIND], 1, memory_order_relaxed);
        for (uint64_t lo = a; lo < end;) {
            uint64_t hi = blind ? end : (lo & ~(ps - 1)) + ps;
            if (hi > end) hi = end;
            if (!blind && nvn_dirty_since((const void *)(uintptr_t)lo, (size_t)(hi - lo), s->dirty)) {
                const uint64_t k = atomic_fetch_add_explicit(&gmw[GMW_SKIP], 1, memory_order_relaxed);
                if (k < 8) {
                    char b[240];
                    snprintf(b, sizeof b, "池表写回跳过一页：片 %d（GPU 地址 0x%llx）宿主页 0x%llx 长 %llu 在同步之后被 CPU 写过，"
                             "这页上 GPU 的写不落（整页拷会把 CPU 刚写的数据倒回旧值）", i,
                             (unsigned long long)(v->r.guest + (lo - a)), (unsigned long long)lo, (unsigned long long)(hi - lo));
                    nvn_plat_log(NVN_PLAT_LOG_INFO, "draw", b);
                }
            } else gm_wb_span(src + (lo - a), lo, hi - lo);
            lo = hi;
        }
    }
}

static const char *gm_arm_writeback(struct gm_slot *s, uint64_t sub) {
    if (!s || s->wb_sub == sub) return NULL;
    if (!rp_sub_defer(gm_writeback, s)) return "pool_map_writeback_register";
    s->wb_sub = sub;
    return NULL;
}

static const char *gm_prepare(nvn_gpu_cmd c, unsigned st, int writes) {
    const nvn_gpu_caps *caps = caps_cached();
    if (!(caps->storage_stages & (1u << st))) return "pool_map_stage_atomics_unsupported";
    // 回放核心的部分夹具只链绘制模块。没有提交完成、脏页或池快照钩子时，不能使用裸池表。
    if (!rp_pool_mirror_epoch || !rp_pool_ranges || !rp_sub_fence || !rp_fence_done || !nvn_dirty_since)
        return "pool_map_optional_hooks_missing";
    uint64_t sub = rp_sub_serial(), epoch = rp_pool_mirror_epoch(NULL, 0);
    if (gm_current && gm_current->sub == sub && gm_current->epoch == epoch) {
        const char *why = gm_sync(c, gm_current, 0);
        if (why) return why;
        return writes ? gm_arm_writeback(gm_current, sub) : NULL;
    }

    struct gm_slot *const prev = gm_current;
    gm_current = NULL;
    gm_serial++;
    struct gm_slot *s = gm_take(prev);
    if (!s) {   // 没有空槽：等最早一个已交出的槽做完再取，不整笔跳过（原先这里直接 pool_map_in_flight，一局跳过 25–162 笔）
        const uint64_t f = gm_wait_fence(rp_sub_fence());
        if (f && nvn_gpu_ok(nvn_gpu_fence_wait(f, 5000000000ull, NULL))) s = gm_take(prev);
    }
    if (!s) s = gm_grow();   // 全被本次提交占着：加槽
    if (!s) return "pool_map_in_flight";
    if (!s->pieces) s->pieces = calloc(GM_ENTRIES, sizeof *s->pieces);
    if (!gm_history) gm_history = calloc(GM_ENTRIES, sizeof *gm_history);
    if (!gm_ranges) gm_ranges = malloc(GM_ENTRIES * sizeof *gm_ranges);
    struct rp_pool_range *const ranges = gm_ranges;
    if (!ranges || !s->pieces || !gm_history) return "pool_map_alloc";
    int n = rp_pool_ranges(ranges, GM_ENTRIES-1, &s->epoch);
    int ok = n >= 0 && gm_plan(s, ranges, n, gm_budget(caps));
    if (!ok) return n < 0 ? "pool_map_snapshot" : "pool_map_size_or_alignment";
    if (s->capacity < s->used) {
        if (s->buf) nvn_gpu_buf_release(s->buf, NULL, NULL);
        s->buf = NULL; s->capacity = 0;
        nvn_gpu_err err = {0};
        if (!nvn_gpu_ok(nvn_gpu_buf_create(s->used, NVN_GPU_MEM_SHARED, NULL, &s->buf, &err))) return "pool_map_gpu_alloc";
        s->capacity = s->used;
    }
    uint8_t *cpu = nvn_gpu_buf_cpu(s->buf);
    if (!cpu) return "pool_map_not_shared";
    gm_table(s, (uint32_t *)cpu);
    // 即使中途失败，之前已录的有序拷贝也可能引用本缓冲，必须等它们的栅栏。
    s->sub = sub; s->fence = rp_sub_fence();
    gm_inherit(c, s, prev);
    const char *why = gm_sync(c, s, 1);
    if (why) return why;
    if (s->epoch != rp_pool_mirror_epoch(NULL, 0)) return "pool_map_range_retired";
    memcpy(gm_history+1, s->pieces+1, (size_t)s->count * sizeof *s->pieces);
    if (writes) {
        const char *why = gm_arm_writeback(s, sub);
        if (why) return why;
    }
    gm_count = s->count; gm_current = s;
    return NULL;
}
