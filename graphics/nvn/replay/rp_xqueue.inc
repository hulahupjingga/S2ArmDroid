// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// 多条 NVN 队列共用一条后端时间线。未满足的 WAIT 只截断当前队列，不能占住
// GPU 等排在自己后面的信号。队列操作由 HLE 提交锁串行化，完成回调不取提交锁。

// 事件写仍归 sub_done。交后端后 post 表不再扩容，按提交顺序串起有事件的段，
// 不再复制一份有容量上限的在途表。写回和推进游标在同一把锁下，ADD 不会算两遍。
static pthread_mutex_t g_ev_mu = PTHREAD_MUTEX_INITIALIZER;
static struct sub *g_ev_head, *g_ev_tail;

// 来源仅用于判断直接回放能否短等 CPU、以及放行诊断。录到信号不等于提交了信号。
enum { EV_CPU = 1, EV_GPU = 2, EV_SOURCES = 256 };
static struct { volatile uint32_t *val; unsigned flags; } g_ev_sources[EV_SOURCES];
static pthread_cond_t g_ev_cv = PTHREAD_COND_INITIALIZER;
static unsigned ev_source(volatile uint32_t *val, unsigned add) {
    size_t i = ((uintptr_t)val >> 2) % EV_SOURCES;
    if (g_ev_sources[i].val != val) {
        if (!add) return 0;
        g_ev_sources[i].val = val;
        g_ev_sources[i].flags = 0;
    }
    return g_ev_sources[i].flags |= add;
}
void nvn_be_event_gpu_recorded(volatile uint32_t *val) {
    if (!val) return;
    pthread_mutex_lock(&g_ev_mu);
    ev_source(val, EV_GPU);
    pthread_mutex_unlock(&g_ev_mu);
}
void nvn_be_event_written(volatile uint32_t *val) {
    if (!val) return;
    pthread_mutex_lock(&g_ev_mu);
    ev_source(val, EV_CPU);
    pthread_cond_broadcast(&g_ev_cv);
    pthread_mutex_unlock(&g_ev_mu);
}

static void ev_submit(struct sub *s) {
    pthread_mutex_lock(&g_ev_mu);
    if (g_ev_tail) g_ev_tail->ev_next = s;
    else g_ev_head = s;
    g_ev_tail = s;
    s->ev_live = 1;
    pthread_mutex_unlock(&g_ev_mu);
}

static void ev_land(struct sub *s, int i) {
    struct post *p = &s->p[i];
    pthread_mutex_lock(&g_ev_mu);
    if (s->ev_live) {
        void *guest = (void *)p->val;
        uint32_t *event = rp_rw_ptr(guest, sizeof *event);
        if (p->mode == 1) __atomic_fetch_add(event, p->v, __ATOMIC_SEQ_CST);
        else __atomic_store_n(event, p->v, __ATOMIC_SEQ_CST);
        s->ev_cursor = i + 1;
        rp_rw_written(guest, event, sizeof *event);
    }
    pthread_mutex_unlock(&g_ev_mu);
}

// 成功与失败都恰好一次。后端按序回调；收局时已脱链的旧段不再碰新局。
static void ev_retire(struct sub *s) {
    pthread_mutex_lock(&g_ev_mu);
    if (s->ev_live) {
        // 正常完成总是队首。提交当场失败的回调只撤它自己，保留先前的在途写。
        struct sub *prev = NULL;
        for (struct sub *p = g_ev_head; p != s; p = p->ev_next) prev = p;
        if (prev) prev->ev_next = s->ev_next;
        else g_ev_head = s->ev_next;
        if (g_ev_tail == s) g_ev_tail = prev;
        s->ev_live = 0;
    }
    pthread_mutex_unlock(&g_ev_mu);
}

typedef struct { volatile uint32_t *val; uint32_t mode, v; } xq_wait;
static uint32_t ev_fold(const struct sub *s, volatile uint32_t *val, uint32_t cur) {
    for (int i = s->ev_cursor; i < s->n; i++) {
        const struct post *p = &s->p[i];
        if (p->val == val) cur = p->mode == 1 ? cur + p->v : p->v;
    }
    return cur;
}

static int ev_ready_locked(xq_wait w) {
    struct rp_rec *const R = rp_rec_cur;
    uint32_t cur = __atomic_load_n((uint32_t *)rp_rw_ptr((const void *)w.val, 4), __ATOMIC_SEQ_CST);
    for (const struct sub *s = g_ev_head; s; s = s->ev_next) cur = ev_fold(s, w.val, cur);
    if (g_sub && g_sub->has_events) cur = ev_fold(g_sub, w.val, cur);
    return w.mode == 1 ? (int32_t)(cur - w.v) >= 0 : cur == w.v;
}

static int ev_ready(xq_wait w) {
    rp_rw_scope(1);
    pthread_mutex_lock(&g_ev_mu);
    int ok = ev_ready_locked(w);
    pthread_mutex_unlock(&g_ev_mu);
    rp_rw_scope(-1);
    return ok;
}
// 后端只有整段栅栏，不能在唯一的 GPU 队列上等后面的提交。直接回放仅对
// 已知的 CPU 写者限时等一次，强制排空持提交锁，不能阻塞后续提交。
static void ev_release(xq_wait w, const char *why, int direct) {
    rp_rw_scope(1);
    pthread_mutex_lock(&g_ev_mu);
    if (direct && ev_source(w.val, 0) == EV_CPU) {
        uint64_t until = mono_now_ns() + 100000000ull;
        while (!ev_ready_locked(w) && ev_source(w.val, 0) == EV_CPU)
            if (mono_cond_wait_until(&g_ev_cv, &g_ev_mu, until)) break;
    }
    unsigned source = ev_source(w.val, 0);
    int ready = ev_ready_locked(w);
    pthread_mutex_unlock(&g_ev_mu);
    rp_rw_scope(-1);
    if (ready) return;
    char msg[320];
    snprintf(msg, sizeof msg, "跨队列等待未满足，强制放行：%s (event=%p mode=%u value=%u cpu=%d gpu=%d)",
             why, (void *)w.val, w.mode, w.v, !!(source & EV_CPU), !!(source & EV_GPU));
    red("%s", msg);
}

// 每项保留一次原始提交的边界。重停时只替换队首，后面的提交仍各自开段。
typedef struct xq_state {
    struct xq_state *next;
    void *q;
    struct rp_state s;
    struct rp_target r;
    struct rp_pass_binding binding;
    int skip, active, counting;
    uint32_t np, cap;
    uint64_t pend[];
} xq_state;

// 普通提交也可能停在任意一条 WAIT 上。复用提交前的快照，正常路径不逐笔分配。
static xq_state *g_xq_outer;
typedef struct xq_fence {
    struct xq_fence *next;
    fsync_t ref;
} xq_fence;

enum { XQ_WATCHDOG = 256 };
typedef struct xq_work {
    struct xq_work *next;
    xq_state *state;
    xq_wait wait;
    uint64_t ticket, through;   // 重新停靠保留原提交的编号。QueueWaitSync 只等到指定栅栏
    fsync_t point;             // 命令内栅栏在同一提交再次停靠前就可能发布
    xq_fence *fences;
    uint64_t since;
    volatile uint32_t **sig;
    unsigned nsig, sig_cap;
    int n;
    uint64_t h[];
} xq_work;
typedef struct xq {
    struct xq *next;
    void *q;
    xq_work *head, *tail;
    struct xq *todo;
    int seen;
} xq;
static xq *g_xq;
static int g_xq_graph_dirty;
static uint64_t g_xq_ticket, g_xq_subs;
static pthread_mutex_t g_xq_mu = PTHREAD_MUTEX_INITIALIZER;   // 跨线程 any 与欠账查询
static struct xq_piece {
    void *q;
    const xq_state *state;
    const xq_work *work;
    xq_work *park;
} *g_xq_cur;

static xq *xq_find(void *q) {
    for (xq *e = g_xq; e; e = e->next) if (e->q == q) return e;
    return NULL;
}
static void *xq_alloc(size_t n) {
    void *p = calloc(1, n);
    if (!p) { red("%s", "跨队列等待：无法保留提交，回放中止"); abort(); }
    return p;
}
static xq_state *xq_state_save(xq_state *x) {
    if (!x || x->cap < g_rc_npend) {
        free(x);
        x = xq_alloc(sizeof *x + (size_t)g_rc_npend * sizeof *x->pend);
        x->cap = g_rc_npend;
    }
    x->s = rp_S;
    x->r = rp_R;
    if (rp_pass_binding_save) rp_pass_binding_save(&x->binding);
    x->skip = g_rc_skip;
    x->active = g_rc_active;
    x->counting = g_occ_counting;
    x->np = g_rc_npend;
    if (x->np) memcpy(x->pend, g_rc_pend, (size_t)x->np * sizeof *x->pend);
    return x;
}
static void xq_state_load(const xq_state *x) {
    // 整份替换也要换所有绑定代号（含分离贴图），不能命中另一队列的缓存。
    rp_state_reset();
    rp_S = x->s;
    rp_R = x->r;
    if (rp_pass_binding_load) rp_pass_binding_load(&x->binding);
    g_rc_skip = x->skip;
    g_rc_active = x->active;
    g_occ_counting = x->counting;
    // pend 的底层数组只扩不缩，容量至少是保存这份快照时的长度。
    g_rc_npend = x->np;
    if (x->np) memcpy(g_rc_pend, x->pend, (size_t)x->np * sizeof *x->pend);
}
static xq *xq_get(void *q) {
    xq *e = xq_find(q);
    if (!e) {
        e = xq_alloc(sizeof *e);
        e->q = q;
        pthread_mutex_lock(&g_xq_mu);
        e->next = g_xq;
        g_xq = e;
        pthread_mutex_unlock(&g_xq_mu);
    }
    return e;
}
static void xq_drop(xq *e) {
    pthread_mutex_lock(&g_xq_mu);
    xq **link = &g_xq;
    while (*link != e) link = &(*link)->next;
    *link = e->next;
    pthread_mutex_unlock(&g_xq_mu);
    free(e);
}
int nvn_be_xq_any(void) {
    pthread_mutex_lock(&g_xq_mu);
    int any = g_xq != NULL;
    pthread_mutex_unlock(&g_xq_mu);
    return any;
}
static xq_work *xq_work_new(int n) {
    xq_work *w = xq_alloc(sizeof *w + (size_t)n * sizeof *w->h);
    w->since = g_xq_subs;
    w->ticket = ++g_xq_ticket;
    w->n = n;
    return w;
}
// 欠账与提交分开存放。SyncWait / Finalize 不持提交锁，不能让它们访问正在回放的队首。
typedef struct xq_owed {
    struct xq_owed *next;
    sync_t *s;
    uint32_t gen;
    void *q;
    uint64_t ticket;
    int recorded;
} xq_owed;
static xq_owed *g_owed;
static pthread_cond_t g_xq_cv = PTHREAD_COND_INITIALIZER;
static xq_owed **xq_owed_locked(const void *s) {
    xq_owed **p = &g_owed;
    while (*p && (*p)->s != s) p = &(*p)->next;
    return p;
}
static int xq_owe(void *q, uint64_t ticket, sync_t *s, uint32_t recorded_gen) {
    pthread_mutex_lock(&g_xq_mu);
    // 与 Finalize 的摘表互斥。重新围栏先撤旧值，迟到发布仍由 sync_publish_gen 核代号。
    pthread_mutex_lock(&g_synct.mu);
    const sync_slot_t *slot = sync_find_locked(s);
    uint32_t gen = slot && (!recorded_gen || slot->gen == recorded_gen) ? slot->gen : 0;
    if (gen) {
        __atomic_store_n(&s->fenced, 0, __ATOMIC_RELEASE);
        __atomic_store_n(&s->ext_ev, NULL, __ATOMIC_RELAXED);
    }
    pthread_mutex_unlock(&g_synct.mu);
    if (gen) {
        xq_owed **p = xq_owed_locked(s);
        if (!*p) *p = xq_alloc(sizeof **p);
        **p = (xq_owed){(*p)->next, s, gen, q, ticket, recorded_gen != 0};
    }
    pthread_mutex_unlock(&g_xq_mu);
    return gen != 0;
}
int nvn_be_xq_fence(void *q, void *sv) {
    xq *e = xq_find(q);
    if (!sv) return 0;
    if (!e) {
        // 另一条队列重新围栏将由 HLE 立即发布，旧欠账不能覆盖这个新值。
        if (g_xq) nvn_be_xq_sync_forget(sv);
        return 0;
    }
    return xq_owe(q, e->tail->ticket, sv, 0);
}
static void xq_remove_owed(xq_owed **p) {
    xq_owed *old = *p;
    *p = old->next;
    free(old);
    pthread_cond_broadcast(&g_xq_cv);
}
static void xq_publish_owed(uint64_t ticket, uint64_t fence) {
    pthread_mutex_lock(&g_xq_mu);
    for (xq_owed **p = &g_owed; *p; ) {
        xq_owed *o = *p;
        if (o->ticket != ticket) { p = &o->next; continue; }
        // CALL 重定向可能使预扫的记录消失；不能把未执行的命令当队尾栅栏发布。
        if (!o->recorded) sync_publish_gen(o->s, o->gen, fence, NULL, 0, SYNC_SRC_XQ);
        else red("%s", "跨队列等待：预扫的命令栅栏未回放，撤销欠账");
        xq_remove_owed(p);
    }
    pthread_mutex_unlock(&g_xq_mu);
}
void nvn_be_xq_sync_forget(const void *s) {
    pthread_mutex_lock(&g_xq_mu);
    xq_owed **p = xq_owed_locked(s);
    if (*p) xq_remove_owed(p);
    pthread_mutex_unlock(&g_xq_mu);
}
int nvn_be_xq_owed(const void *s, void **q) {
    pthread_mutex_lock(&g_xq_mu);
    xq_owed *o = *xq_owed_locked(s);
    int found = o != NULL;
    if (found && q) *q = o->q;
    pthread_mutex_unlock(&g_xq_mu);
    return found;
}
int nvn_be_xq_owed_wait(const void *s, uint64_t ns) {
    const uint64_t now = mono_now_ns();
    const uint64_t deadline = ns > UINT64_MAX - now ? UINT64_MAX : now + ns;
    pthread_mutex_lock(&g_xq_mu);
    const xq_owed *o = *xq_owed_locked(s);
    uint32_t gen = o ? o->gen : 0;
    while (o && o->gen == gen) {
        int rc = mono_cond_wait_until(&g_xq_cv, &g_xq_mu, deadline);
        o = *xq_owed_locked(s);
        if (rc) break;
    }
    int released = !o || o->gen != gen;
    pthread_mutex_unlock(&g_xq_mu);
    return released;
}

static int xq_has_fence(const xq_work *w, fsync_t ref) {
    for (xq_fence *p = w ? w->fences : NULL; p; p = p->next)
        if (p->ref.s == ref.s && p->ref.gen == ref.gen) return 1;
    return 0;
}
static void xq_register(void *q, xq_work *w, const xq_work *prior) {
    for (xq_fence *p = w->fences; p; p = p->next) {
        // 重停时已登记过的记录不能夺回后来别的队列重围的同步对象。
        if (!xq_has_fence(prior, p->ref)) xq_owe(q, w->ticket, p->ref.s, p->ref.gen);
    }
}
static void fsync_publish(uint64_t f) {
    for (int i = 0; i < g_nfsync; i++) {
        fsync_t ref = g_fsync[i];
        if (g_xq_cur && xq_has_fence(g_xq_cur->park, ref)) continue;
        const xq_work *work = g_xq_cur ? g_xq_cur->work : NULL;
        if (!work && !g_xq) {
            sync_publish_gen(ref.s, ref.gen, f, NULL, 0, SYNC_SRC_REPLAY);
            continue;
        }
        pthread_mutex_lock(&g_xq_mu);
        xq_owed **p = xq_owed_locked(ref.s);
        // 旧的已排队记录只能结自己的账。后来重新围栏或 Finalize 之后不能覆盖新对象。
        if (!xq_has_fence(work, ref) || (*p && (*p)->recorded && (*p)->ticket == work->ticket && (*p)->gen == ref.gen)) {
            if (sync_publish_gen(ref.s, ref.gen, f, NULL, 0, SYNC_SRC_REPLAY) && *p) xq_remove_owed(p);
        }
        pthread_mutex_unlock(&g_xq_mu);
    }
    g_nfsync = 0;
}
static void xq_work_free(xq_work *w) {
    while (w->fences) {
        xq_fence *p = w->fences;
        w->fences = p->next;
        free(p);
    }
    free(w->sig);
    free(w->state);
    free(w);
}

// 同队列下一笔继承绑定，但条件渲染账按原提交边界重开。
static xq_state *xq_next_state(void) {
    xq_state *x = xq_state_save(NULL);
    x->skip = x->active = 0;
    x->np = 0;
    return x;
}
// 恢复结束时要还原外层调用方。若下一笔尚未到达，保留一份只给本队列
// 消费的状态。它不属于停靠表，不应使 xq_any 为真或让新栅栏记成欠账。
static xq_state *g_xq_saved;
static xq_state *xq_take_state(void *q) {
    for (xq_state **p = &g_xq_saved; *p; p = &(*p)->next) {
        xq_state *x = *p;
        if (x->q != q) continue;
        *p = x->next;
        x->next = NULL;
        return x;
    }
    return NULL;
}
static void xq_handoff(xq *e, xq_state *x) {
    if (e->head) e->head->state = x;
    else {
        x->q = e->q;
        x->next = g_xq_saved;
        g_xq_saved = x;
    }
}
static void xq_append(xq *e, xq_work *w) {
    if (w->nsig || w->through) g_xq_graph_dirty = 1;
    if (e->tail) e->tail->next = w;
    else e->head = w;
    e->tail = w;
}
// 两种 WaitSync 都锁定所等的那次提交。命令栅栏还要记下记录点，
// 因为同一笔提交在这道栅栏发布后仍可能再次停靠。
static xq_work *xq_wait_work(void *owner, const void *sync, int n) {
    pthread_mutex_lock(&g_xq_mu);
    const xq_owed *o = *xq_owed_locked(sync);
    xq_work *w = NULL;
    if (o && o->q == owner) {
        w = xq_work_new(n);
        w->through = o->ticket;
        if (o->recorded) w->point = (fsync_t){o->s, o->gen};
    }
    pthread_mutex_unlock(&g_xq_mu);
    return w;
}
void nvn_be_xq_wait_queue(void *q, void *owner, const void *sync) {
    if (q == owner) return;
    xq_work *w = xq_wait_work(owner, sync, 0);
    if (!w) return;
    xq *e = xq_get(q);
    if (!e->head) {
        w->state = xq_take_state(q);
        if (!w->state) w->state = xq_next_state();
    }
    xq_append(e, w);
}
static xq *xq_dependency(const xq_work *w) {
    if (!w->through) return NULL;
    // 只存全局唯一的提交号，不保留被等队列的指针（QueueFinalize 后地址可复用）。
    for (xq *e = g_xq; e; e = e->next) {
        if (e->head->ticket > w->through || e->tail->ticket < w->through) continue;
        for (const xq_work *p = e->head; p && p->ticket <= w->through; p = p->next)
            if (p->ticket == w->through) return !w->point.s || xq_has_fence(p, w->point) ? e : NULL;
    }
    return NULL;
}
static int xq_ready(const xq_work *w) {
    return w->wait.val ? ev_ready(w->wait) : !xq_dependency(w);
}

// 只在停靠或排到已停靠的队列后面时扫一次。记信号地址，不在其它队列回放时
// 反复解引用旧流。CALL 按设备地址解析，深度同 exec_list，跳转环有全局步数上限。
static int xq_signals(const xq_work *w, volatile uint32_t *val) {
    for (; w; w = w->next) {
        for (unsigned i = 0; i < w->nsig; i++) if (w->sig[i] == val) return 1;
    }
    return 0;
}
static void xq_sig_walk(xq_work *w, const uint8_t *p, unsigned depth, unsigned *budget) {
    while (p) {
        if (!*budget) { red("%s", "跨队列等待：命令预扫超过步数上限"); return; }
        --*budget;
        op_hdr h; memcpy(&h, p, sizeof h);
        if (rec_bad(h) || h.op == OP_END) return;
        const uint8_t *a = p + 8;
        if (h.op == OP_JUMP && h.size >= 16) { memcpy(&p, a, 8); continue; }
        if (h.op == OP_CALL && h.size >= 16 && depth < 64) {
            uint64_t t;
            if (nvn_cmd_call_resolve_rec(a, h.size, &t) >= 0)
                xq_sig_walk(w, (const uint8_t *)(uintptr_t)t, depth + 1, budget);
        }
        if (h.op == OP_FENCE_SYNC && h.size >= 24) {
            fsync_t ref; uint64_t gen;
            memcpy(&ref.s, a, 8); memcpy(&gen, a + 8, 8); ref.gen = (uint32_t)gen;
            if (ref.s && ref.gen && !xq_has_fence(w, ref)) {
                xq_fence *f = xq_alloc(sizeof *f);
                *f = (xq_fence){w->fences, ref};
                w->fences = f;
            }
        }
        if (h.op == OP_SIGNAL_EVENT && h.size >= 24) {
            volatile uint32_t *val; uint32_t mode;
            memcpy(&val, a, 8); memcpy(&mode, a + 8, 4);
            if (!(mode & NVN_EV_WAIT)) {
                // 表满不能当成「发所有事件」，否则无环的队列也会被强制放行。
                if (w->nsig == w->sig_cap) {
                    w->sig_cap = w->sig_cap ? w->sig_cap * 2 : 8;
                    volatile uint32_t **v = xq_alloc(w->sig_cap * sizeof *v);
                    if (w->nsig) memcpy(v, w->sig, w->nsig * sizeof *v);
                    free(w->sig);
                    w->sig = v;
                }
                w->sig[w->nsig++] = val;
            }
        }
        p += h.size;
    }
}
static void xq_scan(xq_work *w) {
    unsigned budget = 1u << 20;
    for (int i = 0; i < w->n && budget; i++)
        xq_sig_walk(w, (const uint8_t *)(uintptr_t)w->h[i], 0, &budget);
}
// 只在没有就绪队首时判环。等待事件的边指向会发信号的队列，等待栅栏的边指向
// 该次提交的队列。用队列本身作工作表，既不限制队列数，也不递归占用回放线程栈。
static int xq_cycle(xq *start) {
    for (xq *e = g_xq; e; e = e->next) e->seen = 0;
    start->todo = NULL;
    xq *todo = start;
    while (todo) {
        xq *e = todo;
        todo = e->todo;
        xq *dep = xq_dependency(e->head);
        for (xq *t = g_xq; t; t = t->next) {
            if (t == e || t->seen) continue;
            if (dep ? t != dep : !xq_signals(t->head, e->head->wait.val)) continue;
            if (t == start) return 1;
            t->seen = 1;
            t->todo = todo;
            todo = t;
        }
    }
    return 0;
}

// 两种命令内等待都要保留内层余流、逐层 CALL 的返回点和本次提交余下的句柄。
static int xq_park(const uint8_t *next, xq_wait wait, void *owner, const sync_t *sync) {
    struct rp_rec *const R = rp_rec_cur;
    int n = 1 + g_ret_n + g_rest_n;
    xq_work *w = sync ? xq_wait_work(owner, sync, n) : xq_work_new(n);
    if (!w) return 0;   // 同步对象已从欠表撤销
    w->wait = wait;
    w->h[0] = (uintptr_t)next;
    for (int i = 0; i < g_ret_n; i++) w->h[i + 1] = (uintptr_t)g_ret_cont[g_ret_n - i - 1];
    if (g_rest_n) memcpy(w->h + 1 + g_ret_n, g_rest_h, (size_t)g_rest_n * sizeof *w->h);
    xq_scan(w);
    if (g_xq_cur->work) w->ticket = g_xq_cur->work->ticket;
    xq_register(g_xq_cur->q, w, g_xq_cur->work);
    g_xq_cur->park = w;
    return 1;
}

static int ev_wait(xq_wait wait, const uint8_t *next) {
    if (!wait.val || ev_ready(wait)) return 0;
    if (!g_xq_cur) {
        ev_release(wait, "直接回放", 1);
        return 0;
    }
    return xq_park(next, wait, NULL, NULL);
}

static uint64_t xq_piece(struct xq_piece *piece, const uint64_t *h, int n);
static void xq_run(void *q, const uint64_t *h, int n, xq_work *work) {
    xq_state *saved = work ? NULL : xq_take_state(q);
    struct xq_piece piece = {.q = q, .state = work ? work->state : saved, .work = work};
    state_init_once();
    g_xq_outer = xq_state_save(g_xq_outer);
    g_xq_cur = &piece;
    uint64_t fence = xq_piece(&piece, h, n);
    g_xq_cur = NULL;
    free(saved);
    if (piece.park) {
        g_xq_graph_dirty = 1;
        piece.park->state = xq_state_save(NULL);
        xq *e = xq_get(q);
        piece.park->next = e->head;
        e->head = piece.park;
        if (!e->tail) e->tail = e->head;
    } else if (work) {
        xq_publish_owed(work->ticket, fence);
        xq_handoff(xq_find(q), xq_next_state());
    }
    // 正常提交仍保持长期状态；只有停靠和代别的队列恢复时才还原调用方。
    if (work || piece.park) xq_state_load(g_xq_outer);
}
static void xq_resume(xq *e) {
    g_xq_graph_dirty = 1;
    xq_work *w = e->head;
    e->head = w->next;
    if (!e->head) e->tail = NULL;
    if (w->through && !w->n) {   // QueueWaitSync 只有依赖，命令缓冲内的等待还有余流要执行
        xq_publish_owed(w->ticket, nvn_be_last_fence());
        xq_handoff(e, w->state);
        w->state = NULL;
    } else xq_run(e->q, w->h, w->n, w);
    xq_work_free(w);
    if (!e->head) xq_drop(e);
}
void nvn_be_xq_resume_ready(void) {
    for (;;) {
        xq *e = g_xq;
        while (e && !xq_ready(e->head)) e = e->next;
        if (!e) {
            if (!g_xq_graph_dirty) break;
            g_xq_graph_dirty = 0;
            for (e = g_xq; e; e = e->next)
                if (e->head->wait.val && xq_cycle(e)) break;
            if (e) ev_release(e->head->wait, "cycle（队列互等）", 0);
            else {
                // 续段可能等到更晚提交的栅栏，环上不一定还有事件边。
                for (e = g_xq; e; e = e->next)
                    if (e->head->through && xq_cycle(e)) break;
                if (!e) break;
                red("%s", "跨队列栅栏互等，强制放行：cycle");
            }
        }
        xq_resume(e);
    }
}
// 先处理依赖队列，不能让 QueueFinish / present 越过前面的 QueueWaitSync。
// 沿依赖查找前先解环。每片都可能重停，不能只放一次。
void nvn_be_xq_flush(void *q, const char *why) {
    if (g_xq_graph_dirty) nvn_be_xq_resume_ready();
    xq *e;
    while ((e = xq_find(q))) {
        xq *owner;
        while ((owner = xq_dependency(e->head))) e = owner;
        if (e->head->wait.val) ev_release(e->head->wait, why ? why : "flush", 0);
        xq_resume(e);
        nvn_be_xq_resume_ready();
    }
}
void nvn_be_xq_finalize(void *q) {
    nvn_be_xq_flush(q, "QueueFinalize");
    free(xq_take_state(q));
}
static void xq_reset(void) {
    while (g_xq) {
        xq *e = g_xq;
        while (e->head) {
            xq_work *w = e->head;
            e->head = w->next;
            xq_work_free(w);
        }
        xq_drop(e);
    }
    pthread_mutex_lock(&g_xq_mu);
    while (g_owed) xq_remove_owed(&g_owed);
    pthread_mutex_unlock(&g_xq_mu);
    g_exec_at = NULL;
    nvn_be_exec_rest(NULL, 0);
    memset(g_ret_cont, 0, sizeof g_ret_cont);
    memset(g_call_stack, 0, sizeof g_call_stack);
    while (g_xq_saved) free(xq_take_state(g_xq_saved->q));
    free(g_xq_outer); g_xq_outer = NULL;
    g_xq_graph_dirty = 0;
    g_xq_ticket = g_xq_subs = 0;
    g_xq_cur = NULL;
    pthread_mutex_lock(&g_ev_mu);
    for (struct sub *s = g_ev_head; s; s = s->ev_next) s->ev_live = 0;
    g_ev_head = g_ev_tail = NULL;
    memset(g_ev_sources, 0, sizeof g_ev_sources);
    pthread_mutex_unlock(&g_ev_mu);
}

static void xq_submit(void *q, const uint64_t *h, int n) {
    g_xq_subs++;
    xq *e = xq_find(q);
    if (e) {
        xq_work *w = xq_work_new(n);
        if (n) memcpy(w->h, h, (size_t)n * sizeof *h);
        xq_scan(w);
        xq_register(q, w, NULL);
        xq_append(e, w);
    } else xq_run(q, h, n, NULL);
    if (!g_xq) return;
    nvn_be_xq_resume_ready();
    for (e = g_xq; e; ) {
        if (!e->head->wait.val || g_xq_subs - e->head->since < XQ_WATCHDOG) { e = e->next; continue; }
        // 只有当前这一道等待已超龄；后面新遇到的 WAIT 单独计龄。栅栏依赖由其源队列推进。
        ev_release(e->head->wait, "watchdog 256 submissions", 0);
        xq_resume(e);
        nvn_be_xq_resume_ready();
        e = g_xq;
    }
}
