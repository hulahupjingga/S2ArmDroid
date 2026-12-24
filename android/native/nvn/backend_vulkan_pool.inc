// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// Immutable pool snapshots. All object ownership changes are made under g_mu.

// 快照数组的同尺寸块回收（只在 g_mu 下用）：每次增量更新都整表新分配 objects / images / tbufs 和按图索引的
// 四个数组外加去重表（图像池约 8449 项，每次合计约 1 MB），销毁旧快照时又全部释放。这么大的块在 Android scudo 上
// 每次都直接 mmap / prctl / munmap，回放线程剖面里约占 9%。尺寸只有少数几种，按字节数精确匹配复用。
enum { POOL_BLK_N = 24 };
static struct { void *p; size_t bytes; } g_pool_blk[POOL_BLK_N];
static void *pool_blk_get(size_t bytes) {
    for (int i = 0; i < POOL_BLK_N; i++)
        if (g_pool_blk[i].p && g_pool_blk[i].bytes == bytes) { void *p = g_pool_blk[i].p; g_pool_blk[i].p = NULL; return p; }
    return malloc(bytes);
}
static void pool_blk_put(void *p, size_t bytes) {
    if (!p) return;
    for (int i = 0; i < POOL_BLK_N; i++)
        if (!g_pool_blk[i].p) { g_pool_blk[i].p = p; g_pool_blk[i].bytes = bytes; return; }
    free(p);
}
static void pool_blk_drain_locked(void) {
    for (int i = 0; i < POOL_BLK_N; i++) { free(g_pool_blk[i].p); g_pool_blk[i].p = NULL; g_pool_blk[i].bytes = 0; }
}

static void pool_destroy_locked(struct nvn_gpu_pool_table_s *t) {
    struct nvn_gpu_pool_table_s **pp = &g.pools;
    while (*pp && *pp != t) pp = &(*pp)->next;
    if (*pp) *pp = t->next;
    if (t->objects) for (uint32_t i = 0; i <= t->count; i++)
        if (t->objects[i]) unref_locked(&g, t->objects[i], t->kind == NVN_GPU_POOL_SAMPLER ? REF_SAMP : REF_VIEW);
    const size_t n = (size_t)t->count + 1;
    pool_blk_put(t->uviews, n * sizeof *t->uviews); pool_blk_put(t->unext, n * sizeof *t->unext);
    pool_blk_put(t->ikey, (size_t)t->idx_cap * sizeof *t->ikey); pool_blk_put(t->ihead, (size_t)t->idx_cap * sizeof *t->ihead);
    pool_blk_put(t->objects, n * sizeof *t->objects); pool_blk_put(t->images, n * sizeof *t->images);
    pool_blk_put(t->tbufs, n * sizeof *t->tbufs);
    free(t->changed); free(t);
}

// 图像池的按图索引（建表时调一次，之后只读）：objects[0..count] 先按视图指针去重（占位视图会占掉很多项），再按 VkImage 串链。
// 建不出（内存不足）不算错：表照常可用，反馈检测退回逐项扫（ikey == NULL）。
static void pool_build_index(struct nvn_gpu_pool_table_s *t) {
    const uint32_t n = t->count + 1;
    uint32_t cap = 16; while (cap < n * 2) cap <<= 1;
    uint64_t *seen = pool_blk_get((size_t)cap * sizeof *seen), *ik = pool_blk_get((size_t)cap * sizeof *ik);
    void **uv = pool_blk_get((size_t)n * sizeof *uv); uint32_t *un = pool_blk_get((size_t)n * sizeof *un), *ih = pool_blk_get((size_t)cap * sizeof *ih);
    if (!seen || !ik || !uv || !un || !ih) { free(seen); free(ik); free(uv); free(un); free(ih); return; }
    memset(seen, 0, (size_t)cap * sizeof *seen); memset(ik, 0, (size_t)cap * sizeof *ik);
    uint32_t nu = 0;
    for (uint32_t i = 0; i < n; i++) {
        struct nvn_gpu_view_s *v = t->objects[i];
        const uint64_t img = v && v->tex ? (uint64_t)(uintptr_t)v->tex->image : 0, vk = (uint64_t)(uintptr_t)v;
        if (!img) continue;
        uint32_t h = pool_hash64(vk, cap);
        while (seen[h] && seen[h] != vk) h = (h + 1) & (cap - 1);
        if (seen[h]) continue;   // 这个视图已收过
        seen[h] = vk; uv[nu] = v;
        uint32_t g = pool_hash64(img, cap);
        while (ik[g] && ik[g] != img) g = (g + 1) & (cap - 1);
        if (!ik[g]) { ik[g] = img; ih[g] = UINT32_MAX; }
        un[nu] = ih[g]; ih[g] = nu; nu++;
    }
    pool_blk_put(seen, (size_t)cap * sizeof *seen);
    t->uviews = uv; t->unext = un; t->ikey = ik; t->ihead = ih; t->nuniq = nu; t->idx_cap = cap;
}

int nvn_gpu_pool_has_texture(nvn_gpu_pool_table t, nvn_gpu_tex tex) {
    if (!t || !pool_is_image(t->kind) || !tex || !tex->image) return 0;
    if (t->ikey) return pool_img_first(t, (uint64_t)(uintptr_t)tex->image) != UINT32_MAX;
    for (uint32_t i = 0; i <= t->count; i++) {
        const struct nvn_gpu_view_s *v = t->objects[i];
        if (v && v->tex && v->tex->image == tex->image) return 1;
    }
    return 0;
}

nvn_gpu_tex nvn_gpu_pool_texture_at(nvn_gpu_pool_table t, uint32_t index) {
    if (!t || !pool_is_image(t->kind) || index >= t->count || t->objects[index] == t->objects[t->count])
        return NULL;
    const struct nvn_gpu_view_s *v = t->objects[index];
    return v ? v->tex : NULL;
}

nvn_gpu_view nvn_gpu_pool_access_view(nvn_gpu_pool_table t, uint32_t i) {
    if (!t || !pool_is_image(t->kind)) return NULL;
    if (t->uviews) return i < t->nuniq ? t->uviews[i] : NULL;
    return i <= t->count ? t->objects[i] : NULL;
}

static int pool_view_class(const struct nvn_gpu_view_s *v) {
    nvn_fmt_info info;
    if (!v || !nvn_fmt_info_of(v->nvn_format, &info)) return -1;
    if (v->buffer_view) return info.kind == NVN_FMT_UINT ? 1 : info.kind == NVN_FMT_SINT ? 2 : 0;
    if (!v->tex || !v->view) return -1;
    return info.kind == NVN_FMT_UINT ? 1 : info.kind == NVN_FMT_SINT ? 2 : 0;
}
#ifdef S2A_NVK_POOL_HOST_TEST
static uint64_t g_pool_view_probes;
#endif

// Resolve untrusted handles by address under g_mu, before reading any view fields.
static struct nvn_gpu_view_s *pool_live_view(nvn_gpu_view h) {
    const int linear = g.pool_view_lookup_linear;
    struct nvn_gpu_view_s *v = linear ? g.views : g.pool_views[pool_view_bucket(h)];
    for (; v; v = linear ? v->all_next : v->pool_next) {
#ifdef S2A_NVK_POOL_HOST_TEST
        g_pool_view_probes++;
#endif
        if (v == h) return v->released ? NULL : v;
    }
    return NULL;
}

#ifdef S2A_NVK_POOL_HOST_TEST
// Run the same lookup used by pool normalization without creating a Vulkan device.
int nvn_gpu_vk_test_pool_view_lookup(uint32_t count, uint64_t *probes) {
    struct nvn_gpu_view_s *views = calloc(count, sizeof *views);
    if (!views) return 1;
    int bad = 0;
    pthread_mutex_lock(&g_mu);
    for (uint32_t i = 0; i < count; i++) view_link_locked(&g, &views[i]);
    g_pool_view_probes = 0;
    for (uint32_t i = 0; i < count; i++) bad += pool_live_view(&views[i]) != &views[i];
    *probes = g_pool_view_probes;

    // A released view still retained by a snapshot cannot enter another snapshot.
    views[0].released = 1;
    bad += pool_live_view(&views[0]) != NULL;
    for (uint32_t i = 0; i < count; i += 2) view_unlink_locked(&g, &views[i]);
    for (uint32_t i = 0; i < count; i++) {
        bad += pool_live_view(&views[i]) != (i % 2 ? &views[i] : NULL);
        if (i % 2) view_unlink_locked(&g, &views[i]);
    }
    // A fresh registration at the same address has its own lifetime.
    views[0].released = 0;
    view_link_locked(&g, &views[0]);
    bad += pool_live_view(&views[0]) != &views[0];
    view_unlink_locked(&g, &views[0]);
    bad += pool_live_view(&views[0]) != NULL;
    pthread_mutex_unlock(&g_mu);
    free(views);
    return bad;
}
// 等价性对拍：同一串随机的登记 / 摘除 / released 翻转 / 句柄查找，按地址分桶的索引必须与原全链表遍历
// 逐次给出相同结果。期望值由旧算法（走 g.views 的 all_next）现算，不读索引自己的桶链。
static struct nvn_gpu_view_s *pool_expect_live_locked(nvn_gpu_view h) {
    for (struct nvn_gpu_view_s *v = g.views; v; v = v->all_next) if (v == h) return v->released ? 0 : v;
    return NULL;
}
int nvn_gpu_vk_test_pool_view_equiv(uint32_t count, uint32_t ops, uint32_t seed, uint32_t *mismatch) {
    if (!count || !ops) return 1;
    struct nvn_gpu_view_s *views = calloc(count, sizeof *views);
    uint8_t *linked = calloc(count, 1), *rel = calloc(count, 1);
    if (!views || !linked || !rel) { free(views); free(linked); free(rel); return 1; }
    char foreign[64] = {0};
    uint32_t bad = 0, want = 0, x = seed ? seed : 0x9E3779B9u;
    pthread_mutex_lock(&g_mu);
    for (uint32_t step = 0; step < ops && !bad; step++) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        const uint32_t at = x % count, what = (x >> 8) % 100;
        if (what < 6) {                       // 登记（新视图，或同一地址重新登记）
            if (!linked[at]) { views[at].released = rel[at]; view_link_locked(&g, &views[at]); linked[at] = 1; }
        } else if (what < 12) {               // 摘除
            if (linked[at]) { view_unlink_locked(&g, &views[at]); linked[at] = 0; }
        } else if (what < 18) {               // released 翻转：链表位置不动，与原实现同语义
            rel[at] ^= 1; if (linked[at]) views[at].released = rel[at];
        }
        for (uint32_t k = 0; k < 4 && !bad; k++) {   // 每步改完逐次核：桶索引 == 全链表遍历
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            const uint32_t j = x % count;
            nvn_gpu_view h = (x & 1) ? (nvn_gpu_view)&views[j] : (nvn_gpu_view)&foreign[j & 63];
            if (pool_live_view(h) != pool_expect_live_locked(h)) bad++;
        }
    }
    if (!bad) {                               // 集合等价：每个视图恰在自己的桶里，桶里的节点总数等于登记数
        uint32_t nodes = 0;
        for (uint32_t i = 0; i < count && !bad; i++) {
            struct nvn_gpu_view_s *v = g.pool_views[pool_view_bucket(&views[i])];
            uint32_t n = 0; int hit = 0;
            for (; v && n <= count; v = v->pool_next, n++) if (v == &views[i]) { hit = 1; break; }
            if (n > count) bad++;             // 桶里有环，或串进不属于这桶的视图
            if (hit != (int)linked[i]) bad++;
        }
        for (uint32_t b = 0; b < POOL_VIEW_BUCKETS && !bad; b++) {
            uint32_t n = 0;
            for (struct nvn_gpu_view_s *v = g.pool_views[b]; v && n <= count; v = v->pool_next, n++) {}
            nodes += n; if (n > count) bad++;
        }
        for (uint32_t i = 0; i < count; i++) want += linked[i];
        if (nodes != want) bad++;
    }
    for (uint32_t i = 0; i < count; i++) if (linked[i]) view_unlink_locked(&g, &views[i]);
    pthread_mutex_unlock(&g_mu);
    free(views); free(linked); free(rel);
    *mismatch = bad;
    return 0;
}
#endif
static struct nvn_gpu_samp_s *pool_live_samp(nvn_gpu_samp h) {
    struct nvn_gpu_samp_s *s = g.samps;
    while (s && s != h) s = s->all_next;
    return s && !s->released ? s : NULL;
}

static int pool_normalize_item(uint32_t kind, uint32_t integer, void *dummy, int cls,
                               nvn_gpu_pool_item item, void **obj, VkDescriptorImageInfo *image, VkBufferView *buffer_view,
                               const char **reason) {
    if (item.state == NVN_GPU_POOL_UNAVAILABLE) {
        *reason = "pool registered resource unavailable"; return NVN_GPU_E_UNSUPPORTED;
    }
    if (item.state != NVN_GPU_POOL_EMPTY && item.state != NVN_GPU_POOL_READY) {
        *reason = "pool item state invalid"; return NVN_GPU_E_ARG;
    }
    if (kind == NVN_GPU_POOL_IMAGE_TBUF) {
        struct nvn_gpu_view_s *dv = dummy, *v = dv;
        if (!dv || !dv->buffer_view) { *reason = "pool buffer dummy invalid"; return NVN_GPU_E_ARG; }
        if (item.state == NVN_GPU_POOL_READY) {
            v = pool_live_view(item.resource.view);
            if (!v) { *reason = "pool buffer view invalid or released"; return NVN_GPU_E_ARG; }
            int got = pool_view_class(v);
            if (!v->buffer_view || got < 0 || got != cls) v = dv;
        }
        *obj = v;
        if (buffer_view) *buffer_view = v->buffer_view;
        if (image) memset(image, 0, sizeof *image);
        return NVN_GPU_OK;
    }
    if (pool_is_image(kind)) {
        struct nvn_gpu_view_s *dv = dummy, *v = dv;
        if (item.state == NVN_GPU_POOL_READY) {
            v = pool_live_view(item.resource.view);
            if (!v) { *reason = "pool image handle invalid or released"; return NVN_GPU_E_ARG; }
            int got = pool_view_class(v);
            if (v->buffer_view) v = dv;
            else if (got < 0) { *reason = "pool image numeric type unproven"; return NVN_GPU_E_UNSUPPORTED; }
            else if (got != cls || v->type != dv->type || v->aspect != dv->aspect ||
                     (kind == NVN_GPU_POOL_STORAGE_IMAGE ? (v->tex->samples > 1) != (dv->tex->samples > 1) :
                                                            v->tex->samples != dv->tex->samples)) v = dv;
            else if (kind == NVN_GPU_POOL_STORAGE_IMAGE) {
                // view_usage_next 可能按实际视图格式去掉存储用途。只替换这一槽，不放过 UNAVAILABLE。
                if (!(v->usage & VK_IMAGE_USAGE_STORAGE_BIT)) {
                    static int said;   // 持 g_mu
                    if (!said) { said = 1; nvn_plat_log(NVN_PLAT_LOG_RED, "tex", "compute_image_pool_storage_unsupported：视图无存储用途，使用池占位图"); }
                    v = dv;
                } else if (v->levels != 1 || v->swizzled) {
                    *reason = "pool storage image requires a writable single-level identity view"; return NVN_GPU_E_UNSUPPORTED;
                }
            } else if (!(v->tex->usage & VK_IMAGE_USAGE_SAMPLED_BIT)) {
                *reason = "pool image is not sampleable"; return NVN_GPU_E_UNSUPPORTED;
            }
        }
        *obj = v;
        *image = (VkDescriptorImageInfo){.imageView = v->view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
    } else {
        struct nvn_gpu_samp_s *s = item.state == NVN_GPU_POOL_READY ? pool_live_samp(item.resource.samp) : dummy;
        if (!s) { *reason = "pool sampler handle invalid or released"; return NVN_GPU_E_ARG; }
        *obj = s;
        *image = (VkDescriptorImageInfo){.sampler = integer ? s->int_sampler : s->sampler};
    }
    return NVN_GPU_OK;
}

nvn_gpu_rc nvn_gpu_pool_create(const nvn_gpu_pool_desc *d, nvn_gpu_pool_table *out, nvn_gpu_err *err) {
    if (!out) return fail(err, NVN_GPU_E_ARG, "pool out is null");
    *out = NULL;
    if (!d || (!pool_is_image(d->kind) && d->kind != NVN_GPU_POOL_SAMPLER && d->kind != NVN_GPU_POOL_IMAGE_TBUF) ||
        (d->count && !d->items) || d->sampler_integer > 1 || (d->kind != NVN_GPU_POOL_SAMPLER && d->sampler_integer))
        return fail(err, NVN_GPU_E_ARG, "pool kind or items invalid");
    if (!session_accepting()) return fail(err, NVN_GPU_E_STOPPED, "pool session closed");
    if (!g.dev->descriptor_indexing_enabled)
        return fail(err, NVN_GPU_E_UNSUPPORTED, "pool requires enabled descriptor indexing");
    if (d->kind == NVN_GPU_POOL_IMAGE_TBUF && !g.dev->tbuf_array_indexing_enabled)
        return fail(err, NVN_GPU_E_UNSUPPORTED, "texel buffer pool requires shaderUniformTexelBufferArrayNonUniformIndexing");
    const VkPhysicalDeviceLimits *l = &g.dev->properties.limits;
    const int image_kind = d->kind != NVN_GPU_POOL_SAMPLER;
    uint32_t lim1 = image_kind ? l->maxPerStageDescriptorSampledImages : l->maxPerStageDescriptorSamplers;
    uint32_t lim2 = image_kind ? l->maxDescriptorSetSampledImages : l->maxDescriptorSetSamplers;
    if (d->kind == NVN_GPU_POOL_STORAGE_IMAGE) {
        lim1 = l->maxPerStageDescriptorStorageImages;
        lim2 = l->maxDescriptorSetStorageImages;
    }
    if (d->count >= UINT16_MAX || (uint64_t)d->count + 1 > lim1 || (uint64_t)d->count + 1 > lim2 ||
        (image_kind && (uint64_t)d->count + 1 > l->maxPerStageResources))
        return fail(err, NVN_GPU_E_UNSUPPORTED, "pool descriptor count exceeds stage, set or layout limit");
    struct nvn_gpu_pool_table_s *t = calloc(1, sizeof *t);
    if (!t) return fail(err, NVN_GPU_E_OOM, "pool table allocation failed");
    t->kind = d->kind; t->count = d->count; t->sampler_integer = d->sampler_integer;
    t->objects = calloc((size_t)d->count + 1, sizeof *t->objects);
    t->images = calloc((size_t)d->count + 1, sizeof *t->images);
    if (d->kind == NVN_GPU_POOL_IMAGE_TBUF) t->tbufs = calloc((size_t)d->count + 1, sizeof *t->tbufs);
    if (!t->objects || !t->images || (d->kind == NVN_GPU_POOL_IMAGE_TBUF && !t->tbufs)) {
        free(t->objects); free(t->images); free(t->tbufs); free(t);
        return fail(err, NVN_GPU_E_OOM, "pool entries allocation failed");
    }
    int error = 0; const char *reason = NULL;
    pthread_mutex_lock(&g_mu);
    if (g.closing) { error = NVN_GPU_E_STOPPED; reason = "pool session closing"; goto failed; }
    struct nvn_gpu_view_s *dv = NULL; struct nvn_gpu_samp_s *ds = NULL; int cls = -1;
    if (d->kind == NVN_GPU_POOL_IMAGE_TBUF) {
        dv = pool_live_view(d->dummy.view); cls = pool_view_class(dv);
        if (cls < 0 || !dv->buffer_view) { error = NVN_GPU_E_ARG; reason = "pool dummy buffer view invalid"; goto failed; }
    } else if (d->kind == NVN_GPU_POOL_STORAGE_IMAGE) {
        dv = pool_live_view(d->dummy.view); cls = pool_view_class(dv);
        if (cls < 0 || !dv->tex || !(dv->usage & VK_IMAGE_USAGE_STORAGE_BIT) || dv->levels != 1 || dv->swizzled ||
            (dv->tex->usage & VK_IMAGE_USAGE_SAMPLED_BIT)) {
            error = NVN_GPU_E_ARG; reason = "storage image pool requires a dedicated writable dummy"; goto failed;
        }
    } else if (d->kind == NVN_GPU_POOL_IMAGE) {
        dv = pool_live_view(d->dummy.view); cls = pool_view_class(dv);
        if (cls < 0 || !(dv->tex->usage & VK_IMAGE_USAGE_SAMPLED_BIT)) { error = NVN_GPU_E_ARG; reason = "pool dummy image invalid"; goto failed; }
    } else {
        ds = pool_live_samp(d->dummy.samp);
        if (!ds) { error = NVN_GPU_E_ARG; reason = "pool dummy sampler invalid"; goto failed; }
    }
    void *dummy = dv ? (void *)dv : ds;
    const int type = dv ? REF_VIEW : REF_SAMP;
    for (uint32_t i = 0; i <= d->count; i++) {
        const nvn_gpu_pool_item item = i == d->count ? (nvn_gpu_pool_item){.state = NVN_GPU_POOL_EMPTY} : d->items[i];
        error = pool_normalize_item(t->kind, t->sampler_integer, dummy, cls, item, &t->objects[i], &t->images[i],
                                    t->tbufs ? &t->tbufs[i] : NULL, &reason);
        if (error != NVN_GPU_OK) goto failed;
        ref_bump(t->objects[i], type);
    }
    if (pool_is_image(d->kind)) pool_build_index(t);
    t->uid = ++g_pool_uid;
    t->next = g.pools; g.pools = t;
    pthread_mutex_unlock(&g_mu);
    *out = t; return rc(NVN_GPU_OK);
failed:
    pool_destroy_locked(t);
    pthread_mutex_unlock(&g_mu);
    return fail(err, error, "%s", reason);
}

// 版本史（B，12-11）：增量快照记 (uid, 直接前身 uid, 改动槽)，表释放后仍留着，供空闲整池组沿前身链求「它装着的版本 → 这一笔要的版本」
//   之间所有改动槽的并集，只写并集。原先只认直接前身：过场后组表每帧出约 6 个新版本、每种布局各要一组，空闲组几乎从不恰好是直接前身，
//   一律整表重写——vivo 一款大型 3D 游戏过场后每帧整池写入 290 万项，录制线程 83% 耗在 vkUpdateDescriptorSets（约 58 ms / 帧）。
//   环形 PHIST_N 项，按 uid 取模定位、核 uid；被挤掉的版本查不到 = 链断，调用方整表写（正确性不依赖史书多长）。
enum { PHIST_N = 256, PHIST_DEPTH = 128 };
struct pool_hist { uint64_t uid, parent; uint32_t *changed, n; };
static struct pool_hist g_phist[PHIST_N];
static pthread_mutex_t g_phist_mu = PTHREAD_MUTEX_INITIALIZER;

static void phist_put(uint64_t uid, uint64_t parent, const uint32_t *changed, uint32_t n) {
    uint32_t *copy = n ? malloc((size_t)n * sizeof *copy) : NULL;
    if (n && !copy) return;   // 记不下 = 以后查不到这一代 = 链断整表写，不影响正确
    if (n) memcpy(copy, changed, (size_t)n * sizeof *copy);
    pthread_mutex_lock(&g_phist_mu);
    struct pool_hist *h = &g_phist[uid % PHIST_N];
    free(h->changed);
    *h = (struct pool_hist){uid, parent, copy, n};
    pthread_mutex_unlock(&g_phist_mu);
}

// 持 g_phist_mu。from → to 沿 to 的前身链走：改动槽数之和（上界，含重复）；-1 = 链断 / 超过 PHIST_DEPTH 代 / 和超过 limit。
static int64_t phist_cost_locked(uint64_t from, uint64_t to, uint64_t limit) {
    uint64_t sum = 0;
    for (uint32_t d = 0; to != from; d++) {
        if (d >= PHIST_DEPTH) return -1;
        const struct pool_hist *h = &g_phist[to % PHIST_N];
        if (h->uid != to || !h->parent) return -1;
        sum += h->n;
        if (sum > limit) return -1;
        to = h->parent;
    }
    return (int64_t)sum;
}

// from → to 的改动槽并集写进位图 bits（count + 1 位，调用方清零）；0 = 链断（这期间被挤出史书），调用方整表写。
static int phist_union(uint64_t from, uint64_t to, uint64_t *bits) {
    pthread_mutex_lock(&g_phist_mu);
    for (uint32_t d = 0; to != from; d++) {
        const struct pool_hist *h = &g_phist[to % PHIST_N];
        if (d >= PHIST_DEPTH || h->uid != to || !h->parent) { pthread_mutex_unlock(&g_phist_mu); return 0; }
        for (uint32_t i = 0; i < h->n; i++) bits[h->changed[i] >> 6] |= 1ull << (h->changed[i] & 63);
        to = h->parent;
    }
    pthread_mutex_unlock(&g_phist_mu);
    return 1;
}

nvn_gpu_rc nvn_gpu_pool_update(nvn_gpu_pool_table old, const nvn_gpu_pool_patch *changes, uint32_t n,
                              nvn_gpu_pool_table *out, nvn_gpu_err *err) {
    if (!out) return fail(err, NVN_GPU_E_ARG, "pool out is null");
    *out = NULL;
    if (!old || !changes || !n || n >= UINT16_MAX) return fail(err, NVN_GPU_E_ARG, "pool delta invalid");
    if (!session_accepting()) return fail(err, NVN_GPU_E_STOPPED, "pool session closed");
    const char *reason = "pool delta allocation failed";
    int error = NVN_GPU_E_OOM;
    struct pool_update_entry { uint32_t slot; void *object; VkDescriptorImageInfo image; VkBufferView buffer_view; };
    struct pool_update_entry local[16], *pending = n <= 16 ? local : malloc((size_t)n * sizeof *pending);
    if (!pending) return fail(err, error, "%s", reason);
    struct nvn_gpu_pool_table_s *t = NULL;
    pthread_mutex_lock(&g_mu);
    if (g.closing) { error = NVN_GPU_E_STOPPED; reason = "pool session closing"; goto done; }
    struct nvn_gpu_pool_table_s *prev = g.pools;
    while (prev && prev != old) prev = prev->next;
    if (!prev || prev->released || n > prev->count) { error = NVN_GPU_E_ARG; reason = "pool delta base invalid"; goto done; }
    void *dummy = prev->objects[prev->count];
    const int is_image = prev->kind != NVN_GPU_POOL_SAMPLER;
    const int cls = is_image ? pool_view_class(dummy) : -1;
    uint32_t changed = 0;
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t at = changes[i].index;
        if (at >= prev->count || (i && at <= changes[i - 1].index)) {
            error = NVN_GPU_E_ARG; reason = "pool delta slots not strictly increasing or out of range"; goto done;
        }
        struct pool_update_entry *entry = &pending[changed];
        error = pool_normalize_item(prev->kind, prev->sampler_integer, dummy, cls, changes[i].item,
                                    &entry->object, &entry->image, prev->tbufs ? &entry->buffer_view : NULL, &reason);
        if (error != NVN_GPU_OK) goto done;
        if (entry->object != prev->objects[at]) { entry->slot = at; changed++; }
    }
    if (!changed) { *out = old; goto done; }   // 同一视图或采样器，RT 唤醒后无需复制整表。
    error = NVN_GPU_E_OOM;
    reason = "pool delta allocation failed";
    t = calloc(1, sizeof *t);
    if (!t) goto done;
    const uint32_t count = prev->count + 1;
    t->kind = prev->kind; t->count = prev->count; t->sampler_integer = prev->sampler_integer;
    t->objects = pool_blk_get((size_t)count * sizeof *t->objects);
    t->images = pool_blk_get((size_t)count * sizeof *t->images);
    t->changed = malloc((size_t)changed * sizeof *t->changed);
    if (prev->tbufs) t->tbufs = pool_blk_get((size_t)count * sizeof *t->tbufs);
    if (!t->objects || !t->images || !t->changed || (prev->tbufs && !t->tbufs)) goto done;
    memcpy(t->objects, prev->objects, (size_t)count * sizeof *t->objects);
    memcpy(t->images, prev->images, (size_t)count * sizeof *t->images);
    if (t->tbufs) memcpy(t->tbufs, prev->tbufs, (size_t)count * sizeof *t->tbufs);
    t->nchanged = changed;
    for (uint32_t i = 0; i < changed; i++) {
        const uint32_t at = pending[i].slot;
        t->changed[i] = at;
        t->objects[at] = pending[i].object;
        t->images[at] = pending[i].image;
        if (t->tbufs) t->tbufs[at] = pending[i].buffer_view;
    }
    for (uint32_t i = 0; i < count; i++) ref_bump(t->objects[i], is_image ? REF_VIEW : REF_SAMP);
    if (pool_is_image(prev->kind)) pool_build_index(t);
    t->parent_uid = prev->uid;
    t->uid = ++g_pool_uid;
    phist_put(t->uid, t->parent_uid, t->changed, t->nchanged);
    t->next = g.pools; g.pools = t;
    *out = t;
    t = NULL;
    error = NVN_GPU_OK;
done:
    pthread_mutex_unlock(&g_mu);
    if (pending != local) free(pending);
    if (t) { free(t->objects); free(t->images); free(t->tbufs); free(t->changed); free(t); }
    return error == NVN_GPU_OK ? rc(error) : fail(err, error, "%s", reason);
}

// Limits apply to the full pipeline layout, including bindings outside the pool.
// Samplers count against sampler limits but not maxPerStageResources.
static const char *pool_pipeline_limit(const struct nvn_gpu_pipe_s *p, const nvn_gpu_pipe_desc *graphics) {
    const VkPhysicalDeviceLimits *l = &g.dev->properties.limits;
    uint64_t storage = 0, stage_storage[6] = {0};
    uint64_t images = 0, samplers = 0, stage_images[6] = {0}, stage_samplers[6] = {0}, resources[6] = {0};
    for (uint32_t set = 0; set < p->nset; set++) {
        const struct dset_lay *layout = p->dlay[set];
        if (!layout) return "pool layout missing";
        for (uint32_t i = 0; i < layout->nb; i++) {
            const struct dset_lb *b = &layout->b[i];
            int image = b->type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || b->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || b->type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
            int store = b->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE || b->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
            int sampler = b->type == VK_DESCRIPTOR_TYPE_SAMPLER || b->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            int resource = b->type != VK_DESCRIPTOR_TYPE_SAMPLER;
            if (store) storage += b->count;
            if (image) images += b->count;
            if (sampler) samplers += b->count;
            for (int st = 0; st <= NVN_GPU_SH_CS; st++) if (b->stages & vk_shader_stage((nvn_gpu_stage)st)) {
                if (store) stage_storage[st] += b->count;
                if (image) stage_images[st] += b->count;
                if (sampler) stage_samplers[st] += b->count;
                if (resource) resources[st] += b->count;
            }
        }
    }
    if (graphics) for (uint32_t i = 0; i < 8; i++) if (graphics->cfmt[i]) resources[NVN_GPU_SH_FS]++;
    if (storage > l->maxDescriptorSetStorageImages) return "本机 pool maxDescriptorSetStorageImages exceeded";
    if (images > l->maxDescriptorSetSampledImages) return "本机 pool maxDescriptorSetSampledImages exceeded";
    if (samplers > l->maxDescriptorSetSamplers) return "本机 pool maxDescriptorSetSamplers exceeded";
    for (int st = 0; st <= NVN_GPU_SH_CS; st++) {
        if (stage_storage[st] > l->maxPerStageDescriptorStorageImages) return "本机 pool maxPerStageDescriptorStorageImages exceeded";
        if (stage_images[st] > l->maxPerStageDescriptorSampledImages) return "本机 pool maxPerStageDescriptorSampledImages exceeded";
        if (stage_samplers[st] > l->maxPerStageDescriptorSamplers) return "本机 pool maxPerStageDescriptorSamplers exceeded";
        if (resources[st] > l->maxPerStageResources) return "本机 pool maxPerStageResources exceeded";
    }
    return NULL;
}

// Pool-sourced bindings opt in to preflight even when their individual counts are small.
static int pool_shader_source(const struct nvn_gpu_shader_s *sh) {
    if (!sh) return 0;
    for (uint32_t i = 0; i < sh->nent; i++)
        if (sh->ents[i].src_kind == NVN_RB_TEXP || sh->ents[i].src_kind == NVN_RB_SAMPP || sh->ents[i].src_kind == NVN_RB_IMGP) return 1;
    return 0;
}
static const char *pool_pipeline_preflight(const struct nvn_gpu_pipe_s *p, const nvn_gpu_pipe_desc *graphics,
                                           const struct nvn_gpu_shader_s *compute) {
    if (pool_shader_source(compute)) return pool_pipeline_limit(p, graphics);
    if (graphics) for (int st = 0; st < 5; st++)
        if (pool_shader_source(graphics->st[st].sh)) return pool_pipeline_limit(p, graphics);
    return NULL;
}

static nvn_gpu_rc pool_bind_error(nvn_gpu_cmd c, nvn_gpu_err *err, int code, const char *message) {
    if (c) set_sticky(c, code, "%s", message);
    return fail(err, code, "%s", message);
}

// 池表不在「句柄活到 cmd 完成」的核心保证内（release 线程：[任意]），所以「在册 + 未释放 + 加引用」
// 必须在同一个 g_mu 临界区里完成；在此之前对入参只比较指针、不解引用（销毁前一定先摘链）。
// 成功：本段持一份引用（登记在 c->refs）；失败：0，不入引用表。
#ifdef S2A_NVK_POOL_HOST_TEST
static void (*g_pool_test_hook)(nvn_gpu_pool_table);
void nvn_gpu_vk_test_pool_hook(void (*fn)(nvn_gpu_pool_table)) { g_pool_test_hook = fn; }
#endif
static int pool_cmd_ref(struct nvn_gpu_cmd_s *c, nvn_gpu_pool_table t) {
    pthread_mutex_lock(&g_mu);
    struct nvn_gpu_pool_table_s *p = g.pools;
    while (p && p != t) p = p->next;
    if (!p || p->released) { pthread_mutex_unlock(&g_mu); return 0; }
    p->refs++;
    pthread_mutex_unlock(&g_mu);
    return cmd_ref_append(c, t, REF_POOL);   // OOM 时内部已归还这一份引用
}

// 布局 / 限额检查失败时归还刚加的那一份（录制线程单线程，引用表最后一项就是它）。
static void pool_cmd_unref(struct nvn_gpu_cmd_s *c, nvn_gpu_pool_table t) {
    if (c->nrefs && c->refs[c->nrefs - 1].obj == t && c->refs[c->nrefs - 1].type == REF_POOL) c->nrefs--;
    pthread_mutex_lock(&g_mu);
    unref_locked(&g, t, REF_POOL);
    pthread_mutex_unlock(&g_mu);
}

static int pool_layout_matches(nvn_gpu_pool_table t, const nvn_gpu_layout_ent *e, int st) {
    if (e->count != t->count + 1) return 0;
    switch (t->kind) {
    case NVN_GPU_POOL_IMAGE: return e->cls == NVN_GPU_RES_TEX && e->src_kind == NVN_RB_TEXP;
    case NVN_GPU_POOL_IMAGE_TBUF: return e->cls == NVN_GPU_RES_TBUF && e->src_kind == NVN_RB_TEXP;
    case NVN_GPU_POOL_STORAGE_IMAGE: return st == NVN_GPU_SH_CS && e->cls == NVN_GPU_RES_IMAGE && e->src_kind == NVN_RB_IMGP;
    default: return e->cls == NVN_GPU_RES_SAMP && e->src_kind == NVN_RB_SAMPP;
    }
}
static VkDescriptorType pool_descriptor_type(uint32_t kind) {
    switch (kind) {
    case NVN_GPU_POOL_IMAGE: return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    case NVN_GPU_POOL_IMAGE_TBUF: return VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
    case NVN_GPU_POOL_STORAGE_IMAGE: return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    default: return VK_DESCRIPTOR_TYPE_SAMPLER;
    }
}

nvn_gpu_rc nvn_gpu_pool_bind(nvn_gpu_cmd c, nvn_gpu_stage st, uint32_t ent, nvn_gpu_pool_table t, nvn_gpu_err *err) {
    if (!c || !t || (uint32_t)st > NVN_GPU_SH_CS || ent >= 64 || !c->pipe || ent >= c->pipe->stage_nent[st])
        return pool_bind_error(c, err, NVN_GPU_E_ARG, "pool bind command, stage or entry invalid");
    if (!rc_is(c->sticky, NVN_GPU_OK)) return fail(err, c->sticky.code, "%s", c->why);
    if (!pool_cmd_ref(c, t)) {
        if (!rc_is(c->sticky, NVN_GPU_OK)) return fail(err, c->sticky.code, "%s", c->why);
        return pool_bind_error(c, err, NVN_GPU_E_ARG, "pool table invalid or released");
    }
#ifdef S2A_NVK_POOL_HOST_TEST
    if (g_pool_test_hook) { void (*hook)(nvn_gpu_pool_table) = g_pool_test_hook; g_pool_test_hook = NULL; hook(t); }
#endif
    // 下面可以安全解引用 t：本段已持一份引用，release 只能置 released，销毁推迟到段完成 / abort。
    const nvn_gpu_layout_ent *e = &c->pipe->stage_ents[st][ent];
    if (e->set >= NVK_NSET || !pool_layout_matches(t, e, st)) {
        pool_cmd_unref(c, t);
        return pool_bind_error(c, err, NVN_GPU_E_LAYOUT, "pool table type, size or set conflicts with shader layout");
    }
    const char *limit = pool_pipeline_limit(c->pipe, c->pipe->is_gfx ? &c->pipe->key : NULL);
    if (limit) { pool_cmd_unref(c, t); return pool_bind_error(c, err, NVN_GPU_E_UNSUPPORTED, limit); }
    for (uint32_t i = 0; i < c->nbinds[st]; i++)
        if (c->binds[st][i].b.ent == ent) {
            pool_cmd_unref(c, t);
            return pool_bind_error(c, err, NVN_GPU_E_LAYOUT, "pool conflicts with ordinary binding");
        }
    c->pool_binds[st][ent] = t; c->pool_active = 1; c->desc_dirty |= 1u << e->set;
    return rc(NVN_GPU_OK);
}
void nvn_gpu_pool_release(nvn_gpu_pool_table t) {
    if (!t) return;
    pthread_mutex_lock(&g_mu);
    struct nvn_gpu_pool_table_s *found = g.pools;
    while (found && found != t) found = found->next;
    if (found && !found->released) {
        found->released = 1; rel_epoch_bump();
        if (!found->refs) pool_destroy_locked(found);
    }
    pthread_mutex_unlock(&g_mu);
}

// 整池组的键里「这个池绑定」那一项：（绑定号, 池快照序号）混成 64 位，两路独立混合（两路都撞才会误认；备忘 / 回收没有「内容再核对」这一步，键要足够强）。
// 用序号不用指针：池快照销毁后地址会被新表复用，指针相同不代表内容相同；序号全进程单调增、不复用。每组各项相加（与阶段顺序无关）。
static inline uint64_t pool_key_mix1(uint32_t binding, uint64_t uid) {
    uint64_t x = uid * 0x9E3779B97F4A7C15ull + binding + 1u;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull; x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
static inline uint64_t pool_key_mix2(uint32_t binding, uint64_t uid) {
    uint64_t x = (uid + 0x632BE59BD9B4E019ull) * 0xD6E8FEB86659FD93ull ^ ((uint64_t)binding << 32 | 0x85EBCA6Bu);
    x ^= x >> 32; x *= 0xFF51AFD7ED558CCDull; x ^= x >> 33; x *= 0xC4CEB9FE1A85EC53ull;
    return x ^ (x >> 29);
}

// 本笔哪些组带整池数组（mask），以及每组的键与第一张池快照（info[set]；组内同一池绑定被多个阶段共用只算一次）。
static int pool_set_mask(struct nvn_gpu_cmd_s *c, const struct nvn_gpu_pipe_s *p, int compute, uint32_t *mask, struct pool_set_info *info) {
    *mask = 0;
    nvn_gpu_pool_table seen[NVK_NSET][32] = {{0}}; uint32_t bind[NVK_NSET][32] = {{0}}, n[NVK_NSET] = {0};
    for (int st = compute ? NVN_GPU_SH_CS : 0; st < (compute ? NVN_GPU_SH_CS + 1 : 5); st++) {
        for (uint32_t i = 0; i < 64; i++) {
            nvn_gpu_pool_table t = c->pool_binds[st][i]; if (!t) continue;
            if (i >= p->stage_nent[st]) { set_sticky(c, NVN_GPU_E_LAYOUT, "pool entry missing from pipeline"); return 0; }
            const nvn_gpu_layout_ent *e = &p->stage_ents[st][i];
            if (e->set >= p->nset || !pool_layout_matches(t, e, st)) {
                set_sticky(c, NVN_GPU_E_LAYOUT, "pool table does not match pipeline"); return 0;
            }
            uint32_t k = 0; while (k < n[e->set] && bind[e->set][k] != e->binding) k++;
            if (k == n[e->set]) {
                if (k == 32) { set_sticky(c, NVN_GPU_E_LAYOUT, "too many pool bindings"); return 0; }
                bind[e->set][k] = e->binding; seen[e->set][k] = t; n[e->set]++;
                info[e->set].k1 += pool_key_mix1(e->binding, t->uid); info[e->set].k2 += pool_key_mix2(e->binding, t->uid);
                if (t->parent_uid) {
                    info[e->set].prior_k1 += pool_key_mix1(e->binding, t->parent_uid) - pool_key_mix1(e->binding, t->uid);
                    info[e->set].prior_k2 += pool_key_mix2(e->binding, t->parent_uid) - pool_key_mix2(e->binding, t->uid);
                    info[e->set].delta = 1;
                }
                if (!info[e->set].own) info[e->set].own = t;
                if (info[e->set].nb < PRS_HELD) { info[e->set].bind[info[e->set].nb] = e->binding; info[e->set].uid[info[e->set].nb] = t->uid; }
                info[e->set].nb++;
            } else if (seen[e->set][k] != t) { set_sticky(c, NVN_GPU_E_LAYOUT, "shared pool binding differs across stages"); return 0; }
            *mask |= 1u << e->set;
        }
    }
    return 1;
}

static int pool_alloc_set(struct nvn_gpu_cmd_s *c, const struct nvn_gpu_pipe_s *p, uint32_t set, VkDescriptorSet *out) {
    const int tm = g_draw_tm; const uint64_t t0 = tm ? now_ns() : 0;   // 读数：建池 + 分组用多久（nvk_diag 的 GPUTIME 位 开着才计）
    const struct dset_lay *l = p->dlay[set]; VkDescriptorPoolSize sizes[32] = {{0}}; uint32_t ns = 0;
    if (!l) { set_sticky(c, NVN_GPU_E_LAYOUT, "pool set layout missing"); return 0; }
    for (uint32_t i = 0; i < l->nb; i++) {
        uint32_t j = 0; while (j < ns && sizes[j].type != (VkDescriptorType)l->b[i].type) j++;
        if (j == ns) { sizes[ns].type = (VkDescriptorType)l->b[i].type; ns++; }
        if (UINT32_MAX - sizes[j].descriptorCount < l->b[i].count) { set_sticky(c, NVN_GPU_E_UNSUPPORTED, "pool descriptor count overflow"); return 0; }
        sizes[j].descriptorCount += l->b[i].count;
    }
    if (c->pool_ndpools == c->pool_dpool_cap) {
        uint32_t cap = c->pool_dpool_cap ? c->pool_dpool_cap * 2 : 4;
        VkDescriptorPool *v = realloc(c->pool_dpools, (size_t)cap * sizeof *v);
        if (!v) { set_sticky(c, NVN_GPU_E_OOM, "pool descriptor ownership allocation failed"); return 0; }
        c->pool_dpools = v; c->pool_dpool_cap = cap;
    }
    VkDescriptorPoolCreateInfo ci = {0}; ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    ci.maxSets = 1; ci.poolSizeCount = ns; ci.pPoolSizes = sizes; VkDescriptorPool dp = VK_NULL_HANDLE;
    VkResult vr = vkCreateDescriptorPool(g.d, &ci, NULL, &dp);
    if (vr != VK_SUCCESS) { set_sticky(c, NVN_GPU_E_OOM, "pool vkCreateDescriptorPool failed %d", vr); return 0; }
    c->pool_dpools[c->pool_ndpools++] = dp;
    VkDescriptorSetAllocateInfo ai = {0}; ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = dp; ai.descriptorSetCount = 1; ai.pSetLayouts = &p->dsl[set];
    vr = vkAllocateDescriptorSets(g.d, &ai, out);
    if (vr != VK_SUCCESS) { set_sticky(c, NVN_GPU_E_OOM, "pool vkAllocateDescriptorSets failed %d", vr); return 0; }
    __atomic_fetch_add(&g_pool_n[PN_NEW], 1, __ATOMIC_RELAXED);
    if (tm) __atomic_fetch_add(&g_pool_ns[0], now_ns() - t0, __ATOMIC_RELAXED);
    return 1;
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// 整池组回收（nvk_pool_rec，缺省开；0 = 关，回到「每笔新建一个单组专用池、整表重写、段完成销毁」的老路径，A/B 与负对照用）。
// 真机读数（一款 3D 游戏的标题场景，稳态每帧；同一个包只差本开关，3 局中位）：关回收（只剩段内备忘）时要 289.2 个整池组，段内备忘命中 127.3 个，向驱动新建 164.2 个；整池写入 241 万项（85.0 毫秒），建池 + 分组 12.1 毫秒，上屏 6.3 帧 / 秒；开回收后新建 0 个、整池写入 424 项（0.0 毫秒），上屏 23.7 帧 / 秒。
// 池快照建好就不可变，整池里写的内容只由「布局 + 池快照序号」决定，
// 所以整池组用完不销毁，按布局放回空闲串；下一笔要同样的池快照（键同 pool_set_mask）时取回来，整张表不用重写，只写这一笔的普通绑定（它们本来就要写）。
// 键对不上的空闲组也拿来用（省掉建池、分组），整表重写。
// 反馈拷贝在用时，整池里被拷贝的那几个视图要换成快照（老路径：整表复制一份再换）：回收的组只对那几项发补丁写入，补丁记在本段名下，
// 段完成时在 finish_cmd 最先一步按正典内容写回，再放回空闲串；空闲串里的组内容永远是「纯正典」。
// 为什么对：
// 1) 回收组里的整池条目只会是（a）正典（池快照里的视图 / 采样器）或（b）本段的补丁；补丁段内打、段完成还原，其间这个组只属于这一段。
// 2) 取到的组键与这一笔相同，就是里面写着的正是这几张池快照（序号全进程单调增、不复用）；这几张表本段已持引用（pool_cmd_ref），表里的视图 / 采样器活到段完成。
//    键对不上就整表重写：整池数组每一项都被覆盖，空闲组里不会残留已销毁表的句柄被用到。键只在整表写完之后才记（prs_mark）。
// 3) 普通绑定部分与老的按布局回收（dset_take）同一套「写法签名」守卫：同一布局下这一笔的写法与表项里定下的不同，不从这一项取、走老路径。
// 4) 放回发生在段完成之后（GPU 不再用）；放弃的段在 finish_cmd 最开头先清空两级回放队列。补丁还原先于快照视图销毁、先于表引用归还。
// 总量按字节封顶：在用 + 空闲的回收组估算字节合计 ≤ g_prs_cap（缺省 384 MB）；空闲串另有 g_prs_idle_cap，缺省与总量封顶相等（空闲 ≤ 总量，等于只有总量封顶在起作用：
// 一帧用到的整池组在各段完成时一起放回空闲串，空闲封顶设成总量的一半就可能比一帧的用量还小，每帧放回时淘汰超出的、下一帧又重建；这个口子留给用例和调参）。要新建而放不下时，先淘汰全局最久没用的空闲组
// （各表项空闲串的头最老，seq 全局递增），淘汰完还放不下才退回老路径；段完成放回时空闲超封顶，同样先淘汰最久没用的。碰锁、写法不同、补丁太多、内存不够也一律退回老路径，不拦任何操作。
// ---------------------------------------------------------------------------------------------------------------------------------------------------
struct pool_patch { uint32_t binding, idx; VkDescriptorImageInfo canon; };   // 本段在回收组里改过的一项：位置 + 它的正典内容（段完成时写回）
#define PRS_NSZ 32
struct pool_rs { struct pool_rs *next; VkDescriptorPool pool; VkDescriptorSet set; uint64_t k1, k2; uint64_t bytes, seq;
                 uint32_t nheld, hbind[PRS_HELD]; uint64_t huid[PRS_HELD];
                 uint32_t nsz; VkDescriptorPoolSize sz[PRS_NSZ]; };   // sz / nsz：建这个池时的每类项数（跨布局改用时核「装得下」）   // nheld / hbind / huid：里面装着的每个池绑定是哪一版（prs_mark 记；0 = 不知道）   // 一个可回收的整池组：独占一个池（maxSets = 1）；k1 / k2 = 里面各池绑定现在写着哪几张表（0, 0 = 内容未知）；bytes = 这个池的估算字节；seq = 最近一次放回空闲串的序号（越小越久没用）
struct pool_rbin { struct pool_rbin *next; const struct dset_lay *lay; struct pool_rs **free; uint32_t nfree, cap; uint64_t sig; uint8_t sig_set; uint64_t bytes; };   // 每个布局结构一项：空闲串（先放回的在前，seq 递增）+ 普通绑定的写法签名 + 这个布局一个整池组的估算字节
struct prs_use { struct pool_rs *rs; struct pool_rbin *bin; struct pool_patch *patch; uint32_t npatch;
                 uint32_t nfrom, fbind[PRS_HELD]; uint64_t from[PRS_HELD]; };   // 走增量时：取到时组里每个池绑定装的版本（写入按它求并集）   // 本段取过的一个回收组
static struct pool_rbin *g_prs_bins;
static int g_prs_closed = 1;

// 向驱动建一个独占池（maxSets = 1）并分出一组；NULL = 建不出（调用方退回老路径）。
// 布局要的每类项数（建池参数）；-1 = 类型超过 PRS_NSZ 种或项数溢出
static int prs_lay_sizes(const struct dset_lay *l, VkDescriptorPoolSize sizes[PRS_NSZ]) {
    uint32_t ns = 0; memset(sizes, 0, PRS_NSZ * sizeof *sizes);
    for (uint32_t i = 0; i < l->nb; i++) {
        uint32_t j = 0; while (j < ns && sizes[j].type != (VkDescriptorType)l->b[i].type) j++;
        if (j == ns) { if (ns == PRS_NSZ) return -1; sizes[ns].type = (VkDescriptorType)l->b[i].type; ns++; }
        if (UINT32_MAX - sizes[j].descriptorCount < l->b[i].count) return -1;
        sizes[j].descriptorCount += l->b[i].count;
    }
    return (int)ns;
}
// 池 rs 装得下这组每类项数（maxSets 都是 1、flags 都是 0：只比每类数量）
static int prs_covers(const struct pool_rs *rs, const VkDescriptorPoolSize *sizes, int ns) {
    for (int i = 0; i < ns; i++) {
        uint32_t have = 0; for (uint32_t j = 0; j < rs->nsz; j++) if (rs->sz[j].type == sizes[i].type) have += rs->sz[j].descriptorCount;
        if (have < sizes[i].descriptorCount) return 0;
    }
    return 1;
}
static struct pool_rs *prs_make(const struct dset_lay *l) {
    VkDescriptorPoolSize sizes[PRS_NSZ]; const int nsi = prs_lay_sizes(l, sizes);
    if (nsi < 0) return NULL;
    const uint32_t ns = (uint32_t)nsi;
    struct pool_rs *rs = calloc(1, sizeof *rs);
    if (!rs) return NULL;
    rs->nsz = ns; memcpy(rs->sz, sizes, ns * sizeof *sizes);
    VkDescriptorPoolCreateInfo ci = {0}; ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    ci.maxSets = 1; ci.poolSizeCount = ns; ci.pPoolSizes = sizes;
    if (vkCreateDescriptorPool(g.d, &ci, NULL, &rs->pool) != VK_SUCCESS) { free(rs); return NULL; }
    VkDescriptorSetAllocateInfo ai = {0}; ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = rs->pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &l->dsl;
    if (vkAllocateDescriptorSets(g.d, &ai, &rs->set) != VK_SUCCESS) { vkDestroyDescriptorPool(g.d, rs->pool, NULL); free(rs); return NULL; }
    return rs;
}
static int prs_push(struct pool_rbin *b, struct pool_rs *rs) {   // 持 g_prs_mu；0 = 内存不够
    if (b->nfree == b->cap) {
        uint32_t cap = b->cap ? b->cap * 2 : 16;
        struct pool_rs **n = realloc(b->free, (size_t)cap * sizeof *n);
        if (!n) return 0;
        b->free = n; b->cap = cap;
    }
    b->free[b->nfree++] = rs;
    return 1;
}
// 一个整池组的真字节：布局里每条绑定的项数 × 该类型的平台单价（g_desc_bytes），至少 PRS_GROUP_MIN_BYTES（绑定数有上限，乘法不会溢出 64 位）。
static uint64_t prs_lay_bytes(const struct dset_lay *l) {
    uint64_t bytes = 0;
    for (uint32_t i = 0; i < l->nb; i++) bytes += (uint64_t)l->b[i].count * desc_bytes((VkDescriptorType)l->b[i].type);
    return bytes < PRS_GROUP_MIN_BYTES ? PRS_GROUP_MIN_BYTES : bytes;
}
// 持 g_prs_mu：从空闲串里摘走最久没用的一个组（各表项空闲串的头是该串里最老的，seq 递增；全局取 seq 最小的头）并把账扣掉；没有空闲组返回 NULL。
// 返回的组已不在任何串里，由调用方在锁外销毁（空闲组的段都已完成，GPU 不再用）。
static struct pool_rs *prs_evict_oldest_locked(void) {
    struct pool_rbin *ob = NULL;
    for (struct pool_rbin *b = g_prs_bins; b; b = b->next)
        if (b->nfree && (!ob || b->free[0]->seq < ob->free[0]->seq)) ob = b;
    if (!ob) return NULL;
    struct pool_rs *rs = ob->free[0];
    memmove(ob->free, ob->free + 1, (size_t)(ob->nfree - 1) * sizeof *ob->free);
    ob->nfree--;
    g_prs_idle--; g_prs_total--; g_prs_idle_bytes -= rs->bytes; g_prs_bytes -= rs->bytes;
    __atomic_fetch_add(&g_prs_evict, 1, __ATOMIC_RELAXED);
    return rs;
}
// 持 g_prs_mu：到封顶要新组时，先找别的布局里最久没用、池装得下这组（每类项数都够）的空闲组，摘出来改给本布局用
//   （锁外 vkResetDescriptorPool + 按本布局重分一组），驱动不真删真建。整池组的池规模都由游戏贴图池 / 采样器池项数定，各布局基本相同，
//   所以这条几乎总能命中。真机 12-17 trMx10h：原先淘汰 = 真删 + 再真建，末段每秒建删 54–68 个约 26 MiB 的池（约 1.7 GB/秒），
//   gpu_game 账外涨到 4.5 GB、全机 OOM 被杀。摘出的组总数、总字节都不变（池还是那个池），只扣空闲账。
static struct pool_rs *prs_xlay_take_locked(const struct pool_rbin *self, const VkDescriptorPoolSize *sizes, int ns) {
    struct pool_rbin *ob = NULL; uint32_t oi = 0;
    for (struct pool_rbin *b = g_prs_bins; b; b = b->next) {
        if (b == self) continue;
        for (uint32_t i = 0; i < b->nfree; i++)   // 串内按放回先后排（头最老）：每串取第一个装得下的
            if (prs_covers(b->free[i], sizes, ns)) { if (!ob || b->free[i]->seq < ob->free[oi]->seq) { ob = b; oi = i; } break; }
    }
    if (!ob) return NULL;
    struct pool_rs *rs = ob->free[oi];
    memmove(ob->free + oi, ob->free + oi + 1, (size_t)(ob->nfree - oi - 1) * sizeof *ob->free);
    ob->nfree--; g_prs_idle--; g_prs_idle_bytes -= rs->bytes;
    return rs;
}
static void prs_destroy_list(struct pool_rs *dead) {   // 锁外销毁（建出来的池连 CPU 侧结构一起）
    while (dead) { struct pool_rs *nx = dead->next; vkDestroyDescriptorPool(g.d, dead->pool, NULL); free(dead); dead = nx; }
}
// 取组。1 = 取到（*out = 组；*valid = 里面的整池内容已经是这一笔要的，不用再写；*uidx = 本段取用记录里的下标），0 = 没取到（调用方走 pool_alloc_set）。
// 先在空闲串里找键完全相同的（命中，整池免写）；没有就拿最老的一个（整表重写，省建池）；空闲串空了才向驱动要，到上限就不要了。
static int prs_take(struct nvn_gpu_cmd_s *c, const struct nvn_gpu_pipe_s *p, uint32_t set, uint64_t sig, const struct pool_set_info *si,
                    VkDescriptorSet *out, int *valid, uint32_t *uidx) {
    const struct dset_lay *l = set < NVK_NSET ? p->dlay[set] : NULL;
    if (!l || !si->own) return 0;
    const int tm = g_draw_tm; const uint64_t t0 = tm ? now_ns() : 0;
    if (c->prs_n == c->prs_cap) {   // 先给本段的取用记录留好位置，之后取到的组一定记得下来
        const uint32_t cap = c->prs_cap ? c->prs_cap * 2 : 64;
        struct prs_use *n = realloc(c->prs_use, (size_t)cap * sizeof *n);
        if (!n) { __atomic_fetch_add(&g_prs_why[0], 1, __ATOMIC_RELAXED); __atomic_fetch_add(&g_pool_n[PN_RFALL], 1, __ATOMIC_RELAXED); return 0; }
        c->prs_use = n; c->prs_cap = cap;
    }
    struct pool_rs *rs = NULL, *dead = NULL; struct pool_rbin *b = NULL;
    int hit = 0, predecessor = 0, chain = 0, reserve = 0, xlay = 0, why = -1; uint64_t nb = 0;
    if (pthread_mutex_trylock(&g_prs_mu) != 0) why = 0;
    else {
        if (g_prs_closed) why = 0;
        else {
            for (b = g_prs_bins; b && b->lay != l; b = b->next) {}
            if (!b && (b = calloc(1, sizeof *b))) { b->lay = l; b->bytes = prs_lay_bytes(l); b->next = g_prs_bins; g_prs_bins = b; }
            if (!b) why = 0;
            else if (b->sig_set && b->sig != sig) { why = 1; b = NULL; }   // 写法不同：不从这一项取
            else {
                uint32_t at = b->nfree;
                for (uint32_t i = b->nfree; i-- > 0;) if (b->free[i]->k1 == si->k1 && b->free[i]->k2 == si->k2) { at = i; hit = 1; break; }
                if (!hit && si->delta)
                    for (uint32_t i = b->nfree; i-- > 0;)
                        if (b->free[i]->k1 == si->k1 + si->prior_k1 &&
                            b->free[i]->k2 == si->k2 + si->prior_k2) {
                            at = i; predecessor = 1; break;
                        }
                // 前身链（B）：键对不上、也不是直接前身时，找「装着的每个池绑定都在这一笔所要版本的前身链上」的空闲组，取改动最少的那个，
                //   写入时只写链上改动槽的并集（pool_write_delta）。上限：改动和超过整表一半就不值得，照旧整表写。
                if (!hit && !predecessor && si->nb && si->nb <= PRS_HELD && si->own && b->nfree) {
                    const uint64_t limit = ((uint64_t)si->own->count + 1) * si->nb / 2;
                    int64_t best = -1;
                    pthread_mutex_lock(&g_phist_mu);
                    for (uint32_t i = b->nfree; i-- > 0;) {
                        const struct pool_rs *f = b->free[i];
                        if (f->nheld != si->nb) continue;
                        int64_t cost = 0;
                        for (uint32_t j = 0; j < si->nb && cost >= 0; j++) {
                            uint32_t h = 0; while (h < f->nheld && f->hbind[h] != si->bind[j]) h++;
                            const int64_t cj = h < f->nheld ? phist_cost_locked(f->huid[h], si->uid[j], limit) : -1;
                            cost = cj < 0 ? -1 : cost + cj;
                        }
                        if (cost >= 0 && (best < 0 || cost < best)) { best = cost; at = i; chain = 1; if (!cost) break; }
                    }
                    pthread_mutex_unlock(&g_phist_mu);
                }
                if (!hit && !predecessor && !chain && b->nfree) at = 0;
                if (at < b->nfree) {
                    rs = b->free[at];
                    memmove(b->free + at, b->free + at + 1, (size_t)(b->nfree - at - 1) * sizeof *b->free);
                    b->nfree--; g_prs_idle--; g_prs_idle_bytes -= rs->bytes;
                } else {
                    // 要向驱动新建一个：总量按字节封顶，放不下先淘汰全局最久没用的空闲组（任何布局的都算），淘汰完还放不下才退回老路径
                    //   放不下时先改用别的布局里装得下的空闲组（池重置、不真删真建，见 prs_xlay_take_locked）
                    nb = b->bytes;
                    VkDescriptorPoolSize xs[PRS_NSZ]; int xn;
                    if (g_prs_bytes + nb > g_prs_cap && (xn = prs_lay_sizes(l, xs)) >= 0 && (rs = prs_xlay_take_locked(b, xs, xn))) xlay = 1;
                    else {
                        for (struct pool_rs *ev; g_prs_bytes + nb > g_prs_cap && (ev = prs_evict_oldest_locked()); ) { ev->next = dead; dead = ev; }
                        if (g_prs_bytes + nb > g_prs_cap) { why = 2; b = NULL; }   // 到上限
                        else { g_prs_total++; g_prs_bytes += nb; reserve = 1; }
                    }
                }
                if (b && !b->sig_set) { b->sig = sig; b->sig_set = 1; }   // 第一次取到组：这一项的写法定为这一笔的
            }
        }
        pthread_mutex_unlock(&g_prs_mu);
    }
    prs_destroy_list(dead);   // 被淘汰的空闲组在锁外销毁
    if (xlay) {   // 改用的组（锁外）：空闲组的段都已完成，GPU 不再用；池重置后按本布局分一组，内容未知（整表重写）
        VkDescriptorSetAllocateInfo ai = {0}; ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = rs->pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &l->dsl;
        if (vkResetDescriptorPool(g.d, rs->pool, 0) != VK_SUCCESS || vkAllocateDescriptorSets(g.d, &ai, &rs->set) != VK_SUCCESS) {
            vkDestroyDescriptorPool(g.d, rs->pool, NULL);
            pthread_mutex_lock(&g_prs_mu);
            if (g_prs_total) g_prs_total--;
            g_prs_bytes = g_prs_bytes >= rs->bytes ? g_prs_bytes - rs->bytes : 0;
            pthread_mutex_unlock(&g_prs_mu);
            free(rs); rs = NULL; why = 0;
        } else { rs->k1 = rs->k2 = 0; rs->nheld = 0; }
    }
    if (reserve) {   // 向驱动要（锁外）：建池 + 分组
        rs = prs_make(l);
        if (!rs) {
            pthread_mutex_lock(&g_prs_mu);
            if (g_prs_total) g_prs_total--;
            g_prs_bytes = g_prs_bytes >= nb ? g_prs_bytes - nb : 0;
            pthread_mutex_unlock(&g_prs_mu);
            why = 0;
        } else { rs->bytes = nb; if (tm) __atomic_fetch_add(&g_pool_ns[0], now_ns() - t0, __ATOMIC_RELAXED); }
    }
    if (!rs) {
        if (why < 0) why = 0;
        __atomic_fetch_add(&g_prs_why[why], 1, __ATOMIC_RELAXED); __atomic_fetch_add(&g_pool_n[PN_RFALL], 1, __ATOMIC_RELAXED);
        return 0;
    }
    c->prs_use[c->prs_n].rs = rs; c->prs_use[c->prs_n].bin = b; c->prs_use[c->prs_n].patch = NULL; c->prs_use[c->prs_n].npatch = 0;
    c->prs_use[c->prs_n].nfrom = 0;
    if (chain) {   // 取到时组里装的版本：写入按它求并集（prs_mark 稍后会把组改记成这一笔的版本）
        c->prs_use[c->prs_n].nfrom = rs->nheld;
        for (uint32_t j = 0; j < rs->nheld; j++) { c->prs_use[c->prs_n].fbind[j] = rs->hbind[j]; c->prs_use[c->prs_n].from[j] = rs->huid[j]; }
    }
    *uidx = c->prs_n++; *out = rs->set; *valid = hit;
    if (predecessor || chain) *valid = POOL_SET_DELTA;
    if (chain) __atomic_fetch_add(&g_pool_n[PN_RCHAIN], 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_pool_n[hit ? PN_RHIT : reserve ? PN_RNEW : xlay ? PN_RXLAY : PN_RMISS], 1, __ATOMIC_RELAXED);
    if (tm) __atomic_fetch_add(&g_pool_ns[2], now_ns() - t0, __ATOMIC_RELAXED);
    return 1;
}
// 整表写完才记「里面写着哪几张表」：写之前 / 写到一半失败都保持原键（或未知），空闲串里不会有「键对、内容错」的组。
static void prs_mark(struct nvn_gpu_cmd_s *c, uint32_t uidx, const struct pool_set_info *si) {
    c->prs_use[uidx].rs->k1 = si->k1; c->prs_use[uidx].rs->k2 = si->k2;
    struct pool_rs *rs = c->prs_use[uidx].rs;
    rs->nheld = si->nb <= PRS_HELD ? si->nb : 0;
    for (uint32_t j = 0; j < rs->nheld; j++) { rs->hbind[j] = si->bind[j]; rs->huid[j] = si->uid[j]; }
}
// 反馈拷贝在用时，这一笔整池（图像池）里要换成快照的项：按反馈记录的顺序、与老路径 feedback_view 同一口径（同一个视图出现在几处就换几处；同一项只认第一条记录）。
// 返回 0 = 要换的项太多（超过 PRS_PATCH_MAX），这一笔整个走老路径。
static int prs_plan(struct nvn_gpu_cmd_s *c, const struct nvn_gpu_pipe_s *p, int compute, uint32_t mask, struct prs_plan *pl) {
    pl->n = 0;
    uint32_t nseen = 0; struct { uint32_t set, binding; } seen[24];   // 已经算过的（组, 绑定）：同一池绑定被几个阶段共用只算一次
    for (int st = compute ? NVN_GPU_SH_CS : 0; st < (compute ? NVN_GPU_SH_CS + 1 : 5); st++) {
        for (uint32_t i = 0; i < 64; i++) {
            nvn_gpu_pool_table t = c->pool_binds[st][i];
            if (!t || t->kind != NVN_GPU_POOL_IMAGE || i >= p->stage_nent[st]) continue;
            const nvn_gpu_layout_ent *e = &p->stage_ents[st][i];
            if (!(mask & (1u << e->set))) continue;
            uint32_t q = 0; while (q < nseen && !(seen[q].set == e->set && seen[q].binding == e->binding)) q++;
            if (q < nseen) continue;
            if (nseen == 24) { __atomic_fetch_add(&g_prs_why[3], 1, __ATOMIC_RELAXED); return 0; }
            seen[nseen].set = e->set; seen[nseen].binding = e->binding; nseen++;
            for (const struct feedback_copy *f = c->feedback; f != c->feedback_stop; f = f->next) {
                for (uint32_t k = 0; k <= t->count; k++) {
                    if (t->objects[k] != (void *)f->source) continue;
                    uint32_t d = 0; while (d < pl->n && !(pl->e[d].set == e->set && pl->e[d].binding == e->binding && pl->e[d].idx == k)) d++;
                    if (d < pl->n) continue;   // 更靠前的记录已经认领了这一项
                    if (pl->n == PRS_PATCH_MAX) { __atomic_fetch_add(&g_prs_why[3], 1, __ATOMIC_RELAXED); return 0; }
                    pl->e[pl->n].set = e->set; pl->e[pl->n].binding = e->binding; pl->e[pl->n].idx = k;
                    pl->e[pl->n].view = f->view; pl->e[pl->n].canon = t->images[k];
                    pl->n++;
                }
            }
        }
    }
    return 1;
}
// 把计划里属于回收组的补丁写进去（正典内容已经就绪），并记在本段取用记录名下（段完成时写回）。0 = 内存不够（置粘滞错误，这一段不会提交）。
static int prs_apply(struct nvn_gpu_cmd_s *c, const struct prs_plan *pl, uint32_t rec_mask, const uint32_t *uidx) {
    for (uint32_t set = 0; set < NVK_NSET; set++) {
        if (!(rec_mask >> set & 1)) continue;
        uint32_t n = 0; for (uint32_t k = 0; k < pl->n; k++) if (pl->e[k].set == set) n++;
        if (!n) continue;
        struct prs_use *u = &c->prs_use[uidx[set]];
        struct pool_patch *pp = malloc((size_t)n * sizeof *pp);
        if (!pp) { set_sticky(c, NVN_GPU_E_OOM, "pool patch allocation failed"); return 0; }
        VkWriteDescriptorSet w[PRS_PATCH_MAX]; VkDescriptorImageInfo ii[PRS_PATCH_MAX]; uint32_t m = 0;
        for (uint32_t k = 0; k < pl->n; k++) {
            if (pl->e[k].set != set) continue;
            pp[m].binding = pl->e[k].binding; pp[m].idx = pl->e[k].idx; pp[m].canon = pl->e[k].canon;
            ii[m] = pl->e[k].canon; ii[m].imageView = pl->e[k].view;
            memset(&w[m], 0, sizeof w[m]); w[m].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[m].dstSet = u->rs->set; w[m].dstBinding = pl->e[k].binding; w[m].dstArrayElement = pl->e[k].idx;
            w[m].descriptorCount = 1; w[m].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; w[m].pImageInfo = &ii[m];
            m++;
        }
        vkUpdateDescriptorSets(g.d, m, w, 0, NULL);
        u->patch = pp; u->npatch = m;
        __atomic_fetch_add(&g_pool_n[PN_RPATCH], m, __ATOMIC_RELAXED);
    }
    return 1;
}
// 段结束（finish_cmd 最先一步，放弃的段已先清空两级回放队列）：补丁按正典内容写回，再把组放回各自表项的空闲串；放不回（会话已收尾 / 空闲到上限 / 内存不够）的销毁。
static void prs_release(struct nvn_gpu_cmd_s *c, int executed) {
    (void)executed;
    if (c->prs_n) {
        const int tm = g_draw_tm; const uint64_t t0 = tm ? now_ns() : 0;
        for (uint32_t i = 0; i < c->prs_n; i++) {
            struct prs_use *u = &c->prs_use[i];
            if (!u->npatch) { free(u->patch); u->patch = NULL; continue; }
            VkWriteDescriptorSet w[PRS_PATCH_MAX]; VkDescriptorImageInfo ii[PRS_PATCH_MAX];
            for (uint32_t k = 0; k < u->npatch; k++) {
                ii[k] = u->patch[k].canon;
                memset(&w[k], 0, sizeof w[k]); w[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[k].dstSet = u->rs->set; w[k].dstBinding = u->patch[k].binding; w[k].dstArrayElement = u->patch[k].idx;
                w[k].descriptorCount = 1; w[k].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; w[k].pImageInfo = &ii[k];
            }
            vkUpdateDescriptorSets(g.d, u->npatch, w, 0, NULL);
            free(u->patch); u->patch = NULL; u->npatch = 0;
        }
        struct pool_rs *dead = NULL;
        pthread_mutex_lock(&g_prs_mu);
        for (uint32_t i = 0; i < c->prs_n; i++) {
            struct pool_rs *rs = c->prs_use[i].rs;
            if (!g_prs_closed && rs->bytes <= g_prs_idle_cap) {
                // 放回后空闲占用会超过空闲封顶：先淘汰空闲串里最久没用的组（刚用完的这一个最新，留下），再放回
                for (struct pool_rs *ev; g_prs_idle_bytes + rs->bytes > g_prs_idle_cap && (ev = prs_evict_oldest_locked()); ) { ev->next = dead; dead = ev; }
                if (prs_push(c->prs_use[i].bin, rs)) { rs->seq = ++g_prs_seq; g_prs_idle++; g_prs_idle_bytes += rs->bytes; continue; }
            }
            if (g_prs_total) g_prs_total--;
            g_prs_bytes = g_prs_bytes >= rs->bytes ? g_prs_bytes - rs->bytes : 0;
            rs->next = dead; dead = rs;
        }
        pthread_mutex_unlock(&g_prs_mu);
        prs_destroy_list(dead);
        if (tm) __atomic_fetch_add(&g_pool_ns[2], now_ns() - t0, __ATOMIC_RELAXED);
    }
    free(c->prs_use); c->prs_use = NULL; c->prs_n = c->prs_cap = 0;
}
static void prs_open(void) {
    pthread_mutex_lock(&g_prs_mu);
    g_prs_closed = 0; g_prs_total = g_prs_idle = 0; g_prs_bytes = g_prs_idle_bytes = 0; g_prs_seq = 0;
    int mb = nvn_plat_flag("nvk_pool_rec_mb", PRS_CAP_MB);   // 调试包压低封顶验淘汰；玩家包恒取缺省。不收 ≤ 0（没有「不封顶」）
    if (mb < 1 || mb > 65536) mb = PRS_CAP_MB;
    g_prs_cap = (uint64_t)mb << 20; g_prs_idle_cap = g_prs_cap;
    for (int i = 0; i < 4; i++) g_prs_why[i] = 0;
    pthread_mutex_unlock(&g_prs_mu);
}
static void prs_close(void) {   // 会话收尾：所有段都完成了、设备空闲；空闲组连池一起销毁
    pthread_mutex_lock(&g_prs_mu);
    g_prs_closed = 1;
    for (struct pool_rbin *b = g_prs_bins, *nx; b; b = nx) {
        nx = b->next;
        for (uint32_t i = 0; i < b->nfree; i++) { vkDestroyDescriptorPool(g.d, b->free[i]->pool, NULL); free(b->free[i]); }
        free(b->free); free(b);
    }
    g_prs_bins = NULL; g_prs_total = g_prs_idle = 0; g_prs_bytes = g_prs_idle_bytes = 0;
    pthread_mutex_unlock(&g_prs_mu);
    pthread_mutex_lock(&g_phist_mu);   // 版本史随空闲组一起清（版本号全进程单调，不清也不会撞，只为放内存）
    for (uint32_t i = 0; i < PHIST_N; i++) { free(g_phist[i].changed); g_phist[i] = (struct pool_hist){0}; }
    pthread_mutex_unlock(&g_phist_mu);
}

// canon：这些组（位）整池写正典内容，不换反馈快照（回收的组：快照另走补丁，见 prs_plan / prs_apply）。
static int pool_write_sets(struct nvn_gpu_cmd_s *c, const struct nvn_gpu_pipe_s *p, int compute, uint32_t dirty, uint32_t canon) {
    VkWriteDescriptorSet writes[6 * 64]; uint32_t n = 0; uint64_t elems = 0;   // elems：这一次整池写入的描述符项数（读数）
    VkDescriptorImageInfo *copies[6 * 64] = {0};
    for (int st = compute ? NVN_GPU_SH_CS : 0; st < (compute ? NVN_GPU_SH_CS + 1 : 5); st++) {
        for (uint32_t i = 0; i < 64; i++) {
            nvn_gpu_pool_table t = c->pool_binds[st][i]; if (!t) continue;
            const nvn_gpu_layout_ent *e = &p->stage_ents[st][i]; if (!(dirty & (1u << e->set))) continue;
            uint32_t j = 0; for (; j < n; j++) if (writes[j].dstSet == c->desc_sets[e->set] && writes[j].dstBinding == e->binding) break;
            if (j < n) continue;
            VkWriteDescriptorSet w = {0}; w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = c->desc_sets[e->set]; w.dstBinding = e->binding; w.descriptorCount = t->count + 1;
            w.descriptorType = pool_descriptor_type(t->kind);
            w.pImageInfo = t->images;
            if (t->kind == NVN_GPU_POOL_IMAGE_TBUF) { w.pImageInfo = NULL; w.pTexelBufferView = t->tbufs; }
            if (t->kind == NVN_GPU_POOL_IMAGE && (c->feedback_sets & (1u << e->set)) && !(canon & (1u << e->set))) {
                VkDescriptorImageInfo *images = malloc(((size_t)t->count + 1) * sizeof *images);
                if (!images) {
                    for (uint32_t k = 0; k < n; k++) free(copies[k]);
                    set_sticky(c, NVN_GPU_E_OOM, "feedback pool descriptors allocation failed"); return 0;
                }
                memcpy(images, t->images, ((size_t)t->count + 1) * sizeof *images);
                for (uint32_t k = 0; k <= t->count; k++) images[k].imageView = feedback_view(c, t->objects[k]);
                copies[n] = images; w.pImageInfo = images;
            }
            elems += w.descriptorCount;
            writes[n++] = w;
        }
    }
    if (n) {
        const int tm = g_draw_tm; const uint64_t t0 = tm ? now_ns() : 0;
        vkUpdateDescriptorSets(g.d, n, writes, 0, NULL);
        if (tm) __atomic_fetch_add(&g_pool_ns[1], now_ns() - t0, __ATOMIC_RELAXED);
        __atomic_fetch_add(&g_pool_n[PN_ELEMS], elems, __ATOMIC_RELAXED);
    }
    for (uint32_t k = 0; k < n; k++) free(copies[k]);
    return 1;
}

// 组已在前身的段完成后放回。其余槽都由当前快照保活，仅写直接后继的变更槽。
static void pool_write_delta(struct nvn_gpu_cmd_s *c, const struct nvn_gpu_pipe_s *p, int compute, uint32_t mask, const uint32_t *uidx) {
    VkWriteDescriptorSet writes[64];
    uint32_t n = 0, elems = 0;
    uint32_t seen[NVK_NSET][32], counts[NVK_NSET] = {0};
    const int tm = g_draw_tm;
    const uint64_t begin = tm ? now_ns() : 0;
    for (int st = compute ? NVN_GPU_SH_CS : 0; st < (compute ? NVN_GPU_SH_CS + 1 : 5); st++) {
        for (uint32_t i = 0; i < 64; i++) {
            const struct nvn_gpu_pool_table_s *t = c->pool_binds[st][i];
            if (!t) continue;
            const nvn_gpu_layout_ent *e = &p->stage_ents[st][i];
            if (!(mask & (1u << e->set))) continue;
            uint32_t k = 0;
            while (k < counts[e->set] && seen[e->set][k] != e->binding) k++;
            if (k < counts[e->set]) continue;
            seen[e->set][counts[e->set]++] = e->binding;   // pool_set_mask 已验证每组至多 32 个池绑定
            const struct prs_use *u = &c->prs_use[uidx[e->set]];
            if (u->nfrom) {   // 前身链（prs_take 的 chain）：组里装的是 from 版，写 from → t 链上改动槽的并集
                uint32_t h = 0; while (h < u->nfrom && u->fbind[h] != e->binding) h++;
                if (h < u->nfrom && u->from[h] == t->uid) continue;   // 这个池绑定没换版本
                uint64_t bits[(UINT16_MAX + 64) / 64];
                const uint32_t nwords = (t->count + 1 + 63) / 64;
                memset(bits, 0, nwords * sizeof *bits);
                if (h == u->nfrom || !phist_union(u->from[h], t->uid, bits)) {   // 链在取组之后被挤出史书：整表写这个绑定（正确性兜底）
                    memset(bits, 0xff, nwords * sizeof *bits);
                    if ((t->count + 1) & 63) bits[nwords - 1] = (1ull << ((t->count + 1) & 63)) - 1;
                }
                for (uint32_t w = 0; w < nwords; w++) {
                    for (uint64_t v = bits[w]; v;) {
                        const uint32_t first = w * 64 + (uint32_t)__builtin_ctzll(v);
                        uint32_t count = 0;
                        while (first + count <= t->count && (bits[(first + count) >> 6] >> ((first + count) & 63) & 1)) {
                            bits[(first + count) >> 6] &= ~(1ull << ((first + count) & 63)); count++;
                        }
                        v = bits[w];
                        writes[n++] = (VkWriteDescriptorSet){
                            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = c->desc_sets[e->set],
                            .dstBinding = e->binding, .dstArrayElement = first, .descriptorCount = count,
                            .descriptorType = pool_descriptor_type(t->kind),
                            .pImageInfo = t->kind == NVN_GPU_POOL_IMAGE_TBUF ? NULL : t->images + first,
                            .pTexelBufferView = t->kind == NVN_GPU_POOL_IMAGE_TBUF ? t->tbufs + first : NULL,
                        };
                        elems += count;
                        if (n == sizeof writes / sizeof writes[0]) { vkUpdateDescriptorSets(g.d, n, writes, 0, NULL); n = 0; }
                    }
                }
                continue;
            }
            if (!t->nchanged) continue;
            for (uint32_t j = 0; j < t->nchanged;) {
                const uint32_t first = t->changed[j++];
                uint32_t count = 1;
                while (j < t->nchanged && t->changed[j] == first + count) { j++; count++; }
                writes[n++] = (VkWriteDescriptorSet){
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = c->desc_sets[e->set],
                    .dstBinding = e->binding, .dstArrayElement = first, .descriptorCount = count,
                    .descriptorType = pool_descriptor_type(t->kind),
                    .pImageInfo = t->kind == NVN_GPU_POOL_IMAGE_TBUF ? NULL : t->images + first,
                    .pTexelBufferView = t->kind == NVN_GPU_POOL_IMAGE_TBUF ? t->tbufs + first : NULL,
                };
                elems += count;
                if (n == sizeof writes / sizeof writes[0]) { vkUpdateDescriptorSets(g.d, n, writes, 0, NULL); n = 0; }
            }
        }
    }
    if (n) vkUpdateDescriptorSets(g.d, n, writes, 0, NULL);
    __atomic_fetch_add(&g_pool_n[PN_ELEMS], elems, __ATOMIC_RELAXED);
    if (tm) __atomic_fetch_add(&g_pool_ns[1], now_ns() - begin, __ATOMIC_RELAXED);
}

#ifdef S2A_NVK_POOL_HOST_TEST
// 用例读整池组读数（只增不清零，用例自取前后差）：0 要的组数 1 段内备忘命中 2 新建 3 因反馈拷贝在用而绕开备忘 4 整池写入的描述符项数
// 5 回收取到键相同的空闲组 6 取到键不同的 7 向驱动新建 8 没走回收（退回老路径）9 反馈补丁写入的项数 10 前身链 11 到封顶改用别的布局的空闲组。
uint64_t nvn_gpu_vk_test_pool_sets(int which) { return which >= 0 && which < PN_N ? __atomic_load_n(&g_pool_n[which], __ATOMIC_RELAXED) : 0; }
void nvn_gpu_vk_test_pool_memo_refresh(void) { g_pmemo_cur = -1; }   // 用例改了 nvk_pool_memo / nvk_pool_rec 的读值后，让后端下一笔绑定就重读，不等 256 次
// 整池组回收读数：0 现存组（在用 + 空闲）1 其中空闲 2 没走回收：碰锁或内存不够 3 写法不同 4 到上限 5 补丁太多
// 6 现存组的估算字节 7 其中空闲的估算字节 8 按字节封顶淘汰的空闲组（累计，用例自取前后差）9 每个描述符项多少真字节（平台单价表，各类同价）
// 10 当前总量封顶（字节）11 当前空闲封顶（字节）。
uint64_t nvn_gpu_vk_test_prs(int which) {
    uint64_t v = 0;
    pthread_mutex_lock(&g_prs_mu);
    if (which == 0) v = g_prs_total; else if (which == 1) v = g_prs_idle;
    else if (which >= 2 && which <= 5) v = __atomic_load_n(&g_prs_why[which - 2], __ATOMIC_RELAXED);
    else if (which == 6) v = g_prs_bytes; else if (which == 7) v = g_prs_idle_bytes;
    else if (which == 8) v = __atomic_load_n(&g_prs_evict, __ATOMIC_RELAXED);
    else if (which == 9) v = desc_bytes(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);   // 平台单价表各类同价（g_desc_bytes），用例按它乘项数
    else if (which == 10) v = g_prs_cap; else if (which == 11) v = g_prs_idle_cap;
    pthread_mutex_unlock(&g_prs_mu);
    return v;
}
// 销毁全部空闲的回收组（用例要一张干净的空闲串：设备空闲、没有在途段时调）。
void nvn_gpu_vk_test_prs_trim(void) {
    pthread_mutex_lock(&g_prs_mu);
    for (struct pool_rbin *b = g_prs_bins; b; b = b->next) {
        for (uint32_t i = 0; i < b->nfree; i++) {
            vkDestroyDescriptorPool(g.d, b->free[i]->pool, NULL);
            if (g_prs_total) g_prs_total--;
            g_prs_bytes = g_prs_bytes >= b->free[i]->bytes ? g_prs_bytes - b->free[i]->bytes : 0;
            free(b->free[i]);
        }
        b->nfree = 0;
    }
    g_prs_idle = 0; g_prs_idle_bytes = 0;
    pthread_mutex_unlock(&g_prs_mu);
}
// 压低 / 还原回收的封顶（cap = 0 还原缺省）：cap = 总量封顶字节，keep = 空闲封顶字节；验「放不下先淘汰最久没用的空闲组」「淘汰完还放不下退回老路径」「空闲超过空闲封顶就淘汰」。
void nvn_gpu_vk_test_prs_limit(uint64_t cap, uint64_t keep) {
    pthread_mutex_lock(&g_prs_mu);
    g_prs_cap = cap ? cap : (uint64_t)PRS_CAP_MB << 20; g_prs_idle_cap = cap ? keep : (uint64_t)PRS_CAP_MB << 20;
    pthread_mutex_unlock(&g_prs_mu);
}
int nvn_gpu_vk_test_pool_refs(nvn_gpu_pool_table t) {
    pthread_mutex_lock(&g_mu);
    struct nvn_gpu_pool_table_s *p = g.pools;
    while (p && p != t) p = p->next;
    int refs = p ? p->refs : 0;
    pthread_mutex_unlock(&g_mu);
    return refs;
}
int nvn_gpu_vk_test_pool_live(nvn_gpu_pool_table t) {
    pthread_mutex_lock(&g_mu);
    struct nvn_gpu_pool_table_s *p = g.pools;
    while (p && p != t) p = p->next;
    int live = p != NULL;
    pthread_mutex_unlock(&g_mu);
    return live;
}

// ---------------------------------------------------------------- bind 竞态夹具
// 不建 VkDevice：手工造在册空表 + 假 cmd/pipe，只跑 nvn_gpu_pool_bind 的句柄与锁路径。
// 受控交错由 g_pool_test_hook 提供：bind 取到引用之后（修前等价于「验活之后、取引用之前」）
// 同线程执行 release，判据直接看「bind 取到的是不是已释放/已销毁的表」。
static void pool_test_release_hook(nvn_gpu_pool_table t) { nvn_gpu_pool_release(t); }

// 放掉本段最后加的那一份池表引用。与修法无关，修前修后都能编过。
static void pool_test_drop_cmd_ref(struct nvn_gpu_cmd_s *c, nvn_gpu_pool_table t) {
    if (c->nrefs && c->refs[c->nrefs - 1].obj == t && c->refs[c->nrefs - 1].type == REF_POOL) c->nrefs--;
    pthread_mutex_lock(&g_mu);
    unref_locked(&g, t, REF_POOL);
    pthread_mutex_unlock(&g_mu);
}

static struct nvn_gpu_pool_table_s *pool_test_make_table(void) {
    struct nvn_gpu_pool_table_s *t = calloc(1, sizeof *t);
    if (!t) return NULL;
    t->kind = NVN_GPU_POOL_IMAGE; t->count = 0;
    t->objects = calloc(1, sizeof *t->objects);
    t->images = calloc(1, sizeof *t->images);
    if (!t->objects || !t->images) { free(t->objects); free(t->images); free(t); return NULL; }
    pthread_mutex_lock(&g_mu);
    t->next = g.pools; g.pools = t;
    pthread_mutex_unlock(&g_mu);
    return t;
}

static struct nvn_gpu_pipe_s *pool_test_make_pipe(uint16_t count) {
    struct nvn_gpu_pipe_s *p = calloc(1, sizeof *p);
    nvn_gpu_layout_ent *e = calloc(1, sizeof *e);
    struct dset_lay *l = calloc(1, sizeof *l + sizeof(struct dset_lb));
    if (!p || !e || !l) { free(p); free(e); free(l); return NULL; }
    p->nset = 1; p->stage_nent[NVN_GPU_SH_CS] = 1;
    p->stage_ents[NVN_GPU_SH_CS] = e;
    p->dlay[0] = l;
    l->nb = 1;
    l->b[0] = (struct dset_lb){ .binding = 0, .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                .count = 1, .stages = VK_SHADER_STAGE_COMPUTE_BIT };
    *e = (nvn_gpu_layout_ent){ .set = 0, .cls = NVN_GPU_RES_TEX, .count = count,
                               .binding = 0, .src_kind = NVN_RB_TEXP, .stages = 1u << NVN_GPU_SH_CS };
    return p;
}

// 假设备：bind 的管线限额预检只读 limits；不建实例 / 设备。
static struct s2a_vk_device *pool_test_fake_dev(void) {
    struct s2a_vk_device *d = calloc(1, sizeof *d);
    if (!d) return NULL;
    d->properties.limits.maxDescriptorSetSampledImages = 1000000;
    d->properties.limits.maxDescriptorSetSamplers = 1000000;
    d->properties.limits.maxPerStageDescriptorSampledImages = 1000000;
    d->properties.limits.maxPerStageDescriptorSamplers = 1000000;
    d->properties.limits.maxPerStageResources = 1000000;
    return d;
}

static void pool_test_free_cmd(struct nvn_gpu_cmd_s *c) {
    if (!c) return;
    free(c->refs); free(c->refseen); free(c);
}

// 只用宿主句柄走真实建表和绑定。采样零图不能当占位图，空项、类型不符项和表尾必须共用独立的可写视图。
int nvn_gpu_vk_test_storage_pool(void) {
    struct s2a_vk_device *dev = pool_test_fake_dev();
    struct nvn_gpu_pipe_s *p = pool_test_make_pipe(4);
    struct nvn_gpu_cmd_s *c = calloc(1, sizeof *c);
    if (!dev || !p || !c) return 1;
    struct s2a_vk_device *saved = g.dev;
    int was_open = g_open, bad = 0;
    g.dev = dev; g_open = 1; dev->descriptor_indexing_enabled = 1;
    dev->properties.limits.maxDescriptorSetStorageImages = dev->properties.limits.maxPerStageDescriptorStorageImages = 4;
    struct nvn_gpu_tex_s tex[3] = {0};
    struct nvn_gpu_view_s v[3] = {0};
    for (int i = 0; i < 3; i++) {
        tex[i].image = (VkImage)(uintptr_t)(i + 1);
        tex[i].usage = i ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT;
        v[i].tex = &tex[i]; v[i].usage = tex[i].usage; v[i].levels = 1;
        v[i].nvn_format = NVN_FORMAT_R32UI; v[i].view = (VkImageView)(uintptr_t)(100 + i);
        view_link_locked(&g, &v[i]);
    }
    v[0].type = VK_IMAGE_VIEW_TYPE_3D;
    nvn_gpu_pool_item items[3] = {{.state = NVN_GPU_POOL_READY, .resource.view = &v[1]},
                                   {.state = NVN_GPU_POOL_READY, .resource.view = &v[0]}, {0}};
    nvn_gpu_pool_desc d = {.kind = NVN_GPU_POOL_STORAGE_IMAGE, .count = 3, .items = items, .dummy.view = &v[0]};
    nvn_gpu_pool_table t = NULL; nvn_gpu_err err = {0};
    if (nvn_gpu_ok(nvn_gpu_pool_create(&d, &t, &err))) { bad++; nvn_gpu_pool_release(t); }
    d.dummy.view = &v[2];
    if (!nvn_gpu_ok(nvn_gpu_pool_create(&d, &t, &err))) bad++;
    else {
        bad += t->images[1].imageView != v[2].view || nvn_gpu_pool_texture_at(t, 1) != NULL;
        nvn_gpu_pool_release(t);
        t = NULL;
    }
    bad += image_create_error(VK_ERROR_OUT_OF_DEVICE_MEMORY) != NVN_GPU_E_OOM ||
           image_create_error(VK_ERROR_DEVICE_LOST) != NVN_GPU_E_DEVICE ||
           image_create_error(VK_ERROR_FORMAT_NOT_SUPPORTED) != NVN_GPU_E_UNSUPPORTED;
    // 同维度、同格式，槽 1 的实际视图缺存储用途。槽 0 仍须能写，槽 1 和表尾共用专属占位图。
    v[0].type = v[1].type;
    if (!nvn_gpu_ok(nvn_gpu_pool_create(&d, &t, &err))) { printf("FAIL create storage image pool: %s\n", err.why); bad++; }
    else {
        for (unsigned i = 0; i <= 3; i++)
            bad += t->images[i].imageView != v[i ? 2 : 1].view || t->images[i].imageLayout != VK_IMAGE_LAYOUT_GENERAL;
        bad += pool_descriptor_type(t->kind) != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bad += !nvn_gpu_pool_has_texture(t, &tex[1]) || nvn_gpu_pool_texture_at(t, 0) != &tex[1] || nvn_gpu_pool_texture_at(t, 1) != NULL;
        c->pipe = p; p->stage_ents[NVN_GPU_SH_CS]->cls = NVN_GPU_RES_IMAGE;
        nvn_gpu_layout_ent *e = p->stage_ents[NVN_GPU_SH_CS];
        e->src_kind = NVN_RB_IMGP; e->access = NVN_GPU_ACC_RW;
        const uint32_t header[] = {0x07230203u, 0x10300, 0, 1, 0};
        uint32_t *out = NULL; int changed = 0;
        bad += dp_candidate(e) || pool_layout_matches(t, e, NVN_GPU_SH_FS);
        bad += nvn_vk_pool_set_remap(NVN_GPU_SH_CS, header, 5, e, 1, NVK_PSET, &out) != NVK_POOL_SET_SKIP || out != NULL;
        bad += nvn_vk_gpl_sets_remap(1, header, 5, e, 1, &out, &changed) != NVK_GPL_SETS_SKIP || out != NULL;
        nvn_gpu_pool_patch patch = {.index = 2, .item = items[0]};
        nvn_gpu_pool_table next = NULL;
        if (!nvn_gpu_ok(nvn_gpu_pool_update(t, &patch, 1, &next, &err)) || !next || next == t) bad++;
        else {
            bad += nvn_gpu_pool_texture_at(next, 2) != &tex[1] || nvn_gpu_pool_texture_at(t, 2) != NULL ||
                   next->images[2].imageLayout != VK_IMAGE_LAYOUT_GENERAL || next->images[3].imageView != v[2].view;
            nvn_gpu_pool_release(next);
        }
        // 增量替换也不能写进缺用途的真实贴图；资源临时不可用则仍须失败。
        patch.index = 0; patch.item = items[1]; next = NULL;
        if (!nvn_gpu_ok(nvn_gpu_pool_update(t, &patch, 1, &next, &err)) || !next || next == t) bad++;
        else {
            bad += next->images[0].imageView != v[2].view || nvn_gpu_pool_has_texture(next, &tex[0]);
            nvn_gpu_pool_release(next);
        }
        patch.item.state = NVN_GPU_POOL_UNAVAILABLE; next = NULL;
        bad += nvn_gpu_ok(nvn_gpu_pool_update(t, &patch, 1, &next, &err)) || next != NULL;
        p->dlay[0]->b[0].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; p->dlay[0]->b[0].count = 4;
        dev->properties.limits.maxDescriptorSetStorageImages = 3;
        bad += pool_pipeline_limit(p, NULL) == NULL;
        dev->properties.limits.maxDescriptorSetStorageImages = 4;
        if (nvn_gpu_ok(nvn_gpu_pool_bind(c, NVN_GPU_SH_CS, 0, t, &err))) {
            uint32_t mask = 0; struct pool_set_info info[NVK_NSET] = {0};
            bad += !pool_set_mask(c, p, 1, &mask, info) || mask != 1;
            pool_test_drop_cmd_ref(c, t);
        } else bad++;
        nvn_gpu_pool_release(t);
    }
    for (int i = 0; i < 3; i++) { bad += v[i].refs != 0; view_unlink_locked(&g, &v[i]); }
    pool_test_free_cmd(c); free(p->stage_ents[NVN_GPU_SH_CS]); free(p->dlay[0]); free(p);
    g.dev = saved; g_open = was_open; free(dev);
    return bad;
}

int nvn_gpu_vk_test_pool_race(void) {
    int bad = 0;
    struct s2a_vk_device *dev = pool_test_fake_dev();
    struct s2a_vk_device *saved_dev = g.dev;
    if (!dev) return 1;
    g.dev = dev;
    struct nvn_gpu_pool_table_s *t = pool_test_make_table();
    struct nvn_gpu_pipe_s *p = pool_test_make_pipe(1);
    struct nvn_gpu_cmd_s *c = calloc(1, sizeof *c);
    if (!t || !p || !c) return 1;
    c->pipe = p;

    nvn_gpu_err err = {0};
    nvn_gpu_vk_test_pool_hook(pool_test_release_hook);
    nvn_gpu_rc r = nvn_gpu_pool_bind(c, NVN_GPU_SH_CS, 0, t, &err);
    if (!nvn_gpu_ok(r)) { printf("FAIL race bind: rc=%d %s\n", r.code, err.why); bad++; }
    if (nvn_gpu_vk_test_pool_refs(t) != 1) { printf("FAIL race refs\n"); bad++; }
    if (!nvn_gpu_vk_test_pool_live(t)) { printf("FAIL race table died while cmd holds it\n"); bad++; }
    nvn_gpu_pool_release(t);   // 幂等：引用仍在 cmd 手里，表不能销毁
    if (!nvn_gpu_vk_test_pool_live(t)) { printf("FAIL repeated release while ref held\n"); bad++; }
    pool_test_drop_cmd_ref(c, t);
    if (nvn_gpu_vk_test_pool_live(t)) { printf("FAIL table not retired after ref drop\n"); bad++; }
    pool_test_free_cmd(c); free(p->stage_ents[NVN_GPU_SH_CS]); free(p->dlay[0]); free(p);

    // 对照：表已 release 但仍有别的持有者（refs=1）时，bind 必须拒绝，不能复活已释放表。
    struct nvn_gpu_pool_table_s *t2 = pool_test_make_table();
    struct nvn_gpu_pipe_s *p2 = pool_test_make_pipe(1);
    struct nvn_gpu_cmd_s *c2 = calloc(1, sizeof *c2);
    if (!t2 || !p2 || !c2) return 1;
    c2->pipe = p2;
    pthread_mutex_lock(&g_mu); t2->refs = 1; pthread_mutex_unlock(&g_mu);
    nvn_gpu_pool_release(t2);   // released=1，refs=1：留在册上，但已不可再 bind
    memset(&err, 0, sizeof err);
    r = nvn_gpu_pool_bind(c2, NVN_GPU_SH_CS, 0, t2, &err);
    if (r.code != NVN_GPU_E_ARG) { printf("FAIL released table resurrected: rc=%d\n", r.code); bad++; }
    pthread_mutex_lock(&g_mu); unref_locked(&g, t2, REF_POOL); pthread_mutex_unlock(&g_mu);
    pool_test_free_cmd(c2); free(p2->stage_ents[NVN_GPU_SH_CS]); free(p2->dlay[0]); free(p2);

    // 对照：布局不符时 bind 失败且不得留下引用（表应能被 release 立即销毁）。
    struct nvn_gpu_pool_table_s *t3 = pool_test_make_table();
    struct nvn_gpu_pipe_s *p3 = pool_test_make_pipe(2);   // 池 count=0，布局 count 必须是 1
    struct nvn_gpu_cmd_s *c3 = calloc(1, sizeof *c3);
    if (!t3 || !p3 || !c3) return 1;
    c3->pipe = p3;
    memset(&err, 0, sizeof err);
    r = nvn_gpu_pool_bind(c3, NVN_GPU_SH_CS, 0, t3, &err);
    if (r.code != NVN_GPU_E_LAYOUT) { printf("FAIL layout mismatch: rc=%d\n", r.code); bad++; }
    if (nvn_gpu_vk_test_pool_refs(t3) != 0) { printf("FAIL layout failure leaked ref\n"); bad++; }
    nvn_gpu_pool_release(t3);
    if (nvn_gpu_vk_test_pool_live(t3)) { printf("FAIL layout failure kept table alive\n"); bad++; }
    pool_test_free_cmd(c3); free(p3->stage_ents[NVN_GPU_SH_CS]); free(p3->dlay[0]); free(p3);

    g.dev = saved_dev;
    free(dev);
    return bad;
}
#endif
