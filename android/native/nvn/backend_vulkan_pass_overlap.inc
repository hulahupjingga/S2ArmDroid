// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// 独立渲染通道片元级重叠（debug.s2a.nvk_pass_overlap：0 = 关，1 = 不同图与 2D_ARRAY/CUBE 互不相交层，2 = 缺省，现同 1）：
//   3D 图同一级的各 Z 切片在 Vulkan 里是同一个子资源，带 3D 瓦片压缩的 GPU 上跨切片并发写不安全，所有模式都按整级隔离（12-12 起；原 2 档零屏障重叠互不相交切片）。
//   开启时，建管线模板、make_pass 与 rpp_prewarm 全部统一使用 dependencyCount = 0（保证 VUID-vkCmdDraw-renderPass-02684 完全兼容、零额外管线与通道变体），
//   原 dep[0]/dep[1] 仅在需要时于通道外发显式内存屏障：
//   每个已结束的可重叠通道将其写过的附件登记到 c->open_att（上限 64 项 + 64 位布隆过滤器）；
//   后续通道在开通道 / 首笔绘制前核对附件区间与绑定采样 / 存储贴图零冲突且无非通道写待对片元可见时，零屏障直接重叠；
//   任一附件重叠、采样命中、存储写、通道内后续绘制命中（pass_reopen）或任意非通道命令（dispatch / 传输 / 屏障 / 段末）前发唯一一道与 dep[1] 等价的内存屏障一次冲清。

void nvn_vk_pass_overlap_stats(uint64_t out[PO_STAT_N]) {
    for (int i = 0; i < PO_STAT_N; i++)
        out[i] = atomic_load_explicit(&g_po_stat[i], memory_order_relaxed);
}

void nvn_vk_pass_overlap_stats_reset(void) {
    for (int i = 0; i < PO_STAT_N; i++)
        atomic_store_explicit(&g_po_stat[i], 0, memory_order_relaxed);
}

static inline uint64_t po_img_bloom(VkImage img) {
    const uint64_t h = (uint64_t)(uintptr_t)img * 0x9E3779B97F4A7C15ull;
    return (1ull << (h >> 58)) | (1ull << ((h >> 52) & 63u));
}

static inline int po_bloom_hit(uint64_t bloom, VkImage img) {
    if (!bloom || !img) return 0;
    const uint64_t bits = po_img_bloom(img);
    return (bloom & bits) == bits;
}

static inline uint8_t po_aspect_bits(VkImageAspectFlags a) {
    return (uint8_t)(((a & VK_IMAGE_ASPECT_COLOR_BIT) ? 1u : 0u) |
                     ((a & VK_IMAGE_ASPECT_DEPTH_BIT) ? 2u : 0u) |
                     ((a & VK_IMAGE_ASPECT_STENCIL_BIT) ? 4u : 0u));
}

static inline uint32_t po_att_layer(const struct nvn_gpu_view_s *v) {
    return v->tex->target == NVN_TEXTURE_TARGET_3D && v->tex->depth > 1 ? v->att_layer : v->base_layer;
}

static void open_rd_clear(struct nvn_gpu_cmd_s *c) {
    c->open_rd_bloom = 0; c->open_rd_npool = 0; c->open_rd_any = 0;
}

// 这道屏障的源含计算着色器写：派发之后它也罩住回放核心派发的计算写对片元读的可见性（回放核心按范围发布那道因此在重叠开时不承重）。
//   计算读回关跟踪负控为此改在重叠关下跑（android/tests/vk/t_replay_compute_read.c nvk_pass_overlap）；收窄这里的源阶段 / 访问之前，
//   必须先把那组负控搬回重叠开，否则回放核心漏发布时没有任何测试能红。
static void open_att_emit_in_dep(struct nvn_gpu_cmd_s *c) {
    VkSubpassDependency dep[2];
    pass_deps(dep);
    mem_barrier_raw(c, dep[0].srcStageMask, dep[0].srcAccessMask, dep[0].dstStageMask, dep[0].dstAccessMask);
    pd_frag_clear(c->cb);
    open_rd_clear(c);   // dep[0] 源阶段含片元着色器：此前的采样读都已排在之后的附件写之前
}

// 可重叠通道的绘制：登记这笔读的图（逐槽绑定 → 布隆；IMAGE 池 → 表指针，满 8 张记「不知道」）
static void open_rd_note(struct nvn_gpu_cmd_s *c, const struct nvn_gpu_pipe_s *p) {
    if (c->open_rd_any) return;
    for (int st = 0; st < 5; st++) {
        const uint32_t sn = p->stage_nent[st], nb = c->nbinds[st];
        for (uint32_t i = 0; sn && i < nb; i++) {
            const nvn_gpu_binding *b = &c->binds[st][i].b;
            if (b->cls != NVN_GPU_RES_TEX_SAMP && b->cls != NVN_GPU_RES_TEX && b->cls != NVN_GPU_RES_IMAGE) continue;
            if (b->ent >= sn || p->stage_ents[st][b->ent].cls != b->cls) continue;
            const struct nvn_gpu_view_s *v = b->cls == NVN_GPU_RES_TEX_SAMP ? b->u.ts.view : b->u.view;
            if (v && v->tex && v->tex->image) c->open_rd_bloom |= po_img_bloom(v->tex->image);
        }
        if (!c->pool_active) continue;
        for (uint32_t i = 0; i < sn && i < 64; i++) {
            nvn_gpu_pool_table t = c->pool_binds[st][i];
            if (!t || !pool_is_image(t->kind)) continue;
            uint32_t k = 0;
            while (k < c->open_rd_npool && c->open_rd_pool[k] != t) k++;
            if (k < c->open_rd_npool) continue;
            if (c->open_rd_npool == 8) { c->open_rd_any = 1; return; }
            c->open_rd_pool[c->open_rd_npool++] = t;
        }
    }
}

static int open_rd_view_hit(const struct nvn_gpu_cmd_s *c, const struct nvn_gpu_view_s *v) {
    if (!v || !v->tex || !v->tex->image) return 0;
    if (c->open_rd_any || po_bloom_hit(c->open_rd_bloom, v->tex->image)) return 1;
    for (uint32_t k = 0; k < c->open_rd_npool; k++) {
        nvn_gpu_pool_table t = c->open_rd_pool[k];
        if (t->ikey) { if (pool_img_first(t, (uint64_t)(uintptr_t)v->tex->image) != UINT32_MAX) return 1; continue; }
        for (uint32_t j = 0; j <= t->count; j++) {
            const struct nvn_gpu_view_s *o = t->objects[j];
            if (o && o->tex && o->tex->image == v->tex->image) return 1;
        }
    }
    return 0;
}

// 新通道的附件被此前可重叠通道读过（且其后没有源阶段含片元着色器的屏障）：要补 dep[0]
static int open_rd_att_conflict(const struct nvn_gpu_cmd_s *c, const nvn_gpu_pass_desc *d) {
    if (!c->open_rd_any && !c->open_rd_bloom && !c->open_rd_npool) return 0;
    for (uint32_t i = 0; i < d->ncolor && i < 8; i++)
        if (open_rd_view_hit(c, d->color[i].view)) return 1;
    return open_rd_view_hit(c, d->depth.view ? d->depth.view : d->stencil.view);
}

static void open_att_emit_out_dep(struct nvn_gpu_cmd_s *c) {
    VkSubpassDependency dep[2];
    pass_deps(dep);
    mem_barrier_raw(c, dep[1].srcStageMask, dep[1].srcAccessMask, dep[1].dstStageMask, dep[1].dstAccessMask);
}

static void open_att_flush(struct nvn_gpu_cmd_s *c, int reason) {
    if (!c->open_att_n) return;
    open_att_emit_out_dep(c);
    c->open_att_n = 0;
    c->open_att_bloom = 0;
    if (reason >= 0 && reason < PO_STAT_N)
        atomic_fetch_add_explicit(&g_po_stat[reason], 1, memory_order_relaxed);
}

static int open_att_view_overlaps_ent(const struct open_att_ent *e, const struct nvn_gpu_view_s *v,
                                      int as_attachment, uint32_t pass_layers) {
    if (!v || !v->tex || v->tex->image != e->img) return 0;
    const uint8_t vasp = po_aspect_bits(as_attachment ? v->tex->aspect : v->aspect);
    if (!(vasp & e->aspect)) return 0;
    const uint32_t vmip0 = v->base_level;
    const uint32_t vmipn = as_attachment ? 1u : (v->levels ? v->levels : 1u);
    if (e->mip < vmip0 || (uint64_t)e->mip >= (uint64_t)vmip0 + vmipn) return 0;
    if (e->whole_layers) return 1;
    if (!as_attachment && v->type == VK_IMAGE_VIEW_TYPE_3D) return 1;
    if (as_attachment && v->tex->target == NVN_TEXTURE_TARGET_3D) return 1;   // 3D 同一级整级隔离（见文件头）
    const uint32_t vl0 = as_attachment ? po_att_layer(v) : v->base_layer;
    const uint32_t vln = as_attachment ? (pass_layers ? pass_layers : 1u) : (v->layers ? v->layers : 1u);
    return (uint64_t)e->base_layer < (uint64_t)vl0 + vln &&
           (uint64_t)vl0 < (uint64_t)e->base_layer + e->layers;
}

static int open_att_att_conflict(const struct nvn_gpu_cmd_s *c, const nvn_gpu_pass_desc *d, uint32_t pass_layers) {
    if (!c->open_att_n) return 0;
    for (uint32_t i = 0; i < d->ncolor && i < 8; i++) {
        const struct nvn_gpu_view_s *v = d->color[i].view;
        if (!v || !v->tex || !po_bloom_hit(c->open_att_bloom, v->tex->image)) continue;
        for (uint32_t k = 0; k < c->open_att_n; k++)
            if (open_att_view_overlaps_ent(&c->open_att[k], v, 1, pass_layers)) return 1;
    }
    const struct nvn_gpu_view_s *ds = d->depth.view ? d->depth.view : d->stencil.view;
    if (ds && ds->tex && po_bloom_hit(c->open_att_bloom, ds->tex->image)) {
        for (uint32_t k = 0; k < c->open_att_n; k++)
            if (open_att_view_overlaps_ent(&c->open_att[k], ds, 1, pass_layers)) return 1;
    }
    return 0;
}

static void open_att_add_view(struct nvn_gpu_cmd_s *c, const struct nvn_gpu_view_s *v, uint32_t pass_layers) {
    if (!v || !v->tex || !v->tex->image || c->open_att_n >= OPEN_ATT_MAX) return;
    struct open_att_ent *e = &c->open_att[c->open_att_n++];
    e->img = v->tex->image;
    e->mip = v->base_level;
    e->base_layer = po_att_layer(v);
    e->layers = pass_layers ? pass_layers : 1u;
    e->aspect = po_aspect_bits(v->tex->aspect);
    e->whole_layers = v->tex->target == NVN_TEXTURE_TARGET_3D ? 1u : 0u;   // 3D 同一级整级隔离（见文件头）
    c->open_att_bloom |= po_img_bloom(e->img);
}

static void open_att_record_pass(struct nvn_gpu_cmd_s *c) {
    const nvn_gpu_pass_desc *d = &c->pass_desc;
    const uint32_t layers = c->pass_layers ? c->pass_layers : 1u;
    for (uint32_t i = 0; i < d->ncolor && i < 8; i++)
        if (d->color[i].view) open_att_add_view(c, d->color[i].view, layers);
    const struct nvn_gpu_view_s *ds = d->depth.view ? d->depth.view : d->stencil.view;
    if (ds) open_att_add_view(c, ds, layers);
}

static int open_att_pass_eligible(const struct nvn_gpu_cmd_s *c, const nvn_gpu_pass_desc *d, int held) {
    if (!g.pass_overlap || held || d->occlusion || c->feedback_read_mask || c->xfb_want) return 0;
    uint32_t natt = 0;
    for (uint32_t i = 0; i < d->ncolor && i < 8; i++) {
        if (!d->color[i].view) continue;
        if (d->color[i].resolve) return 0;
        natt++;
    }
    if (d->depth.view || d->stencil.view) natt++;
    return natt > 0 && natt <= OPEN_ATT_MAX;
}

static uint32_t open_att_desc_natt(const nvn_gpu_pass_desc *d) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < d->ncolor && i < 8; i++) if (d->color[i].view) n++;
    if (d->depth.view || d->stencil.view) n++;
    return n;
}

// 决定本通道是否可延迟出依赖以及入通道前是否需补 dep[0]；若有附件冲突或跟踪表已满，先在通道外发唯一一道屏障冲清 open_att。
static void open_att_prepare_pass(struct nvn_gpu_cmd_s *c, const nvn_gpu_pass_desc *d, int held,
                                  uint32_t pass_layers, uint8_t *eligible_out, uint8_t *need_in_out) {
    if (!g.pass_overlap) {
        *eligible_out = 0;
        *need_in_out = 0;
        return;
    }
    const int eligible = open_att_pass_eligible(c, d, held);
    *eligible_out = (uint8_t)eligible;
    if (!eligible) {
        if (c->open_att_n) open_att_flush(c, PO_STAT_FLUSH_OTHER);
        *need_in_out = 1;
        return;
    }
    const uint32_t natt = open_att_desc_natt(d);
    if (c->open_att_n) {
        if (c->open_att_n + natt > OPEN_ATT_MAX) {
            open_att_flush(c, PO_STAT_FLUSH_OTHER);
        } else if (open_att_att_conflict(c, d, pass_layers)) {
            open_att_flush(c, PO_STAT_FLUSH_ATT);
        }
    }
    *need_in_out = (c->open_att_frag_dirty || pd_frag_get(c->cb) != 0 || open_rd_att_conflict(c, d)) ? 1u : 0u;
}

static int open_att_binds_conflict(const struct nvn_gpu_cmd_s *c, const struct nvn_gpu_pipe_s *p, int *reason_out) {
    if (!c->open_att_n) return 0;
    if (p->pd_store) { *reason_out = PO_STAT_FLUSH_BIND; return 1; }
    for (int st = 0; st < 5; st++) {
        const uint32_t sn = p->stage_nent[st], nb = c->nbinds[st];
        if (!sn || !nb) continue;
        for (uint32_t i = 0; i < nb; i++) {
            const nvn_gpu_binding *b = &c->binds[st][i].b;
            if (b->cls != NVN_GPU_RES_TEX_SAMP && b->cls != NVN_GPU_RES_TEX && b->cls != NVN_GPU_RES_IMAGE) continue;
            if (b->ent >= sn) continue;
            const nvn_gpu_layout_ent *e = &p->stage_ents[st][b->ent];
            if (e->cls != b->cls) continue;
            const struct nvn_gpu_view_s *v = b->cls == NVN_GPU_RES_TEX_SAMP ? b->u.ts.view : b->u.view;
            if (!v || !v->tex || !po_bloom_hit(c->open_att_bloom, v->tex->image)) continue;
            for (uint32_t k = 0; k < c->open_att_n; k++) {
                if (open_att_view_overlaps_ent(&c->open_att[k], v, 0, 1)) {
                    *reason_out = PO_STAT_FLUSH_BIND;
                    return 1;
                }
            }
        }
    }
    if (c->pool_active) {
        for (int st = 0; st < 5; st++) {
            for (uint32_t i = 0; i < p->stage_nent[st] && i < 64; i++) {
                nvn_gpu_pool_table t = c->pool_binds[st][i];
                if (!t || !pool_is_image(t->kind)) continue;
                if (!t->ikey) {
                    for (uint32_t j = 0; j <= t->count; j++) {
                        const struct nvn_gpu_view_s *v = t->objects[j];
                        if (!v || !v->tex || !po_bloom_hit(c->open_att_bloom, v->tex->image)) continue;
                        for (uint32_t k = 0; k < c->open_att_n; k++) {
                            if (open_att_view_overlaps_ent(&c->open_att[k], v, 0, 1)) {
                                *reason_out = PO_STAT_FLUSH_POOL;
                                return 1;
                            }
                        }
                    }
                    continue;
                }
                for (uint32_t k = 0; k < c->open_att_n; k++) {
                    const uint64_t img_key = (uint64_t)(uintptr_t)c->open_att[k].img;
                    for (uint32_t j = pool_img_first(t, img_key); j != UINT32_MAX; j = t->unext[j]) {
                        if (open_att_view_overlaps_ent(&c->open_att[k], t->uviews[j], 0, 1)) {
                            *reason_out = PO_STAT_FLUSH_POOL;
                            return 1;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

static int open_att_draw_check(struct nvn_gpu_cmd_s *c, const struct nvn_gpu_pipe_s *p) {
    if (c->pass_overlap_eligible) open_rd_note(c, p);
    if (!c->open_att_n) return 1;
    int reason = PO_STAT_FLUSH_BIND;
    if (!open_att_binds_conflict(c, p, &reason)) return 1;
    if (c->pending_pass_on) {
        open_att_flush(c, reason);
        return 1;
    }
    c->open_att_reopen_reason = (uint8_t)reason;
    if (pass_reopen(c, g.pd_occl_defer && c->feedback_on)) return 1;
    c->open_att_reopen_reason = 0;
    if (rc_is(c->sticky, NVN_GPU_OK))
        set_sticky(c, NVN_GPU_E_ORDER, "重叠通道的附件读冲突，无法重开渲染通道");
    return 0;
}

// 内置采样绘制（draw_tex）读单个视图 v：同 open_att_draw_check（读到先前重叠写的附件 → 冲清，通道已开就重开），并登记读（写后读）
static int open_att_view_read_check(struct nvn_gpu_cmd_s *c, const struct nvn_gpu_view_s *v) {
    if (c->pass_overlap_eligible && v && v->tex && v->tex->image) c->open_rd_bloom |= po_img_bloom(v->tex->image);
    if (!c->open_att_n || !v || !v->tex || !po_bloom_hit(c->open_att_bloom, v->tex->image)) return 1;
    uint32_t k = 0;
    while (k < c->open_att_n && !open_att_view_overlaps_ent(&c->open_att[k], v, 0, 1)) k++;
    if (k == c->open_att_n) return 1;
    if (c->pending_pass_on) { open_att_flush(c, PO_STAT_FLUSH_BIND); return 1; }
    c->open_att_reopen_reason = PO_STAT_FLUSH_BIND;
    if (pass_reopen(c, g.pd_occl_defer && c->feedback_on)) return 1;
    c->open_att_reopen_reason = 0;
    if (rc_is(c->sticky, NVN_GPU_OK))
        set_sticky(c, NVN_GPU_E_ORDER, "重叠通道的附件被 draw_tex 读，无法重开渲染通道");
    return 0;
}
