// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// Optional VK_EXT_graphics_pipeline_library path for replay graphics pipelines.
// Legacy render passes require compatibility even for the pre-raster and fragment
// shader libraries. Their keys include the attachment signature, never a transient
// render pass or pipeline layout handle.
enum { GPL_VI, GPL_PRE, GPL_FS, GPL_OUT, GPL_PARTS };
static const VkGraphicsPipelineLibraryFlagBitsEXT gpl_flags[GPL_PARTS] = {
    VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT,
    VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT,
    VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT,
    VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT,
};

enum {
    GPL_DROP_NONE    = 0u,
    GPL_DROP_RP      = 1u << 0, // attribution probe: omit cfmt / dfmt / sfmt / samples
    GPL_DROP_RS      = 1u << 1, // attribution probe: PRE omit *pRasterizationState/clip_neg1/patch_size; FS omit *pDepthStencilState/*pMultisampleState
    GPL_DROP_LAY     = 1u << 2, // attribution probe: omit pSetLayouts / pPushConstantRanges
    GPL_DROP_SHADER  = 1u << 3, // attribution probe: keep only part + stage content/spec (+ FS guard_slots / late_depth)
    GPL_DROP_CONTENT = 1u << 4, // attribution probe: keep only part + stage content (also omit spec[] & FS guard_slots/late_depth)
};

static void gpl_key_masked(unsigned part, const nvn_gpu_pipe_desc *d, const VkGraphicsPipelineCreateInfo *gp,
                           const VkPipelineLayoutCreateInfo *layout, uint32_t guard_slots,
                           unsigned drop_mask, uint8_t key[32]) {
    const int content_only = (drop_mask & GPL_DROP_CONTENT) != 0u;
    const int shader_only = content_only || (drop_mask & GPL_DROP_SHADER) != 0u;
    s2a_sha256 hash;
    s2a_sha256_init(&hash);
#define GPL_FIELD(x) s2a_sha256_update(&hash, &(x), sizeof(x))
#define GPL_ARRAY(ptr, n) do { GPL_FIELD(n); if (n) s2a_sha256_update(&hash, ptr, (n) * sizeof *(ptr)); } while (0)
    GPL_FIELD(part);
    if (part != GPL_VI && !shader_only && !(drop_mask & GPL_DROP_RP)) {
        // VK_KHR_dynamic_rendering: PRE/FS libraries do not depend on attachment formats
        // (only OUT carries VkPipelineRenderingCreateInfo).
        // GPL EDS + dynrender: when both dynrender and gpl_eds are on, rasterizationSamples is dynamic,
        // so PRE/FS keys also omit samples!
        if (!(g.dynrender && (part == GPL_PRE || part == GPL_FS))) {
            GPL_FIELD(d->cfmt); GPL_FIELD(d->dfmt); GPL_FIELD(d->sfmt);
        }
        if (!(g.dynrender && g.gpl_eds && (part == GPL_PRE || part == GPL_FS))) {
            GPL_FIELD(d->samples);
        }
    }
    if (part == GPL_PRE || part == GPL_FS) {
        // dlay_get interns identically defined sets for the whole device session.
        if (!shader_only && !(drop_mask & GPL_DROP_LAY)) {
            GPL_ARRAY(layout->pSetLayouts, layout->setLayoutCount);
            GPL_ARRAY(layout->pPushConstantRanges, layout->pushConstantRangeCount);
        }
        for (unsigned i = 0; i < 5; ++i) {
            const nvn_gpu_stage_desc *st = &d->st[i];
            if (!st->sh || (i == NVN_GPU_SH_FS) != (part == GPL_FS)) continue;
            GPL_FIELD(i); GPL_FIELD(st->sh->content);
            if (!content_only) GPL_ARRAY(st->spec, st->nspec);
        }
    }
    if (part == GPL_VI) {
        const VkPipelineVertexInputStateCreateInfo *vi = gp->pVertexInputState;
        GPL_ARRAY(vi->pVertexBindingDescriptions, vi->vertexBindingDescriptionCount);
        GPL_ARRAY(vi->pVertexAttributeDescriptions, vi->vertexAttributeDescriptionCount);
        const VkPipelineVertexInputDivisorStateCreateInfoEXT *div = vi->pNext;
        if (div) { GPL_ARRAY(div->pVertexBindingDivisors, div->vertexBindingDivisorCount); }
        GPL_FIELD(gp->pInputAssemblyState->topology);
        // g.gpl_eds==1 时 PRIMITIVE_RESTART_ENABLE_EXT 为动态，不入 VI 键；仅 !g.gpl_eds 时静态哈希。
        if (!g.gpl_eds) GPL_FIELD(gp->pInputAssemblyState->primitiveRestartEnable);
    } else if (part == GPL_PRE) {
        if (!shader_only && !(drop_mask & GPL_DROP_RS)) {
            if (!g.gpl_eds) {
                GPL_FIELD(*gp->pRasterizationState); // zero initialized, no pointer-valued state
                GPL_FIELD(d->clip_neg1); GPL_FIELD(d->patch_size);
            } else {
                // GPL EDS (EDS1/2/3): cull/frontFace/depthBiasEnable/polygonMode/depthClamp/patchControlPoints
                // (以及可选 clip_neg1) 均已动态化；仅保留静态 rasterizerDiscardEnable 与是否含细分阶段。
                const VkBool32 rdisc = gp->pRasterizationState->rasterizerDiscardEnable;
                const uint8_t has_tess = gp->pTessellationState != NULL ? 1u : 0u;
                GPL_FIELD(rdisc);
                GPL_FIELD(has_tess);
                if (!g.gpl_eds_clip_neg1) GPL_FIELD(d->clip_neg1);
            }
        }
    } else if (part == GPL_FS) {
        if (!shader_only && !(drop_mask & GPL_DROP_RS)) {
            if (!g.gpl_eds) GPL_FIELD(*gp->pDepthStencilState);
            VkPipelineMultisampleStateCreateInfo ms_k = *gp->pMultisampleState;
            if (g.dynrender && g.gpl_eds) ms_k.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
            GPL_FIELD(ms_k);
        }
        if (!content_only) {
            GPL_FIELD(guard_slots);
            GPL_FIELD(d->late_depth);
        }
    } else {
        const VkPipelineColorBlendStateCreateInfo *cb = gp->pColorBlendState;
        GPL_ARRAY(cb->pAttachments, cb->attachmentCount);
        GPL_FIELD(cb->logicOpEnable); GPL_FIELD(cb->logicOp);
        GPL_FIELD(*gp->pMultisampleState);
    }
#undef GPL_FIELD
#undef GPL_ARRAY
    s2a_sha256_final(&hash, key);
}

static void gpl_key(unsigned part, const nvn_gpu_pipe_desc *d, const VkGraphicsPipelineCreateInfo *gp,
                    const VkPipelineLayoutCreateInfo *layout, uint32_t guard_slots, uint8_t key[32]) {
    gpl_key_masked(part, d, gp, layout, guard_slots, GPL_DROP_NONE, key);
}

// Pin all four handles until the driver returns from the link. A full bucket
// of pinned entries falls back to a temporary library owned by that link.
// GPL 4-part: 4 independent per-part 4-way tables (VI=1024, PRE=4096, FS=4096, OUT=256)
// + live-lib RSS telemetry & optional LRU budget cap (nvk_gpl_lib_budget_mb, default 0 = telemetry only).
enum {
    GPL_VI_BUCKETS      = 256,
    GPL_PRE_BUCKETS     = 1024,
    GPL_FS_BUCKETS      = 1024,
    GPL_OUT_BUCKETS     = 64,
    GPL_WAYS            = 4,
    GPL_SEEN_SLOTS      = 8192,
    GPL_ATTR_SEEN_SLOTS = 4096,
    GPL_ATTR_FACTORS    = 6,
};
struct gpl_entry { uint8_t key[32]; unsigned pins; uint64_t age; VkPipeline handle; uint8_t warm; };
struct gpl_ref { struct gpl_entry *entry; VkPipeline handle; };
struct gpl_part_stats {
    _Atomic uint64_t lookup;
    _Atomic uint64_t hit;
    _Atomic uint64_t miss;
    _Atomic uint64_t reseen;
    _Atomic uint64_t build_ns_sum;
    _Atomic uint64_t build_ns_max;
    _Atomic uint64_t evict;
    _Atomic uint64_t temp_fallback;
    _Atomic uint64_t warm_insert;
    _Atomic uint64_t warm_hit;
    _Atomic uint64_t warm_self_evict;
};
static struct gpl_entry gpl_vi_tab[GPL_VI_BUCKETS][GPL_WAYS];
static struct gpl_entry gpl_pre_tab[GPL_PRE_BUCKETS][GPL_WAYS];
static struct gpl_entry gpl_fs_tab[GPL_FS_BUCKETS][GPL_WAYS];
static struct gpl_entry gpl_out_tab[GPL_OUT_BUCKETS][GPL_WAYS];
static struct gpl_entry (*const gpl_tab[GPL_PARTS])[GPL_WAYS] = {
    gpl_vi_tab, gpl_pre_tab, gpl_fs_tab, gpl_out_tab,
};
static const uint32_t gpl_nbuckets[GPL_PARTS] = {
    GPL_VI_BUCKETS, GPL_PRE_BUCKETS, GPL_FS_BUCKETS, GPL_OUT_BUCKETS,
};
static uint32_t gpl_live_libs[GPL_PARTS];   // protected by gpl_mu
static uint64_t gpl_rss_base_kb;            // RSS before first GPL library build (protected by gpl_mu)
static int64_t  gpl_rss_d100_kb;            // RSS delta when live_total first reached 100 (protected by gpl_mu)
static int64_t  gpl_rss_d1000_kb;           // RSS delta when live_total first reached 1000 (protected by gpl_mu)
static int      gpl_rss_base_set, gpl_rss_d100_set, gpl_rss_d1000_set;
static _Atomic int gpl_budget_mb_cache = -1;
static _Atomic uint64_t gpl_budget_evict;
static uint64_t gpl_seen[GPL_SEEN_SLOTS];   // 8192 * 8B = 64 KB open-addressing seen-key prefix table (0 = empty)
static uint32_t gpl_seen_count;
static _Atomic uint64_t gpl_seen_full;      // seen 表满载后未能记入的 miss 次数（避免 uniq 误导）
// attribution probe: 6-way shadow key attribution tables (PRE/FS x {noRP, noRS, noLAY, shader, noRPRS, content}, 4096 slots each; protected by gpl_mu).
// Active ONLY when GPL is enabled AND nvk_diag >= 5 (zero behavior change).
static uint64_t gpl_attr_seen[2][GPL_ATTR_FACTORS][GPL_ATTR_SEEN_SLOTS];
static uint32_t gpl_attr_uniq[2][GPL_ATTR_FACTORS];
static uint32_t gpl_attr_full[2][GPL_ATTR_FACTORS];
static uint32_t gpl_attr_pre_n, gpl_attr_pre_dyn0;
static uint32_t gpl_attr_fs_n, gpl_attr_fs_guard_nz;
static struct gpl_part_stats gpl_stats[GPL_PARTS];
static _Atomic uint64_t gpl_link_calls, gpl_link_ns_sum, gpl_link_ns_max;
static _Atomic uint64_t gpl_ubo_dyn_ok, gpl_ubo_dyn_fallback, gpl_shared_ubo_dup;
#ifdef S2A_NVK_BACKEND_HOST_TEST
static uint8_t gpl_last_keys[GPL_PARTS][32];   // protected by gpl_mu; snapshot of last gpl_link keys for host tests
static uint32_t g_test_gpl_pre_view_mask;      // negative-control hook: force mismatched viewMask on PRE library
static int g_test_gpl_fs_omit_ds_ri;           // negative-control hook: omit GPL_FS part_ri
static uint32_t g_test_gpl_fs_ri_fmt[2];       // snapshot of last GPL_FS part_ri {depth, stencil} formats
#endif
static uint64_t gpl_age;
static _Atomic int gpl_retry_logged;
static _Atomic int gpl_pre_seen;
static _Atomic int gpl_pre_clip_neg1;
static _Atomic uint64_t gpl_periodic_log_ns;
static pthread_mutex_t gpl_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t gpl_changed = PTHREAD_COND_INITIALIZER;

static inline uint64_t gpl_next_age_locked(void) {
    // 0 = 空槽；1 = GPL warm 预热未命中态（满桶/预算淘汰优先驱逐）；>=2 = 按需热条目
    if (gpl_age < 1u) gpl_age = 1u;
    return ++gpl_age;
}

static int gpl_budget_mb(void) {
    int v = atomic_load_explicit(&gpl_budget_mb_cache, memory_order_acquire);
    if (v < 0) {
        v = nvn_plat_flag("nvk_gpl_lib_budget_mb", 0);
        if (v < 0) v = 0;
        atomic_store_explicit(&gpl_budget_mb_cache, v, memory_order_release);
    }
    return v;
}

static uint64_t gpl_read_rss_kb(void) {
#ifdef S2A_GPL_TEST_RSS_HOOK
    return gpl_test_rss_kb_override();
#elif defined(__linux__)
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f) return 0;
    unsigned long size_pg = 0, res_pg = 0;
    const int ok = (fscanf(f, "%lu %lu", &size_pg, &res_pg) == 2);
    fclose(f);
    if (!ok) return 0;
    const long pg = sysconf(_SC_PAGESIZE);
    if (pg <= 0) return 0;
    return ((uint64_t)res_pg * (uint64_t)pg) >> 10;
#else
    return 0;
#endif
}

static int gpl_seen_record_locked(unsigned part, const uint8_t key[32]) {
    uint64_t prefix = 0;
    memcpy(&prefix, key, sizeof prefix);
    uint64_t tag = prefix ^ ((uint64_t)(part + 1u) * 0x9e3779b97f4a7c15ull);
    if (tag == 0) tag = 1u;
    const uint32_t mask = GPL_SEEN_SLOTS - 1u;
    uint32_t idx = (uint32_t)((tag ^ (tag >> 32)) & mask);
    for (uint32_t probe = 0; probe < GPL_SEEN_SLOTS; ++probe) {
        const uint32_t s = (idx + probe) & mask;
        if (gpl_seen[s] == tag) return 1;
        if (gpl_seen[s] == 0) {
            if (gpl_seen_count < GPL_SEEN_SLOTS - 1u) {
                gpl_seen[s] = tag;
                ++gpl_seen_count;
            } else {
                atomic_fetch_add_explicit(&gpl_seen_full, 1, memory_order_relaxed);
            }
            return 0;
        }
    }
    atomic_fetch_add_explicit(&gpl_seen_full, 1, memory_order_relaxed);
    return 0;
}

static inline int gpl_attr_on(void) {
    return g_nvn_diag >= 5u;
}

static void gpl_attr_record_locked(unsigned pidx, unsigned factor, const uint8_t key[32]) {
    uint64_t prefix = 0;
    memcpy(&prefix, key, sizeof prefix);
    uint64_t tag = prefix ^ ((uint64_t)(pidx * GPL_ATTR_FACTORS + factor + 1u) * 0x9e3779b97f4a7c15ull);
    if (tag == 0) tag = 1u;
    const uint32_t mask = GPL_ATTR_SEEN_SLOTS - 1u;
    uint32_t idx = (uint32_t)((tag ^ (tag >> 32)) & mask);
    uint64_t *tbl = gpl_attr_seen[pidx][factor];
    for (uint32_t probe = 0; probe < GPL_ATTR_SEEN_SLOTS; ++probe) {
        const uint32_t s = (idx + probe) & mask;
        if (tbl[s] == tag) return;
        if (tbl[s] == 0) {
            if (gpl_attr_uniq[pidx][factor] < GPL_ATTR_SEEN_SLOTS - 1u) {
                tbl[s] = tag;
                ++gpl_attr_uniq[pidx][factor];
            } else {
                ++gpl_attr_full[pidx][factor];
            }
            return;
        }
    }
    ++gpl_attr_full[pidx][factor];
}

static void gpl_attr_note(unsigned part, const nvn_gpu_pipe_desc *d, const VkGraphicsPipelineCreateInfo *gp,
                          const VkPipelineLayoutCreateInfo *part_pli, uint32_t guard_slots, int pre_is_canon) {
    if (part != GPL_PRE && part != GPL_FS) return;
    static const unsigned masks[GPL_ATTR_FACTORS] = {
        GPL_DROP_RP, GPL_DROP_RS, GPL_DROP_LAY, GPL_DROP_SHADER,
        GPL_DROP_RP | GPL_DROP_RS, GPL_DROP_CONTENT,
    };
    uint8_t keys[GPL_ATTR_FACTORS][32];
    for (unsigned f = 0; f < GPL_ATTR_FACTORS; ++f)
        gpl_key_masked(part, d, gp, part_pli, guard_slots, masks[f], keys[f]);
    const unsigned pidx = (part == GPL_FS) ? 1u : 0u;
    pthread_mutex_lock(&gpl_mu);
    for (unsigned f = 0; f < GPL_ATTR_FACTORS; ++f)
        gpl_attr_record_locked(pidx, f, keys[f]);
    if (part == GPL_PRE) {
        ++gpl_attr_pre_n;
        if (!pre_is_canon) ++gpl_attr_pre_dyn0;
    } else {
        ++gpl_attr_fs_n;
        if (guard_slots != 0u) ++gpl_attr_fs_guard_nz;
    }
    pthread_mutex_unlock(&gpl_mu);
}

static void gpl_atomic_max(_Atomic uint64_t *dst, uint64_t v) {
    uint64_t cur = atomic_load_explicit(dst, memory_order_relaxed);
    while (v > cur && !atomic_compare_exchange_weak_explicit(dst, &cur, v, memory_order_relaxed, memory_order_relaxed)) {}
}

static void gpl_log_stats(const char *tag) {
    uint64_t lu[GPL_PARTS], hi[GPL_PARTS], mi[GPL_PARTS], rs[GPL_PARTS], bsum[GPL_PARTS], bmax[GPL_PARTS], ev[GPL_PARTS], tf[GPL_PARTS];
    uint64_t any = 0;
    for (unsigned p = 0; p < GPL_PARTS; ++p) {
        lu[p] = atomic_load_explicit(&gpl_stats[p].lookup, memory_order_relaxed);
        hi[p] = atomic_load_explicit(&gpl_stats[p].hit, memory_order_relaxed);
        mi[p] = atomic_load_explicit(&gpl_stats[p].miss, memory_order_relaxed);
        rs[p] = atomic_load_explicit(&gpl_stats[p].reseen, memory_order_relaxed);
        bsum[p] = atomic_load_explicit(&gpl_stats[p].build_ns_sum, memory_order_relaxed);
        bmax[p] = atomic_load_explicit(&gpl_stats[p].build_ns_max, memory_order_relaxed);
        ev[p] = atomic_load_explicit(&gpl_stats[p].evict, memory_order_relaxed);
        tf[p] = atomic_load_explicit(&gpl_stats[p].temp_fallback, memory_order_relaxed);
        any += lu[p];
    }
    const uint64_t lc = atomic_load_explicit(&gpl_link_calls, memory_order_relaxed);
    const uint64_t lsum = atomic_load_explicit(&gpl_link_ns_sum, memory_order_relaxed);
    const uint64_t lmax = atomic_load_explicit(&gpl_link_ns_max, memory_order_relaxed);
    const uint64_t ud_ok = atomic_load_explicit(&gpl_ubo_dyn_ok, memory_order_relaxed);
    const uint64_t ud_fb = atomic_load_explicit(&gpl_ubo_dyn_fallback, memory_order_relaxed);
    const uint64_t ud_dup = atomic_load_explicit(&gpl_shared_ubo_dup, memory_order_relaxed);
    const uint64_t sf = atomic_load_explicit(&gpl_seen_full, memory_order_relaxed);
    const uint64_t bev = atomic_load_explicit(&gpl_budget_evict, memory_order_relaxed);
    const uint64_t warm_ins_pre = atomic_load_explicit(&gpl_stats[GPL_PRE].warm_insert, memory_order_relaxed);
    const uint64_t warm_hit_pre = atomic_load_explicit(&gpl_stats[GPL_PRE].warm_hit, memory_order_relaxed);
    const uint64_t warm_ins_fs  = atomic_load_explicit(&gpl_stats[GPL_FS].warm_insert, memory_order_relaxed);
    const uint64_t warm_hit_fs  = atomic_load_explicit(&gpl_stats[GPL_FS].warm_hit, memory_order_relaxed);
    const uint64_t warm_se = atomic_load_explicit(&gpl_stats[GPL_PRE].warm_self_evict, memory_order_relaxed) +
                             atomic_load_explicit(&gpl_stats[GPL_FS].warm_self_evict, memory_order_relaxed);
    if (!any && !lc && !(warm_ins_pre + warm_ins_fs)) return;
    uint32_t live[GPL_PARTS];
    int d100_set = 0, d1000_set = 0;
    int64_t d100_kb = 0, d1000_kb = 0;
    pthread_mutex_lock(&gpl_mu);
    memcpy(live, gpl_live_libs, sizeof live);
    d100_set = gpl_rss_d100_set;   d100_kb = gpl_rss_d100_kb;
    d1000_set = gpl_rss_d1000_set; d1000_kb = gpl_rss_d1000_kb;
    pthread_mutex_unlock(&gpl_mu);
    const uint64_t rss_kb = gpl_read_rss_kb();
    char d100_s[24], d1000_s[24];
    if (d100_set) snprintf(d100_s, sizeof d100_s, "%.1f", (double)d100_kb / 1024.0);
    else snprintf(d100_s, sizeof d100_s, "na");
    if (d1000_set) snprintf(d1000_s, sizeof d1000_s, "%.1f", (double)d1000_kb / 1024.0);
    else snprintf(d1000_s, sizeof d1000_s, "na");
    static const char *const pname[GPL_PARTS] = {"VI", "PRE", "FS", "OUT"};
    char b[1536];
    size_t o = (size_t)snprintf(
        b, sizeof b,
        "nvk gpl stats (%s): link=%llu(%.1fms avg=%.0fus max=%.0fus) ubo_dyn=%llu/%llu dup=%llu seen_full=%llu "
        "live_libs(VI/PRE/FS/OUT)=%u/%u/%u/%u rss_mb=%.1f rss_d100=%s rss_d1000=%s budget_ev=%llu",
        tag ? tag : "?",
        (unsigned long long)lc, (double)lsum / 1e6,
        lc ? (double)lsum / (double)lc / 1e3 : 0.0, (double)lmax / 1e3,
        (unsigned long long)ud_ok, (unsigned long long)ud_fb, (unsigned long long)ud_dup,
        (unsigned long long)sf,
        live[GPL_VI], live[GPL_PRE], live[GPL_FS], live[GPL_OUT],
        (double)rss_kb / 1024.0, d100_s, d1000_s, (unsigned long long)bev);
    for (unsigned p = 0; p < GPL_PARTS && o < sizeof b - 32; ++p) {
        const double pct = lu[p] ? (100.0 * (double)hi[p] / (double)lu[p]) : 0.0;
        const uint64_t uniq = mi[p] >= rs[p] ? (mi[p] - rs[p]) : 0;
        o += (size_t)snprintf(
            b + o, sizeof b - o,
            " %s=%llu/%llu(%.1f%% m=%llu uniq=%llu rs=%llu ev=%llu tmp=%llu sum=%.1fms max=%.0fus)",
            pname[p], (unsigned long long)hi[p], (unsigned long long)lu[p], pct,
            (unsigned long long)mi[p], (unsigned long long)uniq, (unsigned long long)rs[p],
            (unsigned long long)ev[p], (unsigned long long)tf[p],
            (double)bsum[p] / 1e6, (double)bmax[p] / 1e3);
    }
    if (warm_ins_pre || warm_ins_fs) {
        if (o < sizeof b)
            o += (size_t)snprintf(b + o, sizeof b - o,
                                  " warm_pre=%llu/%llu warm_fs=%llu/%llu warm_self_evict=%llu",
                                  (unsigned long long)warm_hit_pre, (unsigned long long)warm_ins_pre,
                                  (unsigned long long)warm_hit_fs,  (unsigned long long)warm_ins_fs,
                                  (unsigned long long)warm_se);
    }
    nvn_plat_log(NVN_PLAT_LOG_INFO, "gpu", b);
    fflush(stdout);
    fprintf(stderr, "[s2a] %s\n", b);
    uint32_t au[2][GPL_ATTR_FACTORS], af[2][GPL_ATTR_FACTORS];
    uint32_t pre_n = 0, pre_d0 = 0, fs_n = 0, fs_gnz = 0;
    pthread_mutex_lock(&gpl_mu);
    memcpy(au, gpl_attr_uniq, sizeof au);
    memcpy(af, gpl_attr_full, sizeof af);
    pre_n = gpl_attr_pre_n;   pre_d0 = gpl_attr_pre_dyn0;
    fs_n  = gpl_attr_fs_n;    fs_gnz = gpl_attr_fs_guard_nz;
    pthread_mutex_unlock(&gpl_mu);
    uint64_t attr_any = 0, attr_ovf = 0;
    for (unsigned i = 0; i < 2; ++i)
        for (unsigned f = 0; f < GPL_ATTR_FACTORS; ++f) {
            attr_any += au[i][f];
            attr_ovf += af[i][f];
        }
    if (gpl_attr_on() || attr_any) {
        const uint64_t pre_full = mi[GPL_PRE] >= rs[GPL_PRE] ? (mi[GPL_PRE] - rs[GPL_PRE]) : 0;
        const uint64_t fs_full  = mi[GPL_FS]  >= rs[GPL_FS]  ? (mi[GPL_FS]  - rs[GPL_FS])  : 0;
        const double pre_d0_pct = pre_n ? (100.0 * (double)pre_d0 / (double)pre_n) : 0.0;
        const double fs_gnz_pct = fs_n  ? (100.0 * (double)fs_gnz / (double)fs_n)  : 0.0;
        char pre_d0_buf[48];
        if (g.gpl_stage_sets) snprintf(pre_d0_buf, sizeof pre_d0_buf, "%u/%u(%.1f%%)", pre_d0, pre_n, pre_d0_pct);
        else                  snprintf(pre_d0_buf, sizeof pre_d0_buf, "na");
        char ab[384];
        snprintf(ab, sizeof ab,
                 "nvk gpl attr (%s): PRE_attr(full/noRP/noRS/noLAY/shader/noRPRS/content)=%llu/%u/%u/%u/%u/%u/%u "
                 "FS_attr(full/noRP/noRS/noLAY/shader/noRPRS/content)=%llu/%u/%u/%u/%u/%u/%u "
                 "pre_dyn0=%s guard_nz=%u/%u(%.1f%%) ovf=%llu",
                 tag ? tag : "?",
                 (unsigned long long)pre_full, au[0][0], au[0][1], au[0][2], au[0][3], au[0][4], au[0][5],
                 (unsigned long long)fs_full,  au[1][0], au[1][1], au[1][2], au[1][3], au[1][4], au[1][5],
                 pre_d0_buf, fs_gnz, fs_n, fs_gnz_pct,
                 (unsigned long long)attr_ovf);
        nvn_plat_log(NVN_PLAT_LOG_INFO, "gpu", ab);
        fflush(stdout);
        fprintf(stderr, "[s2a] %s\n", ab);
    }
}

struct gpl_build { const nvn_gpu_pipe_desc *recipe; uint64_t wall_ns; };
static VkResult gpl_get_ex(unsigned part, const uint8_t key[32], const VkGraphicsPipelineCreateInfo *ci,
                           struct gpl_ref *ref, int *out_missed, int is_warm, struct gpl_build *build) {
    if (out_missed) *out_missed = 0;
    if (ref) *ref = (struct gpl_ref){NULL, VK_NULL_HANDLE};
    struct gpl_part_stats *st = &gpl_stats[part];
    if (!is_warm) atomic_fetch_add_explicit(&st->lookup, 1, memory_order_relaxed);
    const uint32_t nb = gpl_nbuckets[part];
    const uint32_t bidx = ((uint32_t)key[0] | ((uint32_t)key[1] << 8)) & (nb - 1u);
    struct gpl_entry *bucket = gpl_tab[part][bidx], *slot;
    const int gated = (part == GPL_PRE || part == GPL_FS) &&
                      !(ci->flags & VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_EXT);
    struct pipe_gate_job job = {.priority = pipe_priority_for(is_warm || t_warm_scope, t_demand_worker),
                                .recipe = build ? build->recipe : NULL, .part = part, .key = key};
    pthread_mutex_lock(&gpl_mu);
#ifdef S2A_NVK_BACKEND_HOST_TEST
    if (!is_warm) memcpy(gpl_last_keys[part], key, 32);
#endif
    for (;;) {
        slot = NULL;
        unsigned i;
        for (i = 0; i < GPL_WAYS; ++i) {
            struct gpl_entry *e = &bucket[i];
            if ((e->pins || e->handle) && !memcmp(key, e->key, 32)) {
                if (!e->handle) break; // another thread is compiling this key
                if (is_warm) {
                    pthread_mutex_unlock(&gpl_mu);
                    return VK_SUCCESS;
                }
                ++e->pins;
                if (e->warm) {
                    e->warm = 0;
                    atomic_fetch_add_explicit(&st->warm_hit, 1, memory_order_relaxed);
                }
                e->age = gpl_next_age_locked();
                if (ref) *ref = (struct gpl_ref){e, e->handle};
                pthread_mutex_unlock(&gpl_mu);
                atomic_fetch_add_explicit(&st->hit, 1, memory_order_relaxed);
                return VK_SUCCESS;
            }
            if (!e->pins) {
                if (!is_warm) {
                    if (!slot || e->age < slot->age) slot = e;
                } else if (!e->handle || e->warm) {
                    // GPL warm 预热绝不驱逐按需热条目（warm==0），只占空槽或较早的未命中预热槽
                    if (!slot || e->age < slot->age) slot = e;
                }
            }
        }
        if (i == GPL_WAYS) break;
        if (!gated) {
            pthread_cond_wait(&gpl_changed, &gpl_mu);
            continue;
        }
        // 不在持有表锁时取闸锁。重新拿到表锁后复查占位，防止错过发布。
        pthread_mutex_unlock(&gpl_mu);
        pipe_gate_join(&job, 1);
        pthread_mutex_lock(&gpl_mu);
        if (bucket[i].pins && !bucket[i].handle && !memcmp(key, bucket[i].key, 32))
            pthread_cond_wait(&gpl_changed, &gpl_mu);
        pthread_mutex_unlock(&gpl_mu);
        pipe_gate_join(&job, 0);
        pthread_mutex_lock(&gpl_mu);
    }
    if (is_warm && !slot) {
        pthread_mutex_unlock(&gpl_mu);
        return VK_SUCCESS;
    }
    const int was_seen = is_warm ? 0 : gpl_seen_record_locked(part, key);
    VkPipeline evicted = VK_NULL_HANDLE;
    if (slot) {
        evicted = slot->handle;
        if (evicted && gpl_live_libs[part] > 0u) --gpl_live_libs[part];
        slot->handle = VK_NULL_HANDLE;
        slot->pins = 1;
        slot->warm = is_warm ? 1u : 0u;
        if (is_warm) {
            slot->age = 1u;
            if (!gpl_age) gpl_age = 1u;
        } else {
            slot->age = gpl_next_age_locked();
        }
        memcpy(slot->key, key, 32);
    }
    const int need_base = !gpl_rss_base_set;
    pthread_mutex_unlock(&gpl_mu);
    if (need_base) {
        const uint64_t bkb = gpl_read_rss_kb();
        pthread_mutex_lock(&gpl_mu);
        if (!gpl_rss_base_set) { gpl_rss_base_kb = bkb; gpl_rss_base_set = 1; }
        pthread_mutex_unlock(&gpl_mu);
    }
    if (out_missed) *out_missed = 1;
    if (!is_warm) {
        atomic_fetch_add_explicit(&st->miss, 1, memory_order_relaxed);
        if (was_seen) atomic_fetch_add_explicit(&st->reseen, 1, memory_order_relaxed);
    }
    if (evicted) {
        if (!is_warm) atomic_fetch_add_explicit(&st->evict, 1, memory_order_relaxed);
        else atomic_fetch_add_explicit(&st->warm_self_evict, 1, memory_order_relaxed);
        vkDestroyPipeline(g.d, evicted, NULL);
    } else if (!slot && !is_warm) {
        atomic_fetch_add_explicit(&st->temp_fallback, 1, memory_order_relaxed);
    }
    VkPipeline lib = VK_NULL_HANDLE;
    // 此处已放开 gpl_mu。停局拒收也走下方失败发布，释放占位并唤醒同键等待者。
    const enum pipe_priority permit = gated ? pipe_compile_gate_enter(job) : PIPE_CANCELLED;
    const int admitted = !gated || permit;
    const uint64_t t0 = now_ns();
    VkResult r = admitted ? plc_vk_gfx(g.d, g_plc, 1, ci, NULL, &lib) : VK_NOT_READY;
    const uint64_t dt = admitted ? now_ns() - t0 : 0;
    if (build) build->wall_ns += dt;
    if (permit) pipe_compile_gate_leave(permit);
    if (!is_warm) {
        atomic_fetch_add_explicit(&st->build_ns_sum, dt, memory_order_relaxed);
        gpl_atomic_max(&st->build_ns_max, dt);
    }
    VkPipeline budget_ev = VK_NULL_HANDLE;
    unsigned budget_ev_part = 0;
    int need_ms = 0;
    if (slot) {
        const int bmb = gpl_budget_mb();
        // when budget is disabled (default 0), skip per-miss /proc/self/statm reads;
        // only read RSS once at live_tot>=100 and live_tot>=1000 milestones (outside gpl_mu).
        const uint64_t cur_rss = (r == VK_SUCCESS && bmb > 0) ? gpl_read_rss_kb() : 0;
        pthread_mutex_lock(&gpl_mu);
        if (r == VK_SUCCESS) {
            slot->handle = lib;
            if (is_warm) {
                slot->pins = 0;
                atomic_fetch_add_explicit(&st->warm_insert, 1, memory_order_relaxed);
            }
            ++gpl_live_libs[part];
            const uint32_t live_tot = gpl_live_libs[0] + gpl_live_libs[1] + gpl_live_libs[2] + gpl_live_libs[3];
            const int hit_100  = (!gpl_rss_d100_set && live_tot >= 100u);
            const int hit_1000 = (!gpl_rss_d1000_set && live_tot >= 1000u);
            if (bmb > 0) {
                const int64_t delta_kb = (int64_t)cur_rss - (int64_t)gpl_rss_base_kb;
                if (hit_100)  { gpl_rss_d100_kb  = delta_kb; gpl_rss_d100_set  = 1; }
                if (hit_1000) { gpl_rss_d1000_kb = delta_kb; gpl_rss_d1000_set = 1; }
                if (cur_rss > gpl_rss_base_kb && (cur_rss - gpl_rss_base_kb) > (uint64_t)bmb * 1024ull) {
                    struct gpl_entry *victim = NULL;
                    unsigned vpart = 0;
                    for (unsigned p = 0; p < GPL_PARTS; ++p) {
                        const uint32_t pnb = gpl_nbuckets[p];
                        struct gpl_entry (*tab)[GPL_WAYS] = gpl_tab[p];
                        for (uint32_t bi = 0; bi < pnb; ++bi) {
                            for (unsigned w = 0; w < GPL_WAYS; ++w) {
                                struct gpl_entry *cand = &tab[bi][w];
                                if (!cand->handle || cand->pins) continue;
                                if (!victim || cand->age < victim->age) { victim = cand; vpart = p; }
                            }
                        }
                    }
                    if (victim) {
                        budget_ev = victim->handle;
                        victim->handle = VK_NULL_HANDLE;
                        victim->warm = 0;
                        victim->age = 0;
                        if (gpl_live_libs[vpart] > 0u) --gpl_live_libs[vpart];
                        budget_ev_part = vpart;
                    }
                }
            } else {
                if (hit_100)  need_ms |= 1;
                if (hit_1000) need_ms |= 2;
            }
        } else {
            slot->pins = 0;
            slot->warm = 0;
            slot->age = 0;
        }
        pthread_cond_broadcast(&gpl_changed);
        pthread_mutex_unlock(&gpl_mu);
    }
    if (need_ms) {
        const uint64_t ms_rss = gpl_read_rss_kb();
        pthread_mutex_lock(&gpl_mu);
        const int64_t delta_kb = (int64_t)ms_rss - (int64_t)gpl_rss_base_kb;
        if ((need_ms & 1) && !gpl_rss_d100_set)  { gpl_rss_d100_kb  = delta_kb; gpl_rss_d100_set  = 1; }
        if ((need_ms & 2) && !gpl_rss_d1000_set) { gpl_rss_d1000_kb = delta_kb; gpl_rss_d1000_set = 1; }
        pthread_mutex_unlock(&gpl_mu);
    }
    if (budget_ev) {
        atomic_fetch_add_explicit(&gpl_budget_evict, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&gpl_stats[budget_ev_part].evict, 1, memory_order_relaxed);
        vkDestroyPipeline(g.d, budget_ev, NULL);
    }
    if (r == VK_SUCCESS && !is_warm && ref) *ref = (struct gpl_ref){slot, lib};
    return r;
}

static inline VkResult gpl_get(unsigned part, const uint8_t key[32], const VkGraphicsPipelineCreateInfo *ci, struct gpl_ref *ref) {
    return gpl_get_ex(part, key, ci, ref, NULL, 0, NULL);
}

static void gpl_close(void) {
    // Device close has joined the workers and drained pipeline creation.
    gpl_log_stats("close");
    for (unsigned p = 0; p < GPL_PARTS; ++p) {
        atomic_store_explicit(&gpl_stats[p].lookup, 0, memory_order_relaxed);
        atomic_store_explicit(&gpl_stats[p].hit, 0, memory_order_relaxed);
        atomic_store_explicit(&gpl_stats[p].miss, 0, memory_order_relaxed);
        atomic_store_explicit(&gpl_stats[p].reseen, 0, memory_order_relaxed);
        atomic_store_explicit(&gpl_stats[p].build_ns_sum, 0, memory_order_relaxed);
        atomic_store_explicit(&gpl_stats[p].build_ns_max, 0, memory_order_relaxed);
        atomic_store_explicit(&gpl_stats[p].evict, 0, memory_order_relaxed);
        atomic_store_explicit(&gpl_stats[p].temp_fallback, 0, memory_order_relaxed);
        atomic_store_explicit(&gpl_stats[p].warm_insert, 0, memory_order_relaxed);
        atomic_store_explicit(&gpl_stats[p].warm_hit, 0, memory_order_relaxed);
        atomic_store_explicit(&gpl_stats[p].warm_self_evict, 0, memory_order_relaxed);
    }
    atomic_store_explicit(&gpl_pre_seen, 0, memory_order_relaxed);
    atomic_store_explicit(&gpl_pre_clip_neg1, 0, memory_order_relaxed);
    atomic_store_explicit(&gpl_periodic_log_ns, 0, memory_order_relaxed);
    atomic_store_explicit(&gpl_link_calls, 0, memory_order_relaxed);
    atomic_store_explicit(&gpl_link_ns_sum, 0, memory_order_relaxed);
    atomic_store_explicit(&gpl_link_ns_max, 0, memory_order_relaxed);
    atomic_store_explicit(&gpl_ubo_dyn_ok, 0, memory_order_relaxed);
    atomic_store_explicit(&gpl_ubo_dyn_fallback, 0, memory_order_relaxed);
    atomic_store_explicit(&gpl_shared_ubo_dup, 0, memory_order_relaxed);
    atomic_store_explicit(&gpl_retry_logged, 0, memory_order_relaxed);
    memset(gpl_seen, 0, sizeof gpl_seen);
    gpl_seen_count = 0;
    atomic_store_explicit(&gpl_seen_full, 0, memory_order_relaxed);
    atomic_store_explicit(&gpl_budget_evict, 0, memory_order_relaxed);
    atomic_store_explicit(&gpl_budget_mb_cache, -1, memory_order_relaxed);
    memset(gpl_live_libs, 0, sizeof gpl_live_libs);
    gpl_rss_base_kb = 0;
    gpl_rss_d100_kb = 0;
    gpl_rss_d1000_kb = 0;
    gpl_rss_base_set = gpl_rss_d100_set = gpl_rss_d1000_set = 0;
    memset(gpl_attr_seen, 0, sizeof gpl_attr_seen);
    memset(gpl_attr_uniq, 0, sizeof gpl_attr_uniq);
    memset(gpl_attr_full, 0, sizeof gpl_attr_full);
    gpl_attr_pre_n = gpl_attr_pre_dyn0 = 0;
    gpl_attr_fs_n = gpl_attr_fs_guard_nz = 0;
#ifdef S2A_NVK_BACKEND_HOST_TEST
    memset(gpl_last_keys, 0, sizeof gpl_last_keys);
#endif
    if (!gpl_age) return;
    for (unsigned p = 0; p < GPL_PARTS; ++p) {
        const uint32_t nb = gpl_nbuckets[p];
        struct gpl_entry (*tab)[GPL_WAYS] = gpl_tab[p];
        for (uint32_t i = 0; i < nb; ++i)
            for (unsigned j = 0; j < GPL_WAYS; ++j)
                if (tab[i][j].handle) vkDestroyPipeline(g.d, tab[i][j].handle, NULL);
        memset(tab, 0, (size_t)nb * GPL_WAYS * sizeof(struct gpl_entry));
    }
    gpl_age = 0;
}

// GPL warm 零漂移共享子库构建入口：gpl_link (is_warm=0) 与 nvn_gpu_vk_gpl_warm_parts (is_warm=1) 100% 共用。
static VkResult gpl_part_get(unsigned n, const nvn_gpu_pipe_desc *d, const VkGraphicsPipelineCreateInfo *gp,
                             const VkPipelineLayoutCreateInfo *layout,
                             const VkPipelineLayoutCreateInfo *pre_pli, VkPipelineLayout pre_layout,
                             const VkPipelineLayoutCreateInfo *fs_pli, VkPipelineLayout fs_layout,
                             const VkPipelineRenderingCreateInfo *dyn_ri,
                             uint32_t guard_slots, int is_warm, struct gpl_ref *out_ref, int *out_missed, struct gpl_build *build) {
    if (!is_warm && n == GPL_PRE && !atomic_load_explicit(&gpl_pre_seen, memory_order_relaxed)) {
        atomic_store_explicit(&gpl_pre_clip_neg1, d->clip_neg1 ? 1 : 0, memory_order_relaxed);
        atomic_store_explicit(&gpl_pre_seen, 1, memory_order_release);
    }
    VkGraphicsPipelineLibraryCreateInfoEXT subset = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT, .flags = gpl_flags[n]};
    VkPipelineRenderingCreateInfo part_ri;
    if (dyn_ri && n == GPL_OUT) {
        part_ri = *dyn_ri;
        part_ri.pNext = NULL;
        subset.pNext = &part_ri;
    } else if (dyn_ri && n == GPL_FS &&
#ifdef S2A_NVK_BACKEND_HOST_TEST
               !g_test_gpl_fs_omit_ds_ri &&
#endif
               (g.gpl_eds || (gp->pDepthStencilState &&
                              (gp->pDepthStencilState->depthTestEnable || gp->pDepthStencilState->stencilTestEnable)))) {
        // Vulkan 规范 + Mesa vk_graphics_pipeline_state_fill（Turnip/Lavapipe 共用）：
        // renderPass==NULL 且 GPL_FS 未挂 VkPipelineRenderingCreateInfo 时等同深度/模板格式全 UNDEFINED，
        // 静态深度/模板态会被直接丢弃；动态 DS 下 Turnip 与 Vulkan 规范亦要求 FS 库携带非 UNDEFINED DS 格式。
        // GPL EDS (g.gpl_eds)：深度/模板全走 EDS1 动态态，必须无条件挂接会话固定的深度+模板格式（g.gpl_fs_ds_fmt），
        // 使同一 FS 键对应的库不依赖第一次绘制时的深度/模板开关。
        memset(&part_ri, 0, sizeof part_ri);
        part_ri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        if (g.gpl_eds || (gp->pDepthStencilState && gp->pDepthStencilState->stencilTestEnable)) {
            const VkFormat sf = g.gpl_fs_ds_fmt ? g.gpl_fs_ds_fmt : VK_FORMAT_D32_SFLOAT_S8_UINT;
            part_ri.stencilAttachmentFormat = sf;
            if (g.gpl_eds || (gp->pDepthStencilState && gp->pDepthStencilState->depthTestEnable))
                part_ri.depthAttachmentFormat = sf;
        } else {
            part_ri.depthAttachmentFormat = g.gpl_fs_depth_fmt ? g.gpl_fs_depth_fmt : VK_FORMAT_D16_UNORM;
        }
        subset.pNext = &part_ri;
    }
#ifdef S2A_NVK_BACKEND_HOST_TEST
    else if (dyn_ri && n == GPL_PRE && g_test_gpl_pre_view_mask) {
        memset(&part_ri, 0, sizeof part_ri);
        part_ri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        part_ri.viewMask = g_test_gpl_pre_view_mask;
        subset.pNext = &part_ri;
    }
    if (!is_warm && n == GPL_FS) {
        if (subset.pNext == &part_ri) {
            g_test_gpl_fs_ri_fmt[0] = (uint32_t)part_ri.depthAttachmentFormat;
            g_test_gpl_fs_ri_fmt[1] = (uint32_t)part_ri.stencilAttachmentFormat;
        } else {
            g_test_gpl_fs_ri_fmt[0] = 0;
            g_test_gpl_fs_ri_fmt[1] = 0;
        }
    }
#endif
    VkGraphicsPipelineCreateInfo ci = {.sType = gp->sType, .pNext = &subset,
        .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR, .basePipelineIndex = -1};
    const VkPipelineDynamicStateCreateInfo *all_dynamic = gp->pDynamicState;
    VkDynamicState states[32];
    VkPipelineDynamicStateCreateInfo dynamic = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    VkPipelineShaderStageCreateInfo stages[5];
    if (n == GPL_VI) {
        ci.pVertexInputState = gp->pVertexInputState;
        ci.pInputAssemblyState = gp->pInputAssemblyState;
    } else {
        ci.renderPass = dyn_ri ? VK_NULL_HANDLE : gp->renderPass;
        ci.subpass = dyn_ri ? 0 : gp->subpass;
    }
    if (all_dynamic) {
        for (uint32_t j = 0; j < all_dynamic->dynamicStateCount; ++j) {
            VkDynamicState state = all_dynamic->pDynamicStates[j];
            unsigned owners;
            switch (state) {
            case VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE_EXT:
                owners = 1u << GPL_VI;
                break;
            case VK_DYNAMIC_STATE_VIEWPORT:
            case VK_DYNAMIC_STATE_SCISSOR:
            case VK_DYNAMIC_STATE_DEPTH_BIAS:
            case VK_DYNAMIC_STATE_CULL_MODE_EXT:
            case VK_DYNAMIC_STATE_FRONT_FACE_EXT:
            case VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE_EXT:
            case VK_DYNAMIC_STATE_POLYGON_MODE_EXT:
            case VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT:
            case VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT:
            case VK_DYNAMIC_STATE_PATCH_CONTROL_POINTS_EXT:
                owners = 1u << GPL_PRE;
                break;
            case VK_DYNAMIC_STATE_BLEND_CONSTANTS:
                owners = 1u << GPL_OUT;
                break;
            case VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT:
                owners = (1u << GPL_FS) | (1u << GPL_OUT);
                break;
            case VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE_EXT:
            case VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE_EXT:
            case VK_DYNAMIC_STATE_DEPTH_COMPARE_OP_EXT:
            case VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE_EXT:
            case VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE_EXT:
            case VK_DYNAMIC_STATE_STENCIL_OP_EXT:
            default:
                owners = 1u << GPL_FS; // depth/stencil EDS1 + stencil compare/write/reference
                break;
            }
            if ((owners & (1u << n)) != 0u) states[dynamic.dynamicStateCount++] = state;
        }
        dynamic.pDynamicStates = states;
        if (dynamic.dynamicStateCount) ci.pDynamicState = &dynamic;
    }
    const VkPipelineLayoutCreateInfo *part_pli = layout;
    if (n == GPL_PRE || n == GPL_FS) {
        if (n == GPL_PRE && pre_pli && pre_layout) {
            part_pli = pre_pli;
            ci.layout = pre_layout;
        } else if (n == GPL_FS && fs_pli && fs_layout) {
            part_pli = fs_pli;
            ci.layout = fs_layout;
        } else {
            ci.layout = gp->layout;
        }
        for (unsigned i = 0; i < gp->stageCount; ++i)
            if ((gp->pStages[i].stage == VK_SHADER_STAGE_FRAGMENT_BIT) == (n == GPL_FS))
                stages[ci.stageCount++] = gp->pStages[i];
        ci.pStages = stages;
    }
    if (n == GPL_PRE) {
        ci.pTessellationState = gp->pTessellationState;
        ci.pViewportState = gp->pViewportState;
        ci.pRasterizationState = gp->pRasterizationState;
    } else if (n == GPL_FS) {
        ci.pDepthStencilState = gp->pDepthStencilState;
        ci.pMultisampleState = gp->pMultisampleState;
    } else if (n == GPL_OUT) {
        ci.pMultisampleState = gp->pMultisampleState;
        ci.pColorBlendState = gp->pColorBlendState;
    }
    uint8_t key[32];
    gpl_key(n, d, gp, part_pli, guard_slots, key);
    int missed = 0;
    VkResult r = gpl_get_ex(n, key, &ci, out_ref, &missed, is_warm, build);
    if (out_missed) *out_missed = missed;
    if (__builtin_expect(!is_warm && missed && gpl_attr_on() && (n == GPL_PRE || n == GPL_FS), 0)) {
        const int pre_is_canon = (fs_pli && fs_pli->setLayoutCount >= 2u && fs_pli->pSetLayouts &&
                                  fs_pli->pSetLayouts[1] != VK_NULL_HANDLE);
        gpl_attr_note(n, d, gp, part_pli, guard_slots, pre_is_canon);
    }
    return r;
}

static VkResult gpl_link(const nvn_gpu_pipe_desc *d, const VkGraphicsPipelineCreateInfo *gp,
                         const VkPipelineLayoutCreateInfo *layout,
                         const VkPipelineLayoutCreateInfo *pre_pli, VkPipelineLayout pre_layout,
                         const VkPipelineLayoutCreateInfo *fs_pli, VkPipelineLayout fs_layout,
                         const VkPipelineRenderingCreateInfo *dyn_ri,
                         uint32_t guard_slots, VkPipeline *result, struct gpl_build *build) {
    struct gpl_ref refs[GPL_PARTS] = {0};
    VkPipeline handles[GPL_PARTS];
    VkResult r = VK_SUCCESS;
    unsigned n = 0;
    for (; n < GPL_PARTS; ++n) {
        r = gpl_part_get(n, d, gp, layout, pre_pli, pre_layout, fs_pli, fs_layout, dyn_ri, guard_slots, 0, &refs[n], NULL, build);
        if (r != VK_SUCCESS) break;
        handles[n] = refs[n].handle;
    }
    if (r == VK_SUCCESS) {
        const VkPipelineLibraryCreateInfoKHR libs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
            .pNext = gp->pNext, .libraryCount = GPL_PARTS, .pLibraries = handles};
        const VkGraphicsPipelineCreateInfo link = {.sType = gp->sType, .pNext = &libs, .layout = gp->layout,
            .renderPass = dyn_ri ? VK_NULL_HANDLE : gp->renderPass, .subpass = dyn_ri ? 0 : gp->subpass, .basePipelineIndex = -1};
        const uint64_t lt0 = now_ns();
        r = plc_vk_gfx(g.d, g_plc, 1, &link, NULL, result);
        const uint64_t ldt = now_ns() - lt0;
        if (build) build->wall_ns += ldt;
        atomic_fetch_add_explicit(&gpl_link_calls, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&gpl_link_ns_sum, ldt, memory_order_relaxed);
        gpl_atomic_max(&gpl_link_ns_max, ldt);
    }
    pthread_mutex_lock(&gpl_mu);
    for (unsigned i = 0; i < n; ++i) if (refs[i].entry) --refs[i].entry->pins;
    pthread_mutex_unlock(&gpl_mu);
    for (unsigned i = 0; i < n; ++i) if (!refs[i].entry) vkDestroyPipeline(g.d, refs[i].handle, NULL);
    if (g.gpl_eds && g.dynrender) {
        const uint64_t now_t = now_ns();
        uint64_t prev = atomic_load_explicit(&gpl_periodic_log_ns, memory_order_relaxed);
        if (!prev) {
            (void)atomic_compare_exchange_strong_explicit(&gpl_periodic_log_ns, &prev, now_t,
                                                          memory_order_relaxed, memory_order_relaxed);
        } else if (now_t > prev && now_t - prev >= 30000000000ull) {
            if (atomic_compare_exchange_strong_explicit(&gpl_periodic_log_ns, &prev, now_t,
                                                        memory_order_relaxed, memory_order_relaxed))
                gpl_log_stats("periodic");
        }
    }
    return r;
}
