// SPDX-License-Identifier: Apache-2.0
// unit test: exercises real backend_vulkan_gpl.inc 4-part counters
// (lookup / hit / miss / build_ns_sum / build_ns_max / evict / temp_fallback)
// and gpl_close() summary + reset on both Host and Linux ARM64.
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan_core.h>

#include "s2a_sha256.h"
#include "nvn_plat.h"
#include "nvn_vk_gpl_sets.h"
#include "nvn_vk_gfx_warm.h"

// Minimal backend_vulkan.c context needed to include backend_vulkan_gpl.inc directly.
struct mock_shader { uint8_t content[32]; };
typedef struct {
    struct mock_shader *sh;
    const uint32_t *spec;
    uint32_t nspec;
} mock_stage_desc;
typedef struct {
    uint32_t cfmt[8], dfmt, sfmt, samples;
    mock_stage_desc st[5];
    uint8_t clip_neg1, patch_size, late_depth;
} mock_pipe_desc;
#define nvn_gpu_pipe_desc mock_pipe_desc
#define nvn_gpu_stage_desc mock_stage_desc

static struct { VkDevice d; int gpl_stage_sets; int dynrender; int gpl_eds; int gpl_eds_clip_neg1; VkFormat gpl_fs_depth_fmt; VkFormat gpl_fs_ds_fmt; } g = {
    .gpl_stage_sets = 1, .dynrender = 0, .gpl_eds = 0, .gpl_eds_clip_neg1 = 0,
    .gpl_fs_depth_fmt = VK_FORMAT_D16_UNORM, .gpl_fs_ds_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT
};
static VkPipelineCache g_plc;
static uint32_t g_nvn_diag;

static _Atomic uint64_t g_fake_ns = 1000000ull;
static uint64_t g_next_step_ns = 100000ull;
static uint64_t now_ns(void) { return atomic_fetch_add(&g_fake_ns, 0); }

static _Atomic uint64_t g_destroyed_pipes;
static _Atomic uint64_t g_next_pipe_id = 1;
VKAPI_ATTR void VKAPI_CALL vkDestroyPipeline(VkDevice d, VkPipeline p, const VkAllocationCallbacks *a) {
    (void)d; (void)a;
    assert(p != VK_NULL_HANDLE);
    atomic_fetch_add(&g_destroyed_pipes, 1);
}

static _Atomic uint64_t g_fake_rss_kb = 100u * 1024u;
static _Atomic uint64_t g_rss_step_kb = 0;
VKAPI_ATTR VkResult VKAPI_CALL vkCreateGraphicsPipelines(VkDevice d, VkPipelineCache cache, uint32_t count,
                                                         const VkGraphicsPipelineCreateInfo *ci,
                                                         const VkAllocationCallbacks *alloc, VkPipeline *out) {
    (void)d; (void)cache; (void)count; (void)ci; (void)alloc;
    atomic_fetch_add(&g_fake_ns, g_next_step_ns);
    const uint64_t step = atomic_load_explicit(&g_rss_step_kb, memory_order_relaxed);
    if (step) atomic_fetch_add_explicit(&g_fake_rss_kb, step, memory_order_relaxed);
    *out = (VkPipeline)(uintptr_t)atomic_fetch_add(&g_next_pipe_id, 1);
    return VK_SUCCESS;
}

static char g_last_log[1024];
static char g_last_attr_log[1024];
static int g_log_count;
static int g_attr_log_count;
void nvn_plat_log(int level, const char *cls, const char *text) {
    (void)level; (void)cls;
    if (text && strstr(text, "nvk gpl stats")) {
        snprintf(g_last_log, sizeof g_last_log, "%s", text);
        g_log_count++;
    } else if (text && strstr(text, "nvk gpl attr")) {
        snprintf(g_last_attr_log, sizeof g_last_attr_log, "%s", text);
        g_attr_log_count++;
    }
}

static int g_flag_budget_mb = -1; // -1 = use production default (must be 0)
int nvn_plat_flag(const char *name, int dflt) {
    if (name && !strcmp(name, "nvk_gpl_lib_budget_mb")) return g_flag_budget_mb >= 0 ? g_flag_budget_mb : dflt;
    return dflt;
}
static _Atomic uint64_t g_rss_reads = 0;
static uint64_t gpl_test_rss_kb_override(void) {
    atomic_fetch_add_explicit(&g_rss_reads, 1, memory_order_relaxed);
    return atomic_load_explicit(&g_fake_rss_kb, memory_order_relaxed);
}
#define S2A_GPL_TEST_RSS_HOOK 1
static void observe_driver(void);
static VkResult driver_result;
// 宿主里 GPL 段与链接都经驱动管线缓存增量层 plc_vk_gfx 建管线（backend_vulkan.c）；本单测只测 GPL 统计与回收，
//   增量层不在被测范围：同签名直通到上面打桩的 vkCreateGraphicsPipelines
static VkResult plc_vk_gfx(VkDevice dev, VkPipelineCache cache, uint32_t n, const VkGraphicsPipelineCreateInfo *ci,
                           const VkAllocationCallbacks *alloc, VkPipeline *out) {
    observe_driver();
    if (driver_result) return driver_result;
    return vkCreateGraphicsPipelines(dev, cache, n, ci, alloc, out);
}

static _Thread_local int t_warm_scope, t_demand_worker;
static int pi_eq(const void *a, const void *b) { return a == b; }
#include "backend_vulkan_pipe_gate.inc"
#include "backend_vulkan_gpl.inc"

// 真正包住驱动调用的两条生产路径。假时钟由排队方和驱动分别推进。
#include "nvn_warm_burst.h"
static _Thread_local unsigned observed_draw;
static unsigned slow_notes;
static uint64_t slow_wall;
static uint64_t thread_cpu_ns(void) { return now_ns(); }
static void first_use_slow_note(const nvn_gpu_pipe_desc *d, uint64_t ns, uint64_t cpu,
                                unsigned others, unsigned canon, const VkPipelineCreationFeedback *feedback) {
    (void)d; (void)cpu; (void)others; (void)canon; (void)feedback;
    slow_notes++;
    slow_wall = ns;
}
static VkResult plc_vk_compute(VkDevice dev, VkPipelineCache cache, uint32_t n, const VkComputePipelineCreateInfo *ci,
                               const VkAllocationCallbacks *alloc, VkPipeline *out) {
    (void)dev; (void)cache; (void)n; (void)ci; (void)alloc; (void)out;
    observe_driver();
    atomic_fetch_add(&g_fake_ns, g_next_step_ns);
    return driver_result;
}
#include "backend_vulkan_pipe_create.inc"

static void observe_driver(void) { observed_draw = atomic_load(&g_draw_creating); }
static unsigned demand_draw;
static void *queued_draw(void *arg) {
    VkGraphicsPipelineCreateInfo ci = {0};
    VkPipeline result;
    t_demand_worker = 1;
    assert(pipe_create_graphics(NULL, 0, 0, &ci, &result, NULL, arg) == VK_SUCCESS);
    demand_draw = observed_draw;
    return NULL;
}
static void wait_gate_state(int joining) {
    for (int i = 0; i < 2000; i++) {
        pthread_mutex_lock(&g_gate_mu);
        const int ready = joining ? g_gate_joins != NULL : g_bg_waiting == 1;
        pthread_mutex_unlock(&g_gate_mu);
        if (ready) return;
        nanosleep(&(struct timespec){.tv_nsec = 1000000}, NULL);
    }
    assert(0 && "compile gate did not reach expected state");
}
static void test_driver_readings(void) {
    pipe_compile_gate_open(1);
    assert(pipe_compile_gate_enter((struct pipe_gate_job){.priority = PIPE_WARM}) == PIPE_WARM);
    g_next_step_ns = 100000000;
    pthread_t t;
    uint64_t wall = 0;
    assert(!pthread_create(&t, NULL, queued_draw, &wall));
    wait_gate_state(0);
    assert(!atomic_load(&g_draw_creating));
    atomic_fetch_add(&g_fake_ns, 400000000);
    pipe_compile_gate_leave(PIPE_WARM);
    assert(!pthread_join(t, NULL));
    uint64_t end = atomic_load(&g_draw_last_end);
    fprintf(stderr, "demand gfx: creating=%u slow=%u wall=%llu ns (queued 400ms, driver 100ms)\n",
            demand_draw, slow_notes, (unsigned long long)wall);
    assert(demand_draw == 1 && !atomic_load(&g_draw_creating));
    assert(slow_notes == 1 && slow_wall == 100000000);
    assert(end == now_ns() && warm_draw_busy(0, end + 299999999, end, 300000000));
    assert(!warm_draw_busy(0, end + 300000000, end, 300000000));
    assert(wall == 100000000);
    // 较早返回的并发调用被抢占，晚交回计数也不能把 300 ms 尾窗的起点拨回去。
    draw_create_begin();
    draw_create_end(end - 1);
    assert(atomic_load(&g_draw_last_end) == end);

    VkGraphicsPipelineCreateInfo gp = {0};
    VkComputePipelineCreateInfo cp = {0};
    VkPipeline result;
    t_demand_worker = 1;
    assert(pipe_create_compute(&cp, &result, &wall) == VK_SUCCESS);
    assert(observed_draw == 1 && !atomic_load(&g_draw_creating) && wall == 100000000);
    end = atomic_load(&g_draw_last_end);
    t_warm_scope = 1;
    assert(pipe_create_compute(&cp, &result, &wall) == VK_SUCCESS && !observed_draw);
    assert(pipe_create_graphics(NULL, 0, 0, &gp, &result, NULL, &wall) == VK_SUCCESS && !observed_draw);
    t_warm_scope = 0;
    assert(pipe_create_graphics(NULL, 1, 0, &gp, &result, NULL, &wall) == VK_SUCCESS && !observed_draw);
    assert(pipe_create_graphics(NULL, 0, 1, &gp, &result, NULL, &wall) == VK_SUCCESS && !observed_draw);
    assert(atomic_load(&g_draw_last_end) == end && slow_notes == 1);
    driver_result = VK_ERROR_UNKNOWN;
    assert(pipe_create_compute(&cp, &result, &wall) == VK_ERROR_UNKNOWN && observed_draw == 1);
    assert(pipe_create_graphics(NULL, 0, 0, &gp, &result, NULL, &wall) == VK_ERROR_UNKNOWN && observed_draw == 1);
    assert(!atomic_load(&g_draw_creating) && !atomic_load(&g_gfx_creating) && !atomic_load(&g_canon_creating));
    assert(!g_bg_active && !g_fg_active && slow_notes == 1);
    driver_result = VK_SUCCESS;
    t_demand_worker = 0;
    g_next_step_ns = 99999999;
    assert(pipe_create_graphics(NULL, 0, 0, &gp, &result, NULL, &wall) == VK_SUCCESS && observed_draw == 1);
    assert(slow_notes == 1 && !atomic_load(&g_draw_creating));
    pipe_compile_gate_open(0);
    assert(!atomic_load(&g_draw_last_end));
}

static void make_key(uint8_t out[32], uint8_t bucket, uint8_t tag) {
    memset(out, 0, 32);
    out[0] = bucket;
    out[1] = 0;
    out[2] = tag;
}
static void make_key16(uint8_t out[32], uint16_t bucket16, uint8_t tag) {
    memset(out, 0, 32);
    out[0] = (uint8_t)(bucket16 & 0xFFu);
    out[1] = (uint8_t)((bucket16 >> 8) & 0xFFu);
    out[2] = tag;
}

static void unpin(struct gpl_ref *r) {
    if (r && r->entry) {
        pthread_mutex_lock(&gpl_mu);
        --r->entry->pins;
        pthread_mutex_unlock(&gpl_mu);
    }
}

// 唯一名额不归还。预热占了 PRE 键，首遇等 PRE，前台再等首遇。只许原建者进驱动一次。
static void *shared_part(void *arg) {
    struct gpl_build *build = arg;
    t_demand_worker = build->recipe != NULL;
    const uint8_t key[32] = {7, 1};
    VkGraphicsPipelineCreateInfo ci = {0};
    struct gpl_ref ref = {0};
    assert(gpl_get_ex(GPL_PRE, key, &ci, &ref, NULL, !t_demand_worker, build) == VK_SUCCESS);
    unpin(&ref);
    return NULL;
}
static void test_shared_part(void) {
    pipe_compile_gate_open(1);
    assert(pipe_compile_gate_enter((struct pipe_gate_job){.priority = PIPE_WARM}) == PIPE_WARM);
    nvn_gpu_pipe_desc d = {0};
    struct gpl_build warm = {0}, demand = {.recipe = &d};
    pthread_t a, b;
    assert(!pthread_create(&a, NULL, shared_part, &warm));
    wait_gate_state(0);
    assert(!pthread_create(&b, NULL, shared_part, &demand));
    wait_gate_state(1);
    atomic_fetch_add(&g_fake_ns, 400000000);
    pipe_gate_waiting_for(&d);
    for (int i = 0; i < 2000; i++) {
        pthread_mutex_lock(&g_gate_mu);
        const int passed = !g_bg_waiting;
        pthread_mutex_unlock(&g_gate_mu);
        if (passed) break;
        nanosleep(&(struct timespec){.tv_nsec = 1000000}, NULL);
    }
    pthread_mutex_lock(&g_gate_mu);
    assert(!g_bg_waiting && "foreground promotion must reach shared GPL builder");
    pthread_mutex_unlock(&g_gate_mu);
    assert(!pthread_join(a, NULL) && !pthread_join(b, NULL));
    pipe_gate_waiting_for(NULL);
    assert(warm.wall_ns == g_next_step_ns && !demand.wall_ns);
    assert(g_bg_active == 1 && !g_fg_active && !g_gate_joins);
    pipe_compile_gate_leave(PIPE_WARM);
    gpl_close();
}

struct g5_race_arg { int tid; int is_demand; int nkeys; };
static void *g5_race_worker(void *raw) {
    struct g5_race_arg *a = raw;
    VkGraphicsPipelineCreateInfo dummy_ci = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    for (int step = 0; step < a->nkeys; ++step) {
        const int idx = (a->tid & 1) ? (a->nkeys - 1 - step) : ((step * 7 + a->tid) % a->nkeys);
        uint8_t k[32];
        make_key16(k, (uint16_t)(idx + 1), (uint8_t)(idx + 1));
        struct gpl_ref r = {0};
        if (a->is_demand) {
            assert(gpl_get(GPL_PRE, k, &dummy_ci, &r) == VK_SUCCESS);
            unpin(&r);
            assert(gpl_get(GPL_FS, k, &dummy_ci, &r) == VK_SUCCESS);
            unpin(&r);
        } else {
            int m = 0;
            assert(gpl_get_ex(GPL_PRE, k, &dummy_ci, &r, &m, /*is_warm=*/1, NULL) == VK_SUCCESS);
            assert(gpl_get_ex(GPL_FS,  k, &dummy_ci, &r, &m, /*is_warm=*/1, NULL) == VK_SUCCESS);
        }
    }
    return NULL;
}

int main(void) {
    test_driver_readings();
    VkGraphicsPipelineCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
    uint8_t k[32];
    struct gpl_ref ref = {0};

    // 1. Miss + Hit on GPL_VI with distinct build durations (100us, then 250us)
    g_next_step_ns = 100000ull;
    make_key(k, 7, 1);
    assert(gpl_get(GPL_VI, k, &ci, &ref) == VK_SUCCESS);
    assert(ref.entry != NULL && ref.handle != VK_NULL_HANDLE);
    pthread_mutex_lock(&gpl_mu);
    --ref.entry->pins;
    pthread_mutex_unlock(&gpl_mu);

    // Hit on same key -> no rebuild, hit increments
    assert(gpl_get(GPL_VI, k, &ci, &ref) == VK_SUCCESS);
    pthread_mutex_lock(&gpl_mu);
    --ref.entry->pins;
    pthread_mutex_unlock(&gpl_mu);

    assert(atomic_load(&gpl_stats[GPL_VI].lookup) == 2);
    assert(atomic_load(&gpl_stats[GPL_VI].hit) == 1);
    assert(atomic_load(&gpl_stats[GPL_VI].miss) == 1);
    assert(atomic_load(&gpl_stats[GPL_VI].build_ns_sum) == 100000ull);
    assert(atomic_load(&gpl_stats[GPL_VI].build_ns_max) == 100000ull);
    assert(atomic_load(&gpl_stats[GPL_VI].evict) == 0);
    assert(atomic_load(&gpl_stats[GPL_VI].temp_fallback) == 0);

    // 2. Fill all GPL_WAYS=4 ways in bucket 9 on GPL_PRE, then trigger LRU eviction on 5th unique key
    g_next_step_ns = 250000ull;
    for (uint8_t t = 1; t <= GPL_WAYS; ++t) {
        make_key(k, 9, t);
        assert(gpl_get(GPL_PRE, k, &ci, &ref) == VK_SUCCESS);
        pthread_mutex_lock(&gpl_mu);
        --ref.entry->pins;
        pthread_mutex_unlock(&gpl_mu);
    }
    const uint64_t d0 = atomic_load(&g_destroyed_pipes);
    g_next_step_ns = 500000ull;
    make_key(k, 9, 5);
    assert(gpl_get(GPL_PRE, k, &ci, &ref) == VK_SUCCESS);
    pthread_mutex_lock(&gpl_mu);
    --ref.entry->pins;
    pthread_mutex_unlock(&gpl_mu);
    assert(atomic_load(&gpl_stats[GPL_PRE].evict) == 1);
    assert(atomic_load(&gpl_stats[GPL_PRE].reseen) == 0);
    assert(atomic_load(&g_destroyed_pipes) == d0 + 1);
    assert(atomic_load(&gpl_stats[GPL_PRE].build_ns_max) == 500000ull);

    // 2b. Re-request evicted key t=1 -> capacity miss increments reseen == 1, uniq = miss - reseen == 5
    make_key(k, 9, 1);
    assert(gpl_get(GPL_PRE, k, &ci, &ref) == VK_SUCCESS);
    pthread_mutex_lock(&gpl_mu);
    --ref.entry->pins;
    pthread_mutex_unlock(&gpl_mu);
    assert(atomic_load(&gpl_stats[GPL_PRE].miss) == 6);
    assert(atomic_load(&gpl_stats[GPL_PRE].reseen) == 1);
    assert(atomic_load(&gpl_stats[GPL_PRE].miss) - atomic_load(&gpl_stats[GPL_PRE].reseen) == 5);

    // 3. Pin all GPL_WAYS=4 ways in bucket 12 on GPL_FS, then 5th lookup must take temp_fallback (ref.entry == NULL)
    struct gpl_ref pinned[GPL_WAYS];
    for (uint8_t t = 1; t <= GPL_WAYS; ++t) {
        make_key(k, 12, t);
        assert(gpl_get(GPL_FS, k, &ci, &pinned[t - 1]) == VK_SUCCESS);
        assert(pinned[t - 1].entry != NULL);
    }
    make_key(k, 12, 99);
    struct gpl_ref tmp_ref = {0};
    assert(gpl_get(GPL_FS, k, &ci, &tmp_ref) == VK_SUCCESS);
    assert(tmp_ref.entry == NULL && tmp_ref.handle != VK_NULL_HANDLE);
    assert(atomic_load(&gpl_stats[GPL_FS].temp_fallback) == 1);
    vkDestroyPipeline(g.d, tmp_ref.handle, NULL);
    pthread_mutex_lock(&gpl_mu);
    for (unsigned t = 0; t < GPL_WAYS; ++t) --pinned[t].entry->pins;
    pthread_mutex_unlock(&gpl_mu);

    // 4. Full gpl_link exercises all 4 parts + link timing
    struct mock_shader vs = {0}, fs = {0};
    vs.content[0] = 0x11; fs.content[0] = 0x22;
    nvn_gpu_pipe_desc d = {0};
    d.st[NVN_GPU_SH_VS].sh = &vs;
    d.st[NVN_GPU_SH_FS].sh = &fs;
    VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    VkPipelineInputAssemblyStateCreateInfo ia = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
    VkPipelineRasterizationStateCreateInfo rs = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
    VkPipelineDepthStencilStateCreateInfo ds = { .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
    VkPipelineMultisampleStateCreateInfo ms = { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
    VkPipelineColorBlendStateCreateInfo cb = { .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
    VkDynamicState dyn_states[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dyn = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2, .pDynamicStates = dyn_states,
    };
    VkPipelineShaderStageCreateInfo stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT },
    };
    VkGraphicsPipelineCreateInfo gp = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2, .pStages = stages,
        .pVertexInputState = &vi, .pInputAssemblyState = &ia,
        .pRasterizationState = &rs, .pDepthStencilState = &ds,
        .pMultisampleState = &ms, .pColorBlendState = &cb,
        .pDynamicState = &dyn,
    };
    VkPipelineLayoutCreateInfo pli = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    VkPipeline linked1 = VK_NULL_HANDLE, linked2 = VK_NULL_HANDLE;
    struct gpl_build first = {.recipe = &d}, hit = {.recipe = &d};
    assert(gpl_link(&d, &gp, &pli, NULL, VK_NULL_HANDLE, NULL, VK_NULL_HANDLE, NULL, 0, &linked1, &first) == VK_SUCCESS && linked1 != VK_NULL_HANDLE);
    assert(gpl_link(&d, &gp, &pli, NULL, VK_NULL_HANDLE, NULL, VK_NULL_HANDLE, NULL, 0, &linked2, &hit) == VK_SUCCESS && linked2 != VK_NULL_HANDLE);
    assert(first.wall_ns == 5 * 500000 && hit.wall_ns == 500000);   // 四个库加链接，复用后只有链接
    assert(atomic_load(&gpl_link_calls) == 2);
    assert(atomic_load(&gpl_stats[GPL_OUT].lookup) == 2);
    assert(atomic_load(&gpl_stats[GPL_OUT].hit) == 1);
    assert(atomic_load(&gpl_stats[GPL_OUT].miss) == 1);
    vkDestroyPipeline(g.d, linked1, NULL);
    vkDestroyPipeline(g.d, linked2, NULL);

    // 4b. GPL stage-split key stage-independence + negative control:
    //     Same FS paired with two different VS layouts (VS_A vs VS_B):
    //     - stage-split ON (fs_pli = [NULL, NULL, fs2, fs3] + canonical push): gpl_key(GPL_FS) EQUAL
    //     - stage-split OFF (combined layout mixing vs_dsl):                   gpl_key(GPL_FS) NOT EQUAL
    {
        struct mock_shader vs_a = {0}, vs_b = {0};
        vs_a.content[0] = 0xAA; vs_b.content[0] = 0xBB;
        nvn_gpu_pipe_desc da = d, db = d;
        da.st[NVN_GPU_SH_VS].sh = &vs_a;
        db.st[NVN_GPU_SH_VS].sh = &vs_b;
        VkPushConstantRange canon_pr = { VK_SHADER_STAGE_ALL_GRAPHICS, 0, 256 };
        VkDescriptorSetLayout fs_only_dsl[4] = {
            VK_NULL_HANDLE, VK_NULL_HANDLE,
            (VkDescriptorSetLayout)(uintptr_t)0x2001, (VkDescriptorSetLayout)(uintptr_t)0x3001,
        };
        VkPipelineLayoutCreateInfo fs_pli = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .flags = VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT,
            .setLayoutCount = 4, .pSetLayouts = fs_only_dsl,
            .pushConstantRangeCount = 1, .pPushConstantRanges = &canon_pr,
        };
        uint8_t k_on_a[32], k_on_b[32];
        gpl_key(GPL_FS, &da, &gp, &fs_pli, 0, k_on_a);
        gpl_key(GPL_FS, &db, &gp, &fs_pli, 0, k_on_b);
        assert(memcmp(k_on_a, k_on_b, 32) == 0);

        // Negative control (stage-split OFF): combined layout includes VS_A vs VS_B DSLs
        VkDescriptorSetLayout comb_a[1] = { (VkDescriptorSetLayout)(uintptr_t)0xA001 };
        VkDescriptorSetLayout comb_b[1] = { (VkDescriptorSetLayout)(uintptr_t)0xB001 };
        VkPipelineLayoutCreateInfo pli_a = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1, .pSetLayouts = comb_a,
        };
        VkPipelineLayoutCreateInfo pli_b = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1, .pSetLayouts = comb_b,
        };
        uint8_t k_off_a[32], k_off_b[32];
        gpl_key(GPL_FS, &da, &gp, &pli_a, 0, k_off_a);
        gpl_key(GPL_FS, &db, &gp, &pli_b, 0, k_off_b);
        assert(memcmp(k_off_a, k_off_b, 32) != 0);
    }

    // 4c. GPL stage-split SPIR-V remapper unit checks (PRE {0,1}, FS {2,3}, skips nonzero-set / pool / decoration group)
    {
        // Minimal SPIR-V: id 1=Struct(Block), id 2=Ptr(Uniform,1), id 3=Var(Uniform,2,set=0,bind=0) [UBO]
        //                 id 4=Struct(BufferBlock), id 5=Ptr(Uniform,4), id 6=Var(Uniform,5,set=0,bind=1) [SSBO]
        const uint32_t spv[] = {
            0x07230203u, 0x00010000u, 0u, 10u, 0u,
            (3u << 16) | 71u, 1u, 2u,          // OpDecorate %1 Block
            (4u << 16) | 71u, 3u, 34u, 0u,     // OpDecorate %3 DescriptorSet 0 (idx 11)
            (4u << 16) | 71u, 3u, 33u, 0u,     // OpDecorate %3 Binding 0
            (3u << 16) | 71u, 4u, 3u,          // OpDecorate %4 BufferBlock
            (4u << 16) | 71u, 6u, 34u, 0u,     // OpDecorate %6 DescriptorSet 0 (idx 22)
            (4u << 16) | 71u, 6u, 33u, 1u,     // OpDecorate %6 Binding 1
            (2u << 16) | 30u, 1u,              // OpTypeStruct %1
            (4u << 16) | 32u, 2u, 2u, 1u,      // OpTypePointer %2 Uniform %1
            (4u << 16) | 59u, 2u, 3u, 2u,      // OpVariable %2 %3 Uniform
            (2u << 16) | 30u, 4u,              // OpTypeStruct %4
            (4u << 16) | 32u, 5u, 2u, 4u,      // OpTypePointer %5 Uniform %4
            (4u << 16) | 59u, 5u, 6u, 2u,      // OpVariable %5 %6 Uniform
        };
        nvn_gpu_layout_ent ents[2] = {
            { .set = 0, .binding = 0, .cls = NVN_GPU_RES_UBO,  .count = 1 },
            { .set = 0, .binding = 1, .cls = NVN_GPU_RES_SSBO, .count = 1 },
        };
        uint32_t *out_w = NULL; int changed = 0;
        // PRE: UBO -> 1, SSBO -> 0
        assert(nvn_vk_gpl_sets_remap(0, spv, sizeof spv / 4, ents, 2, &out_w, &changed) == NVK_GPL_SETS_OK);
        assert(changed == 1 && out_w != NULL);
        assert(ents[0].set == 1 && ents[1].set == 0);
        assert(out_w[11] == 1u && out_w[22] == 0u);
        free(out_w);

        // FS: UBO -> 3, SSBO -> 2
        ents[0].set = 0; ents[1].set = 0; out_w = NULL; changed = 0;
        assert(nvn_vk_gpl_sets_remap(1, spv, sizeof spv / 4, ents, 2, &out_w, &changed) == NVK_GPL_SETS_OK);
        assert(changed == 1 && out_w != NULL);
        assert(ents[0].set == 3 && ents[1].set == 2);
        assert(out_w[11] == 3u && out_w[22] == 2u);
        free(out_w);

        // Nonzero-set skip: zero mutation
        ents[0].set = 1; ents[1].set = 0; out_w = NULL; changed = 0;
        assert(nvn_vk_gpl_sets_remap(1, spv, sizeof spv / 4, ents, 2, &out_w, &changed) == NVK_GPL_SETS_SKIP);
        assert(out_w == NULL && changed == 0 && ents[0].set == 1 && ents[1].set == 0);

        // 4c-2. stage-split dense UBO binding renumbering: sparse UBOs (binding=5, 2) -> dense (1, 0), non-UBO (binding=3) untouched
        const uint32_t spv_sparse[] = {
            0x07230203u, 0x00010000u, 0u, 14u, 0u,
            (3u << 16) | 71u, 1u, 2u,          // OpDecorate %1 Block (UBO #1, orig bind=5)
            (4u << 16) | 71u, 3u, 34u, 0u,     // OpDecorate %3 DescriptorSet 0 (idx 11)
            (4u << 16) | 71u, 3u, 33u, 5u,     // OpDecorate %3 Binding 5       (idx 15 -> 1)
            (3u << 16) | 71u, 4u, 3u,          // OpDecorate %4 BufferBlock (SSBO, orig bind=3)
            (4u << 16) | 71u, 6u, 34u, 0u,     // OpDecorate %6 DescriptorSet 0 (idx 22)
            (4u << 16) | 71u, 6u, 33u, 3u,     // OpDecorate %6 Binding 3       (idx 26 -> 3 unchanged)
            (3u << 16) | 71u, 7u, 2u,          // OpDecorate %7 Block (UBO #2, orig bind=2)
            (4u << 16) | 71u, 9u, 34u, 0u,     // OpDecorate %9 DescriptorSet 0 (idx 33)
            (4u << 16) | 71u, 9u, 33u, 2u,     // OpDecorate %9 Binding 2       (idx 37 -> 0)
            (2u << 16) | 30u, 1u,
            (4u << 16) | 32u, 2u, 2u, 1u,
            (4u << 16) | 59u, 2u, 3u, 2u,
            (2u << 16) | 30u, 4u,
            (4u << 16) | 32u, 5u, 2u, 4u,
            (4u << 16) | 59u, 5u, 6u, 2u,
            (2u << 16) | 30u, 7u,
            (4u << 16) | 32u, 8u, 2u, 7u,
            (4u << 16) | 59u, 8u, 9u, 2u,
        };
        nvn_gpu_layout_ent sents[3] = {
            { .set = 0, .binding = 5, .cls = NVN_GPU_RES_UBO,  .count = 1 },
            { .set = 0, .binding = 3, .cls = NVN_GPU_RES_SSBO, .count = 1 },
            { .set = 0, .binding = 2, .cls = NVN_GPU_RES_UBO,  .count = 1 },
        };
        out_w = NULL; changed = 0;
        assert(nvn_vk_gpl_sets_remap(1, spv_sparse, sizeof spv_sparse / 4, sents, 3, &out_w, &changed) == NVK_GPL_SETS_OK);
        assert(changed == 1 && out_w != NULL);
        assert(sents[0].set == 3 && sents[0].binding == 1);
        assert(sents[1].set == 2 && sents[1].binding == 3);
        assert(sents[2].set == 3 && sents[2].binding == 0);
        assert(out_w[11] == 3u && out_w[15] == 1u);
        assert(out_w[22] == 2u && out_w[26] == 3u);
        assert(out_w[33] == 3u && out_w[37] == 0u);
        free(out_w);

        // Pool binding skip: zero mutation
        ents[0].set = 0; ents[1].set = 0; ents[1].src_kind = NVN_RB_TEXP;
        assert(nvn_vk_gpl_sets_remap(1, spv, sizeof spv / 4, ents, 2, &out_w, &changed) == NVK_GPL_SETS_SKIP);
        assert(out_w == NULL && changed == 0 && ents[0].set == 0 && ents[1].set == 0);
    }

    // 5. gpl_close logs summary line and resets all counters to 0
    g_log_count = 0;
    gpl_close();
    assert(g_log_count == 1);
    assert(strstr(g_last_log, "nvk gpl stats (close): link=2(") != NULL);
    assert(strstr(g_last_log, "seen_full=0") != NULL);
    assert(strstr(g_last_log, "live_libs(VI/PRE/FS/OUT)=") != NULL);
    assert(strstr(g_last_log, "rss_mb=") != NULL && strstr(g_last_log, "budget_ev=0") != NULL);
    assert(strstr(g_last_log, "uniq=") != NULL && strstr(g_last_log, "rs=") != NULL);
    assert(strstr(g_last_log, "VI=") != NULL && strstr(g_last_log, "PRE=") != NULL &&
           strstr(g_last_log, "FS=") != NULL && strstr(g_last_log, "OUT=") != NULL);
    for (unsigned p = 0; p < GPL_PARTS; ++p) {
        assert(atomic_load(&gpl_stats[p].lookup) == 0);
        assert(atomic_load(&gpl_stats[p].hit) == 0);
        assert(atomic_load(&gpl_stats[p].miss) == 0);
        assert(atomic_load(&gpl_stats[p].reseen) == 0);
        assert(atomic_load(&gpl_stats[p].build_ns_sum) == 0);
        assert(atomic_load(&gpl_stats[p].build_ns_max) == 0);
        assert(atomic_load(&gpl_stats[p].evict) == 0);
        assert(atomic_load(&gpl_stats[p].temp_fallback) == 0);
    }
    assert(atomic_load(&gpl_link_calls) == 0);
    assert(gpl_seen_count == 0);
    assert(atomic_load(&gpl_seen_full) == 0);

    // 6. Calling gpl_close() when idle (0 lookups, e.g. Stock without GPL) emits 0 log lines
    g_log_count = 0;
    g_attr_log_count = 0;
    gpl_close();
    assert(g_log_count == 0);
    assert(g_attr_log_count == 0);

    // 7. attribution probe: 4-way shadow key attribution probe (active ONLY when nvk_diag >= 5)
    {
        // 7a. nvk_diag < 5 -> zero shadow attribution recorded, zero attr log emitted
        g_nvn_diag = 4;
        VkPipeline p0 = VK_NULL_HANDLE;
        assert(gpl_link(&d, &gp, &pli, NULL, VK_NULL_HANDLE, NULL, VK_NULL_HANDLE, NULL, 0, &p0, NULL) == VK_SUCCESS);
        vkDestroyPipeline(g.d, p0, NULL);
        for (unsigned i = 0; i < 2; ++i)
            for (unsigned f = 0; f < GPL_ATTR_FACTORS; ++f)
                assert(gpl_attr_uniq[i][f] == 0);
        g_log_count = 0; g_attr_log_count = 0;
        gpl_close();
        assert(g_log_count == 1 && g_attr_log_count == 0);

        // 7b. nvk_diag = 5 -> 5 distinct variants sharing the SAME VS+FS content:
        //   v0: baseline (cfmt=1, cull=NONE, depthTest=0, dsl=0x100, spec=[1], guard=0, pre_canon=1)
        //   v1: RP-only change (cfmt=2)                     -> collapses under noRP, noRPRS, shader, content
        //   v2: RS-only change (cull=BACK, depthTest=1)     -> collapses under noRS, noRPRS, shader, content
        //   v3: LAY-only change (dsl=0x200)                 -> collapses under noLAY, shader, content
        //   v4: spec-only change (spec=[2]) + pre_dyn0 + guard_slots=1 -> collapses ONLY under content!
        // Expected for BOTH PRE and FS: full=5, noRP=4, noRS=4, noLAY=4, shader=2, noRPRS=3, content=1
        // Expected ratios: pre_dyn0=1/5(20.0%), guard_nz=1/5(20.0%)
        g_nvn_diag = 5;
        nvn_gpu_pipe_desc dv = d;
        const uint32_t spec1[1] = { 1u }, spec2[1] = { 2u };
        dv.st[NVN_GPU_SH_VS].spec = spec1; dv.st[NVN_GPU_SH_VS].nspec = 1;
        dv.st[NVN_GPU_SH_FS].spec = spec1; dv.st[NVN_GPU_SH_FS].nspec = 1;
        VkPipelineRasterizationStateCreateInfo rs_v = rs;
        VkPipelineDepthStencilStateCreateInfo ds_v = ds;
        VkGraphicsPipelineCreateInfo gp_v = gp;
        gp_v.pRasterizationState = &rs_v;
        gp_v.pDepthStencilState = &ds_v;
        VkDescriptorSetLayout dsl1 = (VkDescriptorSetLayout)(uintptr_t)0x100;
        VkDescriptorSetLayout dsl2 = (VkDescriptorSetLayout)(uintptr_t)0x200;
        VkDescriptorSetLayout canon_pre_dsl = (VkDescriptorSetLayout)(uintptr_t)0xCA01;
        VkDescriptorSetLayout fs_canon_dsls[4] = { VK_NULL_HANDLE, canon_pre_dsl, dsl1, VK_NULL_HANDLE };
        VkDescriptorSetLayout fs_canon_dsls2[4] = { VK_NULL_HANDLE, canon_pre_dsl, dsl2, VK_NULL_HANDLE };
        VkDescriptorSetLayout fs_nocanon_dsls[4] = { VK_NULL_HANDLE, VK_NULL_HANDLE, dsl1, VK_NULL_HANDLE };
        VkPipelineLayoutCreateInfo pli_v = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1, .pSetLayouts = &dsl1,
        };
        VkPipelineLayoutCreateInfo fs_pli_v = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 4, .pSetLayouts = fs_canon_dsls,
        };
        VkPipelineLayout fake_lay = (VkPipelineLayout)(uintptr_t)0x1234;
        VkPipeline pv[6] = {0};

        dv.cfmt[0] = 1; rs_v.cullMode = VK_CULL_MODE_NONE; ds_v.depthTestEnable = VK_FALSE;
        pli_v.pSetLayouts = &dsl1; fs_pli_v.pSetLayouts = fs_canon_dsls;
        assert(gpl_link(&dv, &gp_v, &pli_v, &pli_v, fake_lay, &fs_pli_v, fake_lay, NULL, 0, &pv[0], NULL) == VK_SUCCESS);
        // Repeat v0 (cache hit) -> must not inflate uniq or pre_n/fs_n
        assert(gpl_link(&dv, &gp_v, &pli_v, &pli_v, fake_lay, &fs_pli_v, fake_lay, NULL, 0, &pv[4], NULL) == VK_SUCCESS);

        dv.cfmt[0] = 2; // v1: RP-only change
        assert(gpl_link(&dv, &gp_v, &pli_v, &pli_v, fake_lay, &fs_pli_v, fake_lay, NULL, 0, &pv[1], NULL) == VK_SUCCESS);

        dv.cfmt[0] = 1; rs_v.cullMode = VK_CULL_MODE_BACK_BIT; ds_v.depthTestEnable = VK_TRUE; // v2: RS-only change
        assert(gpl_link(&dv, &gp_v, &pli_v, &pli_v, fake_lay, &fs_pli_v, fake_lay, NULL, 0, &pv[2], NULL) == VK_SUCCESS);

        rs_v.cullMode = VK_CULL_MODE_NONE; ds_v.depthTestEnable = VK_FALSE;
        pli_v.pSetLayouts = &dsl2; fs_pli_v.pSetLayouts = fs_canon_dsls2; // v3: LAY-only change
        assert(gpl_link(&dv, &gp_v, &pli_v, &pli_v, fake_lay, &fs_pli_v, fake_lay, NULL, 0, &pv[3], NULL) == VK_SUCCESS);

        // v4: spec-only change + pre_dyn0 (fs_dsl[1]=NULL) + guard_slots=1
        pli_v.pSetLayouts = &dsl1; fs_pli_v.pSetLayouts = fs_nocanon_dsls;
        dv.st[NVN_GPU_SH_VS].spec = spec2;
        dv.st[NVN_GPU_SH_FS].spec = spec2;
        assert(gpl_link(&dv, &gp_v, &pli_v, &pli_v, fake_lay, &fs_pli_v, fake_lay, NULL, 1u, &pv[5], NULL) == VK_SUCCESS);

        for (int i = 0; i < 6; ++i) vkDestroyPipeline(g.d, pv[i], NULL);

        // Verify exact 6-way attribution counts + pre_dyn0 & guard_nz before gpl_close()
        assert(gpl_attr_uniq[0][0] == 4 && gpl_attr_uniq[0][1] == 4 && gpl_attr_uniq[0][2] == 4 &&
               gpl_attr_uniq[0][3] == 2 && gpl_attr_uniq[0][4] == 3 && gpl_attr_uniq[0][5] == 1);
        assert(gpl_attr_uniq[1][0] == 4 && gpl_attr_uniq[1][1] == 4 && gpl_attr_uniq[1][2] == 4 &&
               gpl_attr_uniq[1][3] == 2 && gpl_attr_uniq[1][4] == 3 && gpl_attr_uniq[1][5] == 1);
        assert(gpl_attr_pre_n == 5 && gpl_attr_pre_dyn0 == 1);
        assert(gpl_attr_fs_n == 5 && gpl_attr_fs_guard_nz == 1);

        g_log_count = 0; g_attr_log_count = 0;
        gpl_close();
        assert(g_log_count == 1 && g_attr_log_count == 1);
        assert(strstr(g_last_attr_log, "PRE_attr(full/noRP/noRS/noLAY/shader/noRPRS/content)=5/4/4/4/2/3/1") != NULL);
        assert(strstr(g_last_attr_log, "FS_attr(full/noRP/noRS/noLAY/shader/noRPRS/content)=5/4/4/4/2/3/1") != NULL);
        assert(strstr(g_last_attr_log, "pre_dyn0=1/5(20.0%)") != NULL);
        assert(strstr(g_last_attr_log, "guard_nz=1/5(20.0%)") != NULL);
        assert(strstr(g_last_attr_log, "ovf=0") != NULL);
        // Verify gpl_close() reset all attr tables & ratios to 0
        for (unsigned i = 0; i < 2; ++i)
            for (unsigned f = 0; f < GPL_ATTR_FACTORS; ++f) {
                assert(gpl_attr_uniq[i][f] == 0);
                assert(gpl_attr_full[i][f] == 0);
            }
        assert(gpl_attr_pre_n == 0 && gpl_attr_pre_dyn0 == 0 && gpl_attr_fs_n == 0 && gpl_attr_fs_guard_nz == 0);

        // 7c. !g.gpl_stage_sets -> pre_dyn0 must print "na" (avoid misleading 0% when stage-split manually disabled)
        g.gpl_stage_sets = 0;
        VkPipeline p_nost = VK_NULL_HANDLE;
        assert(gpl_link(&dv, &gp_v, &pli_v, NULL, VK_NULL_HANDLE, NULL, VK_NULL_HANDLE, NULL, 0, &p_nost, NULL) == VK_SUCCESS);
        vkDestroyPipeline(g.d, p_nost, NULL);
        g_log_count = 0; g_attr_log_count = 0;
        gpl_close();
        assert(g_log_count == 1 && g_attr_log_count == 1);
        assert(strstr(g_last_attr_log, "pre_dyn0=na ") != NULL);
        g.gpl_stage_sets = 1;
        g_nvn_diag = 0;
    }

    // 8. GPL 4-part: 4 independent per-part tables (VI=1024, PRE=4096, FS=4096, OUT=256) + default budget=0 telemetry + lazy RSS reads
    {
        g_flag_budget_mb = -1; // test production default (must be 0 -> no eviction even under huge RSS growth)
        atomic_store(&g_rss_reads, 0);
        atomic_store(&g_fake_rss_kb, 100u * 1024u);
        atomic_store(&g_rss_step_kb, 64u);
        // Insert 128 VI + 512 PRE + 512 FS + 64 OUT = 1216 distinct libs across high key[1] bucket bits:
        // Under old shared 256x4 table this would overflow & evict; under 4 independent tables -> 0 evict, 0 reseen!
        // Under default budget=0, RSS is read ONLY 3 times during 1216 inserts (base + d100 + d1000).
        const uint32_t counts[GPL_PARTS] = { 128, 512, 512, 64 };
        for (unsigned part = 0; part < GPL_PARTS; ++part) {
            for (uint32_t i = 0; i < counts[part]; ++i) {
                make_key16(k, (uint16_t)i, (uint8_t)(part + 1u));
                assert(gpl_get(part, k, &ci, &ref) == VK_SUCCESS && ref.entry != NULL);
                pthread_mutex_lock(&gpl_mu);
                --ref.entry->pins;
                pthread_mutex_unlock(&gpl_mu);
            }
        }
        atomic_store(&g_rss_step_kb, 0);
        assert(gpl_budget_mb() == 0);
        assert(atomic_load(&g_rss_reads) == 3); // ONLY base + d100 + d1000 (not 1216!)
        for (unsigned p = 0; p < GPL_PARTS; ++p) {
            assert(atomic_load(&gpl_stats[p].evict) == 0);
            assert(atomic_load(&gpl_stats[p].reseen) == 0);
            assert(gpl_live_libs[p] == counts[p]);
        }
        assert(gpl_rss_d100_set == 1 && gpl_rss_d100_kb == 100 * 64);
        assert(gpl_rss_d1000_set == 1 && gpl_rss_d1000_kb == 1000 * 64);
        assert(atomic_load(&gpl_budget_evict) == 0);

        g_log_count = 0;
        gpl_close();
        assert(atomic_load(&g_rss_reads) == 4); // +1 in gpl_log_stats("close")
        assert(g_log_count == 1);
        assert(strstr(g_last_log, "live_libs(VI/PRE/FS/OUT)=128/512/512/64") != NULL);
        assert(strstr(g_last_log, "rss_d100=6.2") != NULL || strstr(g_last_log, "rss_d100=6.3") != NULL);
        assert(strstr(g_last_log, "rss_d1000=62.5") != NULL);
        assert(strstr(g_last_log, "budget_ev=0") != NULL);
        for (unsigned p = 0; p < GPL_PARTS; ++p) assert(gpl_live_libs[p] == 0);
        assert(gpl_rss_base_set == 0 && gpl_rss_d100_set == 0 && gpl_rss_d1000_set == 0);

        // 8b. Budget cap LRU eviction: budget=4 MB; RSS delta +5 MB -> inserting 1 new lib evicts oldest unpinned lib!
        g_flag_budget_mb = 4;
        atomic_store(&g_fake_rss_kb, 50u * 1024u);
        for (uint16_t i = 0; i < 4; ++i) {
            make_key16(k, i, 1);
            assert(gpl_get(GPL_PRE, k, &ci, &ref) == VK_SUCCESS && ref.entry != NULL);
            pthread_mutex_lock(&gpl_mu);
            --ref.entry->pins;
            pthread_mutex_unlock(&gpl_mu);
        }
        assert(gpl_live_libs[GPL_PRE] == 4 && atomic_load(&gpl_budget_evict) == 0);
        // Cross budget (+5 MB > 4 MB): inserting 5th key must evict oldest unpinned (key 0), keeping live_libs==4
        atomic_store(&g_fake_rss_kb, 55u * 1024u);
        const uint64_t bd0 = atomic_load(&g_destroyed_pipes);
        make_key16(k, 100, 1);
        assert(gpl_get(GPL_PRE, k, &ci, &ref) == VK_SUCCESS && ref.entry != NULL);
        pthread_mutex_lock(&gpl_mu);
        --ref.entry->pins;
        pthread_mutex_unlock(&gpl_mu);
        assert(atomic_load(&gpl_budget_evict) == 1);
        assert(atomic_load(&gpl_stats[GPL_PRE].evict) == 1);
        assert(atomic_load(&g_destroyed_pipes) == bd0 + 1);
        assert(gpl_live_libs[GPL_PRE] == 4);
        gpl_close();
        assert(atomic_load(&gpl_budget_evict) == 0);

        // 8c. Default budget=0 with huge RSS +500 MB -> 0 budget eviction, only 2 RSS reads (1 base + 1 close)
        g_flag_budget_mb = -1;
        atomic_store(&g_rss_reads, 0);
        atomic_store(&g_fake_rss_kb, 50u * 1024u);
        make_key16(k, 1, 1);
        assert(gpl_get(GPL_FS, k, &ci, &ref) == VK_SUCCESS);
        pthread_mutex_lock(&gpl_mu); --ref.entry->pins; pthread_mutex_unlock(&gpl_mu);
        atomic_store(&g_fake_rss_kb, 600u * 1024u);
        make_key16(k, 2, 1);
        assert(gpl_get(GPL_FS, k, &ci, &ref) == VK_SUCCESS);
        pthread_mutex_lock(&gpl_mu); --ref.entry->pins; pthread_mutex_unlock(&gpl_mu);
        assert(atomic_load(&gpl_budget_evict) == 0 && gpl_live_libs[GPL_FS] == 2);
        assert(atomic_load(&g_rss_reads) == 1); // only base (neither 100 nor 1000 reached)
        gpl_close();
        assert(atomic_load(&g_rss_reads) == 2); // +1 on close
        g_flag_budget_mb = -1;
    }

    // 9. GPL dynamic rendering: PRE/FS keys omit cfmt/dfmt/sfmt, keep samples; OUT keeps all formats.
    {
        nvn_gpu_pipe_desc d0 = d, d1 = d, d2 = d;
        d0.cfmt[0] = 0x10; d0.dfmt = 0x20; d0.sfmt = 0x30; d0.samples = 1;
        d1.cfmt[0] = 0x99; d1.dfmt = 0x88; d1.sfmt = 0x77; d1.samples = 1;
        d2.cfmt[0] = 0x10; d2.dfmt = 0x20; d2.sfmt = 0x30; d2.samples = 4;
        uint8_t k0[32], k1[32], k2[32];

        g.dynrender = 0;
        gpl_key(GPL_PRE, &d0, &gp, &pli, 0, k0);
        gpl_key(GPL_PRE, &d1, &gp, &pli, 0, k1);
        assert(memcmp(k0, k1, 32) != 0); // RenderPass mode: PRE depends on cfmt/dfmt/sfmt

        g.dynrender = 1;
        gpl_key(GPL_PRE, &d0, &gp, &pli, 0, k0);
        gpl_key(GPL_PRE, &d1, &gp, &pli, 0, k1);
        gpl_key(GPL_PRE, &d2, &gp, &pli, 0, k2);
        assert(memcmp(k0, k1, 32) == 0); // dynrender: PRE invariant across cfmt/dfmt/sfmt
        assert(memcmp(k0, k2, 32) != 0); // dynrender: PRE still differentiates samples (until EDS)

        gpl_key(GPL_FS, &d0, &gp, &pli, 0, k0);
        gpl_key(GPL_FS, &d1, &gp, &pli, 0, k1);
        gpl_key(GPL_FS, &d2, &gp, &pli, 0, k2);
        assert(memcmp(k0, k1, 32) == 0); // dynrender: FS invariant across cfmt/dfmt/sfmt
        assert(memcmp(k0, k2, 32) != 0); // dynrender: FS still differentiates samples (until EDS)

        gpl_key(GPL_OUT, &d0, &gp, &pli, 0, k0);
        gpl_key(GPL_OUT, &d1, &gp, &pli, 0, k1);
        assert(memcmp(k0, k1, 32) != 0); // dynrender: OUT MUST still differentiate formats
        g.dynrender = 0;
    }

    // 10. GPL EDS (EDS1/2/3 + rasterizationSamples):
    //     - VI collapses to topology only (ignores vertex bindings/attrs/divisors/primitiveRestartEnable)
    //     - PRE collapses cull/frontFace/depthBiasEnable/polygonMode/depthClamp/patch_size (+ optional clip_neg1),
    //       while keeping static rasterizerDiscardEnable and has_tess
    //     - With dynrender=1 && gpl_eds=1, PRE & FS also omit samples (dynamic RASTERIZATION_SAMPLES_EXT)
    {
        VkVertexInputBindingDescription vb0 = { .binding = 0, .stride = 16, .inputRate = VK_VERTEX_INPUT_RATE_VERTEX };
        VkVertexInputBindingDescription vb1 = { .binding = 0, .stride = 32, .inputRate = VK_VERTEX_INPUT_RATE_INSTANCE };
        VkVertexInputAttributeDescription va0 = { .location = 0, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT, .offset = 0 };
        VkVertexInputAttributeDescription va1 = { .location = 1, .binding = 0, .format = VK_FORMAT_R8G8B8A8_UNORM, .offset = 8 };
        VkPipelineVertexInputStateCreateInfo vi0 = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vb0,
            .vertexAttributeDescriptionCount = 1, .pVertexAttributeDescriptions = &va0,
        };
        VkPipelineVertexInputStateCreateInfo vi1 = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vb1,
            .vertexAttributeDescriptionCount = 1, .pVertexAttributeDescriptions = &va1,
        };
        VkPipelineInputAssemblyStateCreateInfo ia0 = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, .primitiveRestartEnable = VK_FALSE,
        };
        VkPipelineInputAssemblyStateCreateInfo ia1 = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, .primitiveRestartEnable = VK_TRUE,
        };
        VkPipelineInputAssemblyStateCreateInfo ia_strip = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, .primitiveRestartEnable = VK_FALSE,
        };
        VkPipelineRasterizationStateCreateInfo rs0 = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
            .depthClampEnable = VK_FALSE, .depthBiasEnable = VK_FALSE, .rasterizerDiscardEnable = VK_FALSE, .lineWidth = 1.0f,
        };
        VkPipelineRasterizationStateCreateInfo rs1 = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .polygonMode = VK_POLYGON_MODE_LINE, .cullMode = VK_CULL_MODE_BACK_BIT, .frontFace = VK_FRONT_FACE_CLOCKWISE,
            .depthClampEnable = VK_TRUE, .depthBiasEnable = VK_TRUE, .rasterizerDiscardEnable = VK_FALSE, .lineWidth = 1.0f,
        };
        VkPipelineRasterizationStateCreateInfo rs_disc = rs0;
        rs_disc.rasterizerDiscardEnable = VK_TRUE;
        VkPipelineTessellationStateCreateInfo tess_ci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO, .patchControlPoints = 4,
        };
        VkPipelineMultisampleStateCreateInfo ms1 = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
        };
        VkPipelineMultisampleStateCreateInfo ms4 = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_4_BIT,
        };

        nvn_gpu_pipe_desc d0 = d, d1 = d, d_ms4 = d;
        d0.cfmt[0] = 0x10; d0.samples = 1; d0.clip_neg1 = 0; d0.patch_size = 0;
        d1.cfmt[0] = 0x20; d1.samples = 1; d1.clip_neg1 = 1; d1.patch_size = 4;
        d_ms4.cfmt[0] = 0x99; d_ms4.samples = 4; d_ms4.clip_neg1 = 1; d_ms4.patch_size = 3;

        VkGraphicsPipelineCreateInfo gp0 = gp, gp1 = gp, gp_strip = gp, gp_disc = gp, gp_tess = gp, gp_ms4 = gp;
        gp0.pVertexInputState = &vi0; gp0.pInputAssemblyState = &ia0; gp0.pRasterizationState = &rs0; gp0.pMultisampleState = &ms1;
        gp1.pVertexInputState = &vi1; gp1.pInputAssemblyState = &ia1; gp1.pRasterizationState = &rs1; gp1.pMultisampleState = &ms1;
        gp_strip.pVertexInputState = &vi0; gp_strip.pInputAssemblyState = &ia_strip;
        gp_disc.pRasterizationState = &rs_disc;
        gp_tess.pRasterizationState = &rs0; gp_tess.pTessellationState = &tess_ci;
        gp_ms4.pRasterizationState = &rs1; gp_ms4.pMultisampleState = &ms4;

        uint8_t k0[32], k1[32], k2[32];

        // Off baseline: VI differentiates vertex layout/restart; PRE differentiates RS/clip_neg1/patch_size
        g.gpl_eds = 0; g.gpl_eds_clip_neg1 = 0; g.dynrender = 0;
        gpl_key(GPL_VI, &d0, &gp0, &pli, 0, k0);
        gpl_key(GPL_VI, &d0, &gp1, &pli, 0, k1);
        assert(memcmp(k0, k1, 32) != 0);
        gpl_key(GPL_PRE, &d0, &gp0, &pli, 0, k0);
        gpl_key(GPL_PRE, &d0, &gp1, &pli, 0, k1);
        assert(memcmp(k0, k1, 32) != 0);

        // GPL EDS ON (gpl_eds=1, clip_neg1 EDS + dynrender):
        // VI keeps static vertex bindings/attrs (splits vi0 vs vi1) & topology, while collapsing primitiveRestartEnable (EDS2).
        g.gpl_eds = 1; g.gpl_eds_clip_neg1 = 1; g.dynrender = 1;
        {
            VkGraphicsPipelineCreateInfo gp_pr = gp0;
            gp_pr.pInputAssemblyState = &ia1; // same vi0, different primitiveRestartEnable
            gpl_key(GPL_VI, &d0, &gp0, &pli, 0, k0);
            gpl_key(GPL_VI, &d0, &gp_pr, &pli, 0, k1);
            gpl_key(GPL_VI, &d0, &gp1, &pli, 0, k2);
            assert(memcmp(k0, k1, 32) == 0); // primitiveRestartEnable collapsed under gpl_eds=1
            assert(memcmp(k0, k2, 32) != 0); // static vertex layout still differentiates vi0 vs vi1
            gpl_key(GPL_VI, &d0, &gp_strip, &pli, 0, k2);
            assert(memcmp(k0, k2, 32) != 0); // topology still differentiates
        }

        // PRE: collapses across cull/frontFace/polyMode/depthBias/depthClamp/clip_neg1/patch_size/formats/samples
        gpl_key(GPL_PRE, &d0, &gp0, &pli, 0, k0);
        gpl_key(GPL_PRE, &d1, &gp1, &pli, 0, k1);
        gpl_key(GPL_PRE, &d_ms4, &gp_ms4, &pli, 0, k2);
        assert(memcmp(k0, k1, 32) == 0);
        assert(memcmp(k0, k2, 32) == 0);
        // PRE: MUST still split on static rasterizerDiscardEnable and has_tess
        gpl_key(GPL_PRE, &d0, &gp_disc, &pli, 0, k1);
        gpl_key(GPL_PRE, &d0, &gp_tess, &pli, 0, k2);
        assert(memcmp(k0, k1, 32) != 0);
        assert(memcmp(k0, k2, 32) != 0);

        // PRE without clip_neg1 EDS: MUST still differentiate clip_neg1
        g.gpl_eds_clip_neg1 = 0;
        gpl_key(GPL_PRE, &d0, &gp0, &pli, 0, k0);
        gpl_key(GPL_PRE, &d1, &gp1, &pli, 0, k1);
        assert(memcmp(k0, k1, 32) != 0);
        g.gpl_eds_clip_neg1 = 1;

        // FS: with dynrender=1 && gpl_eds=1, collapses across samples=1 vs 4, formats, AND pDepthStencilState (GPL EDS EDS1 DS)
        VkPipelineDepthStencilStateCreateInfo ds0 = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = VK_FALSE, .depthWriteEnable = VK_FALSE, .depthCompareOp = VK_COMPARE_OP_ALWAYS,
        };
        VkPipelineDepthStencilStateCreateInfo ds1 = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS,
            .stencilTestEnable = VK_TRUE,
        };
        gp0.pDepthStencilState = &ds0;
        gp_ms4.pDepthStencilState = &ds1;
        gpl_key(GPL_FS, &d0, &gp0, &pli, 0, k0);
        gpl_key(GPL_FS, &d_ms4, &gp_ms4, &pli, 0, k1);
        assert(memcmp(k0, k1, 32) == 0);
        // GPL EDS DS OFF: FS MUST still differentiate pDepthStencilState
        g.gpl_eds = 0;
        d_ms4.samples = 1; d_ms4.cfmt[0] = d0.cfmt[0]; gp_ms4.pMultisampleState = &ms1;
        gpl_key(GPL_FS, &d0, &gp0, &pli, 0, k0);
        gpl_key(GPL_FS, &d_ms4, &gp_ms4, &pli, 0, k1);
        assert(memcmp(k0, k1, 32) != 0);
        g.gpl_eds = 1; d_ms4.samples = 4; gp_ms4.pMultisampleState = &ms4;

        // Legacy RenderPass (dynrender=0) + gpl_eds=1: PRE & FS MUST still differentiate samples
        g.dynrender = 0;
        d_ms4.cfmt[0] = d0.cfmt[0];
        gpl_key(GPL_PRE, &d0, &gp0, &pli, 0, k0);
        gpl_key(GPL_PRE, &d_ms4, &gp_ms4, &pli, 0, k1);
        assert(memcmp(k0, k1, 32) != 0);
        gpl_key(GPL_FS, &d0, &gp0, &pli, 0, k0);
        gpl_key(GPL_FS, &d_ms4, &gp_ms4, &pli, 0, k1);
        assert(memcmp(k0, k1, 32) != 0);

        g.gpl_eds = 0; g.gpl_eds_clip_neg1 = 0; g.dynrender = 0;
    }

    // 11. GPL warm entry lifecycle: warm_insert/warm_hit transition (no double count),
    //     unused warm entries (age=1) evicted before hot on-demand entries (age>=2),
    //     warm insert never evicts a bucket full of hot entries, and gpl_close resets warm counters & pre_seen.
    {
        gpl_close();
        atomic_store(&g_destroyed_pipes, 0);
        VkGraphicsPipelineCreateInfo dummy_ci = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        uint8_t kw[32], kh0[32], kh1[32], kh2[32], kh3[32], kw_extra[32];
        make_key(kw, 7, 1);
        make_key(kh0, 7, 2);
        make_key(kh1, 7, 3);
        make_key(kh2, 7, 4);
        make_key(kh3, 7, 5);
        make_key(kw_extra, 7, 6);

        // Warm insert kw into bucket 7 -> warm_insert=1, warm_hit=0, on-demand lookup/miss still 0
        int missed = 0;
        struct gpl_ref r = {0};
        assert(gpl_get_ex(GPL_PRE, kw, &dummy_ci, &r, &missed, /*is_warm=*/1, NULL) == VK_SUCCESS);
        assert(missed == 1);
        assert(atomic_load(&gpl_stats[GPL_PRE].warm_insert) == 1);
        assert(atomic_load(&gpl_stats[GPL_PRE].warm_hit) == 0);
        assert(atomic_load(&gpl_stats[GPL_PRE].lookup) == 0);
        assert(gpl_live_libs[GPL_PRE] == 1);

        // Second warm on same key -> fast hit (missed=0, warm_insert stays 1)
        assert(gpl_get_ex(GPL_PRE, kw, &dummy_ci, &r, &missed, /*is_warm=*/1, NULL) == VK_SUCCESS);
        assert(missed == 0);
        assert(atomic_load(&gpl_stats[GPL_PRE].warm_insert) == 1);

        // First on-demand hit promotes kw: warm_hit 0->1, e->warm cleared
        assert(gpl_get(GPL_PRE, kw, &dummy_ci, &r) == VK_SUCCESS);
        assert(r.entry != NULL && r.entry->warm == 0);
        unpin(&r);
        assert(atomic_load(&gpl_stats[GPL_PRE].warm_hit) == 1);
        assert(atomic_load(&gpl_stats[GPL_PRE].hit) == 1);

        // Second on-demand hit does NOT double-count warm_hit
        assert(gpl_get(GPL_PRE, kw, &dummy_ci, &r) == VK_SUCCESS);
        unpin(&r);
        assert(atomic_load(&gpl_stats[GPL_PRE].warm_hit) == 1);
        assert(atomic_load(&gpl_stats[GPL_PRE].hit) == 2);

        // Fill remaining 3 ways of bucket 7 with hot entries -> all 4 ways are hot (warm=0)
        assert(gpl_get(GPL_PRE, kh0, &dummy_ci, &r) == VK_SUCCESS); unpin(&r);
        assert(gpl_get(GPL_PRE, kh1, &dummy_ci, &r) == VK_SUCCESS); unpin(&r);
        assert(gpl_get(GPL_PRE, kh2, &dummy_ci, &r) == VK_SUCCESS); unpin(&r);
        uint64_t dest_before = atomic_load(&g_destroyed_pipes);
        // Warm insert into bucket full of hot entries MUST NOT evict any hot entry!
        assert(gpl_get_ex(GPL_PRE, kw_extra, &dummy_ci, &r, &missed, /*is_warm=*/1, NULL) == VK_SUCCESS);
        assert(missed == 0);
        assert(atomic_load(&g_destroyed_pipes) == dest_before);
        assert(atomic_load(&gpl_stats[GPL_PRE].warm_insert) == 1);

        // Now test eviction priority: new bucket 8 with 3 hot entries + 1 unused warm entry ->
        // 4th hot entry MUST evict the unused warm entry (age=1), NOT any hot entry (age>=2)!
        uint8_t b8_w[32], b8_h0[32], b8_h1[32], b8_h2[32], b8_h3[32];
        make_key(b8_w,  8, 1);
        make_key(b8_h0, 8, 2);
        make_key(b8_h1, 8, 3);
        make_key(b8_h2, 8, 4);
        make_key(b8_h3, 8, 5);
        assert(gpl_get(GPL_FS, b8_h0, &dummy_ci, &r) == VK_SUCCESS); unpin(&r);
        assert(gpl_get(GPL_FS, b8_h1, &dummy_ci, &r) == VK_SUCCESS); unpin(&r);
        assert(gpl_get(GPL_FS, b8_h2, &dummy_ci, &r) == VK_SUCCESS); unpin(&r);
        // Insert warm entry AFTER h0/h1/h2 — still gets age=1 (< h0's age>=2)
        assert(gpl_get_ex(GPL_FS, b8_w, &dummy_ci, &r, &missed, /*is_warm=*/1, NULL) == VK_SUCCESS);
        assert(missed == 1);
        // Now insert b8_h3 on-demand -> MUST evict b8_w, keeping b8_h0/h1/h2 in cache!
        assert(gpl_get(GPL_FS, b8_h3, &dummy_ci, &r) == VK_SUCCESS); unpin(&r);
        uint64_t fs_hits_before = atomic_load(&gpl_stats[GPL_FS].hit);
        assert(gpl_get(GPL_FS, b8_h0, &dummy_ci, &r) == VK_SUCCESS); unpin(&r);
        assert(gpl_get(GPL_FS, b8_h1, &dummy_ci, &r) == VK_SUCCESS); unpin(&r);
        assert(gpl_get(GPL_FS, b8_h2, &dummy_ci, &r) == VK_SUCCESS); unpin(&r);
        assert(atomic_load(&gpl_stats[GPL_FS].hit) == fs_hits_before + 3);

        gpl_close();
        assert(atomic_load(&gpl_stats[GPL_PRE].warm_insert) == 0);
        assert(atomic_load(&gpl_stats[GPL_PRE].warm_hit) == 0);
        assert(atomic_load(&gpl_stats[GPL_PRE].warm_self_evict) == 0);
        assert(atomic_load(&gpl_stats[GPL_FS].warm_insert) == 0);
        assert(atomic_load(&gpl_pre_seen) == 0);

        // 11b. warm_self_evict telemetry + warm-only close log:
        //      5 warm inserts into the same bucket (4 ways) -> 5th evicts oldest unused warm (warm_self_evict==1, evict==0)
        //      and gpl_close() still logs warm_pre=... warm_self_evict=1 even with 0 on-demand lookups!
        for (uint8_t t = 1; t <= GPL_WAYS + 1; ++t) {
            make_key(k, 15, t);
            assert(gpl_get_ex(GPL_PRE, k, &dummy_ci, &r, &missed, /*is_warm=*/1, NULL) == VK_SUCCESS);
            assert(missed == 1);
        }
        assert(atomic_load(&gpl_stats[GPL_PRE].warm_insert) == GPL_WAYS + 1);
        assert(atomic_load(&gpl_stats[GPL_PRE].warm_self_evict) == 1);
        assert(atomic_load(&gpl_stats[GPL_PRE].evict) == 0);
        g_log_count = 0;
        gpl_close();
        assert(g_log_count == 1);
        assert(strstr(g_last_log, "warm_pre=0/5 warm_fs=0/0 warm_self_evict=1") != NULL);
        assert(atomic_load(&gpl_stats[GPL_PRE].warm_self_evict) == 0);
    }

    // 11c. GPL warm cluster core cap (nvk_gpl_warm_cap_from_freqs_impl):
    //      Verify 3 synthetic frequency tables + typical 1+5+2 / edge cases:
    {
        const unsigned long f_8e[8]    = {4320000, 4320000, 3530000, 3530000, 3530000, 3530000, 3530000, 3530000};
        const unsigned long f_eq8[8]   = {3000000, 3000000, 3000000, 3000000, 3000000, 3000000, 3000000, 3000000};
        const unsigned long f_bl44[8]  = {2000000, 2000000, 2000000, 2000000, 1000000, 1000000, 1000000, 1000000};
        const unsigned long f_152[8]   = {3300000, 3000000, 3000000, 3000000, 3000000, 3000000, 2200000, 2200000};
        const unsigned long f_1core[1] = {2400000};
        assert(nvk_gpl_warm_cap_from_freqs_impl(f_8e, 8) == 4);
        assert(nvk_gpl_warm_cap_from_freqs_impl(f_eq8, 8) == 4);
        assert(nvk_gpl_warm_cap_from_freqs_impl(f_bl44, 8) == 3);
        assert(nvk_gpl_warm_cap_from_freqs_impl(f_152, 8) == 4);
        assert(nvk_gpl_warm_cap_from_freqs_impl(f_1core, 1) == 1);
        assert(nvk_gpl_warm_cap_from_freqs_impl(NULL, 0) == 1);
    }

    // 12. GPL warm 3-warm + 1-demand concurrent race stress (TSan clean, every key compiled exactly once!)
    {
        enum { NKEYS = 64 };
        gpl_close();
        pthread_t th[4];
        struct g5_race_arg args[4];
        for (int t = 0; t < 4; ++t) {
            args[t] = (struct g5_race_arg){.tid = t, .is_demand = (t == 3), .nkeys = NKEYS};
            assert(pthread_create(&th[t], NULL, g5_race_worker, &args[t]) == 0);
        }
        for (int t = 0; t < 4; ++t) pthread_join(th[t], NULL);
        const uint64_t pre_tot = atomic_load(&gpl_stats[GPL_PRE].warm_insert) + atomic_load(&gpl_stats[GPL_PRE].miss);
        const uint64_t fs_tot  = atomic_load(&gpl_stats[GPL_FS].warm_insert)  + atomic_load(&gpl_stats[GPL_FS].miss);
        assert(pre_tot == NKEYS);
        assert(fs_tot  == NKEYS);
        gpl_close();
    }

    // 停局时 PRE / FS 背景未准入必须撤销占位；VI、OUT 和只探缓存不取名额。
    pipe_compile_gate_close();
    t_demand_worker = 1;
    for (unsigned part = 0; part < GPL_PARTS; part++) {
        make_key(k, 5, (uint8_t)part);
        const int gated = part == GPL_PRE || part == GPL_FS;
        assert(gpl_get(part, k, &ci, &ref) == (gated ? VK_NOT_READY : VK_SUCCESS));
        if (gated) {
            assert(!ref.handle && !ref.entry);
            ci.flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_EXT;
            assert(gpl_get(part, k, &ci, &ref) == VK_SUCCESS);
            ci.flags = 0;
        }
        assert(ref.entry && ref.handle);
        ref.entry->pins--;
    }
    t_demand_worker = 0;
    gpl_close();
    make_key(k, 9, 1);
    assert(gpl_get_ex(GPL_PRE, k, &ci, &ref, NULL, 1, NULL) == VK_NOT_READY);
    pipe_compile_gate_open(3);
    assert(gpl_get_ex(GPL_PRE, k, &ci, &ref, NULL, 1, NULL) == VK_SUCCESS);
    gpl_close();

    test_shared_part();
    printf("✓ vk_gpl_stats_test: PASS (VI/PRE/FS/OUT 4-part split/RSS-budget/lookup/hit/miss/reseen/uniq/evict/temp_fallback/stage-split-key/remap/attr/dynrender/eds/warm+race/close-reset verified)\n");
    return 0;
}
