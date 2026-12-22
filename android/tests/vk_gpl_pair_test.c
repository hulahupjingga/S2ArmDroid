// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// 真后端装载、组管线、描述符布局；驱动桩只记录提交的模块，不执行 SPIR-V。
#ifdef __APPLE__
#include <pthread.h>
#include <time.h>
typedef pthread_mutex_t pthread_spinlock_t;
extern int pthread_spin_init(pthread_spinlock_t *, int);
extern int pthread_spin_lock(pthread_spinlock_t *);
extern int pthread_spin_unlock(pthread_spinlock_t *);
extern int pthread_condattr_setclock(pthread_condattr_t *, clockid_t);
extern int pthread_getcpuclockid(pthread_t, clockid_t *);
#endif
#include "backend_vulkan.c"
#undef vkCreateShaderModule
#undef vkDestroyShaderModule
#undef vkCreateDescriptorSetLayout
#undef vkDestroyDescriptorSetLayout
#undef vkCreateGraphicsPipelines
#undef vkDestroyPipeline
#undef vkDestroyPipelineLayout

static struct { unsigned set, binding, live; } modules[64];
static unsigned created, destroyed;
// 桩记录每个子库里的实际模块；命中旧库时，从最终链接的库句柄反查。
static VkShaderModule stages[256][5];
static int fail_module, fail_link;
static uintptr_t next_handle;

VkResult vkCreateShaderModule(VkDevice d, const VkShaderModuleCreateInfo *ci, const VkAllocationCallbacks *a, VkShaderModule *out) {
    if (fail_module) {
        fail_module = 0;
        *out = (VkShaderModule)(uintptr_t)99;   // 失败的输出不可使用或销毁
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    unsigned i = ++created;
    assert(i < 64 && ci->codeSize >= 16 * 4);
    modules[i].set = ci->pCode[11];
    modules[i].binding = ci->pCode[15];
    modules[i].live = 1;
    *out = (VkShaderModule)(uintptr_t)i;
    return VK_SUCCESS;
}
void vkDestroyShaderModule(VkDevice d, VkShaderModule mod, const VkAllocationCallbacks *a) {
    assert(mod && (uintptr_t)mod <= created && modules[(uintptr_t)mod].live);
    modules[(uintptr_t)mod].live = 0;
    destroyed++;
}
VkResult vkCreateGraphicsPipelines(VkDevice d, VkPipelineCache cache, uint32_t count,
                                  const VkGraphicsPipelineCreateInfo *ci, const VkAllocationCallbacks *a, VkPipeline *out) {
    assert(count == 1);
    const VkPipelineLibraryCreateInfoKHR *link = ci->pNext;
    uintptr_t id = ++next_handle;
    assert(id < 256);
    if (link && link->sType == VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR) {
        if (fail_link) { fail_link = 0; return VK_ERROR_FEATURE_NOT_PRESENT; }
        for (unsigned i = 0; i < link->libraryCount; i++) {
            uintptr_t lib = (uintptr_t)link->pLibraries[i];
            for (int st = 0; st < 5; st++)
                if (stages[lib][st]) stages[id][st] = stages[lib][st];
        }
    }
    for (unsigned i = 0; i < ci->stageCount; i++)
        for (int st = 0; st < 5; st++)
            if (ci->pStages[i].stage == vk_shader_stage(st)) stages[id][st] = ci->pStages[i].module;
    *out = (VkPipeline)id;
    return VK_SUCCESS;
}
void vkDestroyPipeline(VkDevice d, VkPipeline p, const VkAllocationCallbacks *a) {}
#define STUB_LAYOUT(type) \
VkResult vkCreate##type(VkDevice d, const Vk##type##CreateInfo *ci, const VkAllocationCallbacks *a, Vk##type *out) { \
    *out = (Vk##type)++next_handle; return VK_SUCCESS; \
} \
void vkDestroy##type(VkDevice d, Vk##type h, const VkAllocationCallbacks *a) {}
STUB_LAYOUT(DescriptorSetLayout)
STUB_LAYOUT(PipelineLayout)
int nvn_plat_flag(const char *name, int dflt) { return dflt; }
void nvn_plat_log(int level, const char *cls, const char *line) {}
uint64_t nvn_unimpl(const char *cls, const char *name, const void *site) { abort(); }

static nvn_gpu_shader load(nvn_gpu_stage st, unsigned cls, unsigned set, unsigned binding, int grouped) {
    // %1 Block/BufferBlock, %2 Uniform pointer, %3 variable. set/binding 分别在字 11/15。
    const uint32_t spv[] = {
        0x07230203, 0x10000, 0, 5, 0,
        (3u << 16) | 71, 1, cls == NVN_GPU_RES_UBO ? 2u : 3u,
        (4u << 16) | 71, 3, 34, set, (4u << 16) | 71, 3, 33, binding,
        (2u << 16) | 30, 1, (4u << 16) | 32, 2, 2, 1, (4u << 16) | 59, 2, 3, 2,
        (2u << 16) | 73, 4,   // 可选 OpDecorationGroup：即使 set=0 也须跳过改号
    };
    // 设备编译的片元布局还包含按程序共享的 support UBO。
    const int shared = st == NVN_GPU_SH_FS && set == 1;
    nvn_gpu_layout_ent ent[] = {
        {.set = set, .binding = binding, .cls = cls, .count = 1, .stages = 1u << st},
        {.cls = NVN_GPU_RES_UBO, .count = 1, .stages = 3, .src_kind = NVN_RB_SUPPORT},
    };
    nvn_gpu_layout layout = {.ent = ent, .nent = shared ? 2 : 1};
    nvn_gpu_shader_src src = {.stage = st, .kind = NVN_GPU_BLOB_SPIRV, .blob = spv,
        .bytes = sizeof spv - (grouped ? 0 : 8), .layout = &layout, .precompiled = !shared};
    nvn_gpu_shader sh = NULL;
    nvn_gpu_err err = {0};
    if (!nvn_gpu_ok(nvn_gpu_shader_load(&src, &sh, &err))) { fprintf(stderr, "load: %s\n", err.why); exit(1); }
    return sh;
}

static nvn_gpu_pipe build(nvn_gpu_pipe_desc *d, int split) {
    nvn_gpu_pipe p = NULL;
    nvn_gpu_err err = {0};
    if (!nvn_gpu_ok(pipe_build(d, &p, &err))) { fprintf(stderr, "build: %s\n", err.why); exit(1); }
    assert(p && p->gpl_stage_sets == split);
    return p;
}
static void check(nvn_gpu_pipe p, int st, unsigned set, unsigned binding) {
    uintptr_t m = (uintptr_t)stages[(uintptr_t)p->pipe][st];
    assert(m && m <= created && modules[m].live && modules[m].set == set && modules[m].binding == binding);
    assert(p->stage_nent[st] >= 1 && p->stage_ents[st][0].set == set && p->stage_ents[st][0].binding == binding);
    const struct dset_lay *layout = p->dlay[set];
    unsigned i = 0;
    while (i < layout->nb && layout->b[i].binding != binding) i++;
    assert(i < layout->nb && (layout->b[i].stages & vk_shader_stage(st)));
    const int ubo = p->stage_ents[st][0].cls == NVN_GPU_RES_UBO;
    assert(layout->b[i].type == (ubo ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER));
    assert(p->stage_dyn[st] && p->stage_dyn[st][0] == (ubo ? 0 : -1));
}

static void *prepare(void *arg) {
    struct pipe_gpl_lay_ctx lay;
    nvn_gpu_err err = {0};
    assert(nvn_gpu_ok(pipe_gpl_prepare_layouts(arg, 0, &lay, &err)) && !lay.use_gpl_sets);
    return NULL;
}

int main(void) {
    struct s2a_vk_device dev = {0};
    dev.core_features.vertexPipelineStoresAndAtomics = VK_TRUE;
    g.dev = &dev; g.d = (VkDevice)(uintptr_t)1;
    dev.graphics_pipeline_library_enabled = 1;
    g_open = g.gpl_stage_sets = g.dynrender = g.gpl_eds = 1;
    g.float_blend_nan_guard = 1;
    g.caps.max_sets = 4; g_max_dyn_ubo = 16; g.caps.max_patch_size = 32;
    g.caps.caps = NVN_GPU_CAP_GEOMETRY | NVN_GPU_CAP_TESSELLATION;
    g.canon_dummy_buf = (VkBuffer)(uintptr_t)1;
    gpl_canon_open(g_max_dyn_ubo);
    nvn_gpu_shader vs = load(NVN_GPU_SH_VS, NVN_GPU_RES_UBO, 0, 0, 0);
    nvn_gpu_shader fs = load(NVN_GPU_SH_FS, NVN_GPU_RES_SSBO, 1, 0, 0);
    nvn_gpu_shader split_fs = load(NVN_GPU_SH_FS, NVN_GPU_RES_SSBO, 0, 6, 0);
    assert(vs->gpl_sets_ok && !fs->gpl_sets_ok && split_fs->gpl_sets_ok);
    nvn_gpu_pipe_desc d = {.prim = 4};
    d.poly.mode = 2;
    d.color.logic_op = NVN_LOGIC_OP_COPY;
    d.st[0].sh = vs; d.st[1].sh = fs;
    nvn_gpu_pipe mixed = build(&d, 0);
    assert(mixed->nset == 2 && !mixed->gpl_canon_mask);
    assert(mixed->stage_nent[1] == 2 && mixed->stage_dyn[1][1] == 0 && mixed->ndyn[0] == 1);
    assert(mixed->dlay[0]->b[0].stages == (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT));
    check(mixed, 0, 0, 0); check(mixed, 1, 1, 0);

    const unsigned both = NVN_GPU_GPL_WARM_PRE | NVN_GPU_GPL_WARM_FS;
    nvn_gpu_err err = {0};
    assert(rc_is(nvn_gpu_vk_gpl_warm_parts(&d, both, NULL, &err), NVN_GPU_E_UNSUPPORTED));
    d.st[1].sh = split_fs;
    assert(nvn_gpu_ok(nvn_gpu_vk_gpl_warm_parts(&d, both, NULL, &err)));
    nvn_gpu_pipe split = build(&d, 1);
    assert(split->nset == 4 && split->ndyn[1] == 8 && split->gpl_canon_mask == 2);
    assert(gpl_stats[GPL_PRE].warm_hit == 1 && gpl_stats[GPL_FS].warm_hit == 1);
    check(split, 0, 1, 0); check(split, 1, 2, 6);
    assert((pipe_sets_diff_mask(mixed, split, 0) & 7u) == 7u);
    destroy_pipe_objects(mixed);
    destroy_pipe_objects(split);

    // GS、TCS/TES：VS 和 FS 都已改号，仍须双双退回。第一次补建 FS 失败不得污染重试。
    nvn_gpu_shader gs = load(NVN_GPU_SH_GS, NVN_GPU_RES_SSBO, 1, 0, 0);
    d.st[2].sh = gs;
    fail_module = 1;
    nvn_gpu_pipe p = NULL;
    assert(rc_is(pipe_build(&d, &p, &err), NVN_GPU_E_OOM) && !p && !fail_module);
    unsigned before = created;
    pthread_t threads[8];
    for (unsigned i = 0; i < 8; i++) assert(!pthread_create(&threads[i], NULL, prepare, &d));
    for (unsigned i = 0; i < 8; i++) assert(!pthread_join(threads[i], NULL));
    assert(created == before + 1);
    p = build(&d, 0);
    check(p, 0, 0, 0); check(p, 1, 0, 6); check(p, 2, 1, 0);
    destroy_pipe_objects(p);
    d.st[2].sh = NULL;
    d.prim = NVN_DRAW_PRIMITIVE_PATCHES; d.patch_size = 3;
    d.st[3].sh = load(NVN_GPU_SH_TCS, NVN_GPU_RES_SSBO, 1, 0, 0);
    d.st[4].sh = load(NVN_GPU_SH_TES, NVN_GPU_RES_SSBO, 1, 1, 0);
    before = created;
    p = build(&d, 0);
    check(p, 0, 0, 0); check(p, 1, 0, 6); check(p, 3, 1, 0); check(p, 4, 1, 1);
    assert(created == before);
    destroy_pipe_objects(p);
    nvn_gpu_shader_release(d.st[3].sh); nvn_gpu_shader_release(d.st[4].sh);
    d.st[3].sh = d.st[4].sh = NULL;
    d.prim = 4; d.patch_size = 0;

    // GPL 链接改走完整管线，仍保留已选的阶段编号。
    fail_link = 1;
    p = build(&d, 1);
    assert(!fail_link && created == before);
    check(p, 0, 1, 0); check(p, 1, 2, 6);
    destroy_pipe_objects(p);

    // 反向混合、无碰撞但可能绑错的 set 0，以及原本就不兼容的布局。
    nvn_gpu_shader plain_vs = load(NVN_GPU_SH_VS, NVN_GPU_RES_UBO, 2, 6, 0);
    d.st[0].sh = plain_vs;
    p = build(&d, 0);
    check(p, 0, 2, 6); check(p, 1, 0, 6);
    destroy_pipe_objects(p);
    nvn_gpu_shader sparse = load(NVN_GPU_SH_VS, NVN_GPU_RES_UBO, 0, 9, 0);
    nvn_gpu_shader grouped = load(NVN_GPU_SH_FS, NVN_GPU_RES_SSBO, 0, 0, 1);
    d.st[0].sh = sparse; d.st[1].sh = grouped;
    p = build(&d, 0);
    assert(p->nset == 1);
    check(p, 0, 0, 9); check(p, 1, 0, 0);
    destroy_pipe_objects(p);
    d.st[0].sh = vs;
    assert(rc_is(pipe_build(&d, &p, &err), NVN_GPU_E_LAYOUT) && !p);
    assert(strstr(err.why, "set 0 binding 0"));
    gpl_close();
    nvn_gpu_shader_release(vs); nvn_gpu_shader_release(fs);
    nvn_gpu_shader_release(split_fs); nvn_gpu_shader_release(gs);
    nvn_gpu_shader_release(plain_vs); nvn_gpu_shader_release(sparse); nvn_gpu_shader_release(grouped);
    dlay_close();
    assert(created == destroyed && !g_float_nan_src_live && !g_float_nan_src_bytes);
    printf("vk_gpl_pair_test PASS (%u modules released)\n", destroyed);
}

// 未经过的探针、回写和可选宿主钩子。
void s2a_fatal_note(const char *text) {}
void s2a_vk_format_properties(VkPhysicalDevice physical, VkFormat format, VkFormatProperties *out) { abort(); }
uint32_t s2a_vk_memory_type(const struct s2a_vk_device *dev, uint32_t bits, VkMemoryPropertyFlags req,
                            VkMemoryPropertyFlags *actual) { abort(); }
void nvn_be_tex_counters(uint64_t *init, uint64_t *rel) { abort(); }
int nvk_gfx_canon_pair_where(const uint8_t vs[8], const uint8_t fs[8], size_t *index, size_t *built, int *state,
                             int64_t *hint_age_ms) { return -1; }
void nvk_shader_driver_cache_saved(uint64_t epoch, uint64_t generation, const uint8_t a[32], const uint8_t b[32], int c) { abort(); }
void vkGetPhysicalDeviceProperties(VkPhysicalDevice device, VkPhysicalDeviceProperties *props) {
    *props = g.dev->properties;
}
