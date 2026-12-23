// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// 真着色器装载、建管线、GPL 子库缓存和绑定表。驱动桩记录每个模块的实际装饰，脚本逐份过 spirv-val。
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
#include <stdlib.h>
#include <stdint.h>
#include <assert.h>

// 只在第二遍对点大小策略开启鸿蒙分支，实际装载与管线选择照走生产代码。
#ifdef TEST_NO_PS
#define __OHOS__ 1
#include "nvn_vk_point_size.h"
#undef __OHOS__
#endif

// 记录普通 VS/FS 装载期间的模块大小分配，排除已有的片元变体源。返回调用方前必须已释放重映射副本。
static size_t min_bytes;
static void *copies[16];
static unsigned ncopies, allocations;
static void *track_alloc(size_t bytes) {
    void *p = malloc(bytes);
    if (min_bytes && bytes >= min_bytes) {
        allocations++;
        assert(ncopies < sizeof copies / sizeof *copies);
        copies[ncopies++] = p;
    }
    return p;
}
static void track_free(void *p) {
    if (min_bytes) for (unsigned i = 0; i < ncopies; i++) {
        if (copies[i] == p) { copies[i] = copies[--ncopies]; break; }
    }
    free(p);
}
#define malloc track_alloc
#define free track_free
#undef _POSIX_C_SOURCE
#include "backend_vulkan.c"
#undef malloc
#undef free
#undef vkCreateShaderModule
#undef vkCreateGraphicsPipelines
#undef vkCreateComputePipelines
#undef vkDestroyShaderModule
#undef vkDestroyDescriptorSetLayout
#undef vkCreateDescriptorSetLayout
#undef vkDestroyPipelineLayout
#undef vkDestroyPipeline

static _Atomic uintptr_t serial;
static _Atomic unsigned created, destroyed;
static struct module { unsigned set[3], binding[3], n; uint8_t digest[32]; } mods[96];
unsigned calls[5][2];
int program_load(nvn_gpu_shader_src src[5], uint32_t stages, nvn_gpu_shader sh[5]);
static _Thread_local VkShaderModule used[5];
static _Thread_local VkPipelineLayout part_layout[2], link_layout;
int fail_reload;
static int load_errors;

#define OBJECT(type) \
VkResult vkCreate##type(VkDevice d, const Vk##type##CreateInfo *ci, const VkAllocationCallbacks *a, Vk##type *out) { \
    *out = (Vk##type)++serial; return VK_SUCCESS; \
} \
void vkDestroy##type(VkDevice d, Vk##type o, const VkAllocationCallbacks *a) {}
OBJECT(DescriptorSetLayout)
OBJECT(PipelineLayout)
void vkDestroyPipeline(VkDevice d, VkPipeline o, const VkAllocationCallbacks *a) {}
void vkGetPhysicalDeviceProperties(VkPhysicalDevice d, VkPhysicalDeviceProperties *p) { *p = g.dev->properties; }
void nvn_plat_log(int l, const char *c, const char *s) {}
int nvn_plat_flag(const char *name, int dflt) { return dflt; }
void s2a_fatal_note(const char *s) {}
void s2a_fatal_note_blob(const void *p, size_t n) {}
void nvn_be_tex_counters(uint64_t *x, uint64_t *y) { abort(); }
void s2a_vk_format_properties(VkPhysicalDevice p, VkFormat f, VkFormatProperties *out) { abort(); }
uint32_t s2a_vk_memory_type(const struct s2a_vk_device *d, uint32_t t, VkMemoryPropertyFlags f, VkMemoryPropertyFlags *a) { abort(); }
uint64_t nvn_unimpl(const char *cls, const char *name, const void *site) {
    assert(!strcmp(cls, "shader") && !strcmp(name, "shader_load_failed"));
    return ++load_errors;
}

VkResult vkCreateShaderModule(VkDevice d, const VkShaderModuleCreateInfo *ci, const VkAllocationCallbacks *a, VkShaderModule *out) {
    const unsigned id = ++created;
    assert(id < sizeof mods / sizeof *mods);
    const uint32_t *w = ci->pCode;
    struct module *m = &mods[id];
    s2a_sha256 hash;
    s2a_sha256_init(&hash);
    s2a_sha256_update(&hash, w, ci->codeSize);
    s2a_sha256_final(&hash, m->digest);
    unsigned sets[512], binds[512];
    assert(w[3] <= 512);
    memset(sets, 0xff, sizeof sets);
    memset(binds, 0xff, sizeof binds);
    for (size_t i = 5; i < ci->codeSize / 4; i += w[i] >> 16) {
        assert((w[i] >> 16) && (w[i] >> 16) <= ci->codeSize / 4 - i);
        if (w[i] == ((3u << 16) | SpvOpGroupDecorate)) sets[w[i+2]] = sets[w[i+1]];
        if (w[i] != ((4u << 16) | SpvOpDecorate)) continue;
        if (w[i + 2] == SpvDecorationDescriptorSet) sets[w[i+1]] = w[i+3];
        if (w[i + 2] == SpvDecorationBinding) binds[w[i+1]] = w[i+3];
    }
    for (unsigned i = 0; i < w[3]; i++) if (binds[i] != UINT32_MAX) {
        assert(m->n < 3 && sets[i] != UINT32_MAX);
        m->set[m->n] = sets[i];
        m->binding[m->n++] = binds[i];
    }
    char path[64];
    snprintf(path, sizeof path, "module-%u.spv", id);
    FILE *fp = fopen(path, "wb");
    assert(fp && fwrite(w, 1, ci->codeSize, fp) == ci->codeSize && !fclose(fp));
    *out = (VkShaderModule)(uintptr_t)id;
    return VK_SUCCESS;
}
void vkDestroyShaderModule(VkDevice d, VkShaderModule m, const VkAllocationCallbacks *a) { destroyed++; }

VkResult vkCreateGraphicsPipelines(VkDevice d, VkPipelineCache c, uint32_t n, const VkGraphicsPipelineCreateInfo *ci,
                                    const VkAllocationCallbacks *a, VkPipeline *out) {
    assert(n == 1);
    for (unsigned i = 0; i < ci->stageCount; i++)
        for (int st = 0; st < 5; st++)
            if (ci->pStages[i].stage == vk_shader_stage(st)) {
                used[st] = ci->pStages[i].module;
                if (st < 2 && (ci->flags & VK_PIPELINE_CREATE_LIBRARY_BIT_KHR)) part_layout[st] = ci->layout;
            }
    if (!ci->stageCount && ci->layout) link_layout = ci->layout;
    *out = (VkPipeline)++serial;
    return VK_SUCCESS;
}

VkResult vkCreateComputePipelines(VkDevice d, VkPipelineCache c, uint32_t n, const VkComputePipelineCreateInfo *ci,
                                 const VkAllocationCallbacks *a, VkPipeline *out) {
    assert(n == 1 && ci->stage.stage == VK_SHADER_STAGE_COMPUTE_BIT && ci->layout && ci->stage.module);
    *out = (VkPipeline)++serial;
    return VK_SUCCESS;
}

struct program {
    uint32_t code[6][4096], stages;
    nvn_gpu_layout_ent ent[6][2];
    nvn_gpu_layout layout[6];
    nvn_gpu_shader_src src[6];
    nvn_gpu_shader sh[6];
};

static void add(struct program *a, int st, const char *path, int set, int b, int cls, int kind) {
    FILE *file = fopen(path, "rb");
    assert(file);
    size_t bytes = fread(a->code[st], 1, sizeof a->code[st], file);
    assert(feof(file) && bytes && !fclose(file));
    a->stages |= 1u << st;
    a->ent[st][0] = (nvn_gpu_layout_ent){.set=set, .binding=b, .cls=cls, .src_kind=kind, .count=kind ? 4 : 1,
                                         .access=NVN_GPU_ACC_R, .stages=1u<<st};
    a->layout[st] = (nvn_gpu_layout){.ent=a->ent[st], .nent=1};
    a->src[st] = (nvn_gpu_shader_src){.stage=st, .kind=NVN_GPU_BLOB_SPIRV, .blob=a->code[st], .bytes=bytes,
                                      .entry="main", .layout=&a->layout[st], .precompiled=!strstr(path, "group")};
}

static void release(struct program *a) {
    for (int st = 0; st <= NVN_GPU_SH_CS; st++) if (a->sh[st]) {
        nvn_gpu_shader_release(a->sh[st]);
        a->sh[st] = NULL;
    }
}

static nvn_gpu_pipe_desc load(struct program *a, unsigned keep_mask, unsigned retry_mask) {
    memset(calls, 0, sizeof calls);
    assert(program_load(a->src, a->stages, a->sh));
    nvn_gpu_pipe_desc d = {.prim=NVN_DRAW_PRIMITIVE_TRIANGLES, .poly.mode=2, .color.logic_op=NVN_LOGIC_OP_COPY};
    for (int st = 0; st < 5; st++) {
        assert(calls[st][0] == ((a->stages & ~keep_mask) >> st & 1u));
        assert(calls[st][1] == ((keep_mask | retry_mask) >> st & 1u));
        d.st[st].sh = a->sh[st];
    }
    return d;
}

static void check_module(VkShaderModule mod, const nvn_gpu_layout_ent *ent, unsigned n) {
    assert(mod && (uintptr_t)mod <= created);
    const struct module *m = &mods[(uintptr_t)mod];
    assert(m->n == n);
    for (unsigned i = 0; i < n; i++) {
        unsigned j = 0;
        while (j < n && (m->set[j] != ent[i].set || m->binding[j] != ent[i].binding)) j++;
        assert(j < n);
    }
}

static void check_stage(nvn_gpu_pipe p, int st, unsigned set, unsigned binding) {
    const nvn_gpu_layout_ent *e = p->stage_ents[st];
    assert(e && e->set == set && e->binding == binding);
    assert(set < p->nset && p->dlay[set]);
    if (e->cls == NVN_GPU_RES_UBO) assert(p->stage_dyn[st] && p->stage_dyn[st][0] >= 0);
    for (unsigned j = 0; j < p->dlay[set]->nb; j++) {
        const struct dset_lb *b = &p->dlay[set]->b[j];
        if (b->binding != binding) continue;
        assert(b->count == e->count && (b->stages & vk_shader_stage(st)));
        assert(b->type == (e->cls == NVN_GPU_RES_UBO ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC : vk_desc_type(e->cls)));
        return;
    }
    abort();
}

static nvn_gpu_pipe build(const char *label, const nvn_gpu_pipe_desc *d) {
    memset(used, 0, sizeof used);
    part_layout[0] = part_layout[1] = link_layout = VK_NULL_HANDLE;
    nvn_gpu_pipe p = NULL;
    nvn_gpu_err err = {0};
    nvn_gpu_rc r = pipe_build(d, &p, &err);
    printf("%s: rc %d %s\n", label, r.code, err.why);
    assert(nvn_gpu_ok(r) && p);
    for (int st = 0; st < 5; st++) {
        nvn_gpu_shader sh = d->st[st].sh;
        assert(sh == p->key.st[st].sh);
        if (!sh) continue;
        // GPL 命中子库时驱动不再收到这一阶段。基础模块和本次实际交给驱动的变体都要对上管线。
        check_module(sh->mod, p->stage_ents[st], p->stage_nent[st]);
        if (used[st]) check_module(used[st], p->stage_ents[st], p->stage_nent[st]);
    }
    return p;
}

static void check_compute_pool(void) {
    struct program a = {0};
    const int st = NVN_GPU_SH_CS;
    add(&a, st, "pool.comp.spv", 2, 0, NVN_GPU_RES_TEX, NVN_RB_TEXP);
    a.ent[st][1] = (nvn_gpu_layout_ent){.set=0, .binding=1, .cls=NVN_GPU_RES_SSBO, .access=NVN_GPU_ACC_W,
                                        .count=1, .stages=1u<<st};
    a.layout[st].nent = 2;
    nvn_gpu_err err = {0};
    assert(nvn_gpu_ok(nvn_gpu_shader_load(&a.src[st], &a.sh[st], &err)));
    nvn_gpu_shader sh = a.sh[st];
    const nvn_gpu_stage_desc cs = {.sh=sh};
    nvn_gpu_pipe p = NULL;
    assert(nvn_gpu_ok(cpipe_build(&cs, NVN_GPU_PIPE_SYNC, &p, &err)));
    assert(!p->gpl_stage_sets && p->nset == 5 && p->stage_nent[st] == 2);
    check_stage(p, st, 4, 1512);
    check_module(sh->mod, p->stage_ents[st], 2);
    // 验证真正改写后的模块及其附加布局，基础计算管线仍只占五组。
    assert(sh->dirty_module && sh->dirty_set_index == 5 && sh->dirty_covered && sh->dirty_covered[1]);
    const nvn_gpu_layout_ent dirty[] = {{.set=4, .binding=1512}, {.set=0, .binding=1}, {.set=5, .binding=0}};
    check_module(sh->dirty_module, dirty, 3);
    assert(dirty_claim_build(p) && p->dirty_pipeline && p->dirty_layout && nvn_vk_dbg_pset(2) == 6);
    puts("compute pool: set 4 + dirty set 5");
    destroy_pipe_objects(p);
    release(&a);
}

static void variants(nvn_gpu_pipe_desc d) {
    nvn_gpu_shader vs = d.st[0].sh, fs = d.st[1].sh;
    d.cfmt[0] = NVN_FORMAT_RGBA16F;
    d.chmask.mask = 15;
    d.blend[0].eq_rgb = d.blend[0].eq_a = NVN_BLEND_EQUATION_ADD;
    d.blend[0].src_a = NVN_BLEND_FUNC_ONE;
    d.blend[0].dst_a = NVN_BLEND_FUNC_ZERO;
    d.blend[0].src_rgb = NVN_BLEND_FUNC_SRC_ALPHA;
    d.blend[0].dst_rgb = NVN_BLEND_FUNC_ONE_MINUS_SRC_ALPHA;
    d.dfmt = NVN_FORMAT_DEPTH32F;
    d.ds.dt = 1;
    assert(fs->late_depth_safe && fs->blend_guard);
    const char *names[] = {"base", "nanblend", "late_depth", "nanblend + late_depth"};
    for (int k = 0; k < 4; k++) {
        d.color.blend_en = k & 1;
        d.late_depth = k >> 1;
        nvn_gpu_pipe p = build(names[k], &d);
        check_stage(p, 0, 0, 5);
        check_stage(p, 1, 1, 0);
        if (!k) {
#ifdef TEST_NO_PS
            assert(vs->mod_no_ps && used[0] == vs->mod_no_ps);
#else
            assert(!vs->mod_no_ps && used[0] == vs->mod);
#endif
        }
        VkShaderModule want = k >= 2 ? fs->blend_guard->late_module[k & 1] :
                              k ? fs->blend_guard->module : fs->mod;
        assert(want && used[1] == want && (!k || want != fs->mod));
        destroy_pipe_objects(p);
    }
    assert(!fs->blend_guard->source);
}

static void check_loss(nvn_gpu_pipe p) {
    struct nvn_gpu_cmd_s *cmd = calloc(1, sizeof *cmd);
    assert(cmd);
    loss_note_program(cmd, p);
    struct loss_row rows[2];
    int full = 0;
    assert(loss_rows(cmd, 42, rows, 2, &full) == 2 && !full);
    for (unsigned st = 0; st < 2; st++) {
        assert(rows[st].lib && rows[st].stage == st);
        assert(!memcmp(rows[st].digest, mods[(uintptr_t)p->key.st[st].sh->mod].digest, 32));
    }
    free(cmd);
}

static void *tess_worker(void *arg) {
    nvn_gpu_pipe p = build("VS+TCS+TES+FS", arg);
    assert(!p->gpl_stage_sets);
    check_stage(p, 0, 0, 5);
    check_stage(p, 1, 0, 2);
    check_stage(p, 3, 1, 0);
    check_stage(p, 4, 1, 1);
    assert(p->stage_dyn[0][0] == 1 && p->stage_dyn[1][0] == 0);
    destroy_pipe_objects(p);
    return NULL;
}

int main(void) {
    setbuf(stdout, NULL);
    struct s2a_vk_device dev = {0};
    g.dev = &dev;
    g.d = (VkDevice)(uintptr_t)1;
    g_open = g.gpl_stage_sets = g.dynrender = g.gpl_eds = 1;
    g.caps.max_sets = dev.properties.limits.maxBoundDescriptorSets = 7;
    g.dirty_on = 1;
    g.pool_set = nvk_pool_set_fits(g.caps.max_sets, NVK_PSET, g.dirty_on);
    g.caps.max_push_bytes = 128;
    g.caps.caps = NVN_GPU_CAP_GEOMETRY | NVN_GPU_CAP_TESSELLATION;
    dev.properties.apiVersion = VK_API_VERSION_1_1;
    dev.core_features.geometryShader = dev.core_features.tessellationShader = 1;
    dev.graphics_pipeline_library_enabled = 1;
    VkPhysicalDeviceLimits *lim = &dev.properties.limits;
    lim->maxComputeWorkGroupInvocations = 1;
    for (int i = 0; i < 3; i++) lim->maxComputeWorkGroupSize[i] = 1;
    lim->maxDescriptorSetStorageBuffers = lim->maxPerStageDescriptorStorageBuffers = 8;
    lim->maxDescriptorSetSampledImages = lim->maxPerStageDescriptorSampledImages = 64;
    lim->maxDescriptorSetSamplers = lim->maxPerStageDescriptorSamplers = lim->maxPerStageResources = 64;
    g_max_dyn_ubo = 16;
    g.canon_dummy_buf = (VkBuffer)(uintptr_t)1;
    gpl_canon_open(g_max_dyn_ubo);
    assert(g.gpl_canon_n == 8 && g.gpl_stage_sets && g.pool_set);

    g.float_blend_nan_guard = 1;
    nvn_gpu_layout_ent limit[65] = {0};
    for (int i = 0; i < 65; i++) limit[i].binding = i;
    assert(nvn_vk_gpl_sets_layout_ok(limit, 64) && !nvn_vk_gpl_sets_layout_ok(limit, 65));
    assert(!nvn_vk_gpl_sets_layout_ok(NULL, 1));
    limit[1].binding = 0;
    assert(!nvn_vk_gpl_sets_layout_ok(limit, 2));
    limit[0].cls = NVN_GPU_RES_UBO;
    limit[1].cls = NVN_GPU_RES_SSBO;
    assert(nvn_vk_gpl_sets_layout_ok(limit, 2));
    limit[0].count = 2;
    assert(!nvn_vk_gpl_sets_layout_ok(limit, 2));

    struct program split = {0};
    add(&split, 0, "v.vert.spv", 0, 5, NVN_GPU_RES_UBO, 0);
    add(&split, 1, "f.frag.spv", 0, 2, NVN_GPU_RES_UBO, 0);
    // 带或不带动态渲染 / EDS 时，相同输入的两种编号都不得共用键。
    for (int i = 0; i < 4; i++) {
        g.dynrender = i & 1;
        g.gpl_eds = i >> 1;
        nvn_gpu_shader_src original = split.src[0];
        original.no_gpl_stage_sets = 1;
        uint8_t akey[32], bkey[32];
        nvn_vk_dbg_shader_content_key(&split.src[0], akey);
        nvn_vk_dbg_shader_content_key(&original, bkey);
        assert(memcmp(akey, bkey, 32));
    }
    min_bytes = split.src[0].bytes < split.src[1].bytes ? split.src[0].bytes : split.src[1].bytes;
    nvn_gpu_pipe_desc sd = load(&split, 0, 0);
    assert(split.ent[0][0].set == 0 && split.ent[0][0].binding == 5);
    assert(split.ent[1][0].set == 0 && split.ent[1][0].binding == 2);
    nvn_gpu_shader vs = split.sh[0], fs = split.sh[1];
    assert(vs->gpl_sets_ok && fs->gpl_sets_ok);
    assert(allocations >= 3 && ncopies == 1 && copies[0] == fs->blend_guard->source);
    assert(!vs->fatal_spv && !fs->fatal_spv && !vs->half_store && !fs->half_store);
    printf("shader size=%zu, extra retained GPL SPIR-V=0 bytes\n", sizeof *vs);
    min_bytes = 0;
    nvn_gpu_err err = {0};
    uint8_t hits[2];
    const unsigned both = NVN_GPU_GPL_WARM_PRE | NVN_GPU_GPL_WARM_FS;
    assert(nvn_gpu_ok(nvn_gpu_vk_gpl_warm_parts(&sd, both, hits, &err)) && !hits[0] && !hits[1]);
    assert(used[0] == (vs->mod_no_ps ? vs->mod_no_ps : vs->mod) && used[1] == fs->mod);
    check_module(used[0], vs->ents, vs->nent);
    check_module(used[1], fs->ents, fs->nent);
    nvn_gpu_pipe p = build("split", &sd);
    assert(p->gpl_stage_sets && p->nset == 4 && p->ndyn[1] == 8 && p->ndyn[3] == 8);
    check_stage(p, 0, 1, 0);
    check_stage(p, 1, 3, 0);
    destroy_pipe_objects(p);

    const struct { const char *path; int stage, set, cls, kind; } cases[] = {
        {"storage.frag.spv", NVN_GPU_SH_FS, 1, NVN_GPU_RES_SSBO, 0},
        {"pool.frag.spv", NVN_GPU_SH_FS, 1, NVN_GPU_RES_TEX, NVN_RB_TEXP},
        {"g.geom.spv", NVN_GPU_SH_GS, 1, NVN_GPU_RES_SSBO, 0},
        {"samp.frag.spv", NVN_GPU_SH_FS, 1, NVN_GPU_RES_SAMP, NVN_RB_SAMPP},
        {"tex.frag.spv", NVN_GPU_SH_FS, 2, NVN_GPU_RES_TEX, NVN_RB_TEXP},
        {"alias.frag.spv", NVN_GPU_SH_FS, 1, NVN_GPU_RES_UBO, 0},
        {"zero.frag.spv", NVN_GPU_SH_FS, 0, NVN_GPU_RES_TEX, NVN_RB_TEXP},
        {"zero-samp.frag.spv", NVN_GPU_SH_FS, 0, NVN_GPU_RES_SAMP, NVN_RB_SAMPP},
    };
    struct program a = {0};
    add(&a, 0, "v.vert.spv", 0, 5, NVN_GPU_RES_UBO, 0);
    for (unsigned i = 0; i < sizeof cases / sizeof *cases; i++) {
        const int st = cases[i].stage;
        a.stages = 1;
        add(&a, st, cases[i].path, cases[i].set, 0, cases[i].cls, cases[i].kind);
        nvn_gpu_pipe_desc d = load(&a, a.stages, 0);
        assert(a.sh[0] != vs && memcmp(vs->content, a.sh[0]->content, 32));
        assert(!a.sh[0]->gpl_sets_ok && !a.sh[st]->gpl_sets_ok);
        if (!i) {
            assert(nvn_gpu_vk_gpl_warm_parts(&d, both, hits, &err).code == NVN_GPU_E_UNSUPPORTED);
            variants(d);
        }
        p = build(cases[i].path, &d);
        const unsigned set = cases[i].kind ? 4 : cases[i].set;
        const unsigned binding = cases[i].kind == NVN_RB_TEXP ? 360 : cases[i].kind == NVN_RB_SAMPP ? 289 : 0;
        assert(!p->gpl_stage_sets && p->nset == set + 1);
        check_stage(p, 0, 0, 5);
        check_stage(p, st, set, binding);
        if (cases[i].kind) {
            assert(a.src[0].no_gpl_stage_sets && a.src[st].no_gpl_stage_sets && p->dlay[4]->nb == 1);
            assert(link_layout == p->layout);
            // 命中缓存的子库不会再交给驱动。新建子库与链接管线共用合并布局。
            for (int j = 0; j < 2; j++) if (used[j]) assert(part_layout[j] == p->layout);
        }
        if (!i) check_loss(p);
        destroy_pipe_objects(p);
        // 直接绕过程序装载，混用分组 VS 和未分组阶段（包括同类型 UBO）也必须明确拒绝。
        d.st[0].sh = vs;
        assert(nvn_gpu_pipe_get(&d, NVN_GPU_PIPE_SYNC, &p, &err).code == NVN_GPU_E_LAYOUT && !p);
        assert(strstr(err.why, "GPL"));
        if (st == 1) assert(nvn_gpu_vk_gpl_warm_parts(&d, both, hits, &err).code == NVN_GPU_E_LAYOUT);
        release(&a);
    }

    // 两段源里都是 (0,0) 的 2D 浮点贴图池，拆到同一组里不同的阶段绑定。
    add(&a, 0, "pool.vert.spv", 0, 0, NVN_GPU_RES_TEX, NVN_RB_TEXP);
    add(&a, 1, "zero.frag.spv", 0, 0, NVN_GPU_RES_TEX, NVN_RB_TEXP);
    nvn_gpu_pipe_desc pools = load(&a, 3, 0);
    assert(a.src[0].no_gpl_stage_sets && a.src[1].no_gpl_stage_sets);
    p = build("VS+FS pool", &pools);
    assert(!p->gpl_stage_sets && p->nset == 5 && p->dlay[4]->nb == 2);
    assert(part_layout[0] == p->layout && part_layout[1] == p->layout && link_layout == p->layout);
    check_stage(p, 0, 4, 72);
    check_stage(p, 1, 4, 360);
    destroy_pipe_objects(p);
    release(&a);
    check_compute_pool();

    // 组装饰：只允许改过号的一段再装一次。失败时不留下已经 release 的句柄。
    add(&a, 0, "v.vert.spv", 0, 5, NVN_GPU_RES_UBO, 0);
    add(&a, 1, "group.frag.spv", 0, 0, NVN_GPU_RES_UBO, 0);
    fail_reload = 1;
    assert(!program_load(a.src, 3, a.sh) && load_errors == 1 && !a.sh[0] && a.sh[1]);
    assert(vs->holds == 1 && !fail_reload);
    release(&a);
    nvn_gpu_pipe_desc d = load(&a, 0, 1);
    p = build("OpDecorationGroup FS: reload VS", &d);
    check_stage(p, 0, 0, 5);
    check_stage(p, 1, 0, 0);
    assert(vs->holds == 1 && a.sh[0] != vs);
    destroy_pipe_objects(p);
    release(&a);
    add(&a, 0, "group.vert.spv", 0, 5, NVN_GPU_RES_UBO, 0);
    add(&a, 1, "f.frag.spv", 0, 2, NVN_GPU_RES_UBO, 0);
    d = load(&a, 0, 2);
    p = build("OpDecorationGroup VS: reload FS", &d);
    check_stage(p, 0, 0, 5);
    check_stage(p, 1, 0, 2);
    assert(fs->holds == 1 && a.sh[1] != fs);
    destroy_pipe_objects(p);
    release(&a);

    add(&a, 1, "group.frag.spv", 0, 0, NVN_GPU_RES_UBO, 0);
    d = load(&a, 0, 0);
    p = build("OpDecorationGroup VS + FS: no reload", &d);
    check_stage(p, 0, 0, 5);
    check_stage(p, 1, 0, 0);
    destroy_pipe_objects(p);
    release(&a);

    add(&a, 0, "v.vert.spv", 0, 5, NVN_GPU_RES_UBO, 0);
    add(&a, 1, "f.frag.spv", 0, 2, NVN_GPU_RES_UBO, 0);
    add(&a, 3, "t.tesc.spv", 1, 0, NVN_GPU_RES_SSBO, 0);
    add(&a, 4, "t.tese.spv", 1, 1, NVN_GPU_RES_SSBO, 0);
    d = load(&a, 0x1b, 0);
    d.prim = NVN_DRAW_PRIMITIVE_PATCHES;
    d.patch_size = g.caps.max_patch_size = 1;
    const unsigned before = created;
    pthread_t threads[8];
    for (int i = 0; i < 8; i++) assert(!pthread_create(&threads[i], NULL, tess_worker, &d));
    for (int i = 0; i < 8; i++) assert(!pthread_join(threads[i], NULL));
    assert(created == before);
    release(&a);

    a.stages = 1;
    add(&a, 1, "multi.frag.spv", 0, 0, NVN_GPU_RES_UBO, 0);
    a.ent[1][1] = (nvn_gpu_layout_ent){.set=1, .binding=0, .cls=NVN_GPU_RES_SSBO, .access=NVN_GPU_ACC_R, .count=1, .stages=2};
    a.layout[1].nent = 2;
    a.src[0].precompiled = a.src[1].precompiled = 0;
    d = load(&a, 3, 0);
    p = build("live VS + multi-set FS", &d);
    assert(!p->gpl_stage_sets && p->nset == 2 && p->ndyn[0] == 2);
    check_stage(p, 0, 0, 5);
    assert(p->stage_nent[1] == 2);
    for (int i = 0; i < 2; i++) {
        const nvn_gpu_layout_ent *e = &p->stage_ents[1][i];
        assert(e->set == i && e->binding == 0 && e->cls == a.ent[1][i].cls);
    }
    assert(p->stage_dyn[0][0] == 1 && p->stage_dyn[1][0] == 0 && p->stage_dyn[1][1] == -1);
    destroy_pipe_objects(p);
    release(&a);
    // 负对照必须保留 (0,5) 的真实冲突。挪到整池组后两阶段已不冲突。
    g.pool_set = 0;
    add(&a, 1, "bad.frag.spv", 0, 5, NVN_GPU_RES_TEX, NVN_RB_TEXP);
    d = load(&a, 3, 0);
    assert(pipe_build(&d, &p, &err).code == NVN_GPU_E_LAYOUT && !p && strstr(err.why, "set 0 binding 5"));
    release(&a);
    g.pool_set = 1;

    assert(nvn_gpu_ok(nvn_gpu_vk_gpl_warm_parts(&sd, both, hits, &err)) && hits[0] && hits[1]);
    p = build("split again", &sd);
    assert(p->gpl_stage_sets && !used[0] && !used[1]);
    destroy_pipe_objects(p);
    release(&split);
    gpl_close();
    dlay_close();
    assert(created == destroyed && !g.shaders);
    printf("GPL mixed sets: %u modules, %u destroyed, 0 failures\n", created, destroyed);
    return 0;
}
