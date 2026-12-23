// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// python3 android/tests/spirv_mesh_stage_test.py --backend
// Exercise the production loader with synthetic device properties. Intercept
// vkCreateShaderModule so a refusal must prevent submission, even on a host
// whose real Vulkan driver would accept the original module.
#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
// Declarations for unused Linux worker paths, as in pipe_rp_cache_test.c.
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

int nvn_plat_flag(const char *name, int dflt) { return dflt; }
void nvn_plat_log(int level, const char *tag, const char *line) {}
void nvn_be_tex_counters(uint64_t *init, uint64_t *rel) { abort(); }
void s2a_vk_format_properties(VkPhysicalDevice physical, VkFormat format, VkFormatProperties *out) { abort(); }
uint32_t s2a_vk_memory_type(const struct s2a_vk_device *dev, uint32_t bits, VkMemoryPropertyFlags required,
                            VkMemoryPropertyFlags *actual) { abort(); }

static unsigned created, destroyed, cases, failed;
static const char *capture;
VKAPI_ATTR VkResult VKAPI_CALL vkCreateShaderModule(VkDevice d, const VkShaderModuleCreateInfo *ci,
                                                   const VkAllocationCallbacks *alloc, VkShaderModule *out) {
    if (capture) {
        FILE *f = fopen(capture, "wb");
        assert(f && fwrite(ci->pCode, 1, ci->codeSize, f) == ci->codeSize && !fclose(f));
    }
    *out = (VkShaderModule)(uintptr_t)++created;
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyShaderModule(VkDevice d, VkShaderModule mod, const VkAllocationCallbacks *alloc) {
    ++destroyed;
}

static void check(const nvn_gpu_shader_src *s, unsigned width, int enabled, unsigned stages, unsigned ops,
                  int accept, const char *path) {
    g.subgroup_size = width;
    g.subgroup64 = enabled && width == 64;
    g.subgroup_stages = stages;
    g.subgroup_ops = ops;
    capture = path;
    unsigned prev = created;
    nvn_gpu_shader sh = NULL;
    nvn_gpu_err err = {0};
    nvn_gpu_rc r = nvn_gpu_shader_load(s, &sh, &err);
    ++cases;
    if (r.code != (accept ? NVN_GPU_OK : NVN_GPU_E_UNSUPPORTED) || !!sh != accept ||
        created != prev + accept || (!accept && !strstr(err.why, "subgroup"))) {
        fprintf(stderr, "FAIL width=%u enabled=%d stages=%#x ops=%#x accept=%d rc=%d driver calls=%u %s\n",
                width, enabled, stages, ops, accept, r.code, created - prev, err.why);
        ++failed;
    }
    if (sh) nvn_gpu_shader_release(sh);
    assert(created == destroyed && !g.shaders);
}

int main(int argc, char **argv) {
    assert(argc == 3);
    uint32_t blob[65536];
    FILE *f = fopen(argv[1], "rb");
    assert(f);
    size_t bytes = fread(blob, 1, sizeof blob, f);
    assert(bytes && feof(f) && !fclose(f));
    struct s2a_vk_device dev = {0};
    dev.properties.apiVersion = VK_API_VERSION_1_1;
    dev.properties.limits = (VkPhysicalDeviceLimits){.maxComputeWorkGroupSize = {1024, 1024, 64},
        .maxComputeWorkGroupInvocations = 1024, .maxComputeSharedMemorySize = 32768};
    g.dev = &dev;
    g_open = 1;
    nvn_gpu_shader_src s = {.kind = NVN_GPU_BLOB_SPIRV, .stage = NVN_GPU_SH_CS, .blob = blob,
                            .bytes = bytes, .mesh_wrapped = 1, .precompiled = 1};
    const unsigned widths[] = {0, 4, 16, 32, 64, 128};
    const unsigned cs = VK_SHADER_STAGE_COMPUTE_BIT;
    const unsigned ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
                         VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    int native = strcmp(argv[2], "plain") != 0;
    for (unsigned i = 0; i < sizeof widths / sizeof *widths; ++i) {
        unsigned w = widths[i];
        check(&s, w, 1, cs, ops, !native || w == 32 || w == 64,
              w == 32 ? "driver-32.spv" : w == 64 ? "driver-64.spv" : NULL);
    }
    check(&s, 64, 0, cs, ops, !native, NULL);
    check(&s, 64, 1, 0, ops, !native, NULL);
    if (!strcmp(argv[2], "native")) {
        // Missing Shuffle forces nvn_vk_subgroup64 to decline after the guard pass.
        check(&s, 64, 1, cs, ops & ~VK_SUBGROUP_FEATURE_SHUFFLE_BIT, 0, NULL);
        s.precompiled = 0;
        check(&s, 64, 1, cs, ops, 0, NULL);
    }
    printf("mesh backend %s: %u cases, %u failures, %u driver calls\n", argv[2], cases, failed, created);
    return !!failed;
}
