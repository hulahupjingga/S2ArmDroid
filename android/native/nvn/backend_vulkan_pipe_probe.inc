// SPDX-License-Identifier: Apache-2.0
// 会话只测一次。协调线程连同子线程共持一个 pipe_call，最后一个 Vulkan 对象销毁后才归还。
// 时限只约束新调用，驱动中已开始的编译不能取消。探针不进游戏管线表，也不读写持久缓存。
#include "backend_vulkan_pipe_probe_spv.h"
#include "nvn_vk_thread.h"
#include <sched.h>

struct pipe_probe {
    VkDevice device;
    VkRenderPass pass;
    VkPipelineLayout layout;
    VkShaderModule vs, fs;
    uint64_t deadline;
    uint32_t salt;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int ready, start;
};
struct pipe_sample {
    struct pipe_probe *p;
    int first, count, done;
    uint64_t cpu, end;
};
static uint64_t pipe_probe_ns(clockid_t clock) {
    struct timespec t;
    return clock_gettime(clock, &t) ? 0 : (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}
static int pipe_probe_live(struct pipe_probe *p) {
    pthread_mutex_lock(&g_gate_mu);
    int ok = g_gate_sampling;
    pthread_mutex_unlock(&g_gate_mu);
    return ok && pipe_probe_ns(CLOCK_MONOTONIC) < p->deadline;
}
static int pipe_probe_init(struct pipe_probe *p) {
    VkShaderModuleCreateInfo sm = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof pipe_probe_vert, .pCode = pipe_probe_vert};
    if (vkCreateShaderModule(p->device, &sm, NULL, &p->vs) != VK_SUCCESS) { p->vs = VK_NULL_HANDLE; return 0; }
    sm.codeSize = sizeof pipe_probe_frag; sm.pCode = pipe_probe_frag;
    if (vkCreateShaderModule(p->device, &sm, NULL, &p->fs) != VK_SUCCESS) { p->fs = VK_NULL_HANDLE; return 0; }
    const VkPipelineLayoutCreateInfo layout = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    if (vkCreatePipelineLayout(p->device, &layout, NULL, &p->layout) != VK_SUCCESS) { p->layout = VK_NULL_HANDLE; return 0; }
    const VkAttachmentDescription color = {.format = VK_FORMAT_R8G8B8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkAttachmentReference ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkSubpassDescription sub = {.colorAttachmentCount = 1, .pColorAttachments = &ref};
    const VkRenderPassCreateInfo rp = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 1, .pAttachments = &color, .subpassCount = 1, .pSubpasses = &sub};
    if (vkCreateRenderPass(p->device, &rp, NULL, &p->pass) != VK_SUCCESS) { p->pass = VK_NULL_HANDLE; return 0; }
    return 1;
}
static int pipe_probe_compile(struct pipe_probe *p, int index, uint64_t *cpu) {
    const float k = (float)(p->salt + index + 1) / 1048576.0f;
    const VkSpecializationMapEntry map = {0, 0, sizeof k};
    const VkSpecializationInfo spec = {1, &map, sizeof k, &k};
    const VkPipelineShaderStageCreateInfo stages[] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = p->vs, .pName = "main", .pSpecializationInfo = &spec},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = p->fs, .pName = "main", .pSpecializationInfo = &spec}};
    const VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    const VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    const VkViewport viewport = {0, 0, 16, 16, 0, 1};
    const VkRect2D scissor = {{0, 0}, {16, 16}};
    const VkPipelineViewportStateCreateInfo vp = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .pViewports = &viewport, .scissorCount = 1, .pScissors = &scissor};
    const VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .lineWidth = 1};
    const VkPipelineMultisampleStateCreateInfo ms = {.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
    const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 15};
    const VkPipelineColorBlendStateCreateInfo cb = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1, .pAttachments = &blend};
    const VkGraphicsPipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2, .pStages = stages, .pVertexInputState = &vi, .pInputAssemblyState = &ia,
        .pViewportState = &vp, .pRasterizationState = &rs, .pMultisampleState = &ms, .pColorBlendState = &cb,
        .layout = p->layout, .renderPass = p->pass};
    VkPipeline pipe = VK_NULL_HANDLE;
    const uint64_t begin = pipe_probe_ns(CLOCK_THREAD_CPUTIME_ID);
    const VkResult vr = vkCreateGraphicsPipelines(p->device, VK_NULL_HANDLE, 1, &ci, NULL, &pipe);
    const uint64_t end = pipe_probe_ns(CLOCK_THREAD_CPUTIME_ID);
    if (pipe) vkDestroyPipeline(p->device, pipe, NULL);
    if (vr != VK_SUCCESS || !pipe || !begin || end <= begin) return 0;
    *cpu += end - begin;
    return 1;
}
static void *pipe_probe_worker(void *arg) {
    struct pipe_sample *s = arg;
    struct pipe_probe *p = s->p;
    pthread_mutex_lock(&p->mu);
    p->ready++;
    pthread_cond_broadcast(&p->cv);
    while (!p->start) pthread_cond_wait(&p->cv, &p->mu);
    const int run = p->start > 0;
    pthread_mutex_unlock(&p->mu);
    if (run) for (; s->done < s->count && pipe_probe_live(p); s->done++)
        if (!pipe_probe_compile(p, s->first + s->done, &s->cpu)) break;
    s->end = pipe_probe_ns(CLOCK_MONOTONIC);
    return NULL;
}
static int pipe_probe_round(struct pipe_probe *p, int threads, int first, int per, double *tp, double *cpu) {
    struct pipe_sample s[5];
    pthread_t tid[5];
    int n = 0;
    p->start = p->ready = 0;
    for (; n < threads && pipe_probe_live(p); n++) {
        s[n] = (struct pipe_sample){.p = p, .first = first + n * per, .count = per};
        if (nvk_driver_thread_create(&tid[n], pipe_probe_worker, s + n, 0)) break;
    }
    pthread_mutex_lock(&p->mu);
    while (p->ready < n) pthread_cond_wait(&p->cv, &p->mu);
    p->start = n == threads ? 1 : -1;
    const uint64_t start = pipe_probe_ns(CLOCK_MONOTONIC);
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
    uint64_t sum = 0, end = start;
    int done = 0;
    for (int i = 0; i < n; i++) {
        pthread_join(tid[i], NULL);
        if (s[i].end > end) end = s[i].end;
        sum += s[i].cpu;
        done += s[i].done;
    }
    if (done != threads * per || end <= start || !sum || end > p->deadline) return 0;
    *tp = done * 1e9 / (double)(end - start);
    *cpu = (double)sum / done;
    return 1;
}
// capacity_affinity.cpp；独立 Vulkan 夹具允许不链接平台调度器。
void s2a_capacity_child(void) __attribute__((weak));
void s2a_capacity_restore_worker(void) __attribute__((weak));
static int pipe_probe_bc_ready(uint64_t deadline);
static void *pipe_probe_main(void *arg) {
    // 创建者可能已被收窄。先恢复，再数核，两个测量档都继承同一允许集。
    if (s2a_capacity_child) s2a_capacity_child();
    if (s2a_capacity_restore_worker) s2a_capacity_restore_worker();
    const uint64_t start = pipe_probe_ns(CLOCK_MONOTONIC);
    struct pipe_probe p = {.device = (VkDevice)arg, .deadline = start + 250000000,
        .salt = (uint32_t)start & 0xfffff, .mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER};
    int cores = (int)sysconf(_SC_NPROCESSORS_ONLN);
#if defined(__ANDROID__) || (defined(S2A_PIPE_GATE_TEST) && defined(__linux__))
    cpu_set_t allowed;
    if (!sched_getaffinity(0, sizeof allowed, &allowed)) cores = CPU_COUNT(&allowed);
#endif
    double t2 = 0, t5 = 0, c2 = 0, c5 = 0;
    uint64_t warm = 0;
    // 只让探针等，消耗原来的 250 ms 预算。BC 预热完成前不采样，超时或有实际编译就丢弃。
    int valid = cores >= 4 && pipe_probe_live(&p) && pipe_probe_bc_ready(p.deadline) &&
                pipe_probe_live(&p) && pipe_probe_init(&p) && pipe_probe_live(&p) &&
                pipe_probe_compile(&p, 0, &warm) && pipe_probe_round(&p, 2, 1, 4, &t2, &c2) &&
                pipe_probe_round(&p, 5, 9, 3, &t5, &c5);
    if (p.pass) vkDestroyRenderPass(p.device, p.pass, NULL);
    if (p.layout) vkDestroyPipelineLayout(p.device, p.layout, NULL);
    if (p.fs) vkDestroyShaderModule(p.device, p.fs, NULL);
    if (p.vs) vkDestroyShaderModule(p.device, p.vs, NULL);
    pthread_cond_destroy(&p.cv);
    pthread_mutex_destroy(&p.mu);
    const double ratio = t2 ? t5 / t2 : 0, inf = c2 ? c5 / c2 : 0;
    pthread_mutex_lock(&g_gate_mu);
    valid = valid && g_gate_sampling;
    g_gate_sampling = 0;
    if (valid) g_bg_limit = pipe_gate_pick(cores, ratio, inf);
    const int limit = g_bg_limit;
    pthread_mutex_unlock(&g_gate_mu);
    char line[224];
    snprintf(line, sizeof line, "[s2a] pipe_gate probe: t2=%.1f t5=%.1f tp_ratio=%.3f cpu_inf=%.3f -> bg_limit=%d valid=%d cores=%d ms=%.1f",
             t2, t5, ratio, inf, limit, valid, cores, (pipe_probe_ns(CLOCK_MONOTONIC) - start) / 1e6);
    nvn_plat_log(NVN_PLAT_LOG_INFO, "pipe", line);
    pipe_call_leave();
    return NULL;
}
static void pipe_probe_start(VkDevice device) {
    // 在起线程前占住本次会话，避免延迟调度的线程在下一局误用旧设备。
    if (!pipe_call_enter(NULL)) return;
    pthread_t t;
    if (nvk_driver_thread_create(&t, pipe_probe_main, (void *)device, 1) != 0) {
        nvn_plat_log(NVN_PLAT_LOG_WARN, "pipe", "[s2a] pipe_gate probe: nvk_driver_thread_create failed -> bg_limit=3");
        pipe_call_leave();
    }
}
