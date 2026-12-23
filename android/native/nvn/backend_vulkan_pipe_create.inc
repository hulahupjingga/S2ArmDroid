// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
static _Atomic unsigned g_gfx_creating, g_canon_creating;   // 正在 vkCreateGraphicsPipelines 里的条数（其中规范预热的）
// 绘制路径（非预热、非规范预热）正在驱动里建的管线条数、上一条建完的时刻：规范预热起建前按 warm_draw_busy 让路
static _Atomic unsigned g_draw_creating;
static void draw_create_begin(void) { atomic_fetch_add_explicit(&g_draw_creating, 1, memory_order_relaxed); }
static void draw_create_end(uint64_t end) {
    // 并行调用可能按相反顺序归还，始终从最后一次驱动返回起算尾窗。
    uint64_t last = atomic_load_explicit(&g_draw_last_end, memory_order_relaxed);
    while (last < end && !atomic_compare_exchange_weak_explicit(&g_draw_last_end, &last, end,
                                                                 memory_order_relaxed, memory_order_relaxed)) {}
    atomic_fetch_sub_explicit(&g_draw_creating, 1, memory_order_release);
}

static VkResult pipe_create_graphics(const nvn_gpu_pipe_desc *requested, int canon, int cache_probe,
                                     const VkGraphicsPipelineCreateInfo *gp, VkPipeline *out,
                                     const VkPipelineCreationFeedback *feedback, uint64_t *wall_ns) {
    // 让路和慢编按工作来源记，提档只改变准入。仅查驱动缓存不算绘制在编。
    const int draw = !canon && !t_warm_scope && !cache_probe;
    struct pipe_gate_job job = {.priority = pipe_priority_for(canon || t_warm_scope, t_demand_worker), .recipe = requested};
    const enum pipe_priority permit = cache_probe ? PIPE_CANCELLED : pipe_compile_gate_enter(job);
    if (!cache_probe && !permit) return VK_NOT_READY;
    const unsigned others = atomic_fetch_add_explicit(&g_gfx_creating, 1, memory_order_relaxed),
                   canon_others = atomic_load_explicit(&g_canon_creating, memory_order_relaxed);
    if (canon) atomic_fetch_add_explicit(&g_canon_creating, 1, memory_order_relaxed);
    else if (draw) draw_create_begin();
    const uint64_t c0 = thread_cpu_ns(), w0 = now_ns();
    VkResult gvr = plc_vk_gfx(g.d, g_plc, 1, gp, NULL, out);
    const uint64_t w1 = now_ns(), c1 = thread_cpu_ns();
    if (canon) atomic_fetch_sub_explicit(&g_canon_creating, 1, memory_order_relaxed);
    else if (draw) draw_create_end(w1);
    atomic_fetch_sub_explicit(&g_gfx_creating, 1, memory_order_relaxed);
    if (permit) pipe_compile_gate_leave(permit);
    if (gvr == VK_SUCCESS && draw && w1 - w0 >= 100000000ull)
        first_use_slow_note(requested, w1 - w0, c1 - c0, others, canon_others, feedback);
    *wall_ns = w1 - w0;
    return gvr;
}

static VkResult pipe_create_compute(const VkComputePipelineCreateInfo *cp, VkPipeline *out, uint64_t *wall_ns) {
    const int draw = !t_warm_scope;
    if (draw) draw_create_begin();
    const uint64_t w0 = now_ns();
    VkResult cpvr = plc_vk_compute(g.d, g_plc, 1, cp, NULL, out);
    const uint64_t w1 = now_ns();
    if (draw) draw_create_end(w1);
    *wall_ns = w1 - w0;
    return cpvr;
}
