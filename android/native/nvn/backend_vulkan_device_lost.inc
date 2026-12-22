/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 S2Arm contributors */

// 管线缓存及其着色器在 worker / commit 退出后才销毁。只在实际录下 draw / dispatch 后记程序：出包预编库的和现编的都记
//   （12-19：只记库程序时，旧库被判不可用、整局走现编的玩家局丢设备，报告一支都点不出名）。
static void loss_note_program(struct nvn_gpu_cmd_s *c, const struct nvn_gpu_pipe_s *p) {
    if (p == c->loss_last_pipe || c->loss_programs_truncated) return;
    c->loss_last_pipe = p;
    for (unsigned i = 0; i < c->loss_nprograms; i++) {
        const struct nvn_gpu_pipe_s *other = c->loss_programs[i];
        if (!p->cshader != !other->cshader) continue;
        if (p->cshader) {
            if (p->cshader == other->cshader) return;
            continue;
        }
        // 同一组着色器可以配不同的光栅状态、附件和管线对象。
        unsigned st = 0;
        while (st < NVN_GPU_SH_CS && p->key.st[st].sh == other->key.st[st].sh) st++;
        if (st == NVN_GPU_SH_CS) return;
    }
    if (c->loss_nprograms == LOSS_PROGRAMS_PER_SEGMENT) {
        c->loss_programs_truncated = 1;
        return;
    }
    c->loss_programs[c->loss_nprograms++] = p;
}

enum loss_role { LOSS_OBSERVED, LOSS_INFLIGHT, LOSS_SUBMIT_UNCERTAIN, LOSS_RETIRED };
enum { LOSS_SNAPSHOT_STAGES = 64 + LOSS_RECENT_SEGMENTS * LOSS_RECENT_ROWS };

struct loss_candidate {
    struct loss_row r;
    enum loss_role role;
};

struct loss_snapshot {
    struct loss_candidate items[LOSS_SNAPSHOT_STAGES];
    unsigned nitems, accepted, uncertain, wsi, program_segments, truncated_segments, retired_segments;
    int truncated_log;
};

// 一段录下的程序 → 逐阶段的行（键 + 摘要抄件）。放满 cap 行置 *full 并停
static unsigned loss_rows(const struct nvn_gpu_cmd_s *c, uint64_t signal, struct loss_row *out, unsigned cap, int *full) {
    unsigned n = 0;
    for (unsigned i = 0; i < c->loss_nprograms; i++) {
        const struct nvn_gpu_pipe_s *p = c->loss_programs[i];
        for (unsigned st = 0; st <= NVN_GPU_SH_CS; st++) {
            const struct nvn_gpu_shader_s *sh = st == NVN_GPU_SH_CS ? p->cshader : p->key.st[st].sh;
            if (!sh) continue;
            if (n == cap) {
                *full = 1;
                return n;
            }
            struct loss_row *row = &out[n++];
            row->signal = signal;
            row->program = (uint8_t)i;
            row->stage = (uint8_t)st;
            row->lib = !!(p->lib_stages & (1u << st));   // 库件键 = 库阶段键；现编键 = 装载时调用方给的阶段键，摘要只在库件上算
            memcpy(row->key, row->lib ? sh->stage_key : sh->src_key, sizeof row->key);
            const struct shader_modules *m = !p->gpl_stage_sets && sh->plain ? &sh->plain->modules : &sh->modules;
            memcpy(row->digest, m->spirv_digest, sizeof row->digest);
        }
    }
    return n;
}

static void loss_put(struct loss_snapshot *dst, const struct loss_row *rows, unsigned n, enum loss_role role) {
    for (unsigned i = 0; i < n; i++) {
        if (dst->nitems == LOSS_SNAPSHOT_STAGES) {
            dst->truncated_log = 1;
            return;
        }
        dst->items[dst->nitems].r = rows[i];
        dst->items[dst->nitems++].role = role;
    }
}

static void loss_capture(struct loss_snapshot *dst, const struct vk_segment *s, enum loss_role role) {
    if (role == LOSS_SUBMIT_UNCERTAIN) dst->uncertain++;
    else dst->accepted++;
    if (s->internal) dst->wsi++;
    const struct nvn_gpu_cmd_s *c = s->cmd;
    if (!c || !c->loss_nprograms) return;
    dst->program_segments++;
    dst->truncated_segments += c->loss_programs_truncated;
    struct loss_row rows[LOSS_PROGRAMS_PER_SEGMENT * (NVN_GPU_SH_CS + 1)];
    int full = 0;
    unsigned n = loss_rows(c, s->signal, rows, sizeof rows / sizeof rows[0], &full);
    loss_put(dst, rows, n, role);
}

// 段正常退役（持 g_mu）：带程序的段留一份抄件进环。前一段在 GPU 上出错、到后一次提交才报丢设备时，报告靠它点到前一段
static void loss_retire_locked(struct nvn_gpu_vk *vk, const struct vk_segment *s) {
    const struct nvn_gpu_cmd_s *c = s->cmd;
    if (!c || !c->loss_nprograms) return;
    struct loss_recent *r = &vk->loss_recent[vk->loss_recent_next++ % LOSS_RECENT_SEGMENTS];
    int full = 0;
    r->n = (uint8_t)loss_rows(c, s->signal, r->rows, LOSS_RECENT_ROWS, &full);
    r->truncated = (uint8_t)(full || c->loss_programs_truncated);
}

// Bound driver output on the failure path. VK_INCOMPLETE still returns the
// records that fit. Binary dumps require a separate feature which we leave off.
static void loss_driver_info(const struct s2a_vk_device *dev) {
    if (!dev->get_device_fault_info) return;
    char line[256];
    enum { max_rows = 16 };
    VkDeviceFaultCountsEXT counts = {.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
    VkResult r = dev->get_device_fault_info(dev->device, &counts, NULL);
    // 只取计数失败（#3323 Pura X：-2，规范里这个函数不该回它）：不放弃，按 16 条容量直接取一次——
    //   规范允许不先取计数、直接给容量，多出来的回 VK_INCOMPLETE。总数此时不知道，日志里记「?」
    const int direct = r != VK_SUCCESS;
    if (direct) {
        snprintf(line, sizeof line, "device-lost driver fault counts failed result=%d；按 %d 条容量直接取一次", (int)r, (int)max_rows);
        nvn_plat_log(NVN_PLAT_LOG_RED, "gpu", line);
        counts = (VkDeviceFaultCountsEXT){.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT, .addressInfoCount = max_rows, .vendorInfoCount = max_rows};
    }
    VkDeviceFaultAddressInfoEXT addresses[max_rows];
    VkDeviceFaultVendorInfoEXT vendors[max_rows];
    const uint32_t total_addresses = counts.addressInfoCount, total_vendors = counts.vendorInfoCount;
    counts.addressInfoCount = total_addresses < max_rows ? total_addresses : max_rows;
    counts.vendorInfoCount = total_vendors < max_rows ? total_vendors : max_rows;
    counts.vendorBinarySize = 0;
    VkDeviceFaultInfoEXT details = {.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT,
                                    .pAddressInfos = addresses, .pVendorInfos = vendors};
    r = dev->get_device_fault_info(dev->device, &counts, &details);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) {
        snprintf(line, sizeof line, "device-lost driver fault info failed result=%d", (int)r);
        nvn_plat_log(NVN_PLAT_LOG_RED, "gpu", line);
        return;
    }
    if (direct) snprintf(line, sizeof line, "device-lost driver fault addresses=%u/? vendor=%u/? incomplete=%d direct=1",
                         counts.addressInfoCount, counts.vendorInfoCount, r == VK_INCOMPLETE);
    else snprintf(line, sizeof line, "device-lost driver fault addresses=%u/%u vendor=%u/%u incomplete=%d",
                  counts.addressInfoCount, total_addresses, counts.vendorInfoCount, total_vendors, r == VK_INCOMPLETE);
    nvn_plat_log(NVN_PLAT_LOG_RED, "gpu", line);
    for (uint32_t i = 0; i < counts.addressInfoCount && i < max_rows; i++) {
        snprintf(line, sizeof line, "device-lost driver type=%d address=0x%llx precision=%llu",
                 (int)addresses[i].addressType, (unsigned long long)addresses[i].reportedAddress,
                 (unsigned long long)addresses[i].addressPrecision);
        nvn_plat_log(NVN_PLAT_LOG_RED, "gpu", line);
    }
    for (uint32_t i = 0; i < counts.vendorInfoCount && i < max_rows; i++) {
        snprintf(line, sizeof line, "device-lost driver vendor code=0x%llx data=0x%llx",
                 (unsigned long long)vendors[i].vendorFaultCode, (unsigned long long)vendors[i].vendorFaultData);
        nvn_plat_log(NVN_PLAT_LOG_RED, "gpu", line);
    }
}

// 异步提交入队时 submitted 已置 1。前驱提交失败后，后继可能仍在录制队列中，也可能已被拒交。
// 只把驱动已经接收的段列为 inflight，正在调用和返回 LOST 的段单列。这里持有 g_mu，不能等提交。
static void loss_capture_queued(struct loss_snapshot *snap, const struct vk_segment *s) {
    const int st = atomic_load_explicit(&s->asub, memory_order_acquire);
    if (st == ASUB_NONE || st == ASUB_OK) loss_capture(snap, s, LOSS_INFLIGHT);
    else if (st == ASUB_CALLING || (st == ASUB_FAIL && s->asub_vr == VK_ERROR_DEVICE_LOST))
        loss_capture(snap, s, LOSS_SUBMIT_UNCERTAIN);
}

// 提交线程在调用 Vulkan 之前发布 submitting，与入队在 g_mu 下交接。读到该指针时，
// 提交可能还没返回，也可能未入队：票据状态报未定。等待栅栏的线程不需要等待队列调用返回。
// 栅栏等待失败时把该段标出。提交回 LOST 时该次尝试可能已在途，单独列出。
// 其它候选是已获 VK_SUCCESS、主机尚未见完成的段。驱动不提供这些候选的执行位置。
static void device_loss_report(struct nvn_gpu_vk *vk, const struct vk_segment *trigger, enum loss_role role) {
    struct loss_snapshot snap;
    pthread_mutex_lock(&g_mu);
    if (vk->loss_reported) {
        pthread_mutex_unlock(&g_mu);
        return;
    }
    vk->loss_reported = 1;
    snap.nitems = snap.accepted = snap.uncertain = snap.wsi = snap.program_segments = snap.truncated_segments = snap.retired_segments = 0;
    snap.truncated_log = 0;
    loss_capture(&snap, trigger, role);
    const struct vk_segment *submitting = atomic_load(&vk->submitting);
    if (submitting && submitting != trigger) loss_capture(&snap, submitting, LOSS_SUBMIT_UNCERTAIN);
    if (vk->active_segment && vk->active_segment != trigger && vk->active_segment != submitting)
        loss_capture_queued(&snap, vk->active_segment);
    for (const struct vk_segment *s = vk->qhead; s; s = s->next)
        if (s->submitted && s != submitting && s != trigger) loss_capture_queued(&snap, s);
    for (unsigned k = 1; k <= LOSS_RECENT_SEGMENTS; k++) {   // 最近退役的几段，新的在前
        const struct loss_recent *r = &vk->loss_recent[(vk->loss_recent_next - k) % LOSS_RECENT_SEGMENTS];
        if (k > vk->loss_recent_next || !r->n) continue;
        snap.retired_segments++;
        snap.truncated_segments += r->truncated;
        loss_put(&snap, r->rows, r->n, LOSS_RETIRED);
    }
    pthread_mutex_unlock(&g_mu);

    const int ext = vk->dev->device_fault_ext_state;
    const char *fault = vk->dev->get_device_fault_info ? "enabled" : ext > 0 ? "advertised" : ext == 0 ? "absent" : "unknown";
    char line[360];
    snprintf(line, sizeof line,
             "device-lost first site=%s signal=%llu wsi_seq=%llu VK_EXT_device_fault=%s accepted_unretired=%u submit_uncertain=%u wsi=%u program_segments=%u retired_segments=%u truncated_segments=%u truncated_rows=%d stage_rows=%u",
             role == LOSS_OBSERVED ? "wait-fence" : "queue-submit", (unsigned long long)trigger->signal,
             (unsigned long long)trigger->wsi_seq, fault, snap.accepted, snap.uncertain, snap.wsi, snap.program_segments,
             snap.retired_segments, snap.truncated_segments, snap.truncated_log, snap.nitems);
    nvn_plat_log(NVN_PLAT_LOG_RED, "gpu", line);

    loss_driver_info(vk->dev);

    static const char *const roles[] = {"observed", "inflight", "submit-uncertain", "retired"};
    static const char *const stages[] = {"vs", "fs", "gs", "tcs", "tes", "cs"};
    static const char hex[] = "0123456789abcdef";
    for (unsigned i = 0; i < snap.nitems; i++) {
        const struct loss_row *row = &snap.items[i].r;
        char key[17], digest[65] = "-";
        for (unsigned b = 0; b < sizeof row->key; b++) {
            key[2 * b] = hex[row->key[b] >> 4];
            key[2 * b + 1] = hex[row->key[b] & 15];
        }
        key[16] = '\0';
        if (row->lib) s2a_sha256_hex(row->digest, digest);
        snprintf(line, sizeof line,
                 "device-lost candidate role=%s signal=%llu program=%u stage=%s key=%s origin=%s spirv_sha256=%s",
                 roles[snap.items[i].role], (unsigned long long)row->signal, row->program, stages[row->stage], key,
                 row->lib ? "lib" : "live", digest);
        nvn_plat_log(NVN_PLAT_LOG_RED, "gpu", line);
    }
}
