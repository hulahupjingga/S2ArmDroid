// SPDX-License-Identifier: Apache-2.0
// 异步提交的丢设备日志。驱动桩在真实提交入口记录收到的段，核对首报和逐段候选。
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
#undef vkQueueSubmit

static struct vk_segment seg[5];
static struct nvn_gpu_cmd_s cmd[5];
static struct s2a_vk_device dev;
static struct nvn_gpu_pipe_s pipe_cs;
static struct nvn_gpu_shader_s shader;
static unsigned calls, failures, reports, rows;
enum { SUBMIT_LOSS, FENCE_LOSS, ENQUEUE_DURING_CALL };
static int scenario;

int nvn_plat_flag(const char *name, int fallback) { return fallback; }
void nvn_plat_log(int level, const char *cls, const char *line) {
    if (strstr(line, "device-lost first ")) {
        const char *scope = scenario == SUBMIT_LOSS ? "accepted_unretired=0 submit_uncertain=1 " : "accepted_unretired=2 submit_uncertain=1 ";
        reports++;
        if (!strstr(line, scope)) { fprintf(stderr, "FAIL: expected %s got %s\n", scope, line); failures++; }
    } else if (strstr(line, "device-lost candidate ")) {
        static const char *const expected[] = {
            "role=observed signal=1 ", "role=inflight signal=2 ", "role=submit-uncertain signal=3 "
        };
        unsigned i = 0;
        while (i < 3 && !strstr(line, expected[i])) i++;
        if (i == 3 || (scenario == SUBMIT_LOSS && i != 2) || (rows & (1u << i))) {
            fprintf(stderr, "FAIL: unexpected or duplicate candidate %s\n", line);
            failures++;
        }
        rows |= 1u << i;
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkQueueSubmit(VkQueue q, uint32_t n, const VkSubmitInfo *si, VkFence f) {
    calls++;
    if (f != seg[3].fence) return VK_SUCCESS;
    // 录制线程可能比 commit 入队快。真实入队会清除 submitting，驱动此时还没有返回。
    if (scenario == ENQUEUE_DURING_CALL) enqueue_segment(&g, &seg[3]);
    if (scenario != SUBMIT_LOSS) device_loss_report(&g, &seg[1], LOSS_OBSERVED);
    return VK_ERROR_DEVICE_LOST;
}

int main(void) {
    g.dev = &dev;
    pipe_cs.cshader = &shader;
    for (unsigned i = 1; i <= 4; i++) {
        seg[i].signal = i;
        seg[i].fence = (VkFence)(uintptr_t)i;
        seg[i].cmd = &cmd[i];
        seg[i].submitted = 1;
        loss_note_program(&cmd[i], &pipe_cs);
    }
    for (scenario = SUBMIT_LOSS; scenario <= ENQUEUE_DURING_CALL; scenario++) {
        const int fence_loss = scenario != SUBMIT_LOSS;
        g.loss_reported = 0;
        g_asub_fail = 0;
        calls = reports = rows = 0;
        g.active_segment = &seg[fence_loss ? 1 : 3];
        g.qhead = &seg[fence_loss ? 2 : 4];
        g.qtail = scenario == ENQUEUE_DURING_CALL ? &seg[2] : &seg[4];
        seg[2].next = scenario == ENQUEUE_DURING_CALL ? NULL : &seg[3];
        seg[3].next = scenario == ENQUEUE_DURING_CALL ? NULL : &seg[4];
        for (int i = 1; i <= 4; i++) atomic_store(&seg[i].asub, ASUB_PENDING);
        if (fence_loss) {
            asub_exec(&seg[1], NULL);
            asub_exec(&seg[2], NULL);
        }
        asub_exec(&seg[3], NULL);
        asub_exec(&seg[4], NULL);  // 前驱失败，录制线程没有向驱动提交第 4 段
        device_loss_report(&g, &seg[3], LOSS_SUBMIT_UNCERTAIN);
        if (calls != (fence_loss ? 3u : 1u) || reports != 1 || rows != (fence_loss ? 7u : 4u)) {
            fprintf(stderr, "FAIL: scenario=%d driver calls=%u reports=%u mask=%#x\n", scenario, calls, reports, rows);
            failures++;
        }
    }
    free(g.submitted);
    printf("async device-lost candidates: scenarios=3 failures=%u\n", failures);
    return failures != 0;
}
