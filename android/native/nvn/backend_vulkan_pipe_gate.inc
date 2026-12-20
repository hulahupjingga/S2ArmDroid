// SPDX-License-Identifier: Apache-2.0
// 名额只跨驱动调用。查表、等待同配方建者、发布与回收均在闸外，等待者不挡建者。
// g_gate_mu 不与会话锁、在途表锁、GPL 表锁嵌套；会话关闭等 pipe_calls_active 归零后才能重开。
static pthread_mutex_t g_gate_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_gate_cv = PTHREAD_COND_INITIALIZER;
static int g_gate_closing, g_fg_active, g_bg_active, g_bg_waiting, g_bg_limit = 3;
static int g_gate_sampling;

static inline void pipe_compile_gate_open(int override_limit) {
    pthread_mutex_lock(&g_gate_mu);
    g_gate_closing = 0;
    g_bg_limit = override_limit > 0 ? override_limit : 3;
    g_gate_sampling = override_limit <= 0;
    pthread_mutex_unlock(&g_gate_mu);
}
static inline void pipe_compile_gate_close(void) {
    pthread_mutex_lock(&g_gate_mu);
    g_gate_closing = 1;
    g_gate_sampling = 0;
    pthread_cond_broadcast(&g_gate_cv);
    pthread_mutex_unlock(&g_gate_mu);
}
static int pipe_compile_gate_enter(int is_bg) {
    pthread_mutex_lock(&g_gate_mu);
    g_gate_sampling = 0;   // 实际编译到达，不让探针干扰，也不采纳混入其他负载的样本
    if (is_bg) {
        while (!g_gate_closing && (g_fg_active || g_bg_active >= g_bg_limit)) {
            g_bg_waiting++;
            pthread_cond_wait(&g_gate_cv, &g_gate_mu);
            g_bg_waiting--;
        }
        if (g_gate_closing) {
            pthread_mutex_unlock(&g_gate_mu);
            return 0;
        }
        g_bg_active++;
    } else {
        g_fg_active++;
    }
    pthread_mutex_unlock(&g_gate_mu);
    return 1;
}
static void pipe_compile_gate_leave(int is_bg) {
    pthread_mutex_lock(&g_gate_mu);
    if (is_bg) {
        g_bg_active--;
        if (g_bg_waiting && !g_fg_active) pthread_cond_signal(&g_gate_cv);
    } else if (!--g_fg_active) {
        pthread_cond_broadcast(&g_gate_cv);
    }
    pthread_mutex_unlock(&g_gate_mu);
}
static inline int pipe_gate_pick(int cores, double tp_ratio, double cpu_inf) {
    if (cores < 4 || !(tp_ratio >= 1.25 && cpu_inf > 0 && cpu_inf <= 1.85)) return 3;
    return cores < 7 ? cores - 2 : 5;
}
