// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// 直接驱动生产采样节拍。替换内核读数，不启动异步采样线程。
#include "../../native/capacity_affinity.cpp"
#include <cassert>
#include <sys/stat.h>

namespace {
constexpr int main_role = 50001, recorder = 50002, submit = 50003, helper = 50004;
constexpr int render = 50005, duplicate = 50006, app = 50007;
constexpr int warm = 50008, warm_gpl = 50009, warm_save = 50010;
struct Task {
    const char *name;
    unsigned mask = 255;
    unsigned ticks = 0, born = 1, cpuset = 255;
};
std::map<int, Task> tasks{
    {main_role, {"nx-10"}}, {recorder, {"s2a-vk-record"}}, {submit, {"nx-22"}},
    {helper, {"nx-30"}}, {render, {"RenderThread"}}, {duplicate, {"s2a-vk-record"}}, {app, {"app"}},
    {warm, {"nvk-warm"}}, {warm_gpl, {"nvk-gpl-warm"}}, {warm_save, {"nvk-warm-save"}}
};
unsigned now_ms = 1000;
int fail_set = 0;
pid_t self = 0;
char root[] = "/tmp/capacity-tick-XXXXXX";
void register_role(int role, int tid) {
    slots[role].tid = tid;
    slots[role].recorder = role == 1;
    apply(slots[role], role);
    assert(slots[role].applied && tasks.at(tid).mask == 0x3c);
}
void step(unsigned a, unsigned b, unsigned other = 10, unsigned primary = 12, unsigned ms = 1000) {
    now_ms += ms;
    auto ticks = [ms](unsigned pct) { return (pct * ms + 500) / 1000; }; // 100 Hz
    tasks.at(submit).ticks += ticks(a);
    tasks.at(recorder).ticks += ticks(b);
    tasks.at(helper).ticks += ticks(other);
    tasks.at(main_role).ticks += ticks(primary);
    tasks.at(warm).ticks += ticks(35);
    tasks.at(warm_gpl).ticks += ticks(35);
    tasks.at(warm_save).ticks += ticks(35);
    for (unsigned i = 0; i < (30 * ms + 500) / 1000; ++i) s2a_capacity_note_present(now_ms * 1000000ULL);
    s2a_sd8g3_rebalance_tick();
}
void repeat(int n, unsigned a, unsigned b, unsigned other = 10, unsigned primary = 12) {
    while (n--) step(a, b, other, primary);
}
void expect_split() {
    assert(tasks.at(submit).mask == 0x80);
    assert(tasks.at(recorder).mask == 0x40);
    for (int id : {main_role, helper, render, duplicate, app}) assert(tasks.at(id).mask == 0x3c);
    // 后台预热线程占用 35% 也只在小核（cpu0,1），不升中档 / 顶核
    for (int id : {warm, warm_gpl, warm_save}) assert(tasks.at(id).mask == 3);
}

void closed_loop() {
    // 由上一次实际放置决定本轮 CPU 时间。重新唤醒后录制先上顶核，游戏热点要再确认一轮。
    repeat(8, 80, 60);
    expect_split();
    unsigned exits = 0, entries = 0;
    const unsigned start = now_ms;
    while (now_ms - start < 30000) {
        const bool wide = g_cap_wide_active;
        const unsigned ms = g_cap_fast_poll ? 350 : 1000;
        step(tasks.at(submit).mask == 0x80 ? 38 : 77, tasks.at(recorder).mask == 0x40 ? 38 : 76, 10, 12, ms);
        if (wide != g_cap_wide_active) {
            if (wide) ++exits; else ++entries;
            std::fprintf(stderr, "transition at %u ms wide=%d\n", now_ms - start, int(g_cap_wide_active.load()));
        }
    }
    std::fprintf(stderr, "closed loop exits=%u entries=%u\n", exits, entries);
    assert(!exits && !entries && "tier changes caused a load feedback loop");
    expect_split();
    for (unsigned i = 1; i <= 5; ++i) {
        step(20, 20, 10, 12, 350);
        assert(g_cap_wide_active == (i < 5));
    }
    repeat(12, 20, 20);
    assert(!g_cap_wide_active);
}

void check_backoff() {
    repeat(5, 20, 20);
    assert(!g_cap_wide_active);
    for (unsigned hold : {15u, 30u, 60u, 60u}) {
        // 首次恰好 10 秒，第二次用并行负载唤醒，其余用单线程饱和唤醒。
        for (unsigned i = 0; i < 2 && !g_cap_wide_active; ++i) {
            if (hold == 15) step(77, 76, 10, 12, 10000);
            else if (hold == 30) step(71, 70, 70, 70);
            else step(77, 76);
        }
        assert(g_cap_wide_active);
        const unsigned start = now_ms;
        // 不依赖轮询次数，在满保持窗前 100 ms 仍不允许停泊。
        repeat(hold - 1, 20, 20);
        step(20, 20, 10, 12, 900);
        assert(g_cap_wide_active && "rapid re-entry must extend minimum residency");
        step(20, 20, 10, 12, 100);
        assert(!g_cap_wide_active);
        std::fprintf(stderr, "minimum hold=%u s, exit at %u ms\n", hold, now_ms - start);
    }
    repeat(12, 20, 20);
    repeat(3, 80, 60);
    assert(g_cap_wide_active);
    repeat(5, 20, 20);
    assert(!g_cap_wide_active && "sustained parking clears backoff");
    now_ms += 1000; // 只有上屏停顿，没有负载触发
    s2a_sd8g3_rebalance_tick();
    assert(g_cap_wide_active);
    repeat(5, 20, 20);
    assert(!g_cap_wide_active && "a presentation stall is not a load rebound");
    // 刚停泊就退后台，返回时不能把上次会话的退出误算成负载回弹。
    s2a_capacity_foreground(0);
    s2a_capacity_foreground(1);
    repeat(5, 80, 60);
    expect_split();
    repeat(5, 20, 20);
    assert(!g_cap_wide_active && "backgrounding clears backoff");
}
}
extern "C" long __wrap_syscall(long number, ...) {
    assert(number == SYS_gettid);
    return self;
}
extern "C" pid_t __wrap_getpid() { return app; }
extern "C" int s2a_idle_is_active() { return 0; }
extern "C" long __real_sysconf(int);
extern "C" long __wrap_sysconf(int key) {
    if (key == _SC_NPROCESSORS_CONF) return 8;
    if (key == _SC_CLK_TCK) return 100;
    return __real_sysconf(key);
}
extern "C" int __wrap_clock_gettime(clockid_t, timespec *ts) {
    *ts = {now_ms / 1000, (now_ms % 1000) * 1000000L};
    return 0;
}
extern "C" DIR *__real_opendir(const char *);
extern "C" DIR *__wrap_opendir(const char *path) {
    return __real_opendir(std::strcmp(path, "/proc/self/task") ? path : root);
}
extern "C" FILE *__real_fopen(const char *, const char *);
extern "C" FILE *__wrap_fopen(const char *path, const char *mode) {
    int id;
    static char line[256];
    if (std::sscanf(path, "/sys/devices/system/cpu/cpu%d/cpu_capacity", &id) == 1) {
        std::snprintf(line, sizeof(line), "%d\n", id < 6 ? 792 : 1024);
    } else if (std::sscanf(path, "/proc/self/task/%d/stat", &id) == 1) {
        const auto &task = tasks.at(id);
        std::snprintf(line, sizeof(line), "%d (%s) S 0 0 0 0 0 0 0 0 0 0 %u 0 0 0 0 0 0 0 %u 0\n",
                      id, task.name, task.ticks, task.born);
    } else return __real_fopen(path, mode);
    return fmemopen(line, std::strlen(line), "r");
}
extern "C" int __wrap_sched_getaffinity(pid_t tid, size_t bytes, cpu_set_t *mask) {
    if (!tid) tid = self;
    CPU_ZERO_S(bytes, mask);
    for (int i = 0; i < 8; ++i) if (tasks.at(tid).mask & (1u << i)) CPU_SET_S(i, bytes, mask);
    return 0;
}
extern "C" int __wrap_sched_setaffinity(pid_t tid, size_t bytes, const cpu_set_t *mask) {
    if (!tid) tid = self;
    if (tid == fail_set) { fail_set = 0; errno = EPERM; return -1; }
    unsigned bits = 0;
    for (int i = 0; i < 8; ++i) if (CPU_ISSET_S(i, bytes, mask)) bits |= 1u << i;
    assert(bits);
    bits &= tasks.at(tid).cpuset;
    if (!bits) { errno = EINVAL; return -1; }
    tasks.at(tid).mask = bits;
    return 0;
}
int main(int argc, char **argv) {
    assert(mkdtemp(root));
    for (auto &entry : tasks) assert(!mkdir((std::string(root) + "/" + std::to_string(entry.first)).c_str(), 0700));
    assert(!oryon_6p2({500, 750, 1024}, 1, 3));
    assert(!oryon_6p2({500, 1024}, 2, 6));
    assert(!oryon_6p2({792, 1024}, 1, 7));
    assert(oryon_6p2({792, 1024}, 2, 6));
    const auto &plan = cluster_plan();
    if (argc == 2 && !std::strcmp(argv[1], "probe")) {
        self = helper;
        s2a_capacity_pin_little();
        assert(tasks.at(helper).mask == 3);
        self = submit;
        auto &worker = tasks.at(submit);
        worker.mask = tasks.at(helper).mask;
        s2a_capacity_child();
        assert(worker.mask == 3);  // 没有游戏线程入口的探针只调此函数仍会继承两核
        s2a_capacity_restore_worker();
        assert(worker.mask == 255 && tasks.at(helper).mask == 3);
        worker.mask = 3;
        worker.cpuset = 3;
        s2a_capacity_restore_worker();
        assert(worker.mask == 3);
        worker.cpuset = 255;
        worker.mask = 0x12;  // 外部自定义掩码
        s2a_capacity_restore_worker();
        assert(worker.mask == 0x12);
        worker.mask = 3;
        fail_set = self;
        s2a_capacity_restore_worker();
        assert(!fail_set && worker.mask == 3 && !topology_failed);
        return 0;
    }
    if (argc == 2 && !std::strncmp(argv[1], "inherit-", 8)) {
        const std::string mode(argv[1] + 8);
        // 只注册录制角色。普通创建者先被调度器降到小核，子线程首次采样可能早于命名。
        if (mode == "restricted") tasks.at(app).mask = 0x7f;
        if (mode == "startup") {
            // 进程尚未注册角色，启动线程先主动收窄，之后才派生游戏线程。
            self = helper;
            tasks.at(helper).name = "worker";
            s2a_capacity_pin_little();
            assert(tasks.at(helper).mask == 3);
            self = 0;
        }
        register_role(1, recorder);
        tasks.at(submit).name = "nx-83";
        tasks.at(helper).name = "nx-81";
        if (mode != "startup") {
            self = helper;
            s2a_capacity_pin_little();
            self = 0;
        }
        assert(tasks.at(helper).mask == 3);
        auto &hot = tasks.at(submit);
        hot.mask = tasks.at(helper).mask;
        if (mode == "mid") hot.mask = 0x3c;
        if (mode == "primary") hot.mask = 0x80;
        if (mode == "record") hot.mask = 0x40;
        if (mode == "cpuset") hot.cpuset = 3;
        if (mode == "custom") {
            tasks.at(helper).mask = 0x4c;
            ++tasks.at(helper).born;
            self = helper;
            s2a_capacity_pin_guest_cluster();
            self = 0;
            hot.mask = tasks.at(helper).mask;
        }
        if (mode == "late") {
            // 主线程已被调到中档，不能把它此刻的掩码当作进程初始上限。
            step(0, 0, 0, 0);
            assert(tasks.at(app).mask == 0xfc);   // 起局加载期：主线程在 cpu2-7，仍不是进程初始上限
            ++hot.born;
            hot.mask = 3;
        }
        if (mode == "entry" || mode == "little") {
            self = submit;
            if (mode == "entry") s2a_capacity_pin_guest_cluster();
            else s2a_capacity_pin_little();
            self = 0;
        }
        if (mode == "early") {
            hot.name = "worker";
            step(0, 0, 0, 0);
            hot.name = "nx-83";
        }
        repeat(6, 85, 65, 12, 10);
        std::fprintf(stderr, "inherit-%s wide=%d leader=%d nx-83=%02x nx-81=%02x record=%02x\n",
                     mode.c_str(), int(g_cap_wide_active.load()), leader.tid, hot.mask,
                     tasks.at(helper).mask, tasks.at(recorder).mask);
        assert(g_cap_wide_active && tasks.at(recorder).mask == 0x40 && !topology_failed);
        const bool limited = mode == "cpuset" || mode == "restricted" || mode == "custom";
        if (limited) {
            assert(leader.tid != submit);
            assert(hot.mask == (mode == "cpuset" ? 3u : mode == "custom" ? 0x0cu : 0x3cu));
        } else {
            assert(hot.mask == 0x80 && leader.tid == submit && "inherited affinity excluded the hot guest");
            assert(tasks.at(helper).mask == 0x3c);
        }
        if (mode == "drift") {
            // 首次放置后即使外部写入恰好等于策略的小核集合，也不能再次按继承处理。
            hot.mask = 3;
            repeat(3, 85, 65, 12, 10);
            assert(hot.mask == 3 && placements.at(submit).external);
        }
        s2a_capacity_foreground(0);
        const unsigned initial = (mode == "cpuset" || mode == "drift") ? 3 :
                                 mode == "restricted" ? 0x7f : mode == "custom" ? 0x4c : 255;
        assert(hot.mask == initial && tasks.at(recorder).mask == 255);
        s2a_capacity_foreground(1);
        repeat(6, 85, 65, 12, 10);
        if (!limited && mode != "drift") assert(hot.mask == 0x80 && tasks.at(recorder).mask == 0x40);
        if (mode == "drift" || mode == "cpuset") assert(hot.mask == 3);
        s2a_capacity_stop();
        assert(hot.mask == initial && tasks.at(recorder).mask == 255);
        return 0;
    }
    // thread_bind_host 先缩到中档，再注册角色。子线程出生时也可能继承中档。
    assert(place_thread(main_role, 1, plan.mid_a_cpus));
    register_role(0, main_role);
    tasks.at(submit).mask = tasks.at(main_role).mask;
    assert(place_thread(submit, 1, plan.mid_a_cpus));
    if (argc == 2 && !std::strcmp(argv[1], "limits")) {
        tasks.at(recorder).mask = 0x3f;
        register_role(1, recorder);
        repeat(5, 82, 66);
        assert(tasks.at(submit).mask == 0x80 && tasks.at(recorder).mask == 0x3c);
        // 子线程继承当前提交核，入场应回中档。
        tasks.at(duplicate).born++;
        tasks.at(duplicate).mask = 0x80;
        assert(place_thread(duplicate, 2, plan.mid_a_cpus));
        assert(tasks.at(duplicate).mask == 0x3c);
        // 同 TID 的新线程不能沿用旧热点或旧允许集。
        tasks.at(submit).born++;
        tasks.at(submit).mask = 0x0c;
        repeat(5, 82, 66, 55);
        assert(tasks.at(submit).mask == 0x0c && tasks.at(helper).mask == 0x80);
        s2a_capacity_stop();
        assert(tasks.at(submit).mask == 0x0c && tasks.at(recorder).mask == 0x3f);
        assert(tasks.at(duplicate).mask == 255 && tasks.at(main_role).mask == 255);
        return 0;
    }
    register_role(1, recorder);
    if (argc == 2 && !std::strcmp(argv[1], "load")) {
        // 加载期（起局前 120 帧 / 上屏停顿）整组重线程沿用旧摆位 cpu2-7（0xfc），新进的游戏线程也入这组；
        // 负载触发的稳态宽档才分顶核主热点 / 录制（维护者定：加载时间不退）。
        auto load_wide = [] {
            for (int id : {main_role, recorder, submit, helper, render, duplicate, app}) assert(tasks.at(id).mask == 0xfc);
        };
        repeat(3, 64, 60);   // 30 / 60 / 90 帧：仍在起局
        assert(g_cap_wide_active);
        load_wide();
        tasks.at(duplicate).born++;   // 同 TID 新线程在加载期入场
        tasks.at(duplicate).mask = 255;
        self = duplicate;
        s2a_capacity_pin_guest_cluster();
        self = 0;
        assert(tasks.at(duplicate).mask == 0xfc);
        repeat(2, 64, 60);   // 过 120 帧：稳态，负载仍高 → 顶核分工
        assert(g_cap_wide_active);
        expect_split();
        now_ms += 1000;      // 上屏停 1 秒 = 加载卡顿
        s2a_sd8g3_rebalance_tick();
        load_wide();
        repeat(2, 64, 60);
        expect_split();
        s2a_capacity_stop();
        return 0;
    }
    repeat(5, 64, 60);
    if (argc == 2 && !std::strcmp(argv[1], "loop")) {
        closed_loop();
        s2a_capacity_stop();
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "backoff")) {
        check_backoff();
        s2a_capacity_stop();
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "restore")) {
        s2a_capacity_foreground(0);
        assert(tasks.at(recorder).mask == 255);
        assert(tasks.at(submit).mask == 255);
        return 0;
    }
    expect_split();
    step(65, 0);
    expect_split();
    step(65, 0);
    assert(tasks.at(recorder).mask == 0x3c);
    step(65, 55);
    expect_split();
    step(60, 62, 88); // 一次尖峰不换核
    expect_split();
    repeat(3, 60, 62, 65);
    expect_split();
    repeat(2, 60, 62, 85);
    assert(tasks.at(helper).mask == 0x80 && tasks.at(submit).mask == 0x3c);
    repeat(2, 45, 62, 25, 82);
    assert(tasks.at(main_role).mask == 0x80 && tasks.at(helper).mask == 0x3c);
    repeat(5, 25, 25, 10, 30); // 单线程恰好 30%，不退出
    assert(g_cap_wide_active);
    repeat(4, 25, 25, 10, 29);
    assert(g_cap_wide_active);
    step(25, 25, 10, 29);
    assert(!g_cap_wide_active);
    for (auto &entry : tasks) {
        const bool bg = entry.first == warm || entry.first == warm_gpl || entry.first == warm_save;
        assert(entry.second.mask == (bg ? 3u : 0x3c));
    }
    repeat(8, 60, 60, 48, 46); // 双热合计 214%，不凭占用唤醒
    assert(!g_cap_wide_active);
    repeat(4, 71, 70, 70, 69); // 恰好 280%
    assert(!g_cap_wide_active);
    repeat(4, 71, 70, 70, 70); // 停泊期隔次采样，覆盖一个完整的 281% 窗口。
    assert(g_cap_wide_active);
    repeat(5, 28, 27, 27, 28); // 恰好 110%
    assert(g_cap_wide_active);
    repeat(5, 28, 27, 27, 27); // 109%
    assert(!g_cap_wide_active);
    repeat(5, 72, 60);
    expect_split();
    s2a_capacity_foreground(0);
    for (auto &entry : tasks) assert(entry.second.mask == 255);
    step(80, 60);
    for (auto &entry : tasks) assert(entry.second.mask == 255);
    s2a_capacity_foreground(1);
    repeat(5, 80, 60);
    expect_split();
    if (argc == 2 && !std::strcmp(argv[1], "fallback")) {
        fail_set = recorder;
        repeat(6, 20, 20);
        assert(topology_failed);
        repeat(5, 80, 60);
        for (auto &entry : tasks) assert(entry.second.mask == 255);
        return 0;
    }
    tasks.at(recorder).mask = 255; // 系统复位，重放当前偏好
    step(80, 60);
    expect_split();
    tasks.at(recorder).mask = 12;
    tasks.at(submit).mask = 48;
    repeat(6, 20, 20);
    repeat(5, 80, 60);
    s2a_capacity_foreground(0);
    s2a_capacity_foreground(1);
    repeat(5, 80, 60);
    s2a_capacity_stop();
    step(80, 60);
    assert(tasks.at(recorder).mask == 12 && tasks.at(submit).mask == 48);
    for (int id : {main_role, helper, render, duplicate, app, warm, warm_gpl, warm_save}) assert(tasks.at(id).mask == 255);
}
