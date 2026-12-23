#!/usr/bin/env bash
# Device-free CPU tests: C/C++, CMake 3.18+, JDK 17, Android NDK 29.0.14206865,
# pinned offline rewriter sources and Python Capstone 5.0.7 / LZ4 4.4.5.
# 本机自测排在门禁后面：不在门禁里跑（没有 GATE2_PAR）就把自己降到 nice 15，子进程继承；门禁步的优先级由门禁自己定
[ -n "${GATE2_PAR:-}" ] || renice 15 -p $$ > /dev/null 2>&1 || true
set -euo pipefail
android_dir=$(cd "$(dirname "$0")" && pwd)
repo_dir=$(cd "$android_dir/.." && pwd)
# 超时用仓库的 perl 版 tools/bin/timeout（#591，同 tools/toolchain.sh / graphics/gate.sh）：直接 bash android/test.sh 时
# 子脚本（如 core-runtime/tests/run_shutdown_thread.sh）裸调 timeout，macOS 没有 GNU timeout 就 127。
source "$repo_dir/tools/_timeout.sh"
# 输出目录按运行隔离（#919）：同树两份门禁并行、或上一次运行被中断时，
# 固定目录 build/android-host-tests 里的半写 .class / 半写 boot-spec 会被当成输入，
# 红成 java.lang.ClassFormatError: Truncated class file / JSONDecodeError。
# 这里每次一个独有目录，退出即删；不重试、不放宽超时。
source "$android_dir/tools/host_out.sh"
out=$(s2a_host_out) || { echo '【红】建不出主机测试输出目录（S2A_HOST_OUT_ROOT / TMPDIR 不可写）' >&2; exit 1; }
# 退出前先等并行子步（gate_step.sh s2a_gate_par_*）跑完：子步在本进程后台起，汇总判定在外层 gate.sh，先删 $out / 先退出都会提前判
trap '! type s2a_gate_par_wait > /dev/null 2>&1 || s2a_gate_par_wait; rm -rf "$out"' EXIT
# 原生段的 CMake：$CMAKE → PATH 上的 cmake → SDK cmake/*/bin/cmake 里版本最高的（tools/cmake_pick.sh，#1568 定）
source "$android_dir/tools/cmake_pick.sh"
# 与 gate.sh / 共享改写器门禁同选固定解释器；PY 保留显式开发入口。
# gate.sh 已前置核验版本和扩展，所有 Python 子进程沿用同一个选择。
if [ "${S2A_PY+x}" ]; then
    PY=$S2A_PY
elif [ ! "${PY+x}" ]; then
    PY="$HOME/.s2arm/venv/bin/python3"
fi
export PY S2A_PY="$PY"
# 变异测试（graphics/nvn/tests/*_mutation_test.py）经 tools/cc_cache.py 编译：本局各测试共享不变源的目标文件（12-12，同一批 rp_*.c 原先每个测试各编一遍）。
#   放在本局独有的 $out 下，随局删；调用方已给就沿用（门禁拆子步时给同一局的各子步同一个目录）
export S2A_CC_CACHE_DIR="${S2A_CC_CACHE_DIR:-$out/cc-cache}"
# 环境下限（bash 5 / Python = PYTHON_MINIMUM，tools/env_floor.sh）：错环境跑出的红是假红，不够就不跑
source "$repo_dir/tools/env_floor.sh"; s2a_env_floor "$repo_dir" "$PY" || exit 2
# JDK 17：与宿主构建同一个解析器（tools/jdk17.sh：S2A_JAVAC → JAVA_HOME → macOS java_home -v 17 → Homebrew → 发行版 → PATH，只认真报 17 的）。
#   原先下面裸调 PATH 上的 javac / java：macOS 上 PATH 里常是系统占位 /usr/bin/java，没有 JAVA_HOME 时报「Unable to locate a Java Runtime」整套红，
#   而 Homebrew 的 JDK 17 明明装着。解析到就前置进 PATH；解析不到不在这里拦，照旧由后面各步按原样报错
if s2a_javac=$(bash "$android_dir/tools/jdk17.sh" 2> /dev/null) && [ -n "$s2a_javac" ]; then
    JAVA_HOME=$(cd "$(dirname "$s2a_javac")/.." && pwd -P); export JAVA_HOME PATH="$JAVA_HOME/bin:$PATH"
fi
# The platform gate installs this helper; direct test.sh keeps original streams.
source "$android_dir/tools/gate_step.sh"
# 直接运行（不经 android/gate.sh）也一样跑完全部再汇总（12-12：直接跑 test.sh 时一步红就停、后面整套都没跑到，判据一直是空的——
#   鸿蒙那份第一步诊断包写入器一条红挡住了其后全部单测）。门禁里 gate.sh 已经开过摘要目录，这里不重复开。
#   收尾顺序：先等并行子步、删输出目录，再由 s2a_gate_finish 列出所有红步并按第一个红的退出码返回。S2A_GATE_STOP_FIRST=1 照旧遇红即停。
if [ -z "${S2A_GATE_SUMMARY_FILE:-}" ]; then
    s2a_gate_init
    trap 'rc=$?; ! type s2a_gate_par_wait > /dev/null 2>&1 || s2a_gate_par_wait; rm -rf "$out"; s2a_gate_finish "$rc"' EXIT
fi
# 子项键（GATE_ONLY=<键…> 只跑这些键的步；门禁里每步都要在表里登记，见 android/tools/gate_keys.tsv）
s2a_gate_keys_init "$android_dir/tools/gate_keys.tsv" || exit 1
# 子步并行（12-12，gate_step.sh s2a_gate_par_*）：replay 键的子步互不依赖（变异测试各写 build/<名>-mutations 或临时目录，同一脚本两遍排同道），
#   只跑这些键时后台并行。并发 = min(门禁领到的核 GATE2_PAR, 硬上限 8, 可用内存一半 ÷ 单个子步峰值 S2A_GATE_PAR_PEAK_MB)。
#   峰值 400 MB：12-12 门禁 Linux 机单进程逐个实测 36 步，最大 324 MB（present_tc / present_cpatch_mutation_test），留约两成余量；新子步更吃内存要同笔改这里
export S2A_GATE_PAR_KEYS=replay
S2A_GATE_PAR_N=$(s2a_gate_par_n "${GATE2_PAR:-1}" "${S2A_GATE_PAR_MAX:-8}" "${S2A_GATE_PAR_PEAK_MB:-400}")
# 只跑 replay 键时（门禁拆的子步）：编译依赖采集包装进 PATH 最前、CC 指它（android/tools/ccdeps/cc），每次编译的 .d 写 build/ccdeps，
#   门禁 step.sh 收进实读、补学进 replay 键（replay 的声明只有子步脚本与脚手架，见 android/tools/gate_keys.py DEPS_KEYS）。CC 是别的编译器路径就不换
if [ "${GATE_ONLY:-}" = replay ]; then
    export S2A_CCDEPS_DIR="$repo_dir/build/ccdeps"
    rm -rf "$S2A_CCDEPS_DIR"; mkdir -p "$S2A_CCDEPS_DIR"
    case ${CC:-cc} in cc|clang|gcc) export CC="$android_dir/tools/ccdeps/${CC:-cc}";; esac
    export PATH="$android_dir/tools/ccdeps:$PATH"
fi
# Audio focus policy: lifecycle, denial and late callbacks without Android hardware.
s2a_gate_step mkdir -p "$out/java"
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/AudioFocusPolicy.java" \
    "$android_dir/tests/AudioFocusPolicyTest.java"
s2a_gate_step java -ea -cp "$out/java" org.s2arm.android.AudioFocusPolicyTest
# Private files documents provider: path resolution, hidden keys/ and symlink escape (same java.nio code the device provider uses).
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/PrivateFilesAccess.java" \
    "$android_dir/tests/PrivateFilesAccessTest.java"
s2a_gate_step java -ea -cp "$out/java" org.s2arm.android.PrivateFilesAccessTest
# 游戏内返回键防误触状态机（2 秒窗口 / 边界 / 超时重武装 / reset / 时钟回拨保护）
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/BackExitGuard.java" \
    "$android_dir/tests/BackExitGuardTest.java"
s2a_gate_step java -ea -cp "$out/java" org.s2arm.android.BackExitGuardTest
# Diagnostic archive preflight: synthetic names and sizes only; never reads logs.
s2a_gate_step bash "$android_dir/tests/diagnostics/run.sh"
# Capacity selection is shared by the production Android host implementation.
s2a_gate_step "${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror "$android_dir/tests/capacity/policy_test.cpp" -o "$out/capacity-policy-test"
s2a_gate_step "$out/capacity-policy-test"
# OpenGL 客体判定（Android 直连无 GL 前端 → 自动改走通用 GPU 路径）：合成平坦模块映像，10 例（NVN / SDL-NVN / rule1 / rule2 /
#   glad 字串 / 冲突 / NvMM 例外 / Vulkan / 截短 / 跨扫描块边界），不读真实游戏文件。
s2a_gate_step "${CC:-cc}" -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -I "$repo_dir/runtime/src" "$android_dir/tests/guest_gl_test.c" "$repo_dir/runtime/src/guest_gl.c" -o "$out/guest-gl-test"
s2a_gate_step "$out/guest-gl-test" "$android_dir/tests/vk_guest_cases.tsv"
# GLES 直通层装载入口（graphics/nvn/gfx/gles，安卓 / 鸿蒙共用；名字规则与空实现与苹果共用 gl_names.c）：假宿主 20 项，不要 GPU。
#   EGL 层 / 差异层是弱引用，单测里不链 = 「没链」分支（ELF 弱未定义为 0；macOS 链接器要放行，参数按源码弱声明推出）
gles_undef=(); [ "$(uname)" = Darwin ] && read -r -a gles_undef <<< "$(python3 "$repo_dir/tools/weak_link_decl.py" flags glestest)"   # 放行集由 tools/weak_link_decl.py 按源码弱声明推出
s2a_gate_step "${CC:-cc}" -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror "$repo_dir/graphics/nvn/gfx/gles/tests/t_gles_entry.c" "$repo_dir/graphics/nvn/gfx/gles/gles_entry.c" "$repo_dir/graphics/nvn/gfx/gl/gl_names.c" -lpthread "${gles_undef[@]}" -o "$out/gles-entry-test"
s2a_gate_step "$out/gles-entry-test"
# GLES 直通层 EGL 层（gles_egl.c：游戏面 pbuffer → 原生缓冲 → 上屏器外部图入口）：假 EGL / GLES / 上屏器，两档各跑一遍——
#   有原生栅栏扩展（sync fd）与没有（退路：交出前 glFinish、复用前主机等完成 fd）
s2a_gate_step "${CC:-cc}" -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -I "$repo_dir/graphics/nvn/gfx/nvn" -I "$repo_dir/graphics/nvn/gfx/nvn/include" -I "$repo_dir/graphics/nvn/replay" "$repo_dir/graphics/nvn/gfx/gles/tests/t_gles_egl.c" "$repo_dir/graphics/nvn/gfx/gles/gles_egl.c" "$repo_dir/graphics/nvn/gfx/gles/gles_entry.c" "$repo_dir/graphics/nvn/gfx/gl/gl_names.c" -lpthread -lm "${gles_undef[@]}" -o "$out/gles-egl-test"
s2a_gate_step "$out/gles-egl-test"
s2a_gate_step "$out/gles-egl-test" nofence
s2a_gate_step bash "$android_dir/tests/cf_dictionary_test.sh"
# 模拟机型档（tests/vk/sim_tiers.sh）每次运行的独立检出：两份并行互不覆盖产物（不要 Vulkan）
s2a_gate_step bash "$android_dir/tests/vk/sim_tree_test.sh"
# 模拟机型档各片合起来恰好是「基线 + 全部档」×「主套件 + 全部独立夹具」（不要 Vulkan）
s2a_gate_step bash "$android_dir/tests/vk/sim_shard_test.sh"
# Linux 专项验证真实亲和、继承及音频路径；macOS 由 Linux 门禁执行。
if [ "$(uname -s)" = Linux ]; then
    s2a_gate_step bash "$android_dir/tests/capacity/run_linux.sh" "$out/capacity"
fi
s2a_gate_step bash android/cs/video/tests/run.sh
# T117: production scratch leases and MemoryOwner fallback, CPU-only / offline.
s2a_gate_step bash "$android_dir/core-link/runtime-tests/buffer-scratch/run.sh"
# Buffer 正常上传读取（生产 Buffer.SyncAction → LoadRegion → SetData → Memmove，Mac VM 原生夹具；只在 macOS 跑，11-01 #894 接线）
s2a_gate_step bash "$android_dir/core-link/runtime-tests/buffer-read/run.sh"
# 原生 provider 归属与可选导出（显式绑定 / 苹果老入口共 11 个隔离进程，含补时两导出同一查找口径；11-01 #894 接线）
s2a_gate_step bash "$android_dir/core-link/provider-tests/run.sh"
# 两级回放队列（nvk_dq；宿主，真队列 + 真录制线程 + 记录桩）：多生产者序列 / 环回绕 / 背压 / 跨线程清空 / 两条线程同时清空 / 运行时开关；
# TSan 零报告；六种变异（没写完就发布、清空不等、不等环里有地方、环尾长度写错、先报已读、抹掉别人的「在等」标记）都必须红在预期阶段。
# 队列用 pthread 自旋锁（苹果系统没有）：只在 Linux 上跑，macOS 由 Linux 门禁执行。
if [ "$(uname -s)" = Linux ]; then
    s2a_gate_step bash "$android_dir/tests/run_dq_queue.sh"
fi
# 游戏档（nvk_game_profile，plat_nvn.c 用 <link.h> 的 dl_iterate_phdr 认模块）：macOS 没有 <link.h>，只在 Linux 上跑
if [ "$(uname -s)" = Linux ]; then
    s2a_gate_step "$PY" "$android_dir/tests/nvk_game_profile_test.py"
fi
# 描述符写入初始化（宿主）：三路描述符必须整结构清零、dstArrayElement=0；「漏字段」反例必须被抓到。
# 曾经漏填 dstArrayElement，真机第一笔 draw 就把 Adreno 驱动写崩。
s2a_gate_step bash "$android_dir/tools/nvn_vk_desc_write_test.sh"
# 反馈快照池复用/淘汰判据：在途帧的槽不可复用、不可淘汰；完成证明到手后才可复用。
s2a_gate_step bash "$android_dir/tools/nvn_vk_snap_pool_test.sh"
# 描述符 set 帧内复用：命中条件必须严格（不同 offset/range、布局/池代际变化、跨帧、哈希碰撞都不命中）。
s2a_gate_step bash "$android_dir/tools/nvn_vk_desc_cache_test.sh"
# 纹理子分配：块归属（释放 B 不能回填到 A）、对齐（512 请求不能返回 256）、切分余量、跨块不串、满块失败。
# 第一版生产代码在这里错过：先搬末条覆盖本条、再读本条偏移 → 两张在用的纹理落到同一段内存。
s2a_gate_step bash "$android_dir/tools/nvn_vk_tex_suballoc_test.sh"
# AAudio 省电模式（deep_buffer 路由 + 回退 + 缓冲钳位）：固定省电、失败回退低延迟、用途恒为 GAME、容量上限校验。
s2a_gate_step bash "$android_dir/tests/aaudio_power_save_test.sh"
# 程序结果里 bindings 超出容量必须准确失败（F1：绝不静默截断）；含撤守卫的反例说明。
s2a_gate_step bash "$android_dir/tools/nvn_vk_program_binding_cap.sh"
s2a_gate_step bash "$android_dir/tools/vk_poolahb_alias_test.sh"
# 直连逐帧帧时间（宿主，确定性）：环形语义、丢弃/计数可见、分片转储字节级核回。
s2a_gate_step bash "$android_dir/tools/nvn_vk_frame_log_test.sh"
# WSI actual-present diagnostics: NDK declarations, partial batches and generation isolation.
s2a_gate_step bash "$android_dir/tests/nvk_shown_timing_test.sh"
# WSI preTransform (4 corners x 4 orientations, scissor, selection, and shader parity).
s2a_gate_step bash "$android_dir/tests/nvk_wsi_prerot_test.sh"
# 上屏放大选择（android/tools/nvk_wsi_easu_select_test.sh：生产选择 / 合成函数原样抽出来编、Vulkan 命令用替身）：
#   画质提升 → 模式（Bilinear / Nearest / Easu / Fsr / XEngine / 无效值）、FSR / XEngine 的回落与预旋转改走 EASU，带 8 个变异体负对照
s2a_gate_step sh "$android_dir/tools/nvk_wsi_easu_select_test.sh"
# 设备 / 实例扩展查询：枚举失败（能力未知、报红）与确实不支持分开；VK_INCOMPLETE 重取。
s2a_gate_step bash "$android_dir/tests/vk_dev_ext_test.sh"
# 支持范围下限：GPU 只支持 Vulkan 1.0（物理设备 apiVersion < 1.1）具名拒绝，原因短语与外壳 PlayerError 一致；3 个负对照。
s2a_gate_step bash "$android_dir/tests/vk_api_floor_test.sh"
s2a_gate_step bash "$android_dir/tests/npdm_selfcheck_test.sh"
# 安卓 / 鸿蒙地址窗口保留（vawin_android.inc）：75 GiB 一次成、保留不到退 72 GiB、都不到不持有；整块在 2^39 以下、trim 后尾部按实际保留算。
#   读 /proc/self/maps、macOS 不按提示地址放大块：只在 Linux 上跑，macOS 由 Linux 门禁执行
if [ "$(uname -s)" = Linux ]; then
    s2a_gate_step bash "$android_dir/tests/win_reserve_test.sh"
fi
# 整台设备能力形态档（#1749 只看能力）：每份设备档案（tests/devprofiles/*.json：Adreno、Mali、Vulkan 1.1 保守档）下各跑一遍建设备 /
#   caps JSON / 几何着色器路径 / 数组层夹取缺省 / 设备事实落盘，生成的档案与档案文件逐字段比、再当形态档回读一遍；两台真机档另与
#   devices/*.json 逐项比；「能力判断改坏」与「设备事实漏记」的负对照必须红在对应档（宿主 cc + 假驱动，约 12 秒）
s2a_gate_step bash "$android_dir/tests/caps_shape/run.sh"
# 设备档案白名单校验与导出工具（#1749 M0）：正反例、隐私负对照（白名单外的键必红）、诊断包 / run-as 两条取法（adb 替身，约 2 秒）
s2a_gate_step bash "$android_dir/tests/devprofiles/lint_test.sh"
# 调试开关读数的线程内缓存（宿主，确定性）：命中 / 过期 / 缺省 / 名字比较 / 名字上限，7 个负对照。
s2a_gate_step bash "$android_dir/tests/nvk_flag_cache_test.sh"
# 自定义边框色就近取内置三档（宿主，确定性）：没有 VK_EXT_custom_border_color 时浮点 / 整数各取最近一档。
s2a_gate_step bash "$android_dir/tests/nvk_border_nearest_test.sh"
s2a_gate_step bash "$android_dir/tests/nvk_pass_dep_test.sh"
s2a_gate_step bash "$android_dir/tests/nvk_pass_dep_wrap_test.sh"
s2a_gate_step bash "$android_dir/tools/generic_frame_trace_test.sh"
# #48 A5（宿主，确定性）：BatteryManager 净放电换算与不可用状态、采样器停采/迟到回调/读数开关。
s2a_gate_step bash "$android_dir/tools/system_power_test.sh"
# #48 A3+A4（宿主，确定性）：Surface.setFrameRate 投票边界（去重/未知清票/API<30）、
# 轮询接线（周期→票、省电档→cap、开关、停后迟到回调不采）、生产 present_period 的封顶与登记。
s2a_gate_step bash "$android_dir/tools/frame_rate_vote_test.sh"
s2a_gate_step bash "$android_dir/tools/system_tuning_test.sh"
# #48 P8（宿主，确定性）：热状态映射与 dm_thermal_now / dm_low_power_now 强定义、采样器起停 / 只在变化时推。
s2a_gate_step bash "$android_dir/tools/power_state_test.sh"
# 转储解析器（宿主，确定性）：分片拼回/完整性拒绝、全窗统计、与 16 帧聚合行对拍、C→python 对拍。
s2a_gate_step "$PY" "$android_dir/tests/direct_framelog_test.py"
# 设备锁与起局最小闭环（宿主，确定性；adb 替身不起真机）：锁并发/失效/留置、还原失败保留锁、
# 局目录被 tools/quality_check.py 安卓分支判读。
s2a_gate_step "$PY" "$android_dir/tests/device_lock_test.py"
s2a_gate_step "$PY" "$android_dir/tests/run_game_test.py"
# run_game_test 的用例收场后不留临时目录（通过 / 失败 / setUp 中途出错三种收场）。
s2a_gate_step "$PY" "$android_dir/tests/run_game_tmp_cleanup_test.py"
s2a_gate_step "$PY" "$android_dir/tests/direct_game_mode_test.py"
# 宽画布：TextureBuilder 的 Size1D / 2D / 3D 与 SetWidth 同口径（取真实 hle_nvn.c 函数体，宿主编译运行）
s2a_gate_step "$PY" "$android_dir/tests/nvn_wide_builder_test.py"
# 程序创建信号接线（宿主，只预处理）：ProgramSetShaders 在安卓 / 鸿蒙 / 苹果都调 nvn_be_pair_prefetch（规范预热按程序创建提前建）。
s2a_gate_step "$PY" "$android_dir/tests/pair_prefetch_signal_test.py"
# 通用模式编译事件：原生文件生成、丢弃负控及读取器完整性校验。
s2a_gate_step "$PY" "$android_dir/tests/generic_compile_events_test.py"
s2a_gate_step "$PY" "$android_dir/tests/compile_events_reader_test.py"
s2a_gate_step "$PY" "$android_dir/tests/direct_trace_test.py"
# CMake 挑选规则的宿主单测（假 cmake，可移植，始终跑）
s2a_gate_step bash "$android_dir/tools/cmake_pick_test.sh"
# S2A_TEST_NO_NATIVE 只跳过宿主 ctest 阶段；可移植改写器矩阵始终执行。
# 非 Linux 宿主：CMakeLists 按 CMAKE_SYSTEM_NAME 门掉 Linux 专属 API 的目标
# （memory.c 的 mremap；guest_signal.c 的 SIGRTMIN/sigcontext.h/ucontext；
# host_android.c 的 eventfd；wsi_lease.c 的 pthread_condattr_setclock；
# direct/selection.c 的 getrandom；tsd.c 与 module_test.c 的 /proc/self/maps），
# 这里显式登记未测项，不静默当绿。
if [ -z "${S2A_TEST_NO_NATIVE:-}" ]; then
    s2a_cmake_pick || { s2a_gate_note "【红】安卓宿主测试找不到 CMake（见上一行）"; exit 1; }
    echo "CMake：${S2A_CMAKE}（${S2A_CMAKE_FROM}）；ctest：$S2A_CTEST"
    cmake_bin=$S2A_CMAKE
    # 原生段的子测试有的自己按 PATH 找 cmake（core-link/test_audit.py）：只给 CMake 这三步、只多 cmake / ctest
    #   两个名字（垫片目录）。不把选中目录整个提前、也不改后面各步的 PATH——它可能是 /usr/bin，会换掉 JDK 17 / venv
    s2a_cmake_shim "$out/cmake-shim" || exit 1
    cmake_env=(env "PATH=$out/cmake-shim:$PATH")
    s2a_gate_step "${cmake_env[@]}" "$cmake_bin" -S "$android_dir" -B "$out" -DCMAKE_BUILD_TYPE=Debug
    s2a_gate_step "${cmake_env[@]}" "$cmake_bin" --build "$out" --parallel 2
    s2a_gate_step "${cmake_env[@]}" "$cmake_bin" -E chdir "$out" "$S2A_CTEST" --output-on-failure --timeout 30
    [ "$(uname -s)" = Linux ] ||
        s2a_gate_note "未测：android_memory / android_plat（mremap）、android_guest_signal（SIGRTMIN）、android_host_android（eventfd）、android_wsi_lease（pthread_condattr_setclock）、android_direct_selection（getrandom）、android_tsd / android_module（/proc/self/maps）需 Linux"
fi
s2a_gate_step "$PY" "$android_dir/tests/ldn_settings_test.py"
s2a_gate_step "$PY" "$android_dir/tests/ldn_dialog_test.py"
# 游戏库「社区补丁…」安卓这一层（#528 第 13 项）：起局快照、:game 进程设 S2A_CPATCH_ON（只设一次、没选过不动）、开关写回、读表路径、接线；负对照 5 处
s2a_gate_step "$PY" "$android_dir/tests/community_patch_settings_test.py"
# 仓内随码的社区补丁索引（android/cpatch/gfx）：有本款的行才加进索引目录、S2A_CPATCH=none 不打、走同一个 cpatch scan；负对照 2 处
s2a_gate_step "$PY" "$android_dir/tests/builtin_cpatch_test.py"
s2a_gate_step "$PY" "$android_dir/tests/debug_environment_test.py"
s2a_gate_step "$PY" "$android_dir/tests/debug_gate_test.py"
# 通用层零专用配置（#1357）：native / gfx 源码不得出现具体游戏包名
s2a_gate_step "$PY" "$android_dir/tests/common_layer_no_package_test.py"
s2a_gate_step mkdir -p "$out/java"
s2a_gate_step javac -encoding UTF-8 -Xlint:all -Werror -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/LanDiscoverySession.java" \
    "$android_dir/tests/LanDiscoverySessionTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.LanDiscoverySessionTest
s2a_gate_step "$PY" "$android_dir/tests/lan_discovery_browser_test.py"
s2a_gate_step "$PY" "$android_dir/tests/lan_discovery_publisher_test.py"
s2a_gate_step "$PY" "$android_dir/tests/lan_discovery_jni_test.py"
s2a_gate_step "$PY" "$android_dir/tests/lan_discovery_provider_test.py"
# Pure screenshot pixel contract uses the same JDK 17; no SDK/native/Skia dependency.
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/CapturePixels.java" \
    "$android_dir/tests/capture/CapturePixelsTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.CapturePixelsTest
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/ThreadedRendererConfig.java" \
    "$android_dir/tests/ThreadedRendererConfigTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.ThreadedRendererConfigTest
# 「画质提升」外壳逐档：选项 → S2A_SCALING_FILTER、旧高画质偏好迁移、六种语言文案与 iOS 同名项一致（#3413）
s2a_gate_step javac -encoding UTF-8 -Xlint:all -Werror -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/ScalingFilter.java" \
    "$android_dir/tests/ScalingFilterTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.ScalingFilterTest "$android_dir/app/src/main/res" "$android_dir/../ios/l10n"
# Exercise the production keyboard lifecycle against a controllable host UI.
s2a_gate_step mkdir -p "$out/host-keyboard"
s2a_gate_step javac -encoding UTF-8 -d "$out/host-keyboard" \
    "$android_dir"/tests/host_keyboard_stubs/android/{app,os,text,view,widget,util}/*.java \
    "$android_dir"/tests/host_keyboard_stubs/org/{json,s2arm/android}/*.java \
    "$android_dir/app/src/main/java/org/s2arm/android/HostKeyboard.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/LegacyTextInput.java" \
    "$android_dir/tests/HostKeyboardLifecycleTest.java" \
    "$android_dir/tests/LegacyTextInputTest.java"
s2a_gate_step java -cp "$out/host-keyboard" org.s2arm.android.HostKeyboardLifecycleTest
s2a_gate_step java -cp "$out/host-keyboard" org.s2arm.android.LegacyTextInputTest
# #1456 capprobe：判定合同 + 缓存编排（known-bad / inconclusive 固化 / runtime-lost 回写 / 保留上限）。
# CapProbe 引用 NativeBridge，宿主编译用 tests/stubs 里的替身。
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/tests/stubs/org/s2arm/android/NativeBridge.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/CapProbeVerdict.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/CapProbe.java" \
    "$android_dir/tests/CapProbeVerdictTest.java" \
    "$android_dir/tests/CapProbeStoreTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.CapProbeVerdictTest
s2a_gate_step java -cp "$out/java" org.s2arm.android.CapProbeStoreTest
# 设备端出包的 glibc 执行层（宿主 JDK，无设备）：PackEnv 路径 / 变量 / 缺文件报全；GlibcProcess 的跳板 argv、继承 LD_* 清理、
#   假 linker 脚本真起进程（逐行回调、退出码），假 /proc 认顶层并按进程组（跳板 setsid）先停再杀。AndroidSignals 用 android.system，不在这里编
#   PackPayload / Tar：宿主 tar 两种格式的环境包解包、越界负对照、戳记与重建（修补按序、出错不写戳记）、guest 变量
s2a_gate_step javac -encoding UTF-8 -Xlint:all -Werror -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/pack/PackEnv.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/pack/ProcTree.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/pack/GlibcProcess.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/pack/Tar.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/pack/PackPayload.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/Streams.java" \
    "$android_dir/tests/stubs/android/os/Build.java" \
    "$android_dir/tests/pack/PackEnvTest.java" \
    "$android_dir/tests/pack/GlibcProcessTest.java" \
    "$android_dir/tests/pack/PackPayloadTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.pack.PackEnvTest
s2a_gate_step java -cp "$out/java" org.s2arm.android.pack.GlibcProcessTest
s2a_gate_step java -cp "$out/java" org.s2arm.android.pack.PackPayloadTest
# 出包 execve 垫片的改写判定（include 垫片源码，最终 exec / spawn 换成记录桩）：bionic 目标剥掉 glibc 预载原样 exec，
#   glibc 目标照旧走跳板，静态 ELF / 没设 S2A_LDSO 不动。垫片只在 glibc 上编得过：只在 Linux 跑，macOS 由 Linux 门禁执行
if [ "$(uname -s)" = Linux ]; then
    s2a_gate_step "${CC:-cc}" -std=gnu11 -Wall -Wextra -Werror "$android_dir/tests/execld_shim_test.c" -o "$out/execld-shim-test" -ldl
    s2a_gate_step "$out/execld-shim-test"
    # 手机出包原地读：原件按路径打不开、只有 App 交下来的描述符时，垫片把只读 open / stat / access 改走描述符（含负对照）
    s2a_gate_step python3 "$android_dir/tests/execld_srcfd_test.py"
fi
# #1456 capprobe 进程模型（宿主，无设备）：父进程另一线程持锁跑探测，posix_spawn
# 经系统 linker 起的助手仍在限时内出合同行；同场景下 fork 出的子进程拿不到锁
# 必卡死（负对照，对应门检反馈）。fake linker 断言 exec 目标=linker、argv[1]
# 为「apk!/<entry>」包内 spec（#1482 owner 判据 b）。
s2a_gate_step "${CC:-cc}" -std=gnu11 -Wall -Wextra -Werror \
    "$android_dir/tests/capprobe_fake_helper.c" -o "$out/capprobe-fake-helper"
s2a_gate_step "${CC:-cc}" -std=gnu11 -Wall -Wextra -Werror \
    "$android_dir/tests/capprobe_fake_linker.c" -o "$out/capprobe-fake-linker"
s2a_gate_step "${CC:-cc}" -std=gnu11 -Wall -Wextra -Werror -I "$android_dir/native/capprobe" \
    "$android_dir/tests/capprobe_spawn_test.c" "$android_dir/native/capprobe/capprobe_host.c" \
    -o "$out/capprobe-spawn-test" -lpthread
s2a_gate_step bash -c '
    mkdir -p "'"$out"'/fakeapk/lib/arm64-v8a" &&
    cp "'"$out"'/capprobe-fake-helper" "'"$out"'/fakeapk/lib/arm64-v8a/libs2a_capprobe.so"'
s2a_gate_step env "CAPPROBE_FAKE_APK=$out/fakeapk" "CAPPROBE_FAKE_LINKER=$out/capprobe-fake-linker" \
    "$out/capprobe-spawn-test"
# #1482 GS 路径决策 + debug.s2a.gs_path 强制开关：两变体——debug 变体带
# S2A_ANDROID_DEBUG_ENV（两道门都活，开关生效），release 变体没有（编译期
# 门死，开关不生效）。属性表与 logcat 由测试桩出，门是真门。
s2a_gate_step "${CC:-cc}" -std=gnu11 -Wall -Wextra -Werror -D__ANDROID__ \
    -DS2A_ANDROID_DEBUG_ENV -I "$android_dir/tests/hostvk" \
    "$android_dir/tests/gs_path_test.c" "$android_dir/native/direct/gs_path.c" \
    "$android_dir/native/capprobe/capprobe_host.c" \
    -o "$out/gs-path-test-debug" -lpthread
s2a_gate_step "${CC:-cc}" -std=gnu11 -Wall -Wextra -Werror -D__ANDROID__ \
    -I "$android_dir/tests/hostvk" \
    "$android_dir/tests/gs_path_test.c" "$android_dir/native/direct/gs_path.c" \
    "$android_dir/native/capprobe/capprobe_host.c" \
    -o "$out/gs-path-test-release" -lpthread
s2a_gate_step "$out/gs-path-test-debug"
s2a_gate_step "$out/gs-path-test-release"
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/GamepadState.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/PadFace.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/PadSlots.java" \
    "$android_dir/tests/GamepadStateTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.GamepadStateTest
# 手动分配玩家（#3180）：顺序表 / 去重 / 上限 / 序列化往返 + PadSlots 固定槽绑定
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/PadOrder.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/PadSlots.java" \
    "$android_dir/tests/PadOrderTest.java"
s2a_gate_step java -ea -cp "$out/java" org.s2arm.android.PadOrderTest
# 手柄四键布局（PadFace，#528 第 10 项）：预设同 Mac、改键对调、位置、文案对 Mac l10n；逐值对共用头 s2a_pad_face.h（C 程序当参照，含负对照）
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/PadFace.java" \
    "$android_dir/tests/PadFaceTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.PadFaceTest "$android_dir/app/src/main/res" "$android_dir/../launchers/macos/frontend/l10n"
s2a_gate_step "$PY" "$android_dir/tests/pad_face_reference_test.py"
# Vulkan 款直连三态（#274）：intent 取值、缺省不是手动直连、与 native direct_choice.h 同值
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/VulkanDirectChoice.java" \
    "$android_dir/tests/VulkanDirectChoiceTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.VulkanDirectChoiceTest "$android_dir/native/direct_choice.h"
s2a_gate_step bash "$android_dir/tests/exit_order_test.sh"
# 面板 / 游戏内返回键（12-05）：游戏库面板返回 / 「✕ 关闭」/ 遮罩同一入口收起并注销回调；编辑按键时返回只取消编辑；两页清单都声明返回回调
s2a_gate_step "$PY" "$android_dir/tests/panel_back_test.py"
# 存档原子态（#961）：缺服务层出口时轮询答「未知」（负数、红一次），Java 不当原因位提示；各带一个回退负对照。
s2a_gate_step bash "$android_dir/tests/save_atomic_poll_test.sh" "$out/save-atomic-poll"
s2a_gate_step "$PY" "$android_dir/tests/save_atomic_probe_test.py" --out "$out/save-atomic-probe"
# A0 端到端（合成包 → 改写器 → stage_a0 → current.json → 契约校验 → BootContract）：要 lz4 / capstone（用门禁同一个 ${PY}）+ JDK
PY="$PY" s2a_gate_step bash "$android_dir/tests/stage_a0_test.sh"
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/GameTouch.java" \
    "$android_dir/tests/GameTouchTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.GameTouchTest
s2a_gate_step javac -encoding UTF-8 -d "$out/java" -cp "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/ThreadedRendererConfig.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/Json.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/TouchLayout.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/TouchPad.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/TouchLayoutStore.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/TouchBehavior.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/HudRule.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/TouchRouting.java" \
    "$android_dir/tests/TouchPadTest.java" \
    "$android_dir/tests/TouchPadDpadEdgeTest.java" \
    "$android_dir/tests/TouchRoutingTest.java" \
    "$android_dir/tests/TouchBehaviorTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.TouchPadTest "$repo_dir/ios/layouts/classic-reference.json" \
    "$android_dir/app/src/main/assets"
s2a_gate_step java -cp "$out/java" org.s2arm.android.TouchPadDpadEdgeTest
s2a_gate_step java -cp "$out/java" org.s2arm.android.TouchRoutingTest
# 预设触屏行为（预设 JSON 的 behavior：浮动 / 满推 / 脉冲摇杆、最短按住、分页、画面小块判据）：按声明算的期望值，不按款
s2a_gate_step java -cp "$out/java" org.s2arm.android.TouchBehaviorTest "$android_dir/app/src/main/assets" \
    "$repo_dir/ios/layouts/classic-reference.json"
# 触屏菜单文案：英文默认和 values-zh 必须成对，MainActivity 不再硬编码（#528 第 11 项）
s2a_gate_step "$PY" "$android_dir/tests/touch_strings_test.py"
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/Json.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/BootContract.java" \
    "$android_dir/tests/BootContractTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.BootContractTest
# 出包版本 / 运行版本两行（12-03，同 iOS launchctx.c s2a_version_lines 原文；诊断卡头认这两行）
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/RunVersion.java" \
    "$android_dir/tests/RunVersionTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.RunVersionTest
# B6-1 F01 data/editor model: reads the existing iOS reference; no SDK or device evidence.
s2a_gate_step "$PY" "$android_dir/tests/strings_translation_test.py"
s2a_gate_step "$PY" "$android_dir/tests/touch_layout_model_test.py"
# 触屏外观（尺寸 / 透明度的模型与接线，含两条负对照）：之前没有门禁入口（11-20 android/gate.sh 接回时 test_wired 查出）
s2a_gate_step "$PY" "$android_dir/tests/touch_appearance_model_test.py"
s2a_gate_step "$PY" "$android_dir/tests/touch_appearance_wiring_test.py"
s2a_gate_step javac -encoding UTF-8 -d "$out/java" -cp "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/BootSpec.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/ProcessBirth.java" \
    "$android_dir/tests/BootSpecTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.BootSpecTest "$out/boot-spec"
s2a_gate_step javac -encoding UTF-8 -d "$out/java" -cp "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/RuntimeLibrary.java" \
    "$android_dir/tests/JniAbiFixture.java" \
    "$android_dir/tests/RuntimeLibraryTest.java"
# The JNI ABI hash from source (native/jni_abi.py, baked into the library) must equal the reflection one.
s2a_gate_step java -cp "$out/java" org.s2arm.android.RuntimeLibraryTest \
    "$("$PY" "$android_dir/native/jni_abi.py" "$android_dir/tests/JniAbiFixture.java" | tail -1)"
s2a_gate_step "$PY" "$android_dir/native/jni_abi.py" "$android_dir/app/src/main/java/org/s2arm/android/NativeBridge.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/TouchInputBridge.java" > /dev/null
# Compile the actual Android host-field adapter with a frozen HostApi fixture.
s2a_gate_step "${CC:-cc}" -std=gnu11 -DS2A_UNIT_TEST -DS2A_HOST_FIELDS_ONLY -I "$repo_dir/runtime/include" \
    "$android_dir/tests/host_fields_test.c" "$android_dir/native/plat_android.c" -o "$out/host-fields-test"
s2a_gate_step "$out/host-fields-test"
# 测试宿主日志一行一次写出（android/tests/s2a_test_log.h，各 Vulkan 夹具宿主的 nvn_plat_log 用它）：两线程同管道逐行不劈、按本平台 PIPE_BUF（Linux 4096、macOS 512）截断在字边界；
# 负对照：长行分两次 write（stderr 无缓冲时 fprintf 劈长行就是这样，12-18 main android-vk 偶发红的成因）→ ① 必红
s2a_gate_step "${CC:-cc}" -std=gnu11 -Wall -Wextra -Werror -pthread "$android_dir/tests/s2a_test_log_test.c" -o "$out/s2a-test-log-test"
s2a_gate_step "$out/s2a-test-log-test"
s2a_gate_step "${CC:-cc}" -std=gnu11 -Wall -Wextra -Werror -pthread -DS2A_TEST_LOG_NEG "$android_dir/tests/s2a_test_log_test.c" -o "$out/s2a-test-log-neg"
s2a_gate_step bash -c '"$1" > "$1.log" 2>&1; rc=$?; if [ $rc = 1 ] && grep -q "FAIL ① 被劈开的行" "$1.log"; then echo "负对照 s2a-test-log-neg：如期红（$(grep -c FAIL "$1.log") 项）"; else echo "【红】负对照 s2a-test-log-neg 没红（rc=${rc}）：fprintf 长行竟没被劈，① 的判据测不出劈行"; exit 1; fi' _ "$out/s2a-test-log-neg"
# NVN→Vulkan 格式映射纯函数：ASTC 全 14 尺寸 × UNORM/SRGB + 压缩块表，未知格式必须 UNDEFINED。
s2a_gate_step "${CC:-cc}" -std=gnu11 -Wall -Wextra -Werror \
    -I "$android_dir/native/nvn" -I "$repo_dir/graphics/nvn/gfx/nvn" -I "$repo_dir/graphics/nvn/gfx/nvn/include" \
    -I "$android_dir/tests/vkhost" -I "$repo_dir/graphics/nvn/third_party/vulkan-headers/include" \
    "$android_dir/tests/nvn_vk_format_test.c" "$android_dir/native/nvn/nvn_vk_format.c" -o "$out/nvn-vk-format-test"
s2a_gate_step "$out/nvn-vk-format-test"
# GPL 4 段局部缓存统计与回收：lookup / hit / miss / build_ns / evict / temp_fallback 与收工摘要/归零。
s2a_gate_step "${CC:-cc}" -std=gnu11 -Wall -Wextra -Werror \
    -I "$android_dir/native/nvn" -I "$repo_dir/graphics/nvn/gfx/nvn" -I "$repo_dir/graphics/nvn/gfx/nvn/include" \
    -I "$repo_dir/graphics/nvn/gfx/nvn/include" \
    -I "$repo_dir/graphics/nvn/replay" \
    -I "$repo_dir/graphics/nvn/third_party/vulkan-headers/include" \
    -I "$repo_dir/runtime/src" \
    "$android_dir/tests/vk_gpl_stats_test.c" "$repo_dir/runtime/src/s2a_sha256.c" -lpthread -o "$out/vk-gpl-stats-test"
s2a_gate_step "$out/vk-gpl-stats-test"
# GPL 并行成对预热（programs-v6 + TSV 对）：配对 release、Warm-2 marker 秒跳、blob 预算止损、大核并发聚类与有界 Stop。
s2a_gate_step "${CC:-cc}" -std=gnu11 -Wall -Wextra -Werror \
    -I "$android_dir/native" -I "$android_dir/native/nvn" -I "$android_dir/native/gfx_plat" \
    -I "$repo_dir/graphics/nvn/gfx/nvn" -I "$repo_dir/graphics/nvn/gfx/nvn/include" \
    -I "$repo_dir/graphics/nvn/replay" \
    -I "$repo_dir/graphics/nvn/third_party/vulkan-headers/include" \
    -I "$repo_dir/runtime/src" \
    "$android_dir/tests/nvk_gpl_warm_test.c" "$repo_dir/runtime/src/s2a_sha256.c" -lpthread -o "$out/nvk-gpl-warm-test"
s2a_gate_step "$out/nvk-gpl-warm-test"
# 同一用例的 ThreadSanitizer 实跑（头注第 4 条）+ 停池先销毁队列锁的负对照；没有能跑的 TSan 运行时就跳过
s2a_gate_step bash "$android_dir/tests/run_gpl_warm_tsan.sh"
# 时间戳待写队列的纯记账（不依赖 Vulkan）：帧序号 FIFO 退休 / 跨帧槽位环 / validBits 回绕。
s2a_gate_step "${CC:-cc}" -std=gnu11 -Wall -Wextra -Werror -I "$android_dir/native/nvn" \
    "$android_dir/tests/ts_queue_test.c" -o "$out/ts-queue-test"
s2a_gate_step "$out/ts-queue-test"
# 内部分辨率：「只按归一化坐标采样」证明里函数体字面量不当结果号（spirv_sampler_use.h s2a_spirv_lit_word）。
s2a_gate_step "${CC:-cc}" -std=gnu11 -Wall -Wextra -Werror -I "$android_dir/native/gfx_plat" \
    "$android_dir/tests/spirv_lit_word_test.c" -o "$out/spirv-lit-word-test"
s2a_gate_step "$out/spirv-lit-word-test"
# #653：逐报告时间戳校准纯数学（不建 Vulkan device，不替代真机/VVL 验证）。
s2a_gate_step "${CC:-cc}" -std=gnu11 -Wall -Wextra -Werror -I "$android_dir/native/nvn" \
    "$android_dir/tests/report_ts_test.c" -o "$out/report-ts-test"
s2a_gate_step "$out/report-ts-test"
# 两件套导入的解开一步（runtime/src/pack_apply.c s2a_s2arm_stage，与 iOS 共用解压 / tar / IMG 目录表）：夹具现造，不依赖 zstd 命令行
s2a_gate_step "${CC:-cc}" -std=gnu11 -D_GNU_SOURCE -Wall -Wextra -Werror -Wno-unused-parameter -DS2A_UNIT_TEST -I "$repo_dir/runtime/include" \
    "$android_dir/tests/s2arm_stage_test.c" "$repo_dir/runtime/src/pack_apply.c" -o "$out/s2arm-stage-test"
s2a_gate_step "$out/s2arm-stage-test"
# VM 夹具端点核对（宿主源码级，mac 也跑）：svc_*.c 新引用的 core 符号漏登记当场红，不等 Linux 真链
s2a_gate_step "$PY" "$android_dir/core-link/runtime-tests/vm/check_endpoints.py" --out "$out/vm-endpoints"
# 宽屏 screen_metrics 的宿主两步（screen-widen-test / widen-loader-test）11-01 挪进合入前层：tests/android_screen_host_test.sh
case "$(uname -s)" in
  Darwin) s2a_gate_step bash "$repo_dir/graphics/track/tests/drain_readflush/build_run.sh" "$out/drain-readflush" ;;
  Linux)
    s2a_gate_step "$PY" "$android_dir/native/runtime/tracking/tests/run.py" --out "$out/tracking-precise"
    s2a_gate_step "$PY" "$android_dir/core-link/runtime-tests/vm/run.py" --out "$out/vm-mirror" ;;

  *) s2a_gate_note "【红】unsupported host for READFLUSH precise regression"; exit 1 ;;
esac
s2a_gate_step "$PY" "$android_dir/tests/runtime_library_activity_test.py"
# #1474：LAUNCHER 无界面跳板——存活→:game task 回前台 / 无局→库页 / 恒 finish 不出 UI；负对照：恒走库页必须红。
s2a_gate_step "$PY" "$android_dir/tests/icon_entry_test.py"
# W6.0 全账解析：已知长帧/GPU 完成后读/present 四态/retained 负例，缺字段必须保持 unavailable。
s2a_gate_step "$PY" "$android_dir/tests/w6_account_test.py"
s2a_gate_step "$PY" "$android_dir/tests/native_bridge_load_test.py"
s2a_gate_step "$PY" "$android_dir/tests/jni_abi_test.py"
s2a_gate_step "$PY" "$android_dir/tests/dev_runtime_test.py"
s2a_gate_step "$PY" "$android_dir/tests/direct_batch_test.py"
s2a_gate_step "$PY" "$android_dir/tests/direct_prepare_test.py"
# 首局预热随包种子整理（android/tools/vk_warm_seed.py）：校验 / 配对 / 按程序身份滤管线 / 与来源先后无关；宿主读种子的用例在 nvk_warm_modules_test.sh
s2a_gate_step "$PY" "$android_dir/tests/vk_warm_seed_test.py"
# 出包时收种子进资源包（pack/targets/android/package.py warm_seed，Mac 与 Windows 编排同一个产出点）：index 追加行、indexSha256 重绑、没有来源 / 工具坏不挡出包
s2a_gate_step "$PY" "$android_dir/tests/pack_warm_seed_test.py"
# 普通程序（不带存储缓冲窗口）种子补件：真编译器端到端（真实请求 → 编译 → 调试采集 → 再编译 → 资源根种子）+ 补件各臂（关 / 开 / 别的 profile / 身份被改 / 摘要被改 / 文件缺失，只有「开且补件完好」免前台翻译）
s2a_gate_step "$PY" "$android_dir/tests/vk_warm_nowindow_test.py"
s2a_gate_step "$PY" "$android_dir/tests/host_link_test.py"   # 宿主单测链接闭包：自动补链 / 弱引用放行 / 无提供方点名红 / 替身优先
# 新回放层：真实图形/计算请求生产入口的贴图池容量、超限与调试读数。
s2a_gate_step "$PY" "$android_dir/tests/shader_key_fields_test.py"   # 着色器合并键用到装载参数的每个字段
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py"
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --fill-facts
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --graphics-epoch
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --graphics-epoch-mutants
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --graphics-canon
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --graphics-canon-mutants
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --binding-index
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --withdraw
# 事实复用放宽（#2166）：高槽直连事实不拆程序 / 请求开关依赖来源可复用；尾部事实判据、掩码越界、请求来源白名单、高槽句柄拦截、
#   开关（含关闭态 --fact-wide-off、生产缺省档 --fact-wide-default 各单独起进程）与命中计数各撤一处，对应用例必红
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --fact-wide-mutants
# 几何着色器走出包预编库的负对照（正例在上面无参那一步里单独起进程跑）：撤掉接线各一处，--gs-libpack 必红
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --gs-libpack-mutants
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --spv-override-mutants
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --tally-line-mutants
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --lib-fact-mutants
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --lib-mask-mutants
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --lp-output
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --lp-prepared
# 准备产物复用（#3036）：空常驻表短路 / 浮点写掩码拆分 / C1 核对 / 归一化 / UBO 句柄准入 / 独立贴图坐标各撤一处，对应断言必红
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --lp-prepared-mutants
# 计算程序出包预编库的非对齐闸负对照（#496085）：撤掉 state_ok 对 ckey 的生效，--cs-libpack 必红
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --cs-libpack-mutants
# 图形程序出包预编库的六条状态闸与读数（正例 --lp-gate 在上面无参那一步里单独起进程跑）：六条闸各撤一位、直方图两处累加 / 快照落位 / 并列顺序各改一处，--lp-gate 必红；
#   存储缓冲「非对齐」只看程序真用到的槽（用到的槽集合 / 逐阶段 / 逐槽 / 说不准退回旧口径 / 开关 / 快路摘要 / 三个读数）各改坏一处，同样必红
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --lp-gate-mutants
# 计算程序预热（清单记账 / 阶段 / 从缓存建 / 开关）与现场编译诊断事件（图形 / 计算）的负对照：各撤一处，对应断言必红
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --compute-warm-mutants
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --diag-mutants
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --link-refused-file
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --live-compile-default
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --live-compile-thread
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --live-compile-mutants
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --peek-live
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --peek-live-mutants
# 图形阶段存储图像（#999）：句柄字 72..86 偶 → 图像槽 / 表外·奇字·数组不猜 / 声明落程序记录；解析与声明各改坏一处，graphics_image_layout_test 必红
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --graphics-image-mutants
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --fu-reflection
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --rs-frag
# 计算程序装载：游戏 UBO 形态的类型 3 句柄进程序 usrc 表（#1594 片 10）：撤掉这一步、或对所有项都放，必红（真解析 + 生产 build_compute）
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --cs-ubo-sampler-mutants
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_pool_test.py" --ubo-len-mutants
# Workgroup 共享字节核算的宿主件：OpTypeFloat/Int 词数分校、位宽负控、无共享变量零计数
s2a_gate_step "${CC:-cc}" -std=c11 -Wall -Wextra -Werror -I "$android_dir/native/direct" -I "$repo_dir/graphics/third_party/spirv_cross" \
    "$android_dir/tests/t_spv_workgroup_bytes.c" -o "$out/spv-workgroup-bytes-test"
s2a_gate_step "$out/spv-workgroup-bytes-test"
# #1865 统一 SPIR-V 合规核对的宿主件：声明扫描 / 能力扩展需求表 / push 与 Workgroup 字节，合成模块逐类负控
s2a_gate_step "${CC:-cc}" -std=c11 -Wall -Wextra -Werror -I "$android_dir/native/direct" -I "$repo_dir/graphics/third_party/spirv_cross" \
    "$android_dir/tests/t_spv_compliance.c" -o "$out/spv-compliance-test"
s2a_gate_step "$out/spv-compliance-test"
# 片元 DepthReplacing NoContraction 改写宿主件：10 类浮点算术 + Fma / 非 DepthReplacing 零拷贝 / 整数与 FMax 不误标 / 畸形模块具名报错
s2a_gate_step "${CC:-cc}" -std=c11 -Wall -Wextra -Werror -I "$android_dir/native/direct" -I "$repo_dir/graphics/third_party/spirv_cross" \
    "$android_dir/tests/t_spv_fs_depth_precise.c" -o "$out/spv-fs-depth-precise-test"
s2a_gate_step "$out/spv-fs-depth-precise-test"
# SPIR-V 局部量提升：支配关系、逃逸、字面量、链式替换和损坏输入。
s2a_gate_step "${CC:-cc}" -std=c11 -Wall -Wextra -Werror -I "$android_dir/native/nvn" \
    "$android_dir/tests/nvn_vk_spirv_mem2reg_test.c" -o "$out/spv-mem2reg-test"
s2a_gate_step "$out/spv-mem2reg-test"
# Gather 子纹素偏移：二维与数组、层号和操作数保留、精度夹取、无 Gather 零分配与重复改写。
s2a_gate_step "${CC:-cc}" -std=c11 -Wall -Wextra -Werror -I "$android_dir/native/direct" \
    "$android_dir/tests/t_spv_gather_bias.c" -o "$out/spv-gather-bias-test"
s2a_gate_step "$out/spv-gather-bias-test"
# 整池数组改号进独立整池组（nvn_vk_pool_set.h）：贴图池按图像类型定号（号按公式手算、跨程序同类型同号）、普通项与原代码不动、不认的形状什么都不改；开关按最高组号判
s2a_gate_step "${CC:-cc}" -std=c11 -Wall -Wextra -Werror -I "$android_dir/native/nvn" -I "$repo_dir/graphics/nvn/gfx/nvn" -I "$repo_dir/graphics/nvn/gfx/nvn/include" \
    "$android_dir/tests/t_pool_set_remap.c" -o "$out/pool-set-remap-test"
s2a_gate_step "$out/pool-set-remap-test"
# Shutdown admission, bounded waits and active-context retention (including negative controls).
s2a_gate_step "$PY" "$android_dir/tests/nvk_shutdown_test.py"
# 上屏线程 CPU（rp_present.c，#1501 差距 9）：同线程配对 / 跨线程与时间倒退不计 / 首次只记起点 / 取走清零 / 会话清起点 / 上屏接线，6 个点变异各撤一处必红（纯宿主 C）
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/present_tc_mutation_test.py"
# 上屏接社区满屏补丁画幅（rp_present.c s2a_cpatch_present_aspect，同 Metal 上屏）：补丁开着时 16:9 的图按补丁画幅拉满；撤接线的负对照必红（纯宿主 C）
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/present_cpatch_mutation_test.py"
# GS 脏位、阶段绑定、管线和原始图元拒绝的独立回退反证。
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/gs_replay_mutation_test.py"
# 变异测试共用的进程内目标文件复用（tools/cc_cache.py）：命中 / 只改头文件必须重编 / 改源文件 / 关缓存 / 编译错误照报
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/cc_cache_test.py"
# nvn_hmap 槽位 AoS（key 与 value 同一 stride）：值读在键上 / 8 字节快路不比键 / 扩容丢值 / 通用路径不比键 / 删除不清旧槽 / 槽位访问器读错位置，6 处撤改各必红（纯宿主 C）
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/hmap_aos_mutation_test.py"
# 写跟踪取范围（find_span）的有序索引（#1133）与池查找的线程内备忘（#974）：索引的排序 / 子树最大值 / 复查代际 / 写者纪律 / 上限与停用 / 备忘的键各处的撤改必红（纯宿主 C 编译）。
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/dirty_span_memo_mutation_test.py"
# 存储缓冲槽长度语义：地址有效、长度 0 按硬件语义绑真实内存（池剩余长度，回写按它登记），没有可绑内存才绑空缓冲照画；5 个点变异各撤一处必红（纯宿主 C）
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/storage_unmapped_mutation_test.py"
# 计算派发里「贴图字在游戏常量缓冲里的类型 3 句柄」（#1594 片 10）：读计算阶段绑的常量缓冲、采样器号 = 字高位 | 池下标 + 池起点、没登记绑默认采样器 / 建不出具名跳过、
#   形状校验、取视图带声明；7 个点变异各撤一处必红（纯宿主 C）
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/cs_ubo_sampler_mutation_test.py"
# 回放核心负对照（同步自 S2Harmony：回放核心只在本仓改，守它的变异测试一起在这里跑）
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/pass_area_mutation_test.py"
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/thin_pass_mutation_test.py"
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/gwp_seq_mutation_test.py"
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/bind_dirty_split_mutation_test.py"
# DRV0 结构性解耦：只有布局里有 NVN_RB_DRV0 的阶段才按 base_instance 判重建；空阶段零条已在后端时跳过。旧行为 / 漏重建 / 不跳过各必红（纯宿主 C）
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/drv0_binst_mutation_test.py"
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/bind_part_mutation_test.py"
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/hot_cheap_mutation_test.py"
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/view_reuse_mutation_test.py"
# 脏页日志事件序号（nvn_dirty_log_serial）：恒返 0 / 总是 settled / pub 在 ser 前加 / pub 在槽发布前加 / 不发布 pub，5 个变异各撤一处必红
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/dirty_log_serial_mutation_test.py"
# 同一符号的生产链接：直连核心清单（安卓 / 鸿蒙）同含调用方与 nvn_dirty.c、生产口径目标文件为强定义、静态库链接后弱引用取到它；删定义的负对照必红
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/dirty_log_serial_link_test.py"
# 每笔 resolve 的地址换算 / 序号查存储备忘：别名发布副本 / 长度、序号 g_ser_gen，3 个变异各撤一处必红
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/resolve_memo_mutation_test.py"
# resolve_log 跨 64 页字合并连续脏区间：撤合并 / 桥接间隙 / 漏尾冲 / 错查尾字旧位 / 撤非对齐裁剪 / 撤单段上限，6 个变异各撤一处必红（纯宿主 C）
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/buf_log_coalesce_mutation_test.py"
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/tex_bl_dirty_mutation_test.py"
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/tex_pre_mutation_test.py"
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/ts_true_mutation_test.py"
# ReadTexels 读 GPU 内容（rp_read_texels.inc / 旁路段 / rp_entry 分支）：等之前的活、提交锁、行距片距、READBACK 与块对齐、栅栏推进、提交内拒绝、修前，各撤一处必红（纯宿主 C）
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/read_texels_gpu_mutation_test.py"
# 通道里着色器写之后的游戏屏障（rp_pass.c rp_pass_barrier / rp_pass_prepare_draw，rp_draw.c prog_shader_writes）：开着的通道里已有绘制写了存储缓冲 / 存储图像、其后游戏发了带顺序位的屏障 → 下一笔绘制前结束该通道；
#   没有写 / 只有缓存失效位 / 屏障在写之前 / 拆过之后的新通道，不拆；14 个点变异各撤一处必红（纯宿主 C）
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/shader_write_barrier_mutation_test.py"
# 图形阶段常量缓冲「GPU 待写回」必须在开通道前解析（rp_draw.c 准备阶段前置，#2100）：撤预解析 / 去掉「只许计算阶段」的限定，各必红
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/cbuf_prep_mutation_test.py"
# 中途交段切 chunk 规划器（rp_split.c 边界环/贪心分区）：分区形状 / 下限 / 上限 / 覆盖 / 分类表 / K 计算 / 无边界 / 尾部下限，8 处撤改各必红（纯宿主 C）
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/rp_split_mutation_test.py"
# 前缀走 + skip_defer 与串行全量等价契约：漏条件渲染注记 / 漏跳事件登记 / 漏段栅栏发布，各撤一处必红（纯宿主 C）
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/rp_prefix_mutation_test.py"
# 录制上下文隔离（并行执行器每个 worker 一份）：install 忽略传入上下文必红（纯宿主 C）
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/rp_rec_mutation_test.py"
# 回放长期状态跨线程延续守卫（游戏两队列两线程交替提交）：提交起点清状态（模拟每线程一份）必红（纯宿主 C + pthread）
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/rp_state_thread_mutation_test.py"
# OP_BIND_TEX1 快路：不写槽 / 不升分离槽代号 / AT 也走快路，3 个变异各撤一处必红（纯宿主 C）
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/tex1_fast_mutation_test.py"
# Step 2D8-C：写保护预过滤（避免已 PG_PROT 页发无谓 CAS RMW）+ resolve_log 整字快清 + 长帧 mp_n 诊断（含 ASan/UBSan + 6 变异负控）
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/dirty_fast_clear_mutation_test.py"
# Step 2D8-C2：冷池加保护自适应前瞻窗（nvk_dirty_rearm_win）+ MP_FAULT/PROACTIVE 瞬时退避 + 三类 mp 分账（含 ASan/UBSan + 5 变异负控）
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/dirty_rearm_win_mutation_test.py"
# 绑定热路径 UBO 异步填充槽扩容、C1 预热与长帧分账：5 组点变异各撤一处必红（纯宿主 C + ASan/UBSan）
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/bind_dq_headroom_mutation_test.py"
# C1 零表落位：重复重拷 / 建不出来不回退 / 硬帽失效 / 会话收尾不换代 / 永久回退还分配 / 签名不判内容 / 签名不含指针，7 处撤改各必红（纯宿主 C）
s2a_gate_step "$PY" "$repo_dir/graphics/nvn/tests/c1_persist_mutation_test.py"
# 原创 Maxwell 经生产请求、真实编译器与生产结果解析；GPU 像素由 Vulkan 门禁另验。
s2a_gate_step "$PY" "$android_dir/tests/gs_compiler_chain_test.py"
# 细分请求保留 GS 空槽，用真实统一编译器生成并装载 TCS/TES。
s2a_gate_step "$PY" "$android_dir/tests/tess_compiler_chain_test.py"
# BUFFER texture: real producer, Maxwell compiler and SPIR-V parser.
s2a_gate_step "$PY" "$android_dir/tests/tbuf_compiler_chain_test.py"
s2a_gate_step "$PY" "$android_dir/tests/libpack_tbuf_withdraw_test.py"
# 计算取库的原因码（s2a_libpack_why）：正例 + 改坏 libpack_vk.c 的原因码各一处必红（诊断按码分类，不读报错文本）
s2a_gate_step "$PY" "$android_dir/tests/libpack_reason_code_test.py"
s2a_gate_step "$PY" "$android_dir/tests/libpack_shard_map_test.py"
# 图形阶段「用到哪几个存储缓冲槽」（s2a_libpack_stage_sbuf_slots，引擎判断非对齐绑定是否影响程序的依据）：正例 + 改坏判据各一处必红（说不准一律不猜：少报会把按对齐翻的库件交给非对齐的绑定）
s2a_gate_step "$PY" "$android_dir/tests/libpack_sbuf_slots_test.py"
# Pool-backed TBUF replay: both stages, synchronization and three mutations.
s2a_gate_step "$PY" "$android_dir/tests/tbuf_replay_core_test.py" --withdraw
# W2 compute: real C components with synthetic input / Vulkan mocks, never GPU or device evidence.
s2a_gate_step "$PY" "$android_dir/tests/direct_compute_identity_test.py"
# P0-3：constantBufferUse 宽掩码的 S2AI1 v3/v4 分叉现由计算与图形共用——正例 + 两处撤改必红（纯宿主 C 编译，秒级）。
s2a_gate_step "$PY" "$android_dir/tests/direct_input_identity_mutation_test.py"
# GS 扩容前后 VS / VS+FS / CS 规范身份逐字节一致，96 条事实不截断。
s2a_gate_step "$PY" "$android_dir/tests/direct_input_identity_compat_test.py"
# BUFFER 事实与规范身份；运行时绑定未接通前旧入口仍须拒绝。
s2a_gate_step "$PY" "$android_dir/tests/tbuf_facts_test.py"
s2a_gate_step "$PY" "$android_dir/tests/tbuf_facts_test.py" --withdraw
s2a_gate_step "$PY" "$android_dir/tests/w2_compute_program_test.py"
s2a_gate_step "$PY" "$android_dir/tests/w2_compute_request_test.py"
# kindCheck 调试开关只走请求 JSON（DirectShaderCompiler.cs:39 只读 JSON、不读进程 env）：默认构建不带该键，
# 调试门开 + debug.s2a.kind_check=0 才写 "kindCheck":false；撤成 execute 里 setenv 或删掉该键必须红（宿主 C 编译，秒级）。
s2a_gate_step "$PY" "$android_dir/tests/direct_compile_request_host_test.py"
# 现编时翻译器崩溃留下输入（#1501 D②）：崩溃线程正在编的请求原样落 compile-inflight-<pid>-<槽>.log；crash.c 安卓分支弱引用调（宿主 C 编译，秒级）。
s2a_gate_step "$PY" "$android_dir/tests/compile_inflight_test.py"
s2a_gate_step "$PY" "$android_dir/tests/w2_observation_core_test.py"
# nvk 新层：首次使用的准备工作下沉（iOS 蓝本 warm_start / pso_pend）。
# 回放计时：帧级「回放耗时」只在最外层累加一次（三层嵌套每层 1 ms 期望 3 ms，修前 6 ms）。
s2a_gate_step "$PY" "$android_dir/tests/replay_exec_time_test.py"
# 逐帧 GPU 时间（#48 P8）：回放层按帧累计后端报的每段 GPU 时长；没完成 / 没给时长 / 没交段的帧报 -1（没有读数），带四个变异反证。
s2a_gate_step bash "$android_dir/tests/rp_gpu_time_test.sh"
# 预热调度时序合同：先程序后管线、在途重试、有界 Stop、开关关时不起线程。
s2a_gate_step bash "$android_dir/tools/nvn_warm_test.sh"
# 真实回放/着色器收尾清掉上一局的程序预热清单；宿主两局与遗漏 reset 负对照。
if [ "$(uname -s)" = Linux ]; then
    s2a_gate_step sh "$android_dir/tools/nvk_prog_warm_session_test.sh"
fi
# 程序清单最近使用顺序：CANDIDATE_TREE 是本次门禁检出的仓库。
# 门禁不传 LEGACY_TREE，不依赖 Git 历史或联网；手工查旧格式兼容性时，
# runner 的第二个参数可传修复前的独立源码检出（例如本 PR 的基线）。
s2a_gate_step sh "$android_dir/tools/nvk_prog_warm_recency_test.sh" "$repo_dir"
# 预热用的两个清单模块与「同一配方只有一份」的双检（纯逻辑）：往返一致、碰撞不去重、坏文件整份拒绝、
# 4 线程并发建同一配方只装一份。
s2a_gate_step bash "$android_dir/tools/nvk_warm_modules_test.sh"
# 复核 P1-1 / P1-2：程序借用（ASan 下读收尾释放后的记录）与配方级在途表（同配方合并 / 不同配方不排队）
s2a_gate_step bash "$android_dir/tools/nvk_pipe_flight_test.sh"
# 首用待定表（纯逻辑）与 demand 后台建管线（fake Vulkan）：状态机 / 同键合并 / 有界等待 / late-stuck / P0 不串管线。
s2a_gate_step bash "$android_dir/tools/nvk_pipe_pend_test.sh"
s2a_gate_step bash "$android_dir/tools/nvn_vk_pipe_demand_test.sh"
# 会话关闭留存合同：需求线程未静止时不销毁后端，静止后可重试并安全重开。
s2a_gate_step "$PY" "$android_dir/tests/nvk_session_budget_test.py" --demand-close
# 新层首用管线异步的绘制级用例：真 rp_draw / rp_pass + 真 demand / 待定表 / 判定表，可控建管线闸（跳 / 等 / 预算 / 上限 / 停局丢弃）。
s2a_gate_step bash "$android_dir/tools/nvk_pipe_async_draw_test.sh"
s2a_gate_step bash "$android_dir/tools/nvk_shader_lease_test.sh"
# 首遇推演不读写回放的摘要备忘（rp_shader_peek 的合同）：负对照推演走回放备忘必须红。
s2a_gate_step bash "$android_dir/tools/nvk_shader_peek_test.sh"
# 按结果合并（#1355 方案 A）：编译结果相同（结果摘要 + 负载长度 + 阶段数 + c1 有无与内容都相同）的身份共用一份
# 着色器记录与句柄、管线随之合并；真 program_cache.c + 真缓存文件，ASan 下覆盖「收尾后不留悬空」。
# 比对键每一项各有「只改这一项 → 不合并」的负对照；--mutants 逐项撤掉生产逻辑，每个都必须变红。
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_alias_test.py"
s2a_gate_step "$PY" "$android_dir/tests/nvk_shader_alias_test.py" --mutants
s2a_gate_step javac -encoding UTF-8 -d "$out/java" -cp "$out/java" \
    "$android_dir/tests/stubs/android/util/Log.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/GamePack.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/GameFingerprint.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/GameStorage.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/GameResume.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/GameSession.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/GameMods.java" \
    "$android_dir/tests/GameSessionTest.java" \
    "$android_dir/tests/GameModsTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.GameSessionTest
# 资源替换类 mod 导入（口径同 pack/jobs/mods.py）：发布结构 / 别的程序号 / 逃逸与符号链接 / 上限 / 开关 / 删除 / zip64
s2a_gate_step java -ea -cp "$out/java" org.s2arm.android.GameModsTest
# 库页游玩时间一行（口径同 Playtime.swift summary，期望照抄 PlaytimeTests.swift）：分钟 / 小时取整、今天昨天 N 天前、读文件、只算路径的 statePath
s2a_gate_step javac -encoding UTF-8 -d "$out/java" -cp "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/Playtime.java" \
    "$android_dir/tests/PlaytimeTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.PlaytimeTest "$android_dir/app/src/main/res"
# 游戏库「重新打开帧率补丁」（StallOff：停帧救场标记在本款 state 目录，删了下次起局照常开；删不掉报真原因）
s2a_gate_step javac -encoding UTF-8 -d "$out/java" -cp "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/StallOff.java" \
    "$android_dir/tests/StallOffTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.StallOffTest
# 停帧看门屏上提示（StallNotice：救场横幅定时收、「可能还在加载」等清除才收），文案对 s2a_ui_text.h
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/StallNotice.java" \
    "$android_dir/tests/StallNoticeTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.StallNoticeTest "$android_dir/app/src/main/res" "$android_dir/../runtime/include/s2a_ui_text.h"
# 档位梯子屏上提示（FpsCapNotice，#48 P8：压回带「改回 60 帧」、开 60 帧会加速时只说明、恢复一行；按钮只回一次），文案逐字对 iOS app.fpsCap.*
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/FpsCapNotice.java" \
    "$android_dir/tests/FpsCapNoticeTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.FpsCapNoticeTest "$android_dir/app/src/main/res" "$android_dir/../ios/l10n"
# 局内菜单的后台预热行（WarmLine，#502：「后台预热 35k/40k，约 N 秒 + 首遇 n」、编完消失），用例同 iOS t_warm_line.m，文案逐字对 iOS vpad.warm.*
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/WarmLine.java" \
    "$android_dir/tests/WarmLineTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.WarmLineTest "$android_dir/app/src/main/res" "$android_dir/../ios/l10n"
# 局内 FPS 浮层「NN 帧 · X.X GB」（PerfBrief / PssSampler，#528 第 15 项第二片）：核对匿名常驻量、客体背板、周期与失败显示，文案对 s2a_ui_text.h
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/PerfBrief.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/PssSampler.java" \
    "$android_dir/tests/PerfBriefTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.PerfBriefTest "$android_dir/app/src/main/res" "$android_dir/../runtime/include/s2a_ui_text.h"
# The shell's BootSpec against boot-spec.v1.schema.json (with and without a region).
s2a_gate_step "$PY" - "$android_dir/contracts" "$out/boot-spec" <<'PY'
import importlib.util, os, sys
spec = importlib.util.spec_from_file_location("validate", os.path.join(sys.argv[1], "validate.py"))
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
schema = v.load(os.path.join(sys.argv[1], "boot-spec.v1.schema.json"))
for name in sorted(os.listdir(sys.argv[2])):
    v.check_document(v.load(os.path.join(sys.argv[2], name)), schema, name)
print("BootSpec schema: ok")
PY
s2a_gate_step javac -encoding UTF-8 -d "$out/java" -cp "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/GamePack.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/GameInstall.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/SaveArchive.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/ImportReceiver.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/TwoFileImport.java" \
    "$android_dir/tests/GamePackTest.java" \
    "$android_dir/tests/GameInstallTest.java" \
    "$android_dir/tests/TwoFileImportTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.GamePackTest
s2a_gate_step java -cp "$out/java" org.s2arm.android.GameInstallTest
# 两件套导入（.s2arm + .img）App 侧：扫导入文件夹、配对、.img 同卷改名、版本目录 game.img 链接、起局按头核资源包号
s2a_gate_step java -cp "$out/java" org.s2arm.android.TwoFileImportTest
# 在手机上出包（OnDevicePack，宿主，无设备）：全新出包目录、出包命令（fd_exec.py 收原件后 exec oneclick.sh）/ two_piece 参数、
#   桩原件来源 + 桩 guest 走整条流程进「放这里导入」、prod.keys 拷进本次目录、失败不放半个包、断点续传下载（本机 HttpServer）、R2 → GitHub 顺序
s2a_gate_step javac -encoding UTF-8 -d "$out/java" -cp "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/Json.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/OnDevicePack.java" \
    "$android_dir/tests/OnDevicePackTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.OnDevicePackTest
# 手机出包从 App 收原件描述符（fd_exec.py）：socketpair + SCM_RIGHTS，软链名 / 指向 / 可继承，清单不符、路径外跳、对端早断都报错
s2a_gate_step "$PY" "$android_dir/tests/fd_exec_test.py"
# 出包前问一次通知权限（NotifyAsk + PackActivity 接线）：只问一次、等回答才开始、答什么都开始、回答前重建不重复请求；负对照各红在对应用例
s2a_gate_step "$PY" "$android_dir/tests/notify_ask_test.py"
# 游戏库界面看「放这里导入」：位置说法、游戏名、用 S2Arm 打开落下的文件名（对 TwoFileImport.receive 真结果）
s2a_gate_step javac -encoding UTF-8 -d "$out/java" -cp "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/ImportFolder.java" \
    "$android_dir/tests/ImportFolderTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.ImportFolderTest
# 资源包直传接收（电脑经 adb forward 直接写进 App 私有目录，不经共享存储）
s2a_gate_step javac -encoding UTF-8 -d "$out/java" -cp "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/ImportReceiver.java" \
    "$android_dir/tests/ImportReceiverTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.ImportReceiverTest
# 游戏库导出存档（SaveExport，#528 第 12 项）：当前存档 / 恢复前备份，口径同 iOS 存档页；假服务核请求与清理，文案对 ios/l10n；
#   游戏在跑时（维护方定）：请求带 hostRunning=true、save_changed 隔 1 秒共试 3 次；存储锁在别的进程（子 JVM 扮游戏）手里 → 不拿锁导
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/SaveExport.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/GameStorage.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/Streams.java" \
    "$android_dir/tests/stubs/android/os/Build.java" \
    "$android_dir/tests/SaveExportTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.SaveExportTest "$android_dir/app/src/main/res" "$android_dir/../ios/l10n"
# 安卓存档导入（SaveImport / SaveArchive，#3268）：inspect / restore 带 saveFolder（待读目录 = saveRoot/SaveData）、
#   community / pending 透传、我方恢复前清待读目录；文件夹暂存拒越界 / 重复 / 读错并清干净。假服务只核请求与文件。
s2a_gate_step javac -encoding UTF-8 -d "$out/java" -cp "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/SaveImport.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/SaveArchive.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/ImportReceiver.java" \
    "$android_dir/tests/SaveImportTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.SaveImportTest
# InputStream 的 API 33 方法（Streams，minSdk 30）：33+ 照调原方法、30–32 自己读，两边结果逐字节同 JDK 原方法；低版本一次不碰新方法
s2a_gate_step javac -encoding UTF-8 -Xlint:all -Werror -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/Streams.java" \
    "$android_dir/tests/stubs/android/os/Build.java" \
    "$android_dir/tests/StreamsTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.StreamsTest
# 游戏库「社区补丁…」（CommunityPatches，#528 第 13 项）：iOS 同一组真表夹具读表分组、中文名、三态写回；页面开着的与运行时（cpatch.c 手抄口径）逐行一致；文案对 iOS
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/CommunityPatches.java" \
    "$android_dir/tests/CommunityPatchesTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.CommunityPatchesTest "$android_dir/app/src/main/res" "$android_dir/../ios/l10n" \
    "$android_dir/../runtime/tests/cpatch" "$android_dir/app/src/main/java/org/s2arm/android"
# 游戏语言（GameLanguages / GameLanguageSettings，按款选，同 iOS）：列表、位序、写法、文案对 iOS 与宿主枚举；选了才设 S2A_SYSTEM_LANGUAGE、换语言标签；
# 18 种的标签逐个对服务层 SystemLocale.Map、支持位对 community.py（C# / Python 当参照，含负对照）；宿主那一侧（ExplicitSystemLanguage）在 core-runtime/tests/run_services.sh
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/Json.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/BootContract.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/BootSpec.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/GameLanguages.java" \
    "$android_dir/tests/GameLanguagesTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.GameLanguagesTest "$android_dir/.." "$android_dir/app/src/main/res"
s2a_gate_step "$PY" "$android_dir/tests/game_language_reference_test.py"
s2a_gate_step "$PY" "$android_dir/tests/game_language_settings_test.py"
s2a_gate_step "$PY" "$android_dir/tests/game_identity_prefs_test.py"
# 游戏音量（GameVolume / GameVolumeSettings，按款 0–100，同 iOS #1186）：五档、起局变量与「100 不设」、文案对 iOS，按款文件读写；
# 起局设 S2A_AUDIO_VOLUME、局内五档当场走 JNI、游戏库滑条、接线（含负对照）。真 AAudio 会话乘它（一半 / 原样 / 局中）见 tests/android_game_volume_test.sh
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/GameVolume.java" \
    "$android_dir/tests/GameVolumeTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.GameVolumeTest "$android_dir/.." "$android_dir/app/src/main/res"
s2a_gate_step "$PY" "$android_dir/tests/game_volume_settings_test.py"
# App 界面语言（UiLanguage / UiLanguageSettings，同 iOS「界面语言」，重开 App 生效）：七项和顺序对 iOS、六种语言落到 App 带的字符串、文案对 iOS、读写；
# 只含语言的覆盖配置、进程缺省语言跟着变（游戏「跟随系统」）、进程内只取一次、选择框、每个 activity / service 都套、不接系统应用语言页（含负对照）
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/UiLanguage.java" \
    "$android_dir/tests/UiLanguageTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.UiLanguageTest "$android_dir/.." "$android_dir/app/src/main/res"
s2a_gate_step "$PY" "$android_dir/tests/ui_language_settings_test.py"
# 震动强度档位（同 iOS S2ARumbleLevel）原生那一层：倍率表逐档对共用定义表与 ios/controller.m，手机 / 手柄两路都乘、JNI setRumbleLevel 接线，
# 真编真跑 phone_feedback_test.c（各档振幅、先乘后判停、乘后封顶、「标准」档与改动前逐个相同），含负对照
s2a_gate_step "$PY" "$android_dir/tests/rumble_level_reference_test.py"
# 震动强度档位的安卓这一层（GameRumble / GameRumbleSettings，按款、四指菜单六档）：档数缺省对共用表、文案六种语言对 iOS、按款文件读写；
# 起局交原生、选档当场生效并试震、变灰、接线（含负对照）
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/GameRumble.java" \
    "$android_dir/tests/GameRumbleTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.GameRumbleTest "$android_dir/.." "$android_dir/app/src/main/res"
s2a_gate_step "$PY" "$android_dir/tests/game_rumble_settings_test.py"
# 游戏内金手指面板（Cheats / CheatsPanel，同 iOS，四指菜单进入）：切段、列哪些、版本口径（Mac #2489：公开库来源且不符不列，全等）、开关 / 状态文件、导入、文案对 iOS；
# 切段逐个对服务层 Cheats.Parse 原文、列表逐个对启动器 listing()（C# / Python 当参照，含负对照）；接线（JNI 登记、起局顺序、四指菜单、目录、状态表、范围）
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/Json.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/Cheats.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/Streams.java" \
    "$android_dir/tests/stubs/android/os/Build.java" \
    "$android_dir/tests/CheatsTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.CheatsTest "$android_dir/app/src/main/res" "$android_dir/../ios/l10n"
s2a_gate_step "$PY" "$android_dir/tests/cheats_reference_test.py"
s2a_gate_step "$PY" "$android_dir/tests/cheats_panel_test.py"
# App 界面按 iOS 收口（读源码 / 资源核，含负对照）：右上三钮各开各的、手柄数跟设备表、设置面板分「App 设置 / 游戏设置」、空库给导入入口、
#   游戏局加载页（调试面板只给诊断应用和调试构建）、玩家句不附原始异常串、写死文案收进资源、每个 R.string 中英都有
s2a_gate_step "$PY" "$android_dir/tests/app_ui_wiring_test.py"
# 游戏内菜单入口按 iOS 补齐（读源码 / 资源核，含负对照）：左上角齿轮开 showTouchMenu、右边报修钮开 ReportDialog（导出 / 保存与游戏库共用 DiagnosticExportFlow）、
#   同一套样式与安全区、淡出 0.9 → 3 s → 0.4 s → 0.35、手柄长按「+」1.5 s 开菜单且抬起前取消、编辑按键位置时收起
s2a_gate_step "$PY" "$android_dir/tests/ingame_gear_test.py"
# 首次进入游戏库的引导（同 iOS S2ArmGuideView，读源码 / 资源核，含负对照）：三页键六语齐、iOS 译文逐字、看过不再弹（guide_seen_v1）、
#   跳过 / 开始玩 / 返回键 / 手柄 B 记看过、onCreate 首次弹、手柄左右 / A / B、高度不到 520 dp 左图右文
s2a_gate_step "$PY" "$android_dir/tests/first_run_guide_test.py"
# 会进驱动着色器编译器的宿主线程必须经 nvk_driver_thread_create 开 8 MiB 栈（读源码核 android/native 每个 pthread_create 调用点，含负对照）：
#   12-20 推演取库线程 nvk-peek-fetch 用缺省栈，Adreno 830 首遇进 3D 场景驱动编译器递归栈溢出
s2a_gate_step "$PY" "$android_dir/tests/driver_thread_stack_test.py"
# 两件套导入的游戏库界面：结果码 → 玩家句、空库导入说明与刷新、回前台扫描、用 S2Arm 打开的过场、导入中状态行
s2a_gate_step "$PY" "$android_dir/tests/import_ui_test.py"
# 故障报修（ReportDialog / DiagReport，同 iOS 上传换短码）：入口接线、必填、后台线程、日志不记说明原文、协议常量 / 文案对 iOS；
#   对 DiagReport 做变异（短码、必填、重试、429、总时限、被拒分类）跑 diagnostics/DiagReportTest 必须红（本机假服务器，不连外网）
s2a_gate_step "$PY" "$android_dir/tests/report_dialog_test.py"
# 随包金手指原文放进金手指目录（runtime/src/cpatch.c 核心 + 安卓读面取法 / iOS 目录取法）：假读面用 game_asset_names.h 本身的名字规则；
#   名单、同名不覆盖、删过不放回、同内容不改时间、S2A_CHEATS_DIR；名字规则读面 = make_pack = GameSession（含负对照）
s2a_gate_step "$PY" "$android_dir/tests/cheat_seed_test.py"
s2a_gate_step "$PY" "$android_dir/tests/deploy_game_test.py"
s2a_gate_step "$PY" "$android_dir/tests/test_app_id_test.py"
s2a_gate_step "$PY" "$android_dir/tests/apk_assemble_test.py"   # 通用 App 未签名包：包名 / 不带游戏 / 去签名 / 16 KB 对齐 / 发版 sign_file 能签（合成 APK，不要 SDK）
s2a_gate_step "$PY" "$android_dir/tests/ns2_synth_nacp_test.py"   # Switch 2 合成控制数据：应用号非 0、显示版本「?」不让 aapt 停
s2a_gate_step "$PY" "$android_dir/tests/game_icon_test.py"   # 合成控制分区图标、各密度资源、回退与链接拒绝
s2a_gate_step "$PY" "$android_dir/tests/debug_app_admission_test.py"
s2a_gate_step javac -encoding UTF-8 -d "$out/java" -cp "$out/java" "$android_dir/tests/GameSessionAdmissionTest.java" "$android_dir/tests/GameFingerprintTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.GameSessionAdmissionTest
s2a_gate_step java -cp "$out/java" org.s2arm.android.GameFingerprintTest
# 原地来源（游戏文件留在共享存储、只登记元数据）：首次核 SHA、身份命中、改 / 删 / 挪具名拒、只认登记的根、清理不碰原地文件
s2a_gate_step javac -encoding UTF-8 -d "$out/java" -cp "$out/java" "$android_dir/tests/InPlaceSourceTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.InPlaceSourceTest
s2a_gate_step "$PY" "$android_dir/tests/android_file_stamp_test.py"
s2a_gate_step "$PY" "$android_dir/tests/verified_source_test.py"
s2a_gate_step "$PY" "$android_dir/../graphics/vulkan/wsi/tests/startup_surface_test.py"
# 11-01 接线（扫描分母按 tests 目录后查出没人调）：离线宿主回归 + 固定 NDK 只编译不执行，本机负载 30 时合计约 40 秒。
s2a_gate_step "$PY" "$android_dir/core-link/alt-tests/run.py" --out "$out/alt-tests"
s2a_gate_step "$PY" "$android_dir/core-link/runtime-tests/writers-gate/renew_model.py" --out "$out/renew-model"
s2a_gate_step "$PY" "$repo_dir/runtime/tests/support/test_thread_verdict.py"
ndk_cc=$(. "$android_dir/tools/ndk_toolchain.sh" && s2a_ndk_clang "$(s2a_ndk_resolve)" 29) || { echo '【红】找不到固定 NDK 29（android/tools/ndk_toolchain.sh）' >&2; exit 1; }
s2a_gate_step "$PY" "$repo_dir/runtime/tests/support/build_pause_wait_android.py" --cc "$ndk_cc" --out "$out/pause-wait-android"
s2a_gate_step "$PY" "$android_dir/native/runtime/fault/tests/run.py" --objects-only --cc "$ndk_cc" --out "$out/fault-objects"
# 栈指针未对齐替做读写（runtime/src/emul_sp.c 安卓信号上下文版）：宿主没有 arm64 安卓信号上下文，只用固定 NDK 编译链接；执行在手机上（见用例文件末尾）
s2a_gate_step "$ndk_cc" -O1 -Wall -Werror -I"$repo_dir/runtime/include" "$android_dir/tests/emul_sp_android_test.c" \
    "$repo_dir/runtime/src/emul_sp.c" "$repo_dir/runtime/src/emul_ld.c" "$repo_dir/runtime/src/emul_st.c" -o "$out/emul-sp-android-test"
# 12-18 接线（单测接线扫描把 tests 目录下的 C / ObjC 源纳入后查出没人编，其中 nvk_pipe_pend_reset 因 12-12 改单调钟等待早已挂死没人知道）：
#   宿主单测照跑；真机探针与只在安卓分支编的源用固定 NDK 编译链接、执行在手机上（各脚本 / 文件头写了真机跑法）
s2a_gate_step bash "$android_dir/tools/direct_c2_control_check.sh"
s2a_gate_step sh "$android_dir/tools/nvk_pipe_pend_reset_test.sh"
if [ "$(uname -s)" = Linux ]; then
    s2a_gate_step sh "$android_dir/tools/nvk_prog_warm_transaction_test.sh"
    s2a_gate_step bash "$android_dir/tools/nvn_vk_bcdec_pool_sanitizers.sh"
else
    s2a_gate_note "未测：nvk_prog_warm_transaction_test.sh（生产源用 O_NOFOLLOW 等 Linux 声明）与 nvn_vk_bcdec_pool_sanitizers.sh（ASan / TSan 链接）需 Linux"
fi
export S2A_PROBE_BUILD_ONLY=1
s2a_gate_step bash "$android_dir/tools/nvn_dirty_consume_probe.sh"
s2a_gate_step bash "$android_dir/tools/nvn_host_hooks_probe.sh"
s2a_gate_step bash "$android_dir/tools/vk_interlock_probe.sh"
s2a_gate_step bash "$android_dir/tools/vk_surface_probe.sh"
s2a_gate_step bash "$android_dir/tools/vk_timestamp_probe.sh"
unset S2A_PROBE_BUILD_ONLY
mkdir -p "$out/pipeprobe"
s2a_gate_step "$PY" "$android_dir/tools/pipeprobe.py" build --out "$out/pipeprobe/pipeprobe"
s2a_gate_step "$ndk_cc" -O1 -Wall -Werror -I"$repo_dir/runtime/src" -I"$repo_dir/runtime/include" \
    "$android_dir/native/runtime/platform/tests/boot.c" "$repo_dir/runtime/src/boot.c" -Wl,--wrap=open -o "$out/boot-android-test"
s2a_gate_step "$ndk_cc" -O1 -Wall -Werror -I"$repo_dir" -I"$repo_dir/runtime/src" -I"$repo_dir/runtime/include" \
    "$android_dir/native/runtime/platform/tests/lowva_recursive.c" "$repo_dir/runtime/src/lowva.c" \
    -Wl,--wrap=pthread_mutexattr_settype -o "$out/lowva-recursive-android-test"
s2a_gate_step "$PY" "$android_dir/native/runtime/platform/tests/shutdown_wait_test.py"
s2a_gate_step "$PY" "$android_dir/native/direct-vk-tests/run_shutdown_contract.py"
# Switch 2 SDK 接管（直连 s2a_direct_lookup 对 nv:: / nn::vi 导入的应答）：真 direct_session.c + 假 nvn2 入口，6 组（选择状态 × 游戏代际）+ 内置负对照
#   编译运行段要链 wsi_lease.c（pthread_condattr_setclock）与 direct/selection.c（getrandom），只在 Linux；非 Linux 宿主只跑接线检查（纯源码次序）并登记未测
if [ "$(uname -s)" = Linux ]; then
    s2a_gate_step "$PY" "$android_dir/native/direct-vk-tests/run_ns2_lookup.py"
else
    s2a_gate_step "$PY" "$android_dir/native/direct-vk-tests/run_ns2_lookup.py" --wiring-only
    s2a_gate_note "未测：run_ns2_lookup.py 的 6 组查找与负对照（链 wsi_lease.c 的 pthread_condattr_setclock、direct/selection.c 的 getrandom）需 Linux；接线检查已跑"
fi
# Vulkan 客体直连切后台 / 回前台（窗口撤销拆宿主交换链、回前台重建，不再 1 秒超时 abort）：真 direct_vk.c + 真 wsi_lease.c + 假驱动，来回 3 次 + 内置负对照
#   wsi_lease.c 用 pthread_condattr_setclock，只在 Linux 编得过；非 Linux 宿主登记未测（设备上由 run.py 的 wsi-detach-test 跑）
if [ "$(uname -s)" = Linux ]; then
    s2a_gate_step "$PY" "$android_dir/native/direct-vk-tests/run_wsi_detach.py"
else
    s2a_gate_note "未测：run_wsi_detach.py（链 wsi_lease.c 的 pthread_condattr_setclock）需 Linux"
fi
# App 纯 Java 层整体编译：抓 import 漏缺 / 签名不匹配这类编译错（#38 GameLibrary 漏 import 让 main 编不过就是这类）。
# SDK 依赖的类（GameLibrary / MainActivity / NativeBridge / BootSpecSource / TouchPadView 等 import android.*）需 Android SDK，
# 留给带 SDK 的 Gradle 构建，不在无设备门禁编。新增纯 Java 类时补到这份清单。
s2a_gate_step javac -encoding UTF-8 -d "$out/java" -cp "$out/java" \
    "$android_dir/tests/stubs/android/util/Log.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/TouchPad.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/TouchLayoutStore.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/TouchBehavior.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/HudRule.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/GameMetadata.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/GameSession.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/RuntimeLibrary.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/GamepadState.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/Json.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/BootContract.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/BootSpec.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/GamePack.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/GameFingerprint.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/GameInstall.java" \
    "$android_dir/app/src/main/java/org/s2arm/android/ImportReceiver.java"
# J09-S1：纯合成密钥；长空白回归由 PlayerKeysTest 启独立 JVM，10 秒限时并回收自身子进程。
# 同入口区分系统祖先软链与 App 数据根/files/中间目录软链，并核旧权限恢复及 hardlink 不改 inode。
s2a_gate_step javac -encoding UTF-8 -d "$out/java" \
    "$android_dir/app/src/main/java/org/s2arm/android/PlayerKeys.java" \
    "$android_dir/tests/PlayerKeysTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.PlayerKeysTest
echo "App 纯 Java 类编译：ok"
# 运行时现场改写 NRO 的头转换（android/native/nro_nso.c）与出包侧 runtime/rewriter/nro_to_nso.py 逐字节对拍（合成 NRO + 负对照）
s2a_gate_step "$PY" "$android_dir/tests/nro_nso_c_test.py"
s2a_gate_step "$PY" "$android_dir/contracts/validate.py"
s2a_gate_step "$PY" "$android_dir/tests/contract_validation_test.py"
# 出包版本 / 运行版本（12-03）出包侧：artifact 记 packed_by_*、导出树写运行版本（手机侧见 RunVersionTest / BootContractTest）
s2a_gate_step "$PY" "$android_dir/tests/pack_run_version_test.py"
# 「打安卓包」步内进度（12-05）：make_pack 拷资源字节计数、进本步先报 0、名字与里程碑标签一致
s2a_gate_step "$PY" "$android_dir/tests/pack_progress_test.py"
s2a_gate_step "$PY" "$android_dir/tests/copy_3d_depth_test.py"
s2a_gate_step "$PY" "$android_dir/tests/guest_window_crop_test.py"
s2a_gate_step "$PY" "$android_dir/tests/nvgr_import_guard_test.py"
s2a_gate_step "$PY" "$android_dir/core-runtime/metrics-tests/cli_test.py"
s2a_gate_step bash "$android_dir/core-runtime/fps-tests/test.sh"
s2a_gate_step "$PY" "$android_dir/tests/run_manifest_test.py"
s2a_gate_step "$PY" "$android_dir/tests/game_process_manifest_test.py"
s2a_gate_step javac -encoding UTF-8 -d "$out/java" -cp "$out/java" \
    "$android_dir/app/src/androidTest/java/org/s2arm/android/SessionLogEvidence.java" \
    "$android_dir/app/src/androidTest/java/org/s2arm/android/SessionExitEvidence.java" \
    "$android_dir/tests/SessionExitEvidenceTest.java" \
    "$android_dir/tests/SessionLogEvidenceTest.java"
s2a_gate_step java -cp "$out/java" org.s2arm.android.SessionLogEvidenceTest
s2a_gate_step java -cp "$out/java" org.s2arm.android.SessionExitEvidenceTest
s2a_gate_step "$PY" "$android_dir/tests/job_contract_test.py"
s2a_gate_step "$PY" "$android_dir/tests/sysdata_pack_test.py"
s2a_gate_step "$PY" "$android_dir/tests/pack_layout_test.py"
s2a_gate_step "$PY" "$android_dir/tests/direct_pack_test.py"
s2a_gate_step "$PY" "$android_dir/tests/direct_library_test.py"
s2a_gate_step "$PY" "$android_dir/tests/shader_pack_test.py"
s2a_gate_step "$PY" "$android_dir/tests/direct_qa_compare_test.py"
s2a_gate_step "$PY" "$android_dir/tests/mutex_timedlock_test.py"   # macOS 无 pthread_mutex_timedlock：可移植实现的超时 / 获锁 / 不空转
s2a_gate_step bash "$android_dir/tests/mono_wait_test.sh"   # 等待按单调钟：墙钟前跳不提前醒（带负对照）；源码扫描在 tests/wallclock_wait_lint_test.sh
s2a_gate_step "$PY" "$android_dir/tests/vulkan_modules_test.py"
s2a_gate_step "$PY" "$android_dir/tests/filecopy_test.py"

# 拆线程主机套件（PR #498）：counter/audio/metrics/Runtime.Tests 跨平台；run_lifecycle 仅 Linux。
# 不进默认门禁的 control-tests 十连、writers-gate、run_thread 见 tests/gate_not_default.tsv。
s2a_gate_step "$PY" "$android_dir/tests/verify_apk_test.py"
s2a_gate_step "$PY" "$android_dir/tests/threaded_python_selection_test.py"
s2a_gate_step "$PY" "$android_dir/tests/gate_failure_summary_test.py"
# 门禁子步并行（gate_step.sh s2a_gate_par_*，12-12）：真缩短墙钟 / 并发上限 / 同脚本同道 / 并行下红照判且不交错 / 混键退回串行 / test.sh 式子进程等待
s2a_gate_step "$PY" "$android_dir/tests/gate_step_par_test.py"
# 主机测试输出目录隔离（#919）：并行门禁与上一次被中断的残留都不得成为本次输入。
s2a_gate_step "$PY" "$android_dir/tests/host_output_isolation_test.py"
s2a_gate_step bash "$android_dir/tests/threaded_host_suites.sh"
# APK 内存装载器（macOS ARM64 + 真实 Apple TSD 夹具；#1309 接线，只在 macOS 跑）
if [ "$(uname -s)" = Darwin ]; then
    s2a_gate_step "$PY" "$android_dir/core-link/runtime-tests/apk-loader/run.py" --out "$out/apk-loader"
fi
s2a_gate_step "$PY" "$android_dir/core-link/runtime-tests/readonly-copy/texture_read_test.py"
# 共享 guest 入口的主线程 fault 状态准入顺序（真实 guest_main.c；fault/SDK 端点为合成夹具；11-01 #1309 接线）。
s2a_gate_step "$PY" "$android_dir/core-link/runtime-tests/run_guest_entry.py" --out "$out/guest-entry"
# 主 guest 运行态发布（#961）：真实 HostApi / runtime / guest_main / session / direct_prompt 一起编链，带 5 个回退负对照。
#   GNU ld --wrap 与 host_android.c 的 eventfd 只在 Linux；Android 日志头取固定 NDK 29 的真头。
if [ "$(uname -s)" = Linux ]; then
    s2a_gate_step "$PY" "$android_dir/core-link/runtime-tests/run_save_running.py" --out "$out/save-running" \
        --ndk-include "${ndk_cc%/bin/*}/sysroot/usr/include"
    # 组合层顺序 / 停止准入 / 收尾结果 / 线程门（12-02 接线：原先门禁手动，main 上编链红了没人发现，替身缺口遮住真缺口）。
    #   都直接编生产 runtime.c + guest_main.c，只有 core/SDK/服务端点是合成夹具；runtime_test 带「删 closure 桩」负对照。
    s2a_gate_step "$PY" "$android_dir/core-link/runtime-tests/run.py" --out "$out/runtime-seq"
    # 原生会话日志（os.c s2a_android_session_log_start）：成功 / 目录不存在 / 半接线回滚 / 非法请求 / 本局 uuid / 版本 / 闭包不符进会话日志 / 闭包相同无红行 + 删落盘调用、删补打两个负对照
    s2a_gate_step "$PY" "$android_dir/core-link/runtime-tests/session-log/run.py" --out "$out/session-log" \
        --cflag=-Wno-error=prio-ctor-dtor --ndk-include "${ndk_cc%/bin/*}/sysroot/usr/include"
    s2a_gate_step "$PY" "$android_dir/core-link/runtime-tests/run_stop_admission.py" --out "$out/stop-admission"
    s2a_gate_step "$PY" "$android_dir/core-link/runtime-tests/run_shutdown_result.py" --out "$out/shutdown-result"
    s2a_gate_step "$PY" "$android_dir/core-link/runtime-tests/run_thread_gate.py" --out "$out/thread-gate" \
        --ndk-include "${ndk_cc%/bin/*}/sysroot/usr/include"
    # 游戏进程宿主日志直取口（android/native/logpull.c，不经 logcat）：6 项正例 + 去掉对端身份检查 / 忽略偏移两个变异负对照
    s2a_gate_step "$PY" "$android_dir/core-link/runtime-tests/logpull/run.py" --out "$out/logpull"
else
    s2a_gate_note "未测：run_save_running.py / run.py / run_stop_admission.py / run_shutdown_result.py / run_thread_gate.py / logpull/run.py（安卓组合层）需 Linux（GNU ld --wrap、eventfd、glibc 声明）"
fi
# stderr 接 logcat（android/native/stderr_logcat.c；会话日志接上前 fd 2 是 /dev/null）：纯 POSIX，Mac / Linux 都跑；12 项正例 + 接线 3 项 + 3 个变异负对照
s2a_gate_step "$PY" "$android_dir/core-link/runtime-tests/stderr-logcat/run.py" --out "$out/stderr-logcat"
# Q19/#530：C# 绑定入口 vs Android 单库实际链接定义（fixture + 当前树正例）。
s2a_gate_step python3 "$android_dir/core-link/link_symbols.py"
s2a_gate_step "$PY" "$android_dir/core-link/tests/t_link_symbols.py"
# Cross-compile and partially link the real game loader/provider with the pinned NDK.
s2a_gate_step "$PY" "$android_dir/core-link/test_game_core_closure.py"
# #1309：fault 的 10 个真实 Bionic API34 对象只编不链（crash.c/thread.c 按生产 CMake 带 _GNU_SOURCE）；固定 NDK，不上设备。
s2a_gate_step "$PY" "$android_dir/native/runtime/fault/tests/run_objects.py" --out "$out/fault-owner-objects"
# 真实 NDK 共享链接 / 符号可见性回归（#1309）：entry.S 惰性取核钩子引用的
# g_lazy_core / s2a_guest_return 由测试夹具补齐，生产新增外部符号时这里同步跟平。
# NDK 由测试自己按 link_symbols.find_ndk() 固定解析 29.0.14206865，不信任只按目录判断的环境变量。
s2a_gate_step "$PY" "$android_dir/native/runtime/fault/tests/run_xstack_link.py" --out "$out/xstack-link"
# 真 thread / crash / fault 联合（停世界、暂停、宿主安全点、诊断记录 + 7 个变异体）：要 Linux ARM64 内核 + Bionic 头；macOS 上固定 NDK 编静态程序、进 colima aarch64 虚拟机跑（约 45 秒）。
#   11-29 接线：原先「门禁手动」，diag 模式自 v0.1.0 起红了一整个大版本没人发现。colima 没起 / 没有 NDK 退 75（环境未就绪）
#   环境未就绪（75）不在这里中断整套（12-03：开发机上 colima 没起时 test.sh 跑到这步就退出，后面 19 步从没跑过，那里的「快检查绿」实际不全）：
#   本机没装 colima → 明说「本步未跑、由门禁覆盖」，不影响整套绿；装了没起 / 缺 NDK → 报【黄】、后面各步照跑、整套跑完退 75。别的非零照旧当场退出。
if [ "$(uname -s)" = Darwin ]; then
    set +e
    s2a_gate_step "$PY" "$android_dir/native/runtime/fault/tests/run_thread.py" --out "$out/thread-owner"
    thread_rc=$?
    set -e
    if [ "$thread_rc" = 75 ] && ! command -v colima > /dev/null 2>&1; then
        # 本机根本没装 colima（开发机）：这一步只验 Linux 线程语义，由门禁（门禁机装着 colima，每批跑）覆盖；明说未跑，不拖成黄
        echo "【本步未跑、由门禁覆盖】线程联合单测（run_thread.py）：本机没装 colima，这一步只在门禁跑" >&2
    elif [ "$thread_rc" = 75 ]; then
        s2a_env_unready="线程联合单测（run_thread.py）"
        s2a_gate_note "【黄】线程联合单测环境未就绪（rc=75，装了 colima 但没起 / 缺固定 NDK）：其余各步照跑，整套跑完退 75，不算绿"
    elif [ "$thread_rc" != 0 ]; then
        exit "$thread_rc"
    fi
fi
# Versioned managed-probe ELF contract; same pinned NDK, no AOT or device.
s2a_gate_step "$PY" "$android_dir/cs/savecommit/tests/apk/unit/managed_elf_test.py"

# qa.sh 自测：验证门禁脚本自身的编排逻辑与 preflight 拒绝路径。纯 fixture，不需要 Docker。
s2a_gate_step bash "$android_dir/tests/qa_self_test.sh"
# 10-29 基础设施线接线：其余四支已在上方运行；这里保留新的设备回合契约。
s2a_gate_step "$PY" "$android_dir/tests/device_round_test.py"
# #1449 等价比对工具：纯主机 Python，合成帧 + 负对照，不接触设备。
s2a_gate_step "$PY" "$android_dir/tests/s2a_yuvdiff_test.py"
s2a_gate_step bash "$android_dir/core-runtime/keyboard-tests/run.sh"

# This portable real-backend matrix always runs, including the macOS gate.
# Clear binary overrides only for this test: its private cache must build the
# current source. Production and direct developer tests retain CLI overrides.
# Missing CMake/pinned offline dependencies are errors, never skips/downloads.
echo "Android package C/Python backend matrix: running real rewrites and Java consumers"
(
    unset S2A_REWRITER_C S2A_REWRITER_BUNDLED
    s2a_gate_step "$PY" "$android_dir/tests/make_pack_rewriter_test.py" -v
# 多程序合集安卓包（#3254）：子包嵌进 programs/<n>/、根 artifact programs[]（序号连续、程序号 = 根 + n、只许一层）；负对照 2 处
s2a_gate_step "$PY" "$android_dir/tests/make_pack_programs_test.py"
)
# buf_pre 变异测试缺 lavapipe / 验证层变量时开头就说清并退 75，不跑出像真红的「expected assertion absent」；负对照 1 处
s2a_gate_step "$PY" "$android_dir/tests/vk/buf_pre_env_test.py"
# 池表快照数组的同尺寸块回收（pool_blk_get / put / drain）：手算命中 / 落空 / 满槽 / 清空 + 接线结构 + 负对照
s2a_gate_step "$PY" "$android_dir/tests/pool_blk_test.py"

# Offline codec build/packaging regression (source preparation is explicit).
s2a_gate_step python3 "$android_dir/tests/game_library_import_test.py"
# #528 第 15 项：库页「上一局异常结束」提示（真 LibraryActivity + 导入用例的替身；3 个负对照）
s2a_gate_step python3 "$android_dir/tests/last_session_notice_test.py"
s2a_gate_step python3 "$android_dir/codecs/tests/build_test.py"
s2a_gate_step "$PY" "$android_dir/codecs/tests/managed_test.py"
# #1131：宿主原生构建契约——后端路由 / NativeAOT 静态归档校验 / docker↔host 产物等价核对。
s2a_gate_step "$PY" "$android_dir/tests/build_backend_test.py"
# 宿主准备编排：首次（缓存里还没有固定 .NET SDK）先引导 SDK 再算依赖清单，一次写出完成标记。
s2a_gate_step "$PY" "$android_dir/tests/host_prepare_test.py"
s2a_gate_step "$PY" "$android_dir/tests/archive_check_test.py"
s2a_gate_step "$PY" "$android_dir/tests/compare_apks_test.py"
s2a_gate_step "$PY" "$android_dir/tools/test_compare_apks.py"
s2a_gate_step "$PY" "$android_dir/cs/test_nuget_verify.py"
s2a_gate_step "$PY" "$android_dir/cs/test_static_cache.py"
# doctor 源码布局与缓存契约（版本表、NDK 宿主目录、codec recipe-key 缓存）。
s2a_gate_step "$PY" -B "$android_dir/doctor/test_doctor.py"
# 门禁子项键：每步恰好一个键、bash / python 归键一致、挑键宁多勿漏、GATE_ONLY 只跑名单里的键（android/tools/gate_keys.*）
s2a_gate_step "$PY" "$android_dir/tests/gate_keys_test.py"
if [ -n "${S2A_GK_ON:-}" ]; then
    echo "安卓门禁子项键 ${GATE_ONLY:-全部}：跑 ${S2A_GK_RUN} 步、跳过 ${S2A_GK_SKIP} 步"
    [ "$S2A_GK_RUN" -gt 0 ] || { s2a_gate_note "【红】安卓门禁子项键 ${GATE_ONLY:-全部} 一步都没跑（键表与 test.sh 对不上）"; exit 1; }
fi
# 前面有步环境未就绪：其余各步已全部跑完且都过，整套仍退 75（环境未就绪 ≠ 绿）
if [ -n "${s2a_env_unready:-}" ]; then
    echo "【黄】安卓快检查：其余各步已跑完，${s2a_env_unready}环境未就绪，整套退 75" >&2
    exit 75
fi
