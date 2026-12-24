#!/usr/bin/env bash
# Prebuild the extraction tool host for the builder guest (glibc linux-arm64), same
# source pin as build_payload.sh / prebuilt_vklib.sh:
#
#   bash android/builder/prebuilt_host.sh
#
# Output (staged, payload-ready; build_payload.sh copies it into
# tool/s2a/Binaries/Prepare/host/):
#   /tmp/s2a-vklib-prebuilt/host/
#     s2arm-host     the extraction tool host (DM_OODLE_SERVE / DM_OODLE_JOB; glibc)
#     .src_digest    sha256 over android/builder/hostguest/*.c (the guest-side sources)
#
# Why a guest-only prebuilt (not the Mac `make host` artifact): the Mac host is a
# macOS binary (plat_apple.c, mach/vm_allocate, vaguard, Foundation) — the builder
# guest is a glibc linux-arm64 rootfs with no compiler, so `make host` on-device
# fails with `make: command not found` (Pokémon Legends Z-A on-device build, 2026-12).
# This prebuilt is the SAME runtime sources compiled for the guest, tool mode only:
# it loads the on-device rewritten modules (android-ABI fixups) and serves the game's
# own Oodle decoder exactly like the Mac tool mode (runtime/src/host_main.c tool path).
#
# Platform leg (android/builder/hostguest/):
#   plat_linux.c   plat.h contract on glibc: mmap window reserve, sigaction faults,
#                  TSD slot-table offset probed at runtime (same technique as
#                  ohos/native/tsd_ohos.c — glibc's struct pthread offset is not
#                  a constant), direct guest-memory access.
#   tool_main.c    tool-mode entry mirroring host_main.c host_run's tool block:
#                  window (vawin ctor) -> crash/term -> caps -> load modules ->
#                  NPDM layout -> C# gate (no C# service layer on glibc: LZ5/GLSLC
#                  games exit 3 = the extract stage turns that into a direct-gap
#                  yellow) -> decode-span preflight -> guest thread (decode) -> exit.
#   stubs_linux.c  explicit stand-ins for android-native hooks the routed runtime
#                  sources reference (vm owner, fault dispatcher, NRO rewrite, ...).
#
# Source routing (the "android branch is the POSIX branch" rule): the closure files
# carry `#if defined(__ANDROID__) || defined(__OHOS__)` legs that are plain POSIX.
# The staging step adds a S2A_TOOL_HOST_LINUX leg to those conditionals (mechanical,
# listed below), plus:
#   platform/plat_asm.h   a linux leg: ELF asm naming + TSD base pair (g_s2a_tsdoff,
#                         set by plat_linux.c after the probe)
#   runtime/src/entry.S   the two `#if defined(__OHOS__)` TSD sites take the linux build
#   runtime/src/loader.c  the NRO-reload branch gets an explicit refuse (nn::ro never
#                         runs in tool mode); svc_mem.c's loader_store64 takes the
#                         android leg (/proc/self/maps page protection)
# Two decode-path caveats are handled by the preflight in tool_main.c: android-ABI
# rewritten code computes slot bases as `tpidr_el0 - 8` (bionic_tls), which is not a
# slot table on glibc — if the decoder span contains such slot accesses, svc, or TP
# reads, the prebuilt refuses (exit 3, direct-gap) instead of executing garbage.
#
# Device-side checks (NOT done here): running the host and the TSD probe need the
# real guest; they are exercised when build_payload.sh assembles and on the device.
set -euo pipefail

REF=${S2ARM_REF:-HEAD}   # 与 build_payload.sh 同一口径：本仓当前提交
REPO=${S2ARM_REPO:-$(cd "$(dirname "$0")/../.." && pwd -P)}
STAGE=${S2A_HOST_SRC:-/tmp/s2a-host-prebuilt-src}             # patched staging (throwaway)
CLANGDIR=${S2A_DSX_CLANG:-/opt/homebrew/opt/llvm/bin}   # full LLVM dir (Apple clang has no linux target)
# 缺省 sysroot 按 inputs.lock 取（nixport-sysroot-arm64，纯 Debian 13 原版）；显式给 S2A_DSX_SYSROOT 就用给的
[ -n "${S2A_DSX_SYSROOT:-}" ] || bash "$(dirname -- "${BASH_SOURCE[0]}")/fetch_inputs.sh" nixport-sysroot-arm64
SYSROOT=${S2A_DSX_SYSROOT:-${S2A_BUILDER_CACHE:-${HOME}/.s2arm/android/builder-cache}/arm64-sysroot}
OUT=${S2A_PREBUILT_VKLIB_OUT:-/tmp/s2a-vklib-prebuilt}
HG=$(cd "$(dirname "$0")/hostguest" && pwd -P)
MACRO=S2A_TOOL_HOST_LINUX
CLANG=$CLANGDIR/clang
BINDIR=$CLANGDIR   # llvm-strip / llvm-readelf
# Homebrew 新版 llvm 不再带 ld.lld（lld 单独成包：brew install lld）；-fuse-ld=lld 先找 clang 同目录再找 PATH
LLD_DIR=${S2A_LLD_DIR:-$([[ -x $CLANGDIR/ld.lld ]] && echo "$CLANGDIR" || dirname "$(command -v ld.lld 2>/dev/null || echo /nonexistent)")}
[[ -x $CLANG && -x $BINDIR/llvm-strip && -x $BINDIR/llvm-readelf && -x $BINDIR/llvm-nm && -x $LLD_DIR/ld.lld ]] \
    || { echo "需要完整 LLVM 工具集（clang/llvm-strip/llvm-readelf/llvm-nm）及 ld.lld；可设 S2A_DSX_CLANG / S2A_LLD_DIR" >&2; exit 1; }
export PATH="$LLD_DIR:$CLANGDIR:$PATH"
[[ -d $SYSROOT/usr/include && -e $SYSROOT/usr/lib/gcc/aarch64-linux-gnu/14/crtbeginS.o ]] \
    || { echo "sysroot 缺 Debian 头 / GCC-14 安装: $SYSROOT" >&2; exit 1; }

# ---- staging: pinned source (git archive at REF, read-only) + the linux routing patches -------
rm -rf "$STAGE"
mkdir -p "$STAGE/runtime" "$STAGE/platform" "$STAGE/android/native" "$STAGE/graphics" "$STAGE/shim"
git -C "$REPO" rev-parse --verify -q "$REF^{commit}" > /dev/null \
    || { echo "REF 取不到: ${REF}（$REPO 里没有，fetch 后再跑）" >&2; exit 1; }
# android/native 顶层头文件整类带上：module.c 新加的同目录头（如单款 Mod 表）不再因不在清单里而缺件编不过
git -C "$REPO" archive "$REF" runtime platform \
    android/native/module.c ':(glob)android/native/*.h' android/native/runtime \
    graphics/track graphics/nvn/gfx/nvn \
    | tar -x -C "$STAGE"
rm -rf "$STAGE/graphics/nvn/gfx/nvn/tests"
[[ -d $STAGE/runtime/src && -f $STAGE/android/native/module.c ]] \
    || { echo "archive 少文件（runtime / android/native）" >&2; exit 1; }
cat > "$STAGE/shim/TargetConditionals.h" <<'EOH'
/* probe shim for the tool-host build: the routed closure never takes the apple
   branches, but a few files include <TargetConditionals.h> unconditionally on the
   non-routed path (gfxmode.c). All-zero keeps those branches off. */
#ifndef TARGET_CONDITIONALS_H
#define TARGET_CONDITIONALS_H
#define TARGET_OS_IPHONE 0
#define TARGET_OS_OSX 0
#define TARGET_OS_TV 0
#define TARGET_CPU_ARM64 1
#endif
EOH

python3 - "$STAGE" "$MACRO" <<'PY'
import re, sys, pathlib
root = pathlib.Path(sys.argv[1]); MACRO = sys.argv[2]

# ① mechanical routing: the android/OHOS legs are plain POSIX; add the linux leg
files = ["runtime/src/loader.c", "runtime/src/svc_mem.c", "runtime/src/crash.c", "runtime/src/traps.c",
         "runtime/src/xstack.c", "runtime/src/logcon.c", "runtime/src/lowva.c", "runtime/src/boot.c",
         "runtime/src/vawin.c", "runtime/src/selfcheck.c", "runtime/src/gfxmode.c", "runtime/src/det.c",
         "runtime/src/direct_host.c", "runtime/src/gate.c",
         "runtime/src/emul_ld.c", "runtime/src/emul_sp.c", "runtime/src/emul_st.c",
         "android/native/module.c"]
for rel in files:
    p = root / rel
    s = p.read_text(encoding="utf-8")
    a = s.replace("defined(__ANDROID__) || defined(__OHOS__)",
                  f"defined({MACRO}) || defined(__ANDROID__) || defined(__OHOS__)")
    a = a.replace("!defined(__ANDROID__) && !defined(__OHOS__)",
                  f"!defined({MACRO}) && !defined(__ANDROID__) && !defined(__OHOS__)")
    n = len(re.findall(MACRO, a))
    p.write_text(a, encoding="utf-8")
    print(f"  {rel}: {n} sites")

# ② loader.c: NRO reload has no linux leg (nn::ro never runs in tool mode) — refuse
p = root / "runtime/src/loader.c"
s = p.read_text(encoding="utf-8")
old = "#elif defined(__ANDROID__)\n        if ((rc = nro_reset_android(m, e))) { pthread_mutex_unlock(&g_nro_mu); return rc; }"
new = (f"#elif defined({MACRO})\n"
       "        die(\"nn::ro 重装 NRO：工具宿主没有这条路径（工具模式不跑 nn::ro）\");\n"
       "#elif defined(__ANDROID__)\n"
       "        if ((rc = nro_reset_android(m, e))) { pthread_mutex_unlock(&g_nro_mu); return rc; }")
assert old in s, "loader.c NRO-reload anchor not found"
assert new not in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
# ③ svc_mem.c: loader_store64 (RELRO 补绑写) takes the android leg (/proc/self/maps 保护读)
p = root / "runtime/src/svc_mem.c"
s = p.read_text(encoding="utf-8")
old2 = "#elif defined(__ANDROID__)\n// 安卓同一语义"
new2 = f"#elif defined({MACRO}) || defined(__ANDROID__)\n// 安卓同一语义"
assert old2 in s, "svc_mem.c loader_store64 anchor not found"
assert new2 not in s
s = s.replace(old2, new2, 1)
p.write_text(s, encoding="utf-8")
print("  loader.c NRO-reload refuse + svc_mem.c store64 leg")

# ④ plat_asm.h: linux leg (ELF asm naming; TSD base pair like OHOS, offset from plat_linux.c)
p = root / "platform/plat_asm.h"
s = p.read_text(encoding="utf-8")
leg = (
f"#elif defined({MACRO})\n\n"
"// glibc（builder guest 工具宿主）：槽表基址 = tpidr_el0 + 运行时探测偏移（plat_linux.c 算好存\n"
"// g_s2a_tsdoff，同鸿蒙 musl 口径；符号名无下划线，ELF）。reg 与 scratch 必须不同；不碰 flags 与栈。\n"
"#define PLAT_TSD_BASE_PAIR(reg, scratch) \\\n"
"    adrp scratch, g_s2a_tsdoff; \\\n"
"    ldr scratch, [scratch, :lo12:g_s2a_tsdoff]; \\\n"
"    mrs reg, tpidr_el0; \\\n"
"    add reg, reg, scratch; \\\n"
"    sub reg, reg, #8\n\n"
"#define PLAT_ASM_SYM(sym)         sym\n"
"#define PLAT_ASM_ADRP(reg, sym)   adrp reg, sym\n"
"#define PLAT_ASM_ADD(reg, sym)    add reg, reg, :lo12:sym\n"
"#define PLAT_ASM_LDR(reg, base, sym) ldr reg, [base, :lo12:sym]\n\n")
assert "#elif defined(__OHOS__)" in s
assert f"defined({MACRO})" not in s
s = s.replace("#elif defined(__OHOS__)", leg + "#elif defined(__OHOS__)", 1)
s = s.replace("expected __APPLE__, __ANDROID__ or __OHOS__",
              f"expected __APPLE__, __ANDROID__, __OHOS__ or {MACRO}")
p.write_text(s, encoding="utf-8")
print("  plat_asm.h linux leg")

# ⑤ entry.S: the __OHOS__ TSD sites (PLAT_TSD_BASE_PAIR) + .note.GNU-stack tail take linux too
p = root / "runtime/src/entry.S"
s = p.read_text(encoding="utf-8")
n = s.count("#if defined(__OHOS__)")
assert n >= 2, f"entry.S OHOS sites: {n}"
s = s.replace("#if defined(__OHOS__)", f"#if defined(__OHOS__) || defined({MACRO})")
p.write_text(s, encoding="utf-8")
print(f"  entry.S: {n} sites")
PY

# ---- compile ---------------------------------------------------------------------------------
OUT=$(mkdir -p "$OUT" && cd "$OUT" && pwd -P)
OBJ=$STAGE/obj BIN=$OUT/host
rm -rf "$OBJ" && mkdir -p "$OBJ" "$BIN"
CFLAGS="--target=aarch64-linux-gnu --sysroot=$SYSROOT --gcc-install-dir=$SYSROOT/usr/lib/gcc/aarch64-linux-gnu/14 -fuse-ld=lld -O2 -g -Wall -Wextra -Wno-unused-parameter -Wno-unknown-pragmas -D_GNU_SOURCE -D$MACRO"
INC="-I$STAGE -I$STAGE/runtime/include -I$STAGE/runtime/src -I$STAGE/platform -I$STAGE/android/native -I$STAGE/graphics/nvn/gfx/nvn/include -I$STAGE/graphics/track -I$STAGE/shim -I$STAGE/graphics/nvn/gfx/nvn"
CORE="gfxmode alt ap_host caps cpatch gdefaults det dguard direct_host emul_ld emul_sp emul_st fps gate layout libc loader loadprog logcap nrodefer glslc_tool oodle_tool os pack_apply patch patch_data playtime qladder qladder_host qprompt qprompt_host selfcheck session snapsw svc_mem text_input thread web_page widen widen_remember"
SRCS=""
for n in $CORE; do SRCS="$SRCS $STAGE/runtime/src/$n.c"; done
SRCS="$SRCS $STAGE/runtime/src/boot.c $STAGE/runtime/src/crash.c $STAGE/runtime/src/logcon.c $STAGE/runtime/src/lowva.c \
$STAGE/runtime/src/traps.c $STAGE/runtime/src/vawin.c $STAGE/runtime/src/xstack.c $STAGE/runtime/src/guest_main.c \
$STAGE/runtime/src/entry.S $STAGE/android/native/module.c $STAGE/graphics/track/track.c \
$STAGE/android/native/runtime/tracking/platform.c $STAGE/android/native/runtime/tracking/readonly_copy.c \
$STAGE/android/native/runtime/tracking/runtime.c $STAGE/android/native/runtime/tracking/registry.c \
$STAGE/android/native/runtime/vm/backing.c \
$HG/plat_linux.c $HG/tool_main.c $HG/stubs_linux.c"
LOG=$STAGE/build.log; : > "$LOG"
for f in $SRCS; do
  o=$OBJ/$(basename "$f" | sed 's/\.[^.]*$//').o
  "$CLANG" $CFLAGS $INC -c "$f" -o "$o" 2>> "$LOG" || { grep -m6 "error" "$LOG" >&2; echo "编译失败：${f}（全文 ${LOG}）" >&2; exit 1; }
done
"$CLANG" $CFLAGS -o "$BIN/s2arm-host" "$OBJ"/*.o -lm -lpthread 2>> "$LOG" \
    || { grep -m10 "error\|undefined" "$LOG" >&2; echo "链接失败（全文 ${LOG}）" >&2; exit 1; }
"$BINDIR/llvm-strip" --strip-debug "$BIN/s2arm-host"   # 载荷不带调试段（engine 二进制同口径）

# ---- verify (all red here = stop, nothing ships) ---------------------------------------------
echo ">> verify"
file "$BIN/s2arm-host" | grep -q "ELF 64-bit LSB.*ARM aarch64" \
    || { echo "s2arm-host 不是 aarch64 ELF: $(file "$BIN/s2arm-host")" >&2; exit 1; }
NEED=$("$BINDIR/llvm-readelf" -d "$BIN/s2arm-host" | grep -c "NEEDED.*lib[cm]\.so\.6")
[[ $NEED == 2 ]] || { echo "s2arm-host 动态依赖不对（只要 libc + libm，都要在载荷保留面）: $("$BINDIR/llvm-readelf" -d "$BIN/s2arm-host" | grep NEEDED)" >&2; exit 1; }
INTERPS=$("$BINDIR/llvm-readelf" -l "$BIN/s2arm-host" | grep -c "INTERP")
[[ $INTERPS -ge 1 ]] || { echo "s2arm-host 没有 PT_INTERP（patch_interp 改写不了它）" >&2; exit 1; }
# 关键符号：主入口与工具协议面（可执行文件不导出 .dynsym，查全符号表）
SYMS=$("$BINDIR/llvm-nm" --defined-only "$BIN/s2arm-host")
for sym in main s2a_oodle_tool_on s2a_oodle_tool_needs_sdk s2a_oodle_tool_maybe s2a_glslc_tool_on; do
    grep -q " $sym\$" <<< "$SYMS" || { echo "s2arm-host 缺符号: $sym" >&2; exit 1; }
done
# 源码↔二进制一致性旁注（vklib .src_digest 模式）：digest = guest 侧 C 源；build_payload.sh
# 组装期对拍仓库现值——hostguest 源改了没重编，红在组装不上手机。
D=$(cat "$HG/plat_linux.c" "$HG/tool_main.c" "$HG/stubs_linux.c" | shasum -a 256 | awk '{print $1}')
printf '%s\n' "$D" > "$BIN/.src_digest"
chmod 755 "$BIN/s2arm-host"
du -sh "$BIN" | awk '{print "   " $1 "  -> " $2}'
echo ">> staged: $BIN （digest ${D:0:16}…）"
