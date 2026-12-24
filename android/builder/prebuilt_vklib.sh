#!/usr/bin/env bash
# Prebuild the on-device-offline-shaders P1 payload tools on the Mac (tasks 2.1/2.2):
#
#   bash android/builder/prebuilt_vklib.sh
#
# Outputs (staged, payload-ready; build_payload.sh copies the whole dsh_vklib/ dir into
# $work/tool/s2a/Binaries/Prepare/):
#   /tmp/s2a-vklib-prebuilt/dsh_vklib/
#     dsh_vklib                      the .NET AppHost (linux-arm64 glibc ELF; framework-dependent)
#     dsh_vklib.dll + deps.json + runtimeconfig.json + dependency dlls/satellites
#     .src_digest                    = staged tree's dsh_batch.src_digest(S2A.DshVkLib.csproj)
#     .vkfpv                         = VkFp.V (16 hex), msbuild -t:VkFpPrint on the same source
#     libdsx.so                      graphics/dsx Makefile linux target, cross-built glibc
#   /tmp/s2a-vklib-prebuilt/shmredirect/  libshmredirect.so + .src_digest（⑤）
#   /tmp/s2a-vklib-prebuilt/execld/       libs2a_execld.so + .src_digest（⑤b，execve 垫片 → rootfs/usr/lib/s2a/）
#
# Why framework-dependent (design 预留回退，over the bionic NativeAOT main path): the bionic Exe
# publish cannot link (ILCompiler has no Android crt) and patch_interp would break a bionic
# interpreter anyway (proposal.md 偏差 2). The AppHost rides the exact mechanism nx_unpack
# already uses: patch_interp points its PT_INTERP at the payload rootfs loader, DOTNET_ROOT
# (guestEnv) gives it hostfxr + the shared runtime, dsh_vklib.py's NAMES lookup finds the file
# named `dsh_vklib` and prebuilt()/fp() hit unchanged (v0.7.0 needs no lookup patch).
#
# Why glibc libdsx (not the design's original NDK bionic target): the process that dlopens it
# is the payload's glibc runtime. Sysroot is an arm64 Debian 13 sysroot (S2A_DSX_SYSROOT) — the same
# payload rootfs tar has /usr/include but NOT the Debian C++ headers (usr/include/c++/N was
# pruned); arm64-sysroot is the same Debian 13 set the payload rootfs came from (glibc
# 2.41-12+deb13u4 / libstdc++.so.6.0.33 in both, checked), plus the GCC-14 install dir clang
# needs for crt*/libgcc.
#
# Device-dependent checks (NOT done here): running the AppHost and dlopen'ing libdsx need the
# real guest. They are first exercised when build_payload.sh assembles the payload and finally
# on the device (P2).
set -euo pipefail

REF=${S2ARM_REF:-HEAD}   # 与 build_payload.sh 同一口径：本仓当前提交
SRC=${S2A_SRC:-/tmp/s2a-070-src}                             # read-only working copy (shared clone)
REPO=${S2ARM_REPO:-$(cd "$(dirname "$0")/../.." && pwd -P)}
# 缺省 sysroot 按 inputs.lock 取（nixport-sysroot-arm64，纯 Debian 13 原版）；显式给 S2A_DSX_SYSROOT 就用给的
[ -n "${S2A_DSX_SYSROOT:-}" ] || bash "$(dirname -- "${BASH_SOURCE[0]}")/fetch_inputs.sh" nixport-sysroot-arm64
SYSROOT=${S2A_DSX_SYSROOT:-${S2A_BUILDER_CACHE:-${HOME}/.s2arm/android/builder-cache}/arm64-sysroot}
CLANG=${S2A_DSX_CLANG:-/opt/homebrew/opt/llvm/bin}           # full LLVM (Apple clang has no linux target)
OUT=${S2A_PREBUILT_VKLIB_OUT:-/tmp/s2a-vklib-prebuilt}
# Homebrew 新版 llvm 不再带 ld.lld（lld 单独成包：brew install lld）；-fuse-ld=lld 先找 clang 同目录再找 PATH
LLD_DIR=${S2A_LLD_DIR:-$([[ -x $CLANG/ld.lld ]] && echo "$CLANG" || dirname "$(command -v ld.lld 2>/dev/null || echo /nonexistent)")}
[[ -x $CLANG/clang && -x $CLANG/llvm-strip && -x $CLANG/llvm-readelf && -x $CLANG/llvm-nm && -x $LLD_DIR/ld.lld ]] \
    || { echo "需要完整 LLVM 工具集（clang/llvm-strip/llvm-readelf/llvm-nm）及 ld.lld；可设 S2A_DSX_CLANG / S2A_LLD_DIR" >&2; exit 1; }
export PATH="$LLD_DIR:$CLANG:$PATH"

# ---- source snapshot -----------------------------------------------------------------------
if [[ ! -d $SRC/.git ]] || [[ $(git -C "$SRC" rev-parse HEAD 2>/dev/null) != "$REF" ]]; then
    rm -rf "$SRC"
    git clone --shared -q "$REPO" "$SRC"
    git -C "$SRC" checkout -q --detach "$REF"
fi
[[ $(git -C "$SRC" rev-parse HEAD) == "$REF" ]] || { echo "源快照不对: $SRC" >&2; exit 1; }
# /tmp 是 /private/tmp 的符号链接：DshXfp/VkFp 的哈希任务按 StartsWith(root) 收文件，工程目录与
# 文件列表必须同一前缀写法（实测混用报「翻译器指纹输入不在仓库里」）。OUT 同理（mktemp 类路径都走真名）。
SRC=$(cd "$SRC" && pwd -P)
OUT=$(mkdir -p "$OUT" && cd "$OUT" && pwd -P)
STAGE=$OUT/dsh_vklib

DOTNET=${S2A_DOTNET:-$(bash "$SRC/android/cs/build.sh" --print-dotnet | tail -1)}
[[ -x $DOTNET ]] || { echo "no dotnet from android/cs/build.sh --print-dotnet" >&2; exit 1; }
DN_ENV=(DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1)
echo ">> dotnet: $DOTNET / ref: $REF"

# ---- ① dsh_vklib publish (framework-dependent, linux-arm64) ---------------------------------
# -m:1：并行 publish 下 ref 程序集重生成与依赖工程编译有窗口竞态（实测 CS0006: Metadata file
#   'obj/Release/net10.0/ref/Ryujinx.Common.dll' could not be found）；工程图很小，串行换确定性。
rm -rf "$OUT/publish" "$OUT/dsx" && mkdir -p "$OUT/publish"
env "${DN_ENV[@]}" "$DOTNET" publish "$SRC/graphics/tools/direct/vklib/S2A.DshVkLib.csproj" \
    -c Release -r linux-arm64 --no-self-contained -m:1 -o "$OUT/publish" -nologo -v q "-p:PathMap=$SRC=/_/" \
    || { echo "dsh_vklib publish 失败" >&2; exit 1; }
for f in dsh_vklib dsh_vklib.dll dsh_vklib.runtimeconfig.json dsh_vklib.deps.json; do
    [[ -e $OUT/publish/$f ]] || { echo "publish 缺 $f" >&2; exit 1; }
done
file "$OUT/publish/dsh_vklib" | grep -q "ELF 64-bit LSB.*ARM aarch64" \
    || { echo "AppHost 不是 linux aarch64 ELF: $(file "$OUT/publish/dsh_vklib")" >&2; exit 1; }

# ---- ② sidecars ------------------------------------------------------------------------------
# .src_digest 按载荷实际携带的源码集算：guest 的 prebuilt() 用载荷里那份（无 compat/）源码树 +
# 同一个守卫补丁算摘要——发版侧必须同一文件集同一函数才相等。VkFp.V / Xfp 与载荷裁剪无关
# （输入都是具体列出的文件），仍按完整 clone 现算（bundle_engine 同口径）。
if [[ -z ${S2A_PAYLOAD_ARCHIVE:-} ]]; then
    S2A_PAYLOAD_ARCHIVE="pack runtime android tools launchers graphics translator services"
fi
PRUNE_DIRS="android/tests launchers/macos launchers/windows graphics/nvn/tests graphics/tools/direct/tests"
#   ↑ 与 build_payload.sh 的 s2a 源裁剪清单一致（文件集变 = 摘要变；漂移由组装期摘要对拍当场红）
rm -rf "$OUT/dstree" && mkdir -p "$OUT/dstree"
git -C "$SRC" archive "$REF" $S2A_PAYLOAD_ARCHIVE | tar -x -C "$OUT/dstree"
for d in $PRUNE_DIRS; do rm -rf "$OUT/dstree/$d"; done
V=$(PYTHONDONTWRITEBYTECODE=1 python3 -I "$OUT/dstree/graphics/tools/direct/vklib/dsh_vklib.py" --src-digest)
D=$(PYTHONDONTWRITEBYTECODE=1 python3 -I "$SRC/graphics/tools/direct/vklib/dsh_vklib.py" fp)
[[ $V =~ ^[0-9a-f]{64}$ ]] || { echo "src_digest 不像 sha256: '$V'" >&2; exit 1; }
[[ $D =~ ^[0-9a-f]{16}$ ]] || { echo "VkFp.V 不是 16 hex: '$D'" >&2; exit 1; }
X=$(PYTHONDONTWRITEBYTECODE=1 python3 -I "$SRC/translator/dmsh_chain.py" --xfp)
[[ $X =~ ^[0-9a-f]{16}$ ]] || { echo "Xfp 不是 16 hex: '$X'" >&2; exit 1; }
echo ">> src_digest=$V  VkFp.V=$D  Xfp=$X"

# ---- ③ libdsx.so: graphics/dsx Makefile linux target, cross toolchain -----------------------
# CC 不带 -fuse-ld=lld：Makefile 的 C 循环带 -Werror，链接器选项在 -c 下报 unused 而 fail。
COMMON=(--target=aarch64-linux-gnu --sysroot=$SYSROOT
        --gcc-install-dir=$SYSROOT/usr/lib/gcc/aarch64-linux-gnu/14
        -isystem $SYSROOT/usr/include/c++/14
        -isystem $SYSROOT/usr/include/aarch64-linux-gnu/c++/14
        -isystem $SYSROOT/usr/include/c++/14/backward
        -isystem $SYSROOT/usr/include/aarch64-linux-gnu)
[[ -d $SYSROOT/usr/include/c++/14 && -e $SYSROOT/usr/lib/gcc/aarch64-linux-gnu/14/crtbeginS.o ]] \
    || { echo "sysroot 缺 Debian C++ 头 / GCC-14 安装: $SYSROOT" >&2; exit 1; }
# 日志落文件再核退出码：不把 make 接进 grep 管道（全静默的成功 make 会让 grep -v 退出 1，pipefail 误判失败）
if ! make -s -j"$(getconf _NPROCESSORS_ONLN)" -C "$SRC/graphics/dsx" ROOT="$SRC" SRCDIR="$SRC/graphics/dsx" \
        OUT="$OUT/dsx" CC="$CLANG/clang ${COMMON[*]}" CXX="$CLANG/clang++ ${COMMON[*]} -fuse-ld=lld" \
        "$OUT/dsx/linux/libdsx.so" > "$OUT/dsx_build.log" 2>&1; then
    grep -v "unused during compilation" "$OUT/dsx_build.log" | tail -8 >&2
    echo "libdsx.so 交叉编译失败（全文 $OUT/dsx_build.log）" >&2
    exit 1
fi

# ---- ④ stage the payload dir (whole publish output minus pdbs, + sidecars + libdsx) ---------
rm -rf "$STAGE" && mkdir -p "$STAGE"
rsync -a --exclude='*.pdb' "$OUT/publish/" "$STAGE/"
printf '%s\n' "$V" > "$STAGE/.src_digest"
printf '%s\n' "$D" > "$STAGE/.vkfpv"
cp "$OUT/dsx/linux/libdsx.so" "$STAGE/libdsx.so"
"$CLANG/llvm-strip" --strip-debug "$STAGE/libdsx.so"   # 载荷不带调试段（engine 二进制同口径）；动态符号保留
chmod 755 "$STAGE/dsh_vklib" "$STAGE/libdsx.so"

# ---- ⑤ libshmredirect.so: /dev/shm 重定向（LD_PRELOAD） --------------------------------------
# 真机根因（Y700，v0.7.0 载荷刷新日志 + split.log 抓取）：安卓的 /dev/shm 是 root:root 0000，
# glibc 的 POSIX 具名信号量（sem_open）与 shm_open 都落在 /dev/shm 下面，Python multiprocessing
# 两处都要它（ProcessPoolExecutor 的队列锁 SemLock、mp.Value 的 heap.Arena）——抽取阶段
# shader_split.py 在建进程池一步 FileNotFoundError 退 3、nxsh_extract.py 开工即
# PermissionError，整条直连链在手机上永远「离线 0 支、运行时首遇现编」。
# 桌面三平台都有可写的共享内存目录，引擎代码本身没错；补这块 = 给 guest 环境补上桌面已有的
# 前提：LD_PRELOAD 这一个 .so，把 /dev/shm 下的一切路径改写到 S2A_SHM_DIR（App 私有可写目录）。
# 挂载面终态：只罩抽取段 Python 进程树（stage_extract.sh 补丁是唯一挂载点）——NativeAOT/dotnet
# 进程预载会段错误（nx_unpack --inspect 真机实测，根因未查），不要扩到其它阶段。S2A_SHM_DIR
# 未设时全部转发真 glibc 函数（零干预，开发机无害）；设了才改写——sem_open / shm_open 不能经
# glibc 改写（它无条件再加 /dev/shm 前缀），在 shim 里按 glibc 同款布局自实现：S2A_SHM_DIR 下的
# 文件 MAP_SHARED + pshared 信号量（futex 打在共享映射上，不要求 tmpfs）。
SHMSRC=$(cd "$(dirname "$0")/shmredirect" && pwd -P)/libshmredirect.c
[[ -f $SHMSRC ]] || { echo "缺 shim 源码: $SHMSRC" >&2; exit 1; }
rm -rf "$OUT/shmredirect" && mkdir -p "$OUT/shmredirect"
"$CLANG/clang" --target=aarch64-linux-gnu --sysroot=$SYSROOT \
    --gcc-install-dir=$SYSROOT/usr/lib/gcc/aarch64-linux-gnu/14 -fuse-ld=lld \
    -O2 -fPIC -shared -Wall -Wextra -o "$OUT/shmredirect/libshmredirect.so" "$SHMSRC" \
    || { echo "libshmredirect.so 交叉编译失败" >&2; exit 1; }
"$CLANG/llvm-strip" --strip-debug "$OUT/shmredirect/libshmredirect.so"
file "$OUT/shmredirect/libshmredirect.so" | grep -q "ELF 64-bit LSB shared object, ARM aarch64" \
    || { echo "libshmredirect.so 不是 aarch64 ELF shared object" >&2; exit 1; }
NEED=$("$CLANG/llvm-readelf" -d "$OUT/shmredirect/libshmredirect.so" | grep -c "NEEDED.*libc\.so\.6")
[[ $NEED == 1 ]] || { echo "libshmredirect.so 动态依赖不对（只许 libc）" >&2; exit 1; }
for sym in open open64 openat creat unlink unlinkat stat lstat fstatat access faccessat \
           mkdir mkdirat sem_open sem_unlink shm_open shm_unlink; do
    "$CLANG/llvm-nm" -D --defined-only "$OUT/shmredirect/libshmredirect.so" | grep -q " $sym\$" \
        || { echo "libshmredirect.so 缺导出: $sym" >&2; exit 1; }
done
# 源码↔二进制一致性旁注（vklib .src_digest 同模式）：.src_digest = shim 源文件 sha256，
# build_payload.sh 组装期对拍仓库现值——源码改了没重编，红在组装不上手机。
shasum -a 256 "$SHMSRC" | awk '{print $1}' > "$OUT/shmredirect/.src_digest"
chmod 755 "$OUT/shmredirect/libshmredirect.so"

# ---- ⑤b libs2a_execld.so: execve 垫片（LD_PRELOAD，glibc 侧） ------------------------------------
# 安卓 targetSdk ≥ 29 不许 execve App 数据目录里的文件；垫片把 guest 的 execve / posix_spawn 改写成「经跳板起 ld.so +
# 目标」（android/builder/execld/libs2a_execld.c 头注）。build_payload.sh 放进 rootfs/usr/lib/s2a/（App 的 PackEnv 按这个
# 路径找、GlibcProcess 以 S2A_GLD_PRELOAD 交给顶层进程）。只依赖 libc（glibc 2.34 起 dlsym 在 libc 里）。
# 末段另接只读 open / stat / access：手机出包原地读时原件按路径打不开，改走 App 交下来的描述符（S2A_SRC_FDS）。
EXECLDSRC=$(cd "$(dirname "$0")/execld" && pwd -P)/libs2a_execld.c
[[ -f $EXECLDSRC ]] || { echo "缺垫片源码: $EXECLDSRC" >&2; exit 1; }
rm -rf "$OUT/execld" && mkdir -p "$OUT/execld"
"$CLANG/clang" --target=aarch64-linux-gnu --sysroot=$SYSROOT \
    --gcc-install-dir=$SYSROOT/usr/lib/gcc/aarch64-linux-gnu/14 -fuse-ld=lld \
    -O2 -fPIC -shared -Wall -Wextra -Werror -o "$OUT/execld/libs2a_execld.so" "$EXECLDSRC" \
    || { echo "libs2a_execld.so 交叉编译失败" >&2; exit 1; }
"$CLANG/llvm-strip" --strip-debug "$OUT/execld/libs2a_execld.so"
file "$OUT/execld/libs2a_execld.so" | grep -q "ELF 64-bit LSB shared object, ARM aarch64" \
    || { echo "libs2a_execld.so 不是 aarch64 ELF shared object" >&2; exit 1; }
NEED=$("$CLANG/llvm-readelf" -d "$OUT/execld/libs2a_execld.so" | grep -c "NEEDED")
NEED_C=$("$CLANG/llvm-readelf" -d "$OUT/execld/libs2a_execld.so" | grep -c "NEEDED.*libc\.so\.6")
[[ $NEED == 1 && $NEED_C == 1 ]] || { echo "libs2a_execld.so 动态依赖不对（只许 libc）" >&2; exit 1; }
for sym in execve execv execvp execvpe execl execlp execle posix_spawn posix_spawnp readlink readlinkat realpath \
           open open64 openat openat64 fopen fopen64 stat stat64 fstatat fstatat64 statx __xstat64 access faccessat; do
    "$CLANG/llvm-nm" -D --defined-only "$OUT/execld/libs2a_execld.so" | grep -q " $sym\$" \
        || { echo "libs2a_execld.so 缺导出: $sym" >&2; exit 1; }
done
shasum -a 256 "$EXECLDSRC" | awk '{print $1}' > "$OUT/execld/.src_digest"
chmod 755 "$OUT/execld/libs2a_execld.so"

# ---- ⑥ verify (all red here = stop, nothing ships) ------------------------------------------
echo ">> verify"
# libdsx: ELF / deps / ABI exports (dsx_abi.h's NXGAL_API set, all `nxgal_`)
file "$STAGE/libdsx.so" | grep -q "ELF 64-bit LSB shared object, ARM aarch64" \
    || { echo "libdsx.so 不是 aarch64 ELF shared object" >&2; exit 1; }
NEED=$("$CLANG/llvm-readelf" -d "$STAGE/libdsx.so" | grep -c "NEEDED.*lib\(stdc++\.so\.6\|m\.so\.6\|gcc_s\.so\.1\|c\.so\.6\)")
[[ $NEED == 4 ]] || { echo "libdsx.so 动态依赖不对（要 libc/libm/libstdc++/libgcc 四件）" >&2; exit 1; }
for sym in nxgal_spv_loop_guard nxgal_spv_harden nxgal_spv_free nxgal_dmsh_xc nxgal_dmsh_xc_free \
           nxgal_dmsh_xc_tess nxgal_dmsh_color_round nxgal_dmsh_spill; do
    "$CLANG/llvm-nm" -D --defined-only "$STAGE/libdsx.so" | grep -q " $sym\$" \
        || { echo "libdsx.so 缺导出: $sym" >&2; exit 1; }
done

# guest lookup paths, on the staged dir with the staged tree (what the guest will do):
#   prebuilt() must hit (digest match + AppHost file present) and fp() must read .vkfpv
S2A_PREBUILT_TOOLS="$OUT" PYTHONDONTWRITEBYTECODE=1 python3 -I - "$OUT/dstree" "$D" "$STAGE" <<'PY'
import importlib.util, sys
root, want, stage = sys.argv[1], sys.argv[2], sys.argv[3]
spec = importlib.util.spec_from_file_location("s2a_dsh_vklib", root + "/graphics/tools/direct/vklib/dsh_vklib.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
pb = m.prebuilt()
assert pb is not None, "prebuilt() 未命中（digest / AppHost 文件不对）"
assert pb[1] == stage, f"prebuilt() 指错: {pb[1]} != {stage}"
got = m.fp()
assert got == want, f"fp() = {got}, .vkfpv 是 {want}"
print(f"   prebuilt() -> {pb[0]}\n   fp() -> {got}（读 .vkfpv，不碰 dotnet；导入的是补丁后载荷树，guest 同路径）")
PY

# bundle_engine 同口径对拍（launchers/macos/bundle_engine.py 436-449）：
#   vk_want = sha256("vkfp 1\0" + VkFp.V + "\0" + Xfp)[:16]；宿主 dotnet 跑同一份 dll --fp，必须相等。
#   RID publish 的入口 dll 带目标架构标（本地复现实证：-p:PublishReadyToRun=false 也压不掉，
#   file 出 PE32+ Aarch64），异架构宿主（CI x64）加载即 FileLoadException——对拍用同一份源码的
#   免 RID publish（AnyCPU IL，独立 throwaway 目录，不进载荷）在宿主跑同一道 --fp；出包产物
#   照旧 RID 配方，Mac 缺省路径字节不变。身份锚不靠这一步：.vkfpv/.src_digest 都是源码指纹。
WANT=$(python3 -c "import hashlib,sys; print(hashlib.sha256(('vkfp 1\0'+sys.argv[1]+'\0'+sys.argv[2]).encode()).hexdigest()[:16])" "$D" "$X")
CHECK=$(mktemp -d "$OUT/hostcheck.XXXXXX")
env "${DN_ENV[@]}" "$DOTNET" publish "$SRC/graphics/tools/direct/vklib/S2A.DshVkLib.csproj" \
    -c Release --no-self-contained -m:1 -o "$CHECK" -nologo -v q \
    || { echo "dsh_vklib hostcheck publish 失败" >&2; exit 1; }
GOT=$(cd "$CHECK" && env "${DN_ENV[@]}" "$DOTNET" dsh_vklib.dll --fp)
rm -rf "$CHECK"
[[ $GOT =~ ^[0-9a-f]{16}$ ]] || { echo "宿主 dotnet 跑 dsh_vklib.dll --fp 失败: '$GOT'" >&2; exit 1; }
[[ $GOT == "$WANT" ]] || { echo "内置件自报指纹 $GOT != 源码合算 ${WANT}（bundle_engine 口径）" >&2; exit 1; }
echo "   dsh_vklib --fp -> $GOT = vk_want ✓"

rm -rf "$OUT/publish" "$OUT/dsx" "$OUT/dstree" "$OUT/dsx_build.log" "$OUT/digest.txt" "$OUT/vkfpv.txt" "$OUT/vkfpv.err" "$OUT/xfp.txt"
du -sh "$STAGE"
echo ">> staged: $STAGE"
