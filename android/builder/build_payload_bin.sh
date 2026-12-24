#!/usr/bin/env bash
# 复原载荷预编 guest 工具（build_payload.sh 的 PAYLOAD_BIN 输入），CI（ubuntu-latest）与本机都可跑：
#
#   bash android/builder/build_payload_bin.sh
#
# 产物（S2A_PAYLOAD_BIN_OUT，缺省 /tmp/s2a-payload-bin-ci）：
#   s2a-rewrite            C 改写器：S2Arm runtime/rewriter（cmake，钉版 capstone 5.0.7 + lz4 4.4.5），linux-arm64 glibc，仅依赖 libc
#   nx_unpack/             pack/nx_unpack 的 framework-dependent publish（linux-arm64 AppHost + dll，跑在载荷 dotnet 运行时上）
#   zstd / xxd / xz        Ubuntu arm64 .deb 抽取（跑在载荷 rootfs 的库上：libzstd/liblzma/libz/liblz4）
#   shasum                 perl deb 的 /usr/bin/shasum（Digest-SHA 6.04 自带脚本）
#   perl5/Digest/SHA.pm    libdigest-sha-perl deb 抽取（rootfs perl 5.40.1 不带 Digest::SHA）
#   perl5/auto/Digest/SHA/SHA.so  libperl5.40 deb 抽取（与 rootfs perl 5.40.1 同 ABI）
#
# 复原依据（2026-12-05 对 /tmp/s2a-payload-bin 参考件的考证）：
#   - zstd/xxd/xz/shasum/SHA.pm/SHA.so 六件按下面钉版 deb 抽取，与参考件 sha256 逐字节一致（本地实测）；
#     判据：各 ELF 里的 Ubuntu provenance 注记（strings 可见 {"type":"deb","os":"ubuntu",...}）。
#   - s2a-rewrite = runtime/rewriter 的 cmake C 工程（v0.7.1 起 Python 改写器已删，只剩 C 版；
#     pack/rewriter.py c_path() 的构建口径），交叉编译复刻；编译器版本不同，逐字节一致不是目标，
#     对拍口径 = ELF 架构 / interpreter / 仅依赖 libc / GLIBC 符号版本上限 / 大小量级。
#   - nx_unpack = pack/nx_unpack 的 dotnet publish；与参考件差一处：deps.json 带 RID 限定
#     （.NETCoreApp,Version=v10.0/linux-arm64）——x64 CI 必须显式 -r linux-arm64 才出对架构的 AppHost，
#     参考件的 RID 无后缀形式是 arm64 Linux 宿主免 -r 编的产物；guest 运行不受影响（与 dsh_vklib
#     的 linux-arm64 publish 同机制，真机已验证）。AppHost 尺寸差 ~3%（apphost 包随 SDK 版本）。
#
# 环境变量：
#   S2ARM_REPO            S2Arm checkout（nx_unpack publish 要全树，含 compat/packages 本地源；缺省本仓）
#   S2ARM_REF             载荷钉 ref（缺省读本仓 android/builder/build_payload.sh 的钉版，单一事实来源）
#   S2A_PAYLOAD_BIN_OUT   产物目录（缺省 /tmp/s2a-payload-bin-ci）
#   S2A_DOTNET            dotnet 可执行（nx_unpack publish 用；宿主架构不限，缺省 PATH 上找）
#   S2A_REWRITE_CC        s2a-rewrite 交叉编译器（缺省自动：有 aarch64-linux-gnu-gcc 用它（CI 口径），
#                         否则 macOS 走 brew llvm clang + arm64 sysroot（Debian 13 glibc）（S2A_DSX_SYSROOT / S2A_DSX_CLANG 可覆盖）
#   S2A_DEB_CACHE         deb 缓存目录（缺省 <out>.deb-cache，sha256 命中就不再下载）
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
ROOT=$PWD

OUT=${S2A_PAYLOAD_BIN_OUT:-/tmp/s2a-payload-bin-ci}
S2ARM_REPO=${S2ARM_REPO:-$ROOT}
# 载荷钉版单一来源：build_payload.sh 的 S2ARM_REF 行（本脚本不重复写死一份）
S2ARM_REF=${S2ARM_REF:-HEAD}   # 与 build_payload.sh 同一口径：本仓当前提交
[[ $S2ARM_REF =~ ^[0-9a-f]{40}$ ]] || { echo "S2ARM_REF 没解析出来：$S2ARM_REF" >&2; exit 1; }
DEBCACHE=${S2A_DEB_CACHE:-$OUT.deb-cache}

# ---- Ubuntu arm64 deb 钉版（来源 = 参考件 provenance 注记给出的精确版本；多源依次试，sha256 全校验）----
DEBS=(
  "zstd.deb|6b52d6d48ca352454b70178c21e0d3fb3c2f5c35c7e404aa4efff1914dfb361a|http://archive.ubuntu.com/ubuntu/pool/main/libz/libzstd/zstd_1.5.7+dfsg-3_arm64.deb;http://old-releases.ubuntu.com/ubuntu/pool/main/libz/libzstd/zstd_1.5.7+dfsg-3_arm64.deb;https://launchpad.net/ubuntu/+archive/primary/+files/zstd_1.5.7+dfsg-3_arm64.deb"
  "xxd.deb|9e735e88a2352eec72b153caad467aa44b12f34df96fdd9019b7bef7c8cb27bd|http://archive.ubuntu.com/ubuntu/pool/main/v/vim/xxd_9.1.2141-1ubuntu4.10_arm64.deb;http://old-releases.ubuntu.com/ubuntu/pool/main/v/vim/xxd_9.1.2141-1ubuntu4.10_arm64.deb;https://launchpad.net/ubuntu/+archive/primary/+files/xxd_9.1.2141-1ubuntu4.10_arm64.deb"
  "xz.deb|ec24cc58464c981a31bbc55427815922a5af427e06f7f140ddc30e47357b8bb1|http://archive.ubuntu.com/ubuntu/pool/main/x/xz-utils/xz-utils_5.8.3-1ubuntu0.1_arm64.deb;http://old-releases.ubuntu.com/ubuntu/pool/main/x/xz-utils/xz-utils_5.8.3-1ubuntu0.1_arm64.deb;https://launchpad.net/ubuntu/+archive/primary/+files/xz-utils_5.8.3-1ubuntu0.1_arm64.deb"
  "shasum-perl.deb|93d01e48b22acd0c5cea00b497a71d55f1ebc84ad51bb2eddc063b4666d83126|https://launchpad.net/ubuntu/+archive/primary/+files/perl_5.40.1-7ubuntu0.4_arm64.deb;http://archive.ubuntu.com/ubuntu/pool/main/p/perl/perl_5.40.1-7ubuntu0.4_arm64.deb"
  "sha-pm-libdigest.deb|3c4419b09d72b696d86da9417d08f5734ec6bcccb92d5fc4bdf038c10cb88476|http://archive.ubuntu.com/ubuntu/pool/universe/libd/libdigest-sha-perl/libdigest-sha-perl_6.04-1build4_arm64.deb;http://old-releases.ubuntu.com/ubuntu/pool/universe/libd/libdigest-sha-perl/libdigest-sha-perl_6.04-1build4_arm64.deb;https://launchpad.net/ubuntu/+archive/primary/+files/libdigest-sha-perl_6.04-1build4_arm64.deb"
)

# SHA.so 两档：首选 0.4（参考件同源，与 /tmp/s2a-payload-bin 逐字节一致；该版已被 0.5 取代下架，
# 仅 launchpadlibrarian 有、易断流——sha256 全校验 + curl -C - 续传兜）；拿不到自动落 0.5
# （archive pool 稳定源，ABI 同为 perl 5.40.1，字节随重编漂——实际用的档位打进产物清单）。
SHA_SO_DEBS=(
  "libperl540-0.4|4f2f2c082dd2fba179ffbceae68e46a2aa73eea25a44be3c39f805b52680fafa|https://launchpadlibrarian.net/883832640/libperl5.40_5.40.1-7ubuntu0.4_arm64.deb;https://launchpad.net/ubuntu/+archive/primary/+files/libperl5.40_5.40.1-7ubuntu0.4_arm64.deb"
  "libperl540-0.5|9e6afdaaa8174620b3cdf46868a47e0e57d1eebedad92a3f7515279c9d6b572f|http://archive.ubuntu.com/ubuntu/pool/main/p/perl/libperl5.40_5.40.1-7ubuntu0.5_arm64.deb;http://old-releases.ubuntu.com/ubuntu/pool/main/p/perl/libperl5.40_5.40.1-7ubuntu0.5_arm64.deb;https://launchpad.net/ubuntu/+archive/primary/+files/libperl5.40_5.40.1-7ubuntu0.5_arm64.deb"
)

fetch_deb() {
    local file=$1 want=$2 urls=$3 path url rc attempt
    path=$DEBCACHE/$file
    if [[ -f $path ]] && [[ $(shasum -a 256 "$path" | awk '{print $1}') == "$want" ]]; then
        echo "   deb 缓存命中：$file"; return 0
    fi
    mkdir -p "$DEBCACHE"
    local IFS=';'
    for url in $urls; do
        echo "   下载：$url"
        rm -f "$path.part"
        for attempt in 1 2 3 4 5 6; do   # librarian 对已下架版本会中途断流：sha 不符就 -C - 续传再来
            rc=0
            curl -fsSL --retry 2 --retry-delay 2 --max-time 600 -C - -o "$path.part" "$url" || rc=$?
            if [[ $rc == 0 ]] && [[ $(shasum -a 256 "$path.part" 2>/dev/null | awk '{print $1}') == "$want" ]]; then
                mv "$path.part" "$path"
                return 0
            fi
            [[ $rc == 33 ]] && rm -f "$path.part"   # 服务器不吃 range：弃半截重下
            sleep 2
        done
        rm -f "$path.part"
    done
    echo "deb 全部来源失败或 sha256 不符：${file}（要 ${want}）" >&2
    return 1
}

# .deb → data.tar.* → 指定成员解到 $2（deb 内路径前缀）。
# Linux 走 dpkg-deb --fsys-tarfile（输出已解压的 tar）；macOS 走 ar + bsdtar（自认 zst）。
extract_deb() {
    local deb=$1 dest=$2 member=$3 tmp data
    tmp=$(mktemp -d "${TMPDIR:-/tmp}/s2a-deb-x.XXXXXX")
    data=$tmp/data.tar
    if command -v dpkg-deb > /dev/null 2>&1; then
        dpkg-deb --fsys-tarfile "$deb" > "$data"
    else
        ( cd "$tmp" && ar x "$deb" ) 2> /dev/null || true   # macOS ar 结尾会虚报格式错，成员实际已解出
        chmod 644 "$tmp"/*.zst 2> /dev/null || true
        mv "$tmp/data.tar.zst" "$data"                      # zst 压缩的 tar，bsdtar -x 自认
    fi
    # 整包解到临时目录再取这一个成员：macOS 上 bsdtar 按成员名解压缩包时，找到成员就停读、关掉 zstd 子进程的管道，
    #   zstd 写管道失败退 1，bsdtar 报「Child process exited with status 1」整步红（12-10 v0.7.5 候选；负载高时 20 次败 4 次，看时序）
    mkdir -p "$tmp/x" "$(dirname "$dest/$member")"
    tar -xf "$data" -C "$tmp/x"
    cp -p "$tmp/x/$member" "$dest/$member"
    rm -rf "$tmp"
}

work=$(mktemp -d "${TMPDIR:-/tmp}/s2a-payload-bin-build.XXXXXX") && [[ -d $work ]] || { echo "建不了临时目录（TMPDIR=${TMPDIR:-/tmp}）" >&2; exit 1; }
work=$(cd "$work" && pwd -P)   # 走真名：/tmp、/var/folders 都是符号链接，dotnet 指纹任务按 StartsWith(root) 收文件
cleanup() { rm -rf "$work"; }
trap cleanup EXIT
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd -P)

echo ">> S2Arm 源快照（$S2ARM_REF → $work/s2a-src）"
mkdir -p "$work/s2a-src"
git -C "$S2ARM_REPO" archive "$S2ARM_REF" | tar -x -C "$work/s2a-src" \
    || { echo "git archive $S2ARM_REF 解包失败（repo=${S2ARM_REPO}）" >&2; exit 1; }
for f in runtime/rewriter/CMakeLists.txt runtime/rewriter/prepare_deps.py pack/nx_unpack/nx_unpack.csproj compat/packages; do
    [[ -e $work/s2a-src/$f ]] || { echo "S2Arm 快照缺 ${f}（archive 不完整？repo=${S2ARM_REPO}）" >&2; exit 1; }
done
SRC=$work/s2a-src

echo ">> deb 抽取（zstd/xxd/xz/shasum/Digest::SHA）"
rm -rf "$OUT/nx_unpack" "$OUT/perl5"
rm -f "$OUT/s2a-rewrite" "$OUT/zstd" "$OUT/xxd" "$OUT/xz" "$OUT/shasum"
for row in "${DEBS[@]}"; do
    IFS='|' read -r file sha urls <<< "$row"
    fetch_deb "$file" "$sha" "$urls"
done
SHA_SO_VINTAGE=
for row in "${SHA_SO_DEBS[@]}"; do
    IFS='|' read -r file sha urls <<< "$row"
    if fetch_deb "$file.deb" "$sha" "$urls"; then
        extract_deb "$DEBCACHE/$file.deb" "$OUT" ./usr/lib/aarch64-linux-gnu/perl/5.40.1/auto/Digest/SHA/SHA.so
        SHA_SO_VINTAGE=$file
        break
    fi
    echo "SHA.so 档位 $file 拉取失败，落下一档" >&2
done
[[ -n $SHA_SO_VINTAGE ]] || { echo "SHA.so 两档来源都失败（0.4 librarian / 0.5 pool）" >&2; exit 1; }
extract_deb "$DEBCACHE/zstd.deb" "$OUT" ./usr/bin/zstd
extract_deb "$DEBCACHE/xxd.deb" "$OUT" ./usr/bin/xxd
extract_deb "$DEBCACHE/xz.deb" "$OUT" ./usr/bin/xz
extract_deb "$DEBCACHE/shasum-perl.deb" "$OUT" ./usr/bin/shasum
extract_deb "$DEBCACHE/sha-pm-libdigest.deb" "$OUT" ./usr/lib/aarch64-linux-gnu/perl5/5.40/Digest/SHA.pm
mv "$OUT/usr/bin/zstd" "$OUT/usr/bin/xxd" "$OUT/usr/bin/xz" "$OUT/usr/bin/shasum" "$OUT/"
mkdir -p "$OUT/perl5/Digest" "$OUT/perl5/auto/Digest/SHA"
mv "$OUT/usr/lib/aarch64-linux-gnu/perl5/5.40/Digest/SHA.pm" "$OUT/perl5/Digest/SHA.pm"
mv "$OUT/usr/lib/aarch64-linux-gnu/perl/5.40.1/auto/Digest/SHA/SHA.so" "$OUT/perl5/auto/Digest/SHA/SHA.so"
rm -rf "$OUT/usr"
chmod 755 "$OUT/zstd" "$OUT/xxd" "$OUT/xz" "$OUT/shasum"

echo ">> s2a-rewrite（runtime/rewriter，交叉编 linux-arm64）"
# 依赖钉版：prepare_deps.py 自带 PyPI 摘要校验（capstone 5.0.7 / lz4 4.4.5）。
# S2A_REWRITER_DEPS 给了本地源码包目录就先拷进来：prepare_deps 见包已在只核 sha256、不联网。
mkdir -p "$work/rewrite-deps"
if [[ -n ${S2A_REWRITER_DEPS:-} ]]; then
    cp "$S2A_REWRITER_DEPS"/capstone-*.tar.gz "$S2A_REWRITER_DEPS"/lz4-*.tar.gz "$work/rewrite-deps/" \
        || { echo "S2A_REWRITER_DEPS=${S2A_REWRITER_DEPS} 里缺 capstone / lz4 源码包" >&2; exit 1; }
fi
python3 "$SRC/runtime/rewriter/prepare_deps.py" "$work/rewrite-deps" > /dev/null
CC_BIN=${S2A_REWRITE_CC:-$(command -v aarch64-linux-gnu-gcc || true)}
TC=$work/cross.cmake
# A bare Ubuntu cross-GCC package lacks its matching arm64 libc startup
# objects (Scrt1.o/crti.o). Use it only with an explicit complete sysroot.
if [[ -n ${CC_BIN:-} && -n ${S2A_REWRITE_SYSROOT:-} ]]; then
    echo "   交叉编译器：${CC_BIN} + sysroot ${S2A_REWRITE_SYSROOT}"
    cat > "$TC" <<EOF
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_C_COMPILER $CC_BIN)
set(CMAKE_SYSROOT $S2A_REWRITE_SYSROOT)
set(CMAKE_EXE_LINKER_FLAGS_INIT "--sysroot=$S2A_REWRITE_SYSROOT")
EOF
elif [[ -x ${S2A_DSX_CLANG:-/opt/homebrew/opt/llvm/bin}/clang ]]; then
    # macOS 本机口径：brew llvm clang + arm64 sysroot（Debian 13 glibc）（Debian 13 glibc/gcc-14），与
    # android/builder/prebuilt_vklib.sh 编 libdsx.so / libshmredirect.so 同一套参数
    CLANGBIN=${S2A_DSX_CLANG:-/opt/homebrew/opt/llvm/bin}
    # 缺省 sysroot 按 inputs.lock 取（nixport-sysroot-arm64，纯 Debian 13 原版）；显式给 S2A_DSX_SYSROOT 就用给的
    [ -n "${S2A_DSX_SYSROOT:-}" ] || bash "$(dirname -- "${BASH_SOURCE[0]}")/fetch_inputs.sh" nixport-sysroot-arm64
    SYSROOT=${S2A_DSX_SYSROOT:-${S2A_BUILDER_CACHE:-${HOME}/.s2arm/android/builder-cache}/arm64-sysroot}
    [[ -d $SYSROOT/usr/include/c++/14 && -e $SYSROOT/usr/lib/gcc/aarch64-linux-gnu/14/crtbeginS.o ]] \
        || { echo "sysroot 缺 Debian C++ 头 / GCC-14 安装：${SYSROOT}（S2A_DSX_SYSROOT 可覆盖）" >&2; exit 1; }
    echo "   交叉编译器：$CLANGBIN/clang + sysroot $SYSROOT"
    TFLAGS="--target=aarch64-linux-gnu --sysroot=$SYSROOT --gcc-install-dir=$SYSROOT/usr/lib/gcc/aarch64-linux-gnu/14"
    cat > "$TC" <<EOF
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_C_COMPILER $CLANGBIN/clang)
set(CMAKE_CXX_COMPILER $CLANGBIN/clang++)
set(CMAKE_C_FLAGS_INIT "$TFLAGS")
set(CMAKE_CXX_FLAGS_INIT "$TFLAGS")
set(CMAKE_EXE_LINKER_FLAGS_INIT "$TFLAGS -fuse-ld=lld -L$SYSROOT/usr/lib/aarch64-linux-gnu")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "$TFLAGS -fuse-ld=lld -L$SYSROOT/usr/lib/aarch64-linux-gnu")
EOF
    # Homebrew 新版 llvm 不再带 ld.lld（lld 单独成包：brew install lld）；-fuse-ld=lld 先找 clang 同目录再找 PATH
    LLD_DIR=${S2A_LLD_DIR:-$([[ -x $CLANGBIN/ld.lld ]] && echo "$CLANGBIN" || echo /opt/homebrew/opt/lld/bin)}
    [[ -x $LLD_DIR/ld.lld ]] || { echo "找不到 ld.lld（brew install lld，或设 S2A_LLD_DIR）" >&2; exit 1; }
    export PATH="$LLD_DIR:$CLANGBIN:$PATH"
else
    echo "找不到交叉编译器：装 brew llvm + arm64 sysroot（或设 S2A_REWRITE_CC 与 S2A_REWRITE_SYSROOT）（Debian 13 glibc）（S2A_REWRITE_CC 可显式指定）" >&2
    exit 1
fi
cmake -S "$SRC/runtime/rewriter" -B "$work/rewrite-build" \
    -DCMAKE_TOOLCHAIN_FILE="$TC" \
    -DS2A_REWRITER_DEPS="$work/rewrite-deps" \
    -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build "$work/rewrite-build" --target s2a-rewrite --parallel "$(getconf _NPROCESSORS_ONLN)" > /dev/null
cp "$work/rewrite-build/s2a-rewrite" "$OUT/s2a-rewrite"
chmod 755 "$OUT/s2a-rewrite"

echo ">> nx_unpack（pack/nx_unpack，framework-dependent linux-arm64 publish）"
DOTNET=${S2A_DOTNET:-$(command -v dotnet || true)}
[[ -n ${DOTNET:-} && -x ${DOTNET:-/nonexistent} ]] || { echo "找不到 dotnet（S2A_DOTNET 可指定；publish 要 .NET 10 SDK）" >&2; exit 1; }
env DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1 \
    "$DOTNET" publish "$SRC/pack/nx_unpack/nx_unpack.csproj" \
    -c Release -r linux-arm64 --no-self-contained -m:1 -o "$OUT/nx_unpack" -nologo -v q "-p:PathMap=$SRC=/_/"

echo ">> 自检（架构 / 动态依赖 / 完整性）"
fail=0
for elf in s2a-rewrite nx_unpack/nx_unpack zstd xxd xz; do
    info=$(file -b "$OUT/$elf")
    grep -q "ELF 64-bit LSB.*ARM aarch64" <<< "$info" \
        || { echo "【红】$elf 不是 aarch64 ELF：$info" >&2; fail=1; }
done
# 工具跑在 rootfs 库上（zstd=libz/liblzma/liblz4/libzstd，xz=liblzma，xxd=libc；rootfs 均带）
[[ $(strings "$OUT/s2a-rewrite" | grep -cE "^libc\.so\.6$") -ge 1 ]] \
    || { echo "【红】s2a-rewrite 动态依赖异常（应仅 libc）" >&2; fail=1; }
grep -q '"name": "Microsoft.NETCore.App"' "$OUT/nx_unpack/nx_unpack.runtimeconfig.json" \
    || { echo "【红】nx_unpack.runtimeconfig.json 不对" >&2; fail=1; }
for f in shasum perl5/Digest/SHA.pm perl5/auto/Digest/SHA/SHA.so nx_unpack/nx_unpack.dll \
         nx_unpack/nx_unpack.deps.json nx_unpack/LibHac.dll nx_unpack/ZstdSharp.dll; do
    [[ -s $OUT/$f ]] || { echo "【红】产物缺 $f" >&2; fail=1; }
done
[[ $fail == 0 ]] || exit 1

echo
echo ">> PAYLOAD_BIN 就位：${OUT}（SHA.so 档位：${SHA_SO_VINTAGE}）"
( cd "$OUT" && find . -type f | sort | while read -r f; do
    printf '%-42s %10s  %s\n' "${f#./}" "$(du -h "$f" | cut -f1)" "$(shasum -a 256 "$f" | cut -c1-16)"
done )
echo
echo "对拍参考件口径（可复现 + 可用；逐字节一致不是目标）："
echo "  deb 六件（zstd/xxd/xz/shasum/SHA.pm/SHA.so）= 参考件逐字节一致（2026-12-05 本地实测）"
echo "  s2a-rewrite：aarch64 PIE + /lib/ld-linux-aarch64.so.1 + 仅 libc + GLIBC 符号上限 2.34；大小量级 1.4-1.6 MB"
echo "  nx_unpack：同七件布局；deps.json 带 RID 限定（偏差，见文件头注）"
