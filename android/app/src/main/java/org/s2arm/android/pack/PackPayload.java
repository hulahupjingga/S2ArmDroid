package org.s2arm.android.pack;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.FileVisitResult;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.SimpleFileVisitor;
import java.nio.file.attribute.BasicFileAttributes;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.zip.GZIPInputStream;

/**
 * 设备端出包环境：环境包的布局、戳记与重建判断、解包后的 guest 修补、guest 变量组
 * （参考 zFitness/S2Arm-Builder 的环境约定；具体内容按本仓的出包环境需要写，出处逐条注在下面）。
 *
 * <p>布局（android/builder/build_payload.sh 头注与末尾 {@code tar czf … rootfs tool s2a-fonts}）：files 下
 * rootfs/、tool/、s2a-fonts/ 三个顶层目录；payload-stamp = payload.pkg 的 sha256；manifest.json 带
 * payload_bytes 与要逐个核对的 sha256（现为 rootfs/usr/lib/s2a/libs2a_execld.so）。
 *
 * 首次安装所需的期望戳记随 APK 走（app/build.gradle 的 payloadStampAssets 把 payload-stamp 与 manifest.json 打进
 * assets/payload/，{@link #readStamp} 读）。PackService 只在 app-private pack-env 文件夹不存在时读取它；已有环境不按整包戳记判断更新。
 * 重建（{@link #rebuild}）：解包前先核整个 payload.pkg 的 sha256 = 期望戳记，不符就报真实原因、本机旧环境一点不动；
 * 核过才删戳记、删三个顶层目录、解包（边解边再算一遍，防解包中途文件被换）、核清单里的文件，
 * 再跑 guest 修补（guest_fix.py 把 rootfs 里的绝对符号链接 / shebang 改到 rootfs 自己的文件；fix_globalization.py 给 .NET
 * 的 runtimeconfig 声明 invariant 模式），最后用 python 导入出包硬门要的包做自检；全过才写戳记。中途断了，下次启动戳记对不上，
 * 整个重来。
 *
 * <p>不跑 patch_interp.py：执行内核总是显式把程序交给 rootfs 的 ld.so（跳板 + 垫片，见 PackEnv / GlibcProcess），程序自己的
 * PT_INTERP 写的是什么不影响装载；垫片分类只看 PT_INTERP 里有没有 "/ld-linux"。而原地改 rootfs 里正被映射着的程序
 * （python 自己）会改坏正在跑的进程。
 */
public final class PackPayload {
    /**
     * 出包并行路数的上限（源头）：guest 里 tools/cores.sh 的 S2A_JOBS / S2A_CPU_BAKE 与 tools/pool_workers.py 的进程池路数都从
     * S2A_NCPU 起算（两处的唯一核数来源），App 给 S2A_NCPU = min(手机核数, 本值)。本值 = (进程数兜底上限 − 常驻链) ÷ 每路进程数：
     * 常驻链按 6 个算（oneclick.sh → package.py → make_pack.py → 阶段脚本 → 其子工具，外加余 1 个），每路按 2 个算（stage_rewrite.sh
     * 每路是子 shell + 改写器；direct_batch 每路 1 个编译进程）。(24 − 6) ÷ 2 = 9，8 核手机不降路数；多于 9 核的机器封在 9 路。
     * 这两个系数是读脚本数出来的，没在真机上量过峰值，兜底（GlibcProcess.PROCESS_CAP）照样开着。
     */
    public static final int MAX_LANES = (GlibcProcess.PROCESS_CAP - 6) / 2;

    /** 本机环境的戳记文件（files 下）。 */
    public static final String STAMP_FILE = ".s2a-payload";
    /** 环境包的顶层目录（build_payload.sh 的 tar czf 参数）。 */
    public static final Set<String> ROOTS = Set.of("rootfs", "tool", "s2a-fonts");

    /** 跑 guest 程序（生产用 GlibcProcess，单测用记录桩）：返回退出码，输出逐行进 out。 */
    public interface Runner {
        int run(String program, List<String> args, StringBuilder out) throws IOException, InterruptedException;
    }

    /** 重建进度：0–99 解包（按 payload_bytes 折算），100 完成。 */
    public interface Progress {
        void percent(int p);
    }

    private final File files;

    public PackPayload(File filesDir) {
        this.files = filesDir.getAbsoluteFile();
    }

    public File files() { return files; }
    public File rootfs() { return new File(files, "rootfs"); }
    public File tool() { return new File(files, "tool"); }
    public File fonts() { return new File(files, "s2a-fonts"); }
    public File home() { return new File(files, "home"); }
    public File tmp() { return new File(files, "tmp"); }
    /** rootfs 的 python（usr/bin/python3 → python3.13，相对链接）。 */
    public File python() { return new File(rootfs(), "usr/bin/python3"); }
    public File dotnetRoot() { return new File(tool(), "toolchain/dotnet"); }
    public File toolBin() { return new File(tool(), "bin"); }
    public File s2a() { return new File(tool(), "s2a"); }
    public File prepare() { return new File(s2a(), "Binaries/Prepare"); }

    /** APK 里 assets/payload/payload-stamp 的路径（相对 assets）。 */
    public static final String STAMP_ASSET = "payload/payload-stamp";
    /** APK 里 assets/payload/manifest.json 的路径（相对 assets）。 */
    public static final String MANIFEST_ASSET = "payload/manifest.json";

    /**
     * 读 APK 带的期望戳记（payload-stamp 的内容）。不是 64 位十六进制就如实报：这版 APK 没带对戳记，不能拿它去核环境包。
     */
    public static String readStamp(InputStream in) throws IOException {
        String s = new String(org.s2arm.android.Streams.readAllBytes(in), StandardCharsets.UTF_8).trim().toLowerCase(java.util.Locale.ROOT);
        if (!s.matches("[0-9a-f]{64}")) throw new IOException("APK 带的环境包戳记不是 sha256（" + STAMP_ASSET + "）：「" + s + "」");
        return s;
    }

    /** 本机环境的戳记（没有就是空串）。 */
    public String storedStamp() {
        File f = new File(files, STAMP_FILE);
        try {
            return f.isFile() ? new String(Files.readAllBytes(f.toPath()), StandardCharsets.UTF_8).trim() : "";
        } catch (IOException e) {
            return "";
        }
    }

    /** 旧版整包戳记比较，仅供兼容 / 测试；PackService 不用它决定 APK 更新时是否复用环境。 */
    public boolean needsRebuild(String want) {
        return !want.isEmpty() && !want.equals(storedStamp());
    }

    /**
     * 执行内核的环境：PATH 前加 tool/bin（zstd / xxd / xz / shasum，rootfs 没有），库目录后加 .NET 目录
     * （与 vivo 12-06 T12 / T13 证过的配置一致）。
     */
    public PackEnv env(File apk) throws PackEnv.Missing {
        return env(PackEnv.LINKER64, apk);
    }

    PackEnv env(String linker, File apk) throws PackEnv.Missing {
        return PackEnv.resolve(linker, apk, rootfs(), home(), tmp(), List.of(toolBin()), List.of(dotnetRoot()));
    }

    /**
     * 出包 guest 进程的变量（PackEnv 给的 PATH / HOME / TMPDIR / 跳板变量之外）。每个都有本仓的读取点：
     * pack/targets/android/package.py 的设备端白名单（PERL5LIB / S2A_PY / S2A_PYTHON / S2A_NX_UNPACK /
     * S2A_ANDROID_ENGINE / S2A_MEM_* / S2A_ROOTS_LEAN / DSX_LIB / S2A_PREBUILT_TOOLS / S2A_ANDROID_FETCH_BANNER）、
     * package.py 进程里 pack/banner_fetch.py 取商店横图要的 SSL_CERT_FILE、pack/oneclick/oneclick.sh（S2A_PY、
     * 读取器 apphost 要 DOTNET_ROOT、有 S2A_PREBUILT_TOOLS + S2A_NX_UNPACK 就不找 SDK）、pack/roots.sh（设备端设 S2A_ROOTS_LEAN=1）、
     * tools/cores.sh 与 dsh Build.cs（S2A_MEM_TOTAL_GB / S2A_MEM_AVAIL_MB 覆盖）、payload-tools/fix_globalization.py
     * （rootfs 没有 ICU）、pack/jobs/core.py（作业进程 PYTHONUNBUFFERED=1，逐行出进度）。
     *
     * S2A_NCPU（tools/cores.sh 与 tools/pool_workers.py 的核数覆盖）= min(手机核数, {@link #MAX_LANES})。
     *
     * @param memTotalGb 物理内存（GB，取整）
     * @param memAvailMb 此刻可用内存（MB）
     * @param cores      手机核数（Runtime.availableProcessors）
     */
    public Map<String, String> guestVariables(long memTotalGb, long memAvailMb, int cores) {
        Map<String, String> v = new LinkedHashMap<>();
        File rf = rootfs(), tool = tool();
        // tool/pylibs 不经 PYTHONPATH：环境包 rootfs/usr/lib/python3/dist-packages/s2a-pylibs.pth 指过去（build_payload.sh）
        // rootfs 里只有这两处 perl 模块目录；tool/perl5 带 shasum 要的 Digest::SHA
        v.put("PERL5LIB", String.join(":", new File(tool, "perl5").getPath(),
            new File(rf, "usr/lib/aarch64-linux-gnu/perl-base").getPath(), new File(rf, "usr/share/perl5").getPath()));
        v.put("PYTHONUNBUFFERED", "1");
        v.put("S2A_PY", python().getPath());
        v.put("S2A_PYTHON", python().getPath());
        v.put("DOTNET_ROOT", dotnetRoot().getPath());
        v.put("DOTNET_SYSTEM_GLOBALIZATION_INVARIANT", "1");
        v.put("S2A_NX_UNPACK", new File(tool, "nx_unpack/nx_unpack").getPath());
        v.put("S2A_PREBUILT_TOOLS", prepare().getPath());
        v.put("S2A_ANDROID_ENGINE", new File(s2a(), "Binaries/Android/engine").getPath());
        v.put("DSX_LIB", new File(prepare(), "dsh_vklib/libdsx.so").getPath());
        v.put("S2A_ROOTS_LEAN", "1");
        // 手机出包补取商店横图（#3151 第 3 项）：guest 不 chroot，Python 默认找的是安卓的 /etc/ssl/certs（没有这个文件），
        //   把 CA 包指到环境包 rootfs 自带的那份，pack/banner_fetch.py 的 HTTPS 才验得了证书
        v.put("S2A_ANDROID_FETCH_BANNER", "1");
        v.put("SSL_CERT_FILE", new File(rf, "etc/ssl/certs/ca-certificates.crt").getPath());
        v.put("S2A_MEM_TOTAL_GB", Long.toString(memTotalGb));
        v.put("S2A_MEM_AVAIL_MB", Long.toString(memAvailMb));
        v.put("S2A_NCPU", Integer.toString(Math.max(1, Math.min(cores, MAX_LANES))));
        return v;
    }

    /** 起一个出包 guest 进程：执行内核 + guest 变量 + 进程数兜底（{@link GlibcProcess#PROCESS_CAP}）。 */
    public GlibcProcess.Command command(PackEnv env, Map<String, String> guest, String program, String... args) {
        GlibcProcess.Command c = GlibcProcess.command(env, program, args).processCap(GlibcProcess.PROCESS_CAP);
        for (Map.Entry<String, String> kv : guest.entrySet()) c.env(kv.getKey(), kv.getValue());
        return c;
    }

    /**
     * 用环境包重建本机环境。
     * @param pkg          下载好的 payload.pkg（tar.gz）
     * @param want         APK 带的 payload-stamp（payload.pkg 的 sha256）
     * @param payloadBytes manifest.json 的 payload_bytes（进度用；0 = 不知道）
     * @param sha256       manifest.json 的 sha256 表（相对 files 的路径 → 十六进制）
     */
    public void rebuild(File pkg, String want, long payloadBytes, Map<String, String> sha256, Runner runner,
                        Progress progress) throws IOException, InterruptedException {
        // 解包前核整个文件：下载不全 / 被换 / 与这版 APK 不是同一次发版，都在动本机旧环境之前报出来
        String pre = hex(fileSha256(pkg));
        if (!pre.equalsIgnoreCase(want))
            throw new IOException("环境包 sha256 不符（解包前核，本机旧环境未动）：期望 " + want + "，实际 " + pre + "，文件 " + pkg
                + "（" + pkg.length() + " 字节）");
        Files.createDirectories(files.toPath());
        Files.deleteIfExists(new File(files, STAMP_FILE).toPath());
        for (String r : ROOTS) deleteTree(new File(files, r).toPath());
        MessageDigest md = sha256();
        try (InputStream in = Files.newInputStream(pkg.toPath()); DigestInputStream dig = new DigestInputStream(in, md);
             GZIPInputStream gz = new GZIPInputStream(dig, 1 << 16)) {
            Tar.unpack(gz, files, ROOTS, n -> {
                if (payloadBytes > 0) progress.percent((int) Math.min(99, n * 99 / payloadBytes));
            });
            byte[] rest = new byte[1 << 16];
            while (dig.read(rest) >= 0) { /* 读完尾部（gzip 尾 + tar 补齐），sha256 才是整个文件的 */ }
        }
        String got = hex(md.digest());
        if (!got.equalsIgnoreCase(want))
            throw new IOException("环境包在解包中途被改了（解包前 sha256 " + pre + "，解包读到的 " + got + "）：" + pkg);
        for (Map.Entry<String, String> kv : sha256.entrySet()) {
            File f = new File(files, kv.getKey());
            if (!f.isFile()) throw new IOException("环境包缺清单里的文件：" + kv.getKey());
            String h = hex(fileSha256(f));
            if (!h.equalsIgnoreCase(kv.getValue()))
                throw new IOException("清单里的文件 sha256 不符：" + kv.getKey() + " 期望 " + kv.getValue() + "，实际 " + h);
        }
        progress.percent(99);
        String py = python().getPath(), tools = new File(tool(), "tools").getPath();
        step(runner, py, List.of(tools + "/guest_fix.py", rootfs().getPath(), tool().getPath()), "guest 修补（guest_fix.py）");
        step(runner, py, List.of(tools + "/fix_globalization.py", dotnetRoot().getPath()), ".NET invariant 声明（fix_globalization.py）");
        // 出包硬门要的 Python 包（pack/oneclick/oneclick.sh 的 import 检查 + build_payload.sh 的 PY_DEPS）
        String out = step(runner, py, List.of("-c", "import capstone, lz4, numpy, PIL, zstandard; print('guest ok')"), "自检");
        if (!out.contains("guest ok")) throw new IOException("自检没有输出 guest ok：" + out.trim());
        Files.write(new File(files, STAMP_FILE).toPath(), want.getBytes(StandardCharsets.UTF_8));
        progress.percent(100);
    }

    private static String step(Runner runner, String program, List<String> args, String what)
            throws IOException, InterruptedException {
        StringBuilder out = new StringBuilder();
        int rc = runner.run(program, args, out);
        if (rc != 0) {
            String o = out.toString().trim();
            throw new IOException(what + "失败（退出码 " + rc + "）：" + (o.length() > 400 ? o.substring(o.length() - 400) : o));
        }
        return out.toString();
    }

    /** 删整棵树，不跟随符号链接（rootfs 里满是指向绝对路径的链接）。 */
    static void deleteTree(Path p) throws IOException {
        if (!Files.exists(p, java.nio.file.LinkOption.NOFOLLOW_LINKS)) return;
        Files.walkFileTree(p, new SimpleFileVisitor<Path>() {
            @Override public FileVisitResult visitFile(Path f, BasicFileAttributes a) throws IOException {
                Files.delete(f);
                return FileVisitResult.CONTINUE;
            }

            @Override public FileVisitResult postVisitDirectory(Path d, IOException e) throws IOException {
                if (e != null) throw e;
                Files.delete(d);
                return FileVisitResult.CONTINUE;
            }
        });
    }

    private static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    private static byte[] fileSha256(File f) throws IOException {
        MessageDigest md = sha256();
        try (InputStream in = Files.newInputStream(f.toPath())) {
            byte[] b = new byte[1 << 16];
            for (int r; (r = in.read(b)) >= 0; ) md.update(b, 0, r);
        }
        return md.digest();
    }

    static String hex(byte[] b) {
        StringBuilder s = new StringBuilder();
        for (byte x : b) s.append(String.format("%02x", x & 0xff));
        return s.toString();
    }
}
