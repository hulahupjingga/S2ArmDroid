// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
package org.s2arm.android;

import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import org.s2arm.android.pack.PackPayload;

/**
 * 在手机上出包（Beta）的流程本体：玩家用系统目录选择器选自己放原件（NSP / XCI，本体 + 更新 + DLC）和 prod.keys 的目录，
 * 原件原地读（{@link Source}：App 打开成描述符交给 guest，不挪、不拷），这里跑出与电脑出包同一份格式的两件套（.s2arm + .img），放进「放这里导入」交给
 * {@link TwoFileImport} 装库（出包这边不另写装库逻辑）。设计见共享笔记「手机出包的库页入口设计」（12-06，协调者批）。
 *
 * <p>步骤：① 出包环境（APK 带的戳记与本机不同才做）：用 &lt;media&gt;/payload.pkg（开发期 adb push 的）或下载发版附件
 * （{@link #PAYLOAD_URLS}，先官方域名 R2、不通再 GitHub；断点续传），{@link PackPayload#rebuild} 解包前核整文件 sha256；
 * ② 每次出包用全新的 files/pack-out/run-&lt;时刻&gt;/（先删掉上次留下的：取消 / 被杀的单不会自己清），prod.keys 拷进 keys/；③ guest 里
 * tool/tools/fd_exec.py 收原件描述符、在 src/ 建软链后 exec pack/oneclick/oneclick.sh src/ --target android --consume --img-dir &lt;暂存&gt;
 * （改写模块 + IMG 资源包；中间产物用完即删，game.img 直接写进「放这里导入」里的隐藏暂存目录 .packing-&lt;时刻&gt;/）；④ guest 里跑
 * tool/tools/two_piece.py（上游 adapter.deliver，两件套格式与电脑出包同一份代码），两件套落在同一个暂存目录；⑤ 同一块盘上改名进「放这里导入」，
 * .img 先、.s2arm 后（TwoFileImport 只认不以点开头的文件、见到 .s2arm 才配对），半个包不会被扫到。只有成功才放进去，失败 / 取消连暂存目录一起删。
 * 盘峰值（#2656）：游戏数据任何时刻只有「原件 + 一份解开的内容」（{@link #peakBytes}），两件套不再整份拷一遍。
 *
 * <p>不做空间、机型、系统版本预检：真跑不下去报真原因（guest 输出里的【红】/ 🔴 行、进程数超上限、sha 不符）。
 * 没有安卓类型，宿主 JDK 单测直接跑（guest 与下载换成桩 / 本机 HTTP）。
 */
final class OnDevicePack {
    /** 开发期推进手机的环境包：&lt;media&gt;/payload.pkg（有就先用它，sha256 照样由 rebuild 核）。 */
    static final String LOCAL_PAYLOAD = "payload.pkg";
    /**
     * 首次安装 / pack-env 缺失时的引导下载地址（按顺序试）：按版本钉死、不用 latest——APK 带的 payload-stamp 对应它自己那一版的 payload.pkg。
     * %1$s = App 自己的 versionName；版本目录 / 标签同电脑端更新器（pack/jobs/updater.py R2_DOWNLOAD / RELEASE_DOWNLOAD：v&lt;版本&gt;）。
     * 先官方发版域名（R2），不通再 GitHub Release。sha256 照样由 PackPayload.rebuild 按 APK 带的戳记核。
     */
    static final String[] PAYLOAD_URLS = {
        "https://dl.s2arm.com/v%1$s/payload.pkg",
        "https://github.com/jhaizhou-ops/S2Arm/releases/download/v%1$s/payload.pkg",
    };
    /** 原件 / prod.keys 在玩家目录的子目录里最多认几层（同 oneclick.sh「子目录深 4 层内都算」）。 */
    static final int KEYS_DEPTH = 4;
    static final String KEYS = "prod.keys";
    /** 认密钥文件最多读这么多：真文件几 KB，选成几 GB 的游戏原件时不整份读。 */
    private static final int KEYS_PROBE = 1 << 20;
    private static final java.util.regex.Pattern KEY_LINE =
        java.util.regex.Pattern.compile("(?im)^\\s*\\w*key\\w*\\s*=\\s*[0-9a-f]{32,}\\s*$");

    /** 内容是不是 prod.keys：至少有一行「某某key某某 = 十六进制」。只看内容，不看文件名（title.keys 的行名是权利号，不算）。 */
    static boolean isKeys(InputStream in) throws IOException {
        java.io.ByteArrayOutputStream head = new java.io.ByteArrayOutputStream();
        byte[] buf = new byte[8192];
        for (int n; head.size() < KEYS_PROBE && (n = in.read(buf)) > 0; ) head.write(buf, 0, n);
        return KEY_LINE.matcher(new String(head.toByteArray(), StandardCharsets.ISO_8859_1)).find();
    }

    /** 出包失败：message 是给玩家看的真实原因。 */
    static final class Failure extends IOException {
        Failure(String message) { super(message); }
        Failure(String message, Throwable cause) { super(message, cause); }
    }

    /** guest 里跑一条命令（生产：PackPayload.command + GlibcProcess；单测：桩）。返回退出码；failure 给执行层判的原因（进程数超上限等）。 */
    interface Guest {
        Run run(String program, List<String> args, Lines lines) throws IOException, InterruptedException;
    }

    /** 一次 guest 运行的结果。 */
    static final class Run {
        final int code;
        final String failure;   // 执行层判的失败原因（GlibcProcess.failure()）；没有为 null
        final boolean cancelled;
        Run(int code, String failure, boolean cancelled) { this.code = code; this.failure = failure; this.cancelled = cancelled; }
    }

    interface Lines { void line(String text); }

    /** 原件从哪来（生产：PackSource，玩家选的目录经 ContentResolver 打开；单测：桩）。 */
    interface Source {
        /** 出包日志里列的原件（相对路径 + 字节数）。 */
        List<String> games();
        /** 原件合计字节数（估峰值用）。 */
        long gameBytes();
        /** 把 prod.keys（旁边有 title.keys 一并）拷进 dir → prod.keys；没有就 Failure。 */
        File keys(File dir) throws IOException;
        /** 打开全部原件、开始等 guest 的 fd_exec.py 来取 → 本地抽象 socket 名。 */
        String serve() throws IOException;
        /** .nup 容器先复制进 srcDir（真实文件，nx_unpack 才能随机读）：描述符通道对 .NET 不可 seek（2026-12-10 实测）。
         *  srcDir 在本次 run 目录里，出包结束（成功 / 失败 / 取消）随 run 目录一起删。其它原件不复制。 */
        default void stageNup(File srcDir, Listener listener) throws IOException { }
        /** stageNup 会复制的字节数（估峰值用；没实现的来源不复制，为 0）。 */
        default long copyBytes() { return 0; }
    }

    /** 进度：步骤（{@link Step}）、百分比（-1 = 不知道）、逐行输出。 */
    interface Listener {
        void step(Step step, int percent);
        void line(String text);
    }

    enum Step { DOWNLOAD, PREPARE, PACK, ASSEMBLE, DELIVER }

    /** 下载（生产与单测都是真 HTTP；单测连本机 HttpServer）。 */
    interface Fetch {
        void fetch(String url, File part, Listener listener) throws IOException;
    }

    private OnDevicePack() { }

    /** 全新的出包目录：删掉 packOut 下上次留下的全部（取消 / 被杀的单不会自己清），建 run-&lt;now&gt;/。 */
    static File freshOut(File packOut, long now) throws IOException {
        File[] old = packOut.listFiles();
        if (old != null) for (File f : old) GameInstall.deleteTree(f);
        File out = new File(packOut, "run-" + now);
        if (!out.mkdirs()) throw new Failure("建不出出包目录：" + out);
        return out;
    }

    /** guest 里的 bash（rootfs 自带）。 */
    static String bash(PackPayload p) { return new File(p.rootfs(), "usr/bin/bash").getPath(); }

    /**
     * 出包命令的参数（guest 的 python 之后）：fd_exec.py 从 App 收原件描述符、在 stage 建软链，再 exec bash oneclick.sh stage
     * --target android（字体用环境包带的 s2a-fonts、事件流写 events）。
     */
    static List<String> oneclickArgs(PackPayload p, String socket, File stage, File keys, File out, File events, File imgDir) {
        return List.of(new File(p.tool(), "tools/fd_exec.py").getPath(), "--socket", socket, "--stage", stage.getPath(), "--",
            bash(p), new File(p.s2a(), "pack/oneclick/oneclick.sh").getPath(), stage.getPath(),
            "--keys", keys.getPath(), "--fonts", p.fonts().getPath(), "--target", "android",
            "--out", out.getPath(), "--events", events.getPath(), "--consume", "--img-dir", imgDir.getPath());
    }

    /** two_piece.py 的参数（python 之后）：上游 adapter.deliver 打两件套，落到 out；img = oneclick 写好的 game.img（与 out 同一块盘，改名不拷）。 */
    static List<String> twoPieceArgs(PackPayload p, String program, String pack, String img, File out, String name) {
        return List.of(new File(p.tool(), "tools/two_piece.py").getPath(), "--tool", p.s2a().getPath(),
            "--program", program, "--pack", pack, "--img", img, "--engine", new File(p.s2a(), "Binaries/Android/engine").getPath(),
            "--out", out.getPath(), "--name", name);
    }

    /** 「放这里导入」里的出包暂存目录前缀（点开头：TwoFileImport 不扫）。 */
    static final String STAGING = ".packing-";

    /**
     * 整次出包的盘峰值预估（字节，原件本身算在内；#2656）：峰值 = 原件 + 解开的内容（按原件 × 1.1，同电脑端解包口径 pack/jobs/space_rule.py）。
     * 手机 ext4 / f2fs 没有块克隆：解包、产物根、pack/ 之间是硬链接，写 game.img 时边写边腾，game.img 直接写在导入目录同一块盘上改名交付。
     * 不计：带 DLC 时追加内容阶段短暂多一份 DLC 数据、直连中间产物（设备上没量过）。只用来开工前告诉玩家，不拦。
     */
    static long peakBytes(long sourceBytes) { return sourceBytes + sourceBytes / 10 * 11; }

    /** 事件流里最后一条 result（oneclick.sh 的 ev result）；没有为 null。 */
    static Map<String, Object> result(File events) throws IOException {
        if (!events.isFile()) return null;
        Map<String, Object> last = null;
        // 宽松解码：事件流里混着出包工具转述的外部文字（原件文件名、子进程输出），可能不是合规 UTF-8；
        // Files.readAllLines 遇坏字节抛 MalformedInputException（界面「Input length = 2」），会把已出完的包整单判失败。
        // new String 把坏字节换成 U+FFFD，result 行本身是工具写的 JSON，不受影响。
        for (String line : new String(Files.readAllBytes(events.toPath()), StandardCharsets.UTF_8).split("\n")) {
            Map<String, Object> ev = jsonLine(line);
            if (ev != null && "result".equals(ev.get("ev"))) last = ev;
        }
        return last;
    }

    /** 一行 JSON 对象；不是就 null。 */
    static Map<String, Object> jsonLine(String line) {
        String s = line.trim();
        if (!s.startsWith("{")) return null;
        try {
            return Json.object(Json.parse(s), "line");
        } catch (RuntimeException notJson) {
            return null;
        }
    }

    /**
     * 两件套从暂存目录（「放这里导入」里的 .packing-&lt;时刻&gt;/，同一块盘）改名进「放这里导入」：.img 先、.s2arm 后，原子改名、不拷字节。
     * 已有同名的照常覆盖（同一款重出）。→ 落下的 {.s2arm, .img}
     */
    static File[] deliver(File s2arm, File img, File importDrop) throws IOException {
        File outImg = new File(importDrop, img.getName()), outPack = new File(importDrop, s2arm.getName());
        Files.move(img.toPath(), outImg.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        Files.move(s2arm.toPath(), outPack.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        return new File[] {outPack, outImg};
    }

    /** 新建本次的暂存目录，先删掉上次（取消 / 被杀）留下的。 */
    static File freshStaging(File importDrop, long now) throws IOException {
        if (!importDrop.isDirectory() && !importDrop.mkdirs()) throw new Failure("建不出导入文件夹：" + importDrop);
        File[] old = importDrop.listFiles(f -> f.getName().startsWith(STAGING));
        if (old != null) for (File f : old) GameInstall.deleteTree(f);
        File d = new File(importDrop, STAGING + now);
        if (!d.mkdirs()) throw new Failure("建不出出包暂存目录：" + d);
        return d;
    }

    /** guest 输出里最后一条报红行（oneclick.sh 的 🔴 / 各脚本的【红】）；没有为 null。 */
    static String redLine(List<String> tail) {
        for (int i = tail.size() - 1; i >= 0; i--) {
            String s = tail.get(i);
            if (s.contains("🔴") || s.contains("【红】")) return s.trim();
        }
        return null;
    }

    /** 失败原因：执行层判的 > 报红行 > 退出码 + 最后几行。 */
    static String reason(String what, Run run, List<String> tail) {
        if (run.cancelled && run.failure == null) return what + "已取消";
        if (run.failure != null) return what + "失败：" + run.failure;
        String red = redLine(tail);
        if (red != null) return what + "失败：" + red;
        int from = Math.max(0, tail.size() - 3);
        return what + "失败（退出码 " + run.code + "）" + (tail.isEmpty() ? "" : "：" + String.join(" / ", tail.subList(from, tail.size())));
    }

    /** 本次出包的完整日志：files/pack-out/last.log（run 目录失败会被删，这份留着，支持远程排错）。 */
    static File packLogFile(File out) { return new File(out.getParentFile(), "last.log"); }

    /** 日志同时转给界面与文件（逐行追加；文件写失败不影响出包）。 */
    static Listener tee(final Listener listener, final File log) {
        try { Files.write(log.toPath(), new byte[0]); } catch (java.io.IOException ignored) { }   // 每次出包从头记
        return new Listener() {
            @Override public void step(Step step, int percent) { listener.step(step, percent); }
            @Override public void line(String text) {
                listener.line(text);
                byte[] body = text.getBytes(StandardCharsets.UTF_8);
                byte[] line = java.util.Arrays.copyOf(body, body.length + 1);
                line[body.length] = (byte) 10;
                try {
                    Files.write(log.toPath(), line, StandardOpenOption.APPEND);
                } catch (java.io.IOException ignored) { }
            }
        };
    }

    /** 留最后 n 行的收集器（报原因用），同时转给 listener。 */
    static final class Tail implements Lines {
        final List<String> lines = new ArrayList<>();
        private final Listener listener;
        private final int keep;
        Tail(Listener listener, int keep) { this.listener = listener; this.keep = keep; }
        @Override public synchronized void line(String text) {
            lines.add(text);
            if (lines.size() > keep) lines.remove(0);
            listener.line(text);
        }
        synchronized List<String> snapshot() { return new ArrayList<>(lines); }
    }

    /** 环境包从哪来：&lt;media&gt;/payload.pkg 在就用它；否则按 {@link #PAYLOAD_URLS} 依次下载到 files/payload.pkg.part。→ (文件, 用完要不要删) */
    static File[] obtainPayload(File media, File files, String version, Fetch fetch, Listener listener) throws IOException {
        File local = new File(media, LOCAL_PAYLOAD);
        if (local.isFile()) return new File[] {local, null};
        File part = new File(files, "payload.pkg.part");
        List<String> errors = new ArrayList<>();
        for (String pattern : PAYLOAD_URLS) {
            String url = String.format(Locale.ROOT, pattern, version);
            try {
                fetch.fetch(url, part, listener);
                return new File[] {part, part};
            } catch (IOException e) {
                errors.add(url + "：" + e.getMessage());
            }
        }
        throw new Failure("下载出包环境失败（" + String.join("；", errors) + "）");
    }

    /**
     * HTTP 下载，断点续传：part 已有字节就带 Range 接着下；服务器不认 Range（回 200）就从头写。进度按 Content-Length 折算。
     */
    static void download(String url, File part, Listener listener) throws IOException {
        long have = part.isFile() ? part.length() : 0;
        HttpURLConnection c = (HttpURLConnection) new URL(url).openConnection();
        c.setConnectTimeout(15000);
        c.setReadTimeout(30000);
        c.setInstanceFollowRedirects(true);
        if (have > 0) c.setRequestProperty("Range", "bytes=" + have + "-");
        int code = c.getResponseCode();
        if (code == 416 && have > 0) { c.disconnect(); return; }   // 已下全（服务器说没有更多字节）：sha 由 rebuild 核
        if (code != 200 && code != 206) { c.disconnect(); throw new IOException("HTTP " + code); }
        boolean append = code == 206;
        long total = c.getContentLengthLong();
        if (total >= 0 && append) total += have;
        long done = append ? have : 0;
        try (InputStream in = c.getInputStream(); OutputStream out = Files.newOutputStream(part.toPath(), StandardOpenOption.CREATE,
                append ? StandardOpenOption.APPEND : StandardOpenOption.TRUNCATE_EXISTING, StandardOpenOption.WRITE)) {
            byte[] b = new byte[1 << 16];
            int lastPct = -2;
            for (int r; (r = in.read(b)) >= 0; ) {
                out.write(b, 0, r);
                done += r;
                int pct = total > 0 ? (int) (done * 100 / total) : -1;
                if (pct != lastPct) { listener.step(Step.DOWNLOAD, pct); lastPct = pct; }
            }
        } finally {
            c.disconnect();
        }
        if (total > 0 && done != total) throw new IOException("只下了 " + done + " / " + total + " 字节");
    }

    /** 读 APK 带的 manifest.json：payload_bytes 与 sha256 表。 */
    static long payloadBytes(Map<String, Object> manifest) {
        Object v = manifest.get("payload_bytes");
        return v instanceof Number ? ((Number) v).longValue() : 0;
    }

    @SuppressWarnings("unchecked")
    static Map<String, String> payloadSha(Map<String, Object> manifest) {
        Object v = manifest.get("sha256");
        Map<String, String> out = new java.util.LinkedHashMap<>();
        if (v instanceof Map) for (Map.Entry<String, Object> e : ((Map<String, Object>) v).entrySet()) out.put(e.getKey(), String.valueOf(e.getValue()));
        return out;
    }

    /**
     * 出一次包（环境已就绪之后）。→ 放进「放这里导入」的 {.s2arm, .img}。
     * @param packOut files/pack-out（每次清空，建 run-&lt;now&gt;）
     */
    static File[] pack(PackPayload p, Source source, File media, File packOut, long now, Guest guest, Listener listener)
            throws IOException, InterruptedException {
        File out = freshOut(packOut, now), events = new File(out, "events.jsonl");
        File drop = TwoFileImport.dropDir(media), staging = freshStaging(drop, now);
        try {
            return packInto(p, source, out, events, drop, staging, guest, listener);
        } finally {
            GameInstall.deleteTree(staging);   // 成功时两件套已改名出去，剩空目录；失败 / 取消连半成品一起删
            GameInstall.deleteTree(out);       // 解包 / 产物根十几 GB
        }
    }

    private static File[] packInto(PackPayload p, Source source, File out, File events, File drop, File staging, Guest guest, Listener listener)
            throws IOException, InterruptedException {
        File keys = source.keys(new File(out, "keys"));
        for (String g : source.games()) listener.line("[原件] " + g);
        listener.line(String.format(Locale.ROOT, "[空间] 原件 %.1f GB，预计峰值 %.1f GB（含原件%s）",
            source.gameBytes() / 1e9, (peakBytes(source.gameBytes()) + source.copyBytes()) / 1e9,
            source.copyBytes() > 0 ? String.format(Locale.ROOT, "与 %.1f GB 暂存副本", source.copyBytes() / 1e9) : ""));
        listener.step(Step.PACK, -1);
        Listener sink = tee(listener, packLogFile(out));
        source.stageNup(new File(out, "src"), sink);   // .nup 复制进 run 目录（出包结束随之删除）
        Tail tail = new Tail(sink, 40);
        Run run = guest.run(p.python().getPath(), oneclickArgs(p, source.serve(), new File(out, "src"), keys, new File(out, "oneclick"), events, staging), tail);
        if (run.code != 0 || run.failure != null || run.cancelled) throw new Failure(reason("出包", run, tail.snapshot()));
        Map<String, Object> result = result(events);
        if (result == null || !Boolean.TRUE.equals(result.get("ok")))
            throw new Failure("出包没有报告交付物" + (result != null && result.get("msg") != null ? "：" + result.get("msg") : ""));
        String program = String.valueOf(result.get("program")), packDir = String.valueOf(result.get("pack")), gameImg = String.valueOf(result.get("img"));
        // 游戏名用一键出包认游戏时读出的那个（pack/display_name 解标题表，新旧两种格式都认），App 侧不再另解 control.nacp：
        //   原先这里自己按旧格式切 0x300，固件 19 起的压缩标题表会读成乱码当文件名（#2837 出包报 File name too long）。没有就空，two_piece 退回程序号
        Object gameName = result.get("name");
        String name = gameName instanceof String ? (String) gameName : "";
        listener.step(Step.ASSEMBLE, -1);
        Tail tail2 = new Tail(sink, 40);
        Run assemble = guest.run(p.python().getPath(), twoPieceArgs(p, program, packDir, gameImg, staging, name), tail2);
        if (assemble.code != 0 || assemble.failure != null || assemble.cancelled) throw new Failure(reason("打两件套", assemble, tail2.snapshot()));
        Map<String, Object> done = null;
        for (String line : tail2.snapshot()) {
            Map<String, Object> ev = jsonLine(line);
            if (ev != null && "result".equals(ev.get("ev"))) done = ev;
        }
        if (done == null || !Boolean.TRUE.equals(done.get("ok"))) throw new Failure("打两件套没有报告结果：" + String.join(" / ", tail2.snapshot()));
        File s2arm = new File(String.valueOf(done.get("s2arm"))), img = new File(String.valueOf(done.get("img")));
        if (!s2arm.isFile() || !img.isFile()) throw new Failure("两件套不全：" + s2arm + "、" + img);
        listener.step(Step.DELIVER, -1);
        // 两件套的 sha256 记进出包日志（与电脑出包对拍用；导入后 .s2arm 会被删、.img 挪走）
        listener.line("两件套 sha256：" + s2arm.getName() + " " + sha256(s2arm) + "，" + img.getName() + " " + sha256(img));
        return deliver(s2arm, img, drop);
    }

    static String sha256(File f) throws IOException {
        java.security.MessageDigest md;
        try {
            md = java.security.MessageDigest.getInstance("SHA-256");
        } catch (java.security.NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
        try (InputStream in = Files.newInputStream(f.toPath())) {
            byte[] b = new byte[1 << 20];
            for (int r; (r = in.read(b)) >= 0; ) md.update(b, 0, r);
        }
        StringBuilder s = new StringBuilder();
        for (byte x : md.digest()) s.append(String.format(Locale.ROOT, "%02x", x & 0xff));
        return s.toString();
    }

    /** 读全文（小文件）。 */
    static String read(InputStream in) throws IOException {
        StringBuilder s = new StringBuilder();
        try (BufferedReader r = new BufferedReader(new java.io.InputStreamReader(in, StandardCharsets.UTF_8))) {
            char[] b = new char[4096];
            for (int n; (n = r.read(b)) >= 0; ) s.append(b, 0, n);
        }
        return s.toString();
    }
}
