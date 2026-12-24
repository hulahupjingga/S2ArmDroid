// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
package org.s2arm.android;

import android.app.ActivityManager;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.IBinder;
import android.os.PowerManager;
import android.util.Log;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;

import org.s2arm.android.pack.AndroidSignals;
import org.s2arm.android.pack.GlibcProcess;
import org.s2arm.android.pack.PackEnv;
import org.s2arm.android.pack.PackPayload;

/**
 * 在手机上出包（Beta）的前台服务：出包要十几到几十分钟，App 退到后台后普通进程会被回收、子进程会被 phantom 规则杀掉，
 * 前台服务（常驻通知显示进度）+ 部分唤醒锁让它跑完。流程本体在 {@link OnDevicePack}；这里只接安卓：APK 带的戳记、
 * 内存与核数读数、GlibcProcess 执行、通知、给界面（{@link PackActivity}）的状态。
 *
 * <p>整个出包的逐行输出写进 &lt;media&gt;/出包日志.txt（每次覆盖）：玩家在文件管理器里看得到、能直接发给我们（Beta），
 * 诊断包也带上它（DiagnosticExport → logs/unpack.log）。
 */
public final class PackService extends Service {
    // App 界面语言（UiLanguageSettings，同 iOS「界面语言」）：进程起来时选过的语言套到这个 context，重开 App 才生效
    @Override
    protected void attachBaseContext(android.content.Context base) {
        super.attachBaseContext(UiLanguageSettings.wrap(base));
    }

    private static final String CHANNEL = "pack";
    private static final int NOTE_ID = 0x5241;
    static final String LOG = "出包日志.txt";

    /** 给界面的状态（主线程读；worker 写完整对象再换引用）。 */
    static final class State {
        final boolean running;
        final OnDevicePack.Step step;
        final int percent;
        final String line, error, done;
        State(boolean running, OnDevicePack.Step step, int percent, String line, String error, String done) {
            this.running = running; this.step = step; this.percent = percent; this.line = line; this.error = error; this.done = done;
        }
    }

    interface Watcher { void changed(State state); }

    private static volatile State state = new State(false, null, -1, "", null, null);
    private static volatile Watcher watcher;
    private static volatile GlibcProcess current;
    private static volatile Thread worker;
    private static volatile boolean cancelRequested;

    static State state() { return state; }

    static void watch(Watcher w) { watcher = w; }

    static void start(Context context) {
        if (state.running) return;
        context.startForegroundService(new Intent(context, PackService.class));
    }

    /** 取消：guest 整组先停再杀（GlibcProcess.cancel）；下载 / 解包中就打断线程。 */
    static void cancel() {
        cancelRequested = true;
        GlibcProcess g = current;
        if (g != null) g.cancel();
        Thread t = worker;
        if (t != null) t.interrupt();
    }

    private static void publish(State s) {
        state = s;
        Watcher w = watcher;
        if (w != null) w.changed(s);
    }

    private NotificationManager notes;
    private PowerManager.WakeLock wake;

    @Override public IBinder onBind(Intent intent) { return null; }

    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        notes = getSystemService(NotificationManager.class);
        notes.createNotificationChannel(new NotificationChannel(CHANNEL, getString(R.string.odpack_channel), NotificationManager.IMPORTANCE_LOW));
        startForeground(NOTE_ID, note(getString(R.string.odpack_step_prepare), -1), ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC);
        if (state.running) return START_NOT_STICKY;
        cancelRequested = false;
        publish(new State(true, null, -1, "", null, null));
        wake = getSystemService(PowerManager.class).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "S2Arm:pack");
        wake.acquire();
        Thread t = new Thread(this::work, "s2a-pack");
        worker = t;
        t.start();
        return START_NOT_STICKY;
    }

    /** 安卓 15 起 dataSync 类前台服务一天累计 6 小时：到点系统回调这里，必须停下（否则 App 崩）。 */
    @Override public void onTimeout(int startId, int fgsType) {
        cancel();
    }

    private Notification note(String text, int percent) {
        Intent open = new Intent(this, PackActivity.class).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP);
        PendingIntent pi = PendingIntent.getActivity(this, 0, open, PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
        Notification.Builder b = new Notification.Builder(this, CHANNEL).setSmallIcon(android.R.drawable.stat_sys_download)
            .setContentTitle(getString(R.string.odpack_notification)).setContentText(text).setOngoing(true).setContentIntent(pi)
            .setOnlyAlertOnce(true);
        if (percent >= 0) b.setProgress(100, percent, false); else b.setProgress(0, 0, true);
        return b.build();
    }

    private String stepText(OnDevicePack.Step step) {
        if (step == null) return getString(R.string.odpack_step_prepare);
        switch (step) {
            case DOWNLOAD: return getString(R.string.odpack_step_download);
            case PREPARE: return getString(R.string.odpack_step_prepare);
            case PACK: return getString(R.string.odpack_step_pack);
            case ASSEMBLE: return getString(R.string.odpack_step_assemble);
            default: return getString(R.string.odpack_step_deliver);
        }
    }

    private void work() {
        File files = getFilesDir();
        File media = getExternalMediaDirs()[0];
        PrintWriter log = null;
        try {
            log = new PrintWriter(new java.io.OutputStreamWriter(new java.io.FileOutputStream(logFile(this)), StandardCharsets.UTF_8), true);
            PrintWriter out = log;
            long[] lastNote = {0};
            OnDevicePack.Listener listener = new OnDevicePack.Listener() {
                OnDevicePack.Step step;
                int percent = -1;
                @Override public void step(OnDevicePack.Step s, int p) {
                    if (s != step) out.println("[步骤] " + s);
                    step = s; percent = p;
                    publish(new State(true, s, p, state.line, null, null));
                    long now = System.currentTimeMillis();
                    // 进度更新要通知权限（安卓 13+ 运行时授权，更早不用）；没给就只在出包页显示，服务照跑
                    if (now - lastNote[0] > 1000 && (android.os.Build.VERSION.SDK_INT < 33
                            || checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS)
                            == android.content.pm.PackageManager.PERMISSION_GRANTED)) {
                        lastNote[0] = now;
                        notes.notify(NOTE_ID, note(stepText(s), p));
                    }
                }
                @Override public void line(String text) {
                    out.println(text);
                    publish(new State(true, step, percent, text, null, null));
                }
            };
            File[] placed = run(files, media, listener);
            String name = ImportFolder.gameName(placed[0].getName());
            out.println("[完成] " + placed[0] + " + " + placed[1]);
            publish(new State(false, null, 100, "", null, name));
        } catch (IOException | InterruptedException | RuntimeException e) {
            String why = cancelRequested ? getString(R.string.odpack_cancelled) : String.valueOf(e.getMessage());
            Log.e("S2Arm", "On-device pack failed", e);
            if (log != null) { log.println("[失败] " + why); e.printStackTrace(log); }
            publish(new State(false, null, -1, "", why, null));
        } finally {
            if (log != null) log.close();
            current = null;
            worker = null;
            if (wake != null && wake.isHeld()) wake.release();
            stopForeground(STOP_FOREGROUND_REMOVE);
            stopSelf();
        }
    }

    private File[] run(File files, File media, OnDevicePack.Listener listener) throws IOException, InterruptedException {
        PackPayload payload = new PackPayload(new File(files, "pack-env"));
        File apk = new File(getApplicationInfo().sourceDir);
        ActivityManager.MemoryInfo mem = new ActivityManager.MemoryInfo();
        getSystemService(ActivityManager.class).getMemoryInfo(mem);
        Map<String, String> guest = payload.guestVariables(
            Math.round(mem.totalMem / (double) (1L << 30)), mem.availMem >> 20,
            Runtime.getRuntime().availableProcessors());
        // Reuse an existing, usable app-private environment regardless of the
        // APK's payload stamp. The stamp is only needed to provision a missing
        // or incomplete environment; an ordinary app update must not rebuild it.
        boolean hasEnvironment = payload.files().isDirectory();
        if (hasEnvironment && !environmentReady(payload, apk)) {
            throw new OnDevicePack.Failure("pack-env 文件夹存在，但基础运行文件不完整；不会自动下载或覆盖。"
                + "请手动补齐 payload delta：" + payload.files());
        }
        boolean reuse = hasEnvironment;
        if (reuse) {
            listener.line("[环境] 复用已有 pack-env（不因 APK / payload 戳记变化而下载或重建）：" + payload.files());
        } else {
            listener.line("[环境] 没有 pack-env，首次安装需要完整基础环境");
            String stamp;
            Map<String, Object> manifest;
            try (InputStream s = getAssets().open(PackPayload.STAMP_ASSET);
                 InputStream m = getAssets().open(PackPayload.MANIFEST_ASSET)) {
                stamp = PackPayload.readStamp(s);
                manifest = Json.object(Json.parse(OnDevicePack.read(m)), PackPayload.MANIFEST_ASSET);
            } catch (java.io.FileNotFoundException none) {
                throw new OnDevicePack.Failure(getString(R.string.odpack_no_payload), none);
            }
            listener.step(OnDevicePack.Step.DOWNLOAD, -1);
            String version;
            try {
                version = getPackageManager().getPackageInfo(getPackageName(), 0).versionName;
            } catch (android.content.pm.PackageManager.NameNotFoundException e) {
                throw new OnDevicePack.Failure("读不出本 App 的版本号", e);
            }
            File[] pkg = OnDevicePack.obtainPayload(media, files, version, OnDevicePack::download, listener);
            listener.line("[环境] 环境包 " + pkg[0] + "（" + pkg[0].length() + " 字节）");
            listener.step(OnDevicePack.Step.PREPARE, 0);
            payload.rebuild(pkg[0], stamp, OnDevicePack.payloadBytes(manifest), OnDevicePack.payloadSha(manifest),
                (program, args, out) -> {
                    OnDevicePack.Run run = guest(payload, envOf(payload, apk), guest, program, args,
                        t -> { out.append(t).append('\n'); listener.line(t); });
                    return run.code;
                },
                percent -> listener.step(OnDevicePack.Step.PREPARE, percent));
            if (pkg[1] != null && !pkg[1].delete()) listener.line("[环境] 删不掉下载的环境包：" + pkg[1]);
        }
        PackEnv env = envOf(payload, apk);
        android.net.Uri tree = PackSource.tree(this);
        if (tree == null) throw new OnDevicePack.Failure(getString(R.string.odpack_no_folder));
        listener.line("[原件目录] " + PackSource.shown(tree));
        PackSource.Scan scan = PackSource.scan(getContentResolver(), tree);
        try (PackSource source = new PackSource(this, scan, PackSource.keysDoc(this))) {
            return OnDevicePack.pack(payload, source, media, new File(files, "pack-out"), System.currentTimeMillis(),
                (program, args, lines) -> guest(payload, env, guest, program, args, lines::line), listener);
        }
    }

    /** Existing environment is reusable only if the core runtime and all entry-point files still exist. */
    private static boolean environmentReady(PackPayload payload, File apk) {
        try {
            envOf(payload, apk); // validates the guest linker and execve shim
        } catch (IOException invalid) {
            return false;
        }
        File[] fonts = payload.fonts().listFiles((dir, name) -> name.endsWith(".bfttf"));
        File prepare = payload.prepare();
        File engine = new File(payload.s2a(), "Binaries/Android/engine");
        return payload.python().isFile()
            && new File(payload.rootfs(), "usr/bin/bash").isFile()
            && new File(payload.tool(), "tools/fd_exec.py").isFile()
            && new File(payload.tool(), "tools/two_piece.py").isFile()
            && new File(payload.s2a(), "pack/oneclick/oneclick.sh").isFile()
            && fonts != null && fonts.length > 0
            && new File(payload.tool(), "nx_unpack/nx_unpack").isFile()
            && new File(payload.toolBin(), "zstd").isFile()
            && new File(payload.toolBin(), "xxd").isFile()
            && new File(payload.toolBin(), "xz").isFile()
            && new File(prepare, "rewriter/s2a-rewrite").isFile()
            && new File(prepare, "dsh_vklib/dsh_vklib").isFile()
            && new File(prepare, "dsh_vklib/libdsx.so").isFile()
            && new File(prepare, "host/s2arm-host").isFile()
            && new File(engine, "identity.json").isFile()
            && new File(engine, "engine.json").isFile();
    }

    /** 执行内核的环境（环境包解开之后才齐）。 */
    private static PackEnv envOf(PackPayload payload, File apk) throws IOException {
        try {
            return payload.env(apk);
        } catch (PackEnv.Missing missing) {
            throw new OnDevicePack.Failure("出包环境不全：" + String.join("；", missing.problems()), missing);
        }
    }

    private interface Sink { void line(String text); }

    private static OnDevicePack.Run guest(PackPayload payload, PackEnv env, Map<String, String> vars, String program, List<String> args,
                                          Sink sink) throws IOException, InterruptedException {
        if (cancelRequested) return new OnDevicePack.Run(-1, null, true);
        GlibcProcess g = payload.command(env, vars, program, args.toArray(new String[0]))
            .start((stderr, text) -> sink.line(text), new AndroidSignals());
        current = g;
        try {
            int rc = g.waitFor();
            return new OnDevicePack.Run(rc, g.failure(), g.cancelled());
        } finally {
            current = null;
        }
    }

    /** 出包日志的位置（媒体目录，与「放这里导入」同级）。 */
    static File logFile(Context context) {
        return new File(context.getExternalMediaDirs()[0], LOG);
    }
}
