// #783 dsh_vklib 单测（t_dsh_vklib.sh 调）：把原创合成着色器（VS / PS / CS，同 dsh_vk/Program.cs 的夹具）打成假着色器包
//   （每个 <阶段>_0.bin 一串 "BTCDBTCD" 记录，+0x28 控制段字节数、+0x2c 代码字节数、代码从 +0x38 起）和配置档（shader_map.tsv + 空答案表），整批走 VkLib.Build。
//   期望按卡面写死，不跑被测实现推：
//   ① vk_build.tsv：vs / ps / cs 三键 ok，真几何键（同 dsh_vk ⑫ 的手写 GS）ok，几何包里放顶点代码的键 skipped（几何头阶段号不是 4），记录长度越界的键 failed，共 6 行；
//   ② 输出目录只有三键各自的 _b.json 与 _b.spv、几何键的 _vg0 / _vg1 / _vg3 各 json + spv（加 vk_build.tsv），没有 _b.metal；
//   ③g 几何键的 6 个文件与直接调 DshVk.CompileGeometry 的逐字节相同；
//   ③ 每个 _b.spv 与同一夹具直接调 DshVk.CompileWithSpv（落盘模式，#1254 已有单测）出的逐字节相同，_b.json 的 bindings 相同；
//   ④ 每个 _b.spv 过 spirv-val --target-env vulkan1.1；
//   ⑥ 编进工具的源码部分 VkFp.V 与完整指纹 VkLib.Fp 都是 16 位十六进制、两者不同，汇总行带完整指纹与按阶段分列的 skipped；
//      打 VKFP_SRC= / VKFP= / XFP= 三行，由 t_dsh_vklib.sh 与 VkFpPrint、按公式重算的值比（指纹随源码 / 翻译器变的核对在脚本里）；
//   ⑩ VkLib.Pack 把三键的产物打成离线 Vulkan 库（LibPack 容器）：按宿主格式（graphics/nvn/lib_pack.inc 文件头）自己解析 lib.idx——魔数、版本 1、链号，
//      12 条记录按 (键, 种类) 升序、_b.json 种类 1 / _b.spv 种类 52、_vg<t>.json 种类 112+t / _vg<t>.spv 种类 120+t，每段字节 = 逐键文件，
//      头部 36–43 = 完整指纹 VkLib.Fp（u64 小端）、44–47 为 0；同一目录再打一次报红。
//   ⑪ 跨次复用（--cas，11-24）：同输入二次全命中且产物逐字节同；只改一键记录只重翻那一键；配置档 / 原生工具身份 / 图像读档位 / DMSH_BF 任一变全部重翻。
//   ⑫ 并行（jobs = 4，11-24）：不带仓与带仓命中两种，产物与 vk_build.tsv 都与单路逐字节相同。
// 用法：dsh_vklib_test <spirv-cross> <spirv-val> <工作目录> --dsx <libdsx>
using Ryujinx.Graphics.Shader.Translation;
using S2A.Dsh;
using S2A.DshVkLib;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;

static class Program
{
    // ---- 夹具：与 dsh_vk/Program.cs Fixtures() 同一组原创指令 ----
    const ulong EXIT = 0xe30000000007000fUL;
    static ulong Mov32i(int rd, uint v) => 0x0100000000000000UL | ((ulong)v << 20) | (7UL << 16) | (15UL << 12) | (ulong)rd;
    static ulong Ldc(int rd, int slot, int off, int size) => 0xef90000000000000UL | ((ulong)size << 48) | ((ulong)slot << 36) | ((ulong)off << 20) | (7UL << 16) | (255UL << 8) | (ulong)rd;
    static ulong Ldg32(int rd, int ra, int off) => 0xeed4200000000000UL | ((ulong)off << 20) | (7UL << 16) | ((ulong)ra << 8) | (ulong)rd;
    static ulong Stg32(int rs, int ra, int off) => 0xeedc200000000000UL | ((ulong)off << 20) | (7UL << 16) | ((ulong)ra << 8) | (ulong)rs;
    static ulong Texs2D(int rd, int ra, int rb, int tid) => 0xd800000000000000UL | (1UL << 53) | ((ulong)tid << 36) | (255UL << 28) | ((ulong)rb << 20) | (7UL << 16) | ((ulong)ra << 8) | (ulong)rd;
    static byte[] Bundles(byte[] head, ulong[] ops)
    {
        int n = (ops.Length + 2) / 3 * 3; var b = new byte[head.Length + n / 3 * 32]; head.CopyTo(b, 0);
        for (int i = 0; i < n; i++) BitConverter.TryWriteBytes(b.AsSpan(head.Length + (i / 3 * 4 + i % 3 + 1) * 8), i < ops.Length ? ops[i] : EXIT);
        return b;
    }
    static byte[] Sph(uint word0, int omapByte)
    {
        var h = new byte[0x30 + 0x50]; BitConverter.TryWriteBytes(h.AsSpan(0x30), word0);
        if (omapByte >= 0) h[0x30 + 72] = (byte)omapByte;
        return h;
    }
    static (string Stage, byte[] Code, byte[] Ctl)[] Fixtures()
    {
        const uint store = (1u << 16) | (1u << 26);
        var vs = Bundles(Sph(1 | (3 << 5) | (1 << 10) | store, -1), new[] { Ldc(0, 0, 0x110, 5), Ldc(2, 3, 0, 4), Stg32(2, 0, 0), EXIT });
        var ps = Bundles(Sph(2 | (3 << 5) | (5 << 10), 15), new[] { Mov32i(0, 0x3f000000), Mov32i(1, 0x3f000000), Texs2D(0, 0, 1, 8), Ldc(1, 3, 0, 4), Mov32i(2, 0), Mov32i(3, 0x3f800000), EXIT });
        var csHead = new byte[0x100]; BitConverter.TryWriteBytes(csHead.AsSpan(0), 0x12345679u);
        var cs = Bundles(csHead, new[] { Ldc(0, 0, 0x310, 5), Ldg32(2, 0, 0), Ldc(3, 3, 0, 4), Stg32(3, 0, 4), Stg32(2, 0, 8), EXIT });
        (string, byte[], byte[]) F(string st, byte[] code, byte mark) { var ctl = new byte[0x880]; ctl[0x10] = mark; return (st, code, ctl); }
        return new[] { F("vs", vs, 1), F("ps", ps, 2), F("cs", cs, 3) };
    }
    // 几何夹具：同 dsh_vk/Program.cs GeometryFixture（ALD / AST / OUT 编码见那里）
    static ulong Ald(int rd, int attr, int alSize) => (0b1110111111011UL << 51) | ((ulong)alSize << 47) | (255UL << 39) | ((ulong)attr << 20) | (7UL << 16) | (255UL << 8) | (ulong)rd;
    static ulong Ast(int rs, int attr, int alSize) => (0b1110111111110UL << 51) | ((ulong)alSize << 47) | (255UL << 39) | ((ulong)attr << 20) | (7UL << 16) | (255UL << 8) | (ulong)rs;
    static ulong Out(int type) => (0b1111101111100UL << 51) | ((ulong)type << 39) | (255UL << 20) | (7UL << 16) | (255UL << 8) | 255UL;
    static (byte[] Code, byte[] Ctl) GeometryFixture()
    {
        var h = Sph(1u | (3u << 5) | (4u << 10), -1);
        BitConverter.TryWriteBytes(h.AsSpan(0x30 + 8), 1u << 24); BitConverter.TryWriteBytes(h.AsSpan(0x30 + 12), 7u << 24); BitConverter.TryWriteBytes(h.AsSpan(0x30 + 16), 3u);
        var code = Bundles(h, new[] { Ald(0, 0x70, 3), Mov32i(6, 0x3f000000), Mov32i(7, 0x3f000000), Texs2D(5, 6, 7, 8), Ldc(4, 3, 0, 4),
                                      Ast(0, 0x70, 3), Ast(4, 0x80, 0), Ast(5, 0x84, 0), Out(1), Out(2), EXIT });
        var ctl = new byte[0x880]; ctl[0x10] = 6;
        return (code, ctl);
    }
    static byte[] Record(byte[] code, byte[] ctl, uint? fakeCode = null)
    {
        var h = new byte[0x38]; Encoding.ASCII.GetBytes("BTCDBTCD").CopyTo(h, 0);
        BitConverter.TryWriteBytes(h.AsSpan(0x28), (uint)ctl.Length); BitConverter.TryWriteBytes(h.AsSpan(0x2c), fakeCode ?? (uint)code.Length);
        return h.Concat(code).Concat(ctl).ToArray();
    }
    static string Key(byte[] ctl) => Convert.ToHexStringLower(SHA256.HashData(ctl.AsSpan(0, 0x880)))[..16];

    static int bad;
    static void Check(string what, bool ok, string detail = "")
    {
        Console.WriteLine((ok ? "✓ " : "✗ ") + what + (ok || detail.Length == 0 ? "" : "：" + detail));
        if (!ok) bad = 1;
    }

    // 同一份带 VOTE 的 CS 分别单独出和与 TS/MS 混合出，检查开关没有污染普通阶段。
    static void CheckMeshBatch(string root, string pkg, string prof, string work, ISpvCross xc, string legacy)
    {
        string mix = Path.Combine(root, "mix"), output = Path.Combine(root, "mixed-out");
        Directory.CreateDirectory(mix);
        foreach (string f in Directory.GetFiles(prof)) File.Copy(f, Path.Combine(mix, Path.GetFileName(f)));
        string Add(string stage, MeshFixture.Warp warp = MeshFixture.Warp.Vote)
        {
            var (code, ctl) = MeshFixture.Make(stage, warp: warp);
            string k = MeshFixture.Key(code, ctl), name = stage + "_" + k + ".bin";
            File.WriteAllBytes(Path.Combine(pkg, name), Record(code, ctl));
            File.AppendAllText(Path.Combine(mix, "shader_map.tsv"), $"{name}\t0\t-\t{k}\t-\n");
            return k;
        }
        string cs = Add("cs"), ts = Add("ts"), ms = Add("ms");
        string vote = Add("ts", MeshFixture.Warp.DivergentVote), match = Add("ms", MeshFixture.Warp.DivergentMatch);
        string fail = Add("ts", MeshFixture.Warp.DivergentHmma);
        File.AppendAllText(Path.Combine(mix, "shader_map.tsv"), "hs_a.bin\t0\t-\t0123456789abcdef\t-\nds_a.bin\t0\t-\t123456789abcdef0\t-\n");
        foreach (var st in new[] { "hs", "ds" }) File.Copy(Path.Combine(pkg, "vs_0.bin"), Path.Combine(pkg, st + "_a.bin"));
        string single = Path.Combine(root, "mixed-single");
        bool before = TranslatorContext.S2AWarp32Emulate;
        try
        {
            TranslatorContext.S2AWarp32Emulate = false;
            var (code, ctl) = MeshFixture.Make("cs");
            DshVk.CompileWithSpv(cs, "cs", code, ctl, single, xc, mix, true, work);
            var rows = VkLib.Build(pkg, mix, output, xc, work, true, jobs: 4);
            var table = File.ReadAllLines(Path.Combine(output, "vk_build.tsv"));
            Check("混合批保留键序和阶段，发散 VOTE / MATCH 成功，带子组屏障的 HMMA 拒绝",
                rows.Count == 14 && rows.Count(r => r.Status == "ok") == 9 && rows.Count(r => r.Status == "skipped") == 3 &&
                table.SequenceEqual(rows.OrderBy(r => r.Key, StringComparer.Ordinal).Select(r => $"{r.Key}\t{r.Stage}\t{r.Status}\t{r.Why}")) &&
                table.Contains($"{vote}\tts\tok\t") && table.Contains($"{match}\tms\tok\t") &&
                table.Any(l => l.StartsWith($"{fail}\tts\tfailed\t") && l.Contains("OpControlBarrier")) &&
                !Directory.GetFiles(output, fail + "*").Any(), string.Join(" | ", table));
            bool Same(string f) => File.ReadAllBytes(f).AsSpan().SequenceEqual(File.ReadAllBytes(Path.Combine(output, Path.GetFileName(f))));
            Check("原有四阶段全部产物与独立编译的 VOTE CS 逐字节相同，HS/DS 照旧跳过",
                !TranslatorContext.S2AWarp32Emulate && Directory.GetFiles(single).All(Same) &&
                Directory.GetFiles(legacy).Where(f => !f.EndsWith(".tsv")).All(Same) &&
                new[] { "hs", "ds" }.All(st => rows.Any(r => r.Stage == st && r.Status == "skipped")));
            // 模拟重用 --out 的旧文件。即使同键的两个文件都在，也不得把 failed 键打进 lib.pak。
            foreach (string suffix in new[] { "_b.json", "_b.spv" })
                File.Copy(Path.Combine(output, ts + suffix), Path.Combine(output, fail + suffix));
            string lib = Path.Combine(root, "mixed-lib");
            var (badRows, _) = VkLib.Pack(output, lib, "0123456789ab");
            Check("混合库打包", badRows.Count == 0);
            var idx = File.ReadAllBytes(Path.Combine(lib, "lib.idx")); var pak = File.ReadAllBytes(Path.Combine(lib, "lib.000.pak"));
            Check("拒绝键旧件未进库，仅有原 12 段及 5 个计算核各两段", BitConverter.ToUInt32(idx, 12) == 22 &&
                Enumerable.Range(0, 22).All(i => BitConverter.ToUInt64(idx, 64 + 24 * i) != Convert.ToUInt64(fail, 16)));
            foreach (var (stage, key) in new[] { ("ts", ts), ("ms", ms), ("ts", vote), ("ms", match) })
            {
                byte[] Segment(int kind)
                {
                    for (int i = 64; i < idx.Length; i += 24)
                        if (BitConverter.ToUInt64(idx, i) == Convert.ToUInt64(key, 16) && idx[i + 8] == kind)
                            return pak.AsSpan((int)BitConverter.ToUInt64(idx, i + 16), BitConverter.ToInt32(idx, i + 12)).ToArray();
                    return null;
                }
                var json = Segment(1); var spv = Segment(52);
                Check($"{stage} {key} 容器种类 1/52 原样保留 mesh 与 SPIR-V",
                    json != null && spv != null && (string)JsonNode.Parse(json)["mesh"]?["kind"] == stage &&
                    json.AsSpan().SequenceEqual(File.ReadAllBytes(Path.Combine(output, key + "_b.json"))) &&
                    spv.AsSpan().SequenceEqual(File.ReadAllBytes(Path.Combine(output, key + "_b.spv"))));
            }
        }
        finally { TranslatorContext.S2AWarp32Emulate = before; }
    }

    static int Main(string[] args)
    {
        if (!(args.Length == 5 && args[3] == "--dsx")) { Console.Error.WriteLine("用法：dsh_vklib_test <spirv-cross> <spirv-val> <工作目录> --dsx <libdsx>"); return 2; }
        string val = args[1], root = args[2], dsx = args[4];
        NativeLibrary.SetDllImportResolver(typeof(NxgalSpvCross).Assembly, (name, asm, path) => name == "dsx" ? NativeLibrary.Load(dsx) : IntPtr.Zero);
        string pkg = Path.Combine(root, "pkg"), prof = Path.Combine(root, "profile"), outDir = Path.Combine(root, "out"), refDir = Path.Combine(root, "ref"), work = Path.Combine(root, "work");
        foreach (var d in new[] { pkg, prof, refDir, work }) Directory.CreateDirectory(d);
        File.WriteAllText(Path.Combine(prof, "shader_facts.tsv"), ""); File.WriteAllText(Path.Combine(prof, "shader_pairs.tsv"), "");
        var fx = Fixtures(); var map = new List<string>(); var expect = new Dictionary<string, string>();
        foreach (var (stage, code, ctl) in fx)
        {
            File.WriteAllBytes(Path.Combine(pkg, stage + "_0.bin"), Record(code, ctl));
            map.Add($"{stage}_0.bin\t0\t-\t{Key(ctl)}\t-"); expect[Key(ctl)] = "ok";
        }
        var gsCtl = fx[0].Ctl.ToArray(); gsCtl[0x10] = 4;   // gs 包里放的是顶点代码（几何头阶段号不是 4）：不该翻
        File.WriteAllBytes(Path.Combine(pkg, "gs_0.bin"), Record(fx[0].Code, gsCtl)); map.Add($"gs_0.bin\t0\t-\t{Key(gsCtl)}\t-"); expect[Key(gsCtl)] = "skipped";
        var (gcode, gctl) = GeometryFixture(); string gk = Key(gctl);   // 真几何着色器：原生几何阶段三份
        File.WriteAllBytes(Path.Combine(pkg, "gs_1.bin"), Record(gcode, gctl)); map.Add($"gs_1.bin\t0\t-\t{gk}\t-"); expect[gk] = "ok";
        var gnames = new[] { 0, 1, 3 }.SelectMany(t => new[] { $"{gk}_vg{t}.json", $"{gk}_vg{t}.spv" }).ToList();
        var bkCtl = fx[0].Ctl.ToArray(); bkCtl[0x10] = 5;   // 代码字节数写大：记录越界
        File.WriteAllBytes(Path.Combine(pkg, "vs_1.bin"), Record(fx[0].Code, bkCtl, 0x100000)); map.Add($"vs_1.bin\t0\t-\t{Key(bkCtl)}\t-"); expect[Key(bkCtl)] = "failed";
        File.WriteAllLines(Path.Combine(prof, "shader_map.tsv"), map);

        var xc = new CliSpvCross(args[0], work);
        string progf = Path.Combine(root, "progress.tsv"); Environment.SetEnvironmentVariable("S2A_PROGRESS", progf);
        var rows = VkLib.Build(pkg, prof, outDir, xc, work, imgLoadRaw: true);   // 目标档案 true：与下面两处参照调用同档（false = 最低档案形态另由 dsh_vk ⑬ 覆盖）
        Environment.SetEnvironmentVariable("S2A_PROGRESS", null);
        // ⑪ 逐键进度（#2816）：6 个键（ok / skipped / failed 都算一格）→ 首行 0/6、末行 6/6，阶段名「直连库·翻译成 Vulkan」，已完成数不倒退
        var prog = File.Exists(progf) ? File.ReadAllLines(progf).Select(l => l.Split('\t')).Where(c => c.Length == 4 && c[1] == "直连库·翻译成 Vulkan").ToList() : new List<string[]>();
        Check($"⑪ 进度文件「直连库·翻译成 Vulkan」{prog.Count} 行：首行 0/6、末行 6/6、不倒退",
            prog.Count >= 2 && prog[0][2] == "0" && prog[^1][2] == "6" && prog.All(c => c[3] == "6") && prog.Zip(prog.Skip(1)).All(x => int.Parse(x.First[2]) <= int.Parse(x.Second[2])),
            File.Exists(progf) ? File.ReadAllText(progf).Trim() : "没写进度文件");
        var tsv = File.ReadAllLines(Path.Combine(outDir, "vk_build.tsv")).Select(l => l.Split('\t')).ToDictionary(c => c[0], c => c[2]);
        Check($"① vk_build.tsv：{tsv.Count} 行，vs / ps / cs / 真几何 ok、顶点代码的 gs skipped、越界 failed", tsv.Count == 6 && expect.All(kv => tsv.GetValueOrDefault(kv.Key) == kv.Value),
            string.Join(" ", tsv.Select(kv => kv.Key + "=" + kv.Value)));
        var files = Directory.GetFiles(outDir).Select(Path.GetFileName).OrderBy(x => x, StringComparer.Ordinal).ToList();
        var want = fx.SelectMany(f => new[] { Key(f.Ctl) + "_b.json", Key(f.Ctl) + "_b.spv" }).Concat(gnames).Append("vk_build.tsv").OrderBy(x => x, StringComparer.Ordinal).ToList();
        Check($"② 输出目录只有三键的 _b.json / _b.spv、几何键的 6 个 _vg 文件和 vk_build.tsv（{files.Count} 个），没有 _b.metal", files.SequenceEqual(want), string.Join(",", files));
        var gref = DshVk.CompileGeometry(gk, gcode, gctl, xc, prof, true, work);
        Check("③g 几何键 6 个 _vg 文件与直接调 CompileGeometry 的逐字节相同", gref.Count == 6 && gnames.All(n => File.Exists(Path.Combine(outDir, n)) && File.ReadAllBytes(Path.Combine(outDir, n)).AsSpan().SequenceEqual(gref[n])));

        foreach (var (stage, code, ctl) in fx)
        {
            string k = Key(ctl);
            if (!File.Exists(Path.Combine(outDir, k + "_b.spv")) || !File.Exists(Path.Combine(outDir, k + "_b.json"))) { Check($"③ {stage} 输出里有 _b.spv / _b.json", false, "缺"); continue; }
            DshVk.CompileWithSpv(k, stage, code, ctl, refDir, xc, prof, true, work);   // 落盘模式（DshCompiler.PackOut 已由 Build 复原）
            byte[] a = File.ReadAllBytes(Path.Combine(outDir, k + "_b.spv")), b = File.ReadAllBytes(Path.Combine(refDir, k + "_b.spv"));
            var ja = JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, k + "_b.json")))["bindings"]?.ToJsonString();
            var jb = JsonNode.Parse(File.ReadAllText(Path.Combine(refDir, k + "_b.json")))["bindings"]?.ToJsonString();
            Check($"③ {stage} _b.spv 与直接 CompileWithSpv 逐字节相同（{a.Length} 字节）、bindings 相同", a.AsSpan().SequenceEqual(b) && ja != null && ja == jb);
            var p = Process.Start(new ProcessStartInfo(val) { ArgumentList = { "--target-env", "vulkan1.1", Path.Combine(outDir, k + "_b.spv") }, RedirectStandardError = true, RedirectStandardOutput = true });
            string err = p.StandardError.ReadToEnd() + p.StandardOutput.ReadToEnd(); p.WaitForExit();
            Check($"④ {stage} spirv-val --target-env vulkan1.1", p.ExitCode == 0, err.Trim());
        }
        Check($"⑤ Build 返回 {rows.Count} 行，与 vk_build.tsv 一致", rows.Count == tsv.Count && rows.All(r => tsv.GetValueOrDefault(r.Key) == r.Status));
        static bool Hex16(string x) => x.Length == 16 && x.All(c => c is >= '0' and <= '9' or >= 'a' and <= 'f');
        Check($"⑥ 源码部分 VkFp.V（{VkFp.V}）与完整指纹 VkLib.Fp（{VkLib.Fp}）都是 16 位十六进制、两者不同", Hex16(VkFp.V) && Hex16(VkLib.Fp) && VkFp.V != VkLib.Fp);
        string sum = VkLib.Summary(rows);
        Check($"⑥ 汇总行带完整指纹与按阶段分列的 skipped（{sum}）", sum == $"dsh_vklib (vkfp {VkLib.Fp}): 6 keys, ok 4, skipped 1 (gs 1), failed 1");
        Console.WriteLine("VKFP_SRC=" + VkFp.V); Console.WriteLine("VKFP=" + VkLib.Fp); Console.WriteLine("XFP=" + DshCompiler.Xfp);
        string lib = Path.Combine(root, "b-0123456789ab-vk"); var (pb, pl) = VkLib.Pack(outDir, lib, "0123456789ab");
        Check($"⑩ 四键打成离线 Vulkan 库（{(pb.Count > 0 ? string.Join("；", pb) : pl)}）", pb.Count == 0 && Directory.GetFiles(lib).Select(Path.GetFileName).OrderBy(x => x, StringComparer.Ordinal).SequenceEqual(new[] { "lib.000.pak", "lib.idx" }));
        if (pb.Count == 0)
        {
            byte[] idx = File.ReadAllBytes(Path.Combine(lib, "lib.idx")), pak = File.ReadAllBytes(Path.Combine(lib, "lib.000.pak"));
            uint n = BitConverter.ToUInt32(idx, 12), ns = BitConverter.ToUInt32(idx, 16);
            Check($"⑩ 头：魔数 S2ALIB、版本 1、链号 0123456789ab、{n} 条记录、{ns} 个分片", idx.AsSpan(0, 8).SequenceEqual("S2ALIB\0\0"u8) && BitConverter.ToUInt32(idx, 8) == 1 && Encoding.ASCII.GetString(idx, 24, 12) == "0123456789ab" && n == 12 && ns == 1 && idx.Length == 48 + 16 * ns + 24 * n);
            Check($"⑩ 头部 36–43 = 完整指纹 {VkLib.Fp}（u64 小端）、44–47 为 0", BitConverter.ToUInt64(idx, 36) == Convert.ToUInt64(VkLib.Fp, 16) && BitConverter.ToUInt32(idx, 44) == 0);
            var wantRec = fx.Select(f => (Key(f.Ctl), new[] { (1, "_b.json"), (52, "_b.spv") }))
                .Append((gk, new[] { (112, "_vg0.json"), (113, "_vg1.json"), (115, "_vg3.json"), (120, "_vg0.spv"), (121, "_vg1.spv"), (123, "_vg3.spv") }))
                .OrderBy(e => Convert.ToUInt64(e.Item1, 16)).SelectMany(e => e.Item2.Select(r => (e.Item1, r.Item1, r.Item2))).ToList();
            var got = Enumerable.Range(0, (int)n).Select(i => 48 + 16 * (int)ns + 24 * i).Select(o => (Key: BitConverter.ToUInt64(idx, o), Kind: (int)idx[o + 8], Len: BitConverter.ToUInt32(idx, o + 12), Off: BitConverter.ToUInt64(idx, o + 16))).ToList();
            Check("⑩ 12 条记录按 (键, 种类) 升序、_b.json 种类 1 / _b.spv 种类 52、_vg<t>.json 112+t / _vg<t>.spv 120+t、每段字节 = 逐键文件",
                got.Count == wantRec.Count && got.Zip(wantRec).All(x => x.First.Key == Convert.ToUInt64(x.Second.Item1, 16) && x.First.Kind == x.Second.Item2
                    && pak.AsSpan((int)x.First.Off, (int)x.First.Len).SequenceEqual(File.ReadAllBytes(Path.Combine(outDir, x.Second.Item1 + x.Second.Item3)))));
            var (pb2, _) = VkLib.Pack(outDir, lib, "0123456789ab");
            Check($"⑩ 同一目录再打一次 → 报红（{string.Join("；", pb2)}）", pb2.Count > 0);
        }
        // ⑪ 跨次复用（--cas）：期望按输入写死——同输入第二次全命中且产物逐字节同不复用那次；只改一键记录只重翻那一键；
        //    配置档 / 原生工具身份 / 图像读档位 / DMSH_BF 任一变全部重翻。失败与跳过的键不进仓，命中 + 翻译 = 4（三键 + 真几何）。
        {
            string cas = Path.Combine(root, "cas");
            Dictionary<string, byte[]> Outs(string d) => Directory.GetFiles(d).Where(f => !f.EndsWith("vk_build.tsv", StringComparison.Ordinal))
                .ToDictionary(f => Path.GetFileName(f), File.ReadAllBytes, StringComparer.Ordinal);
            bool Same(Dictionary<string, byte[]> x, Dictionary<string, byte[]> y) => x.Count == y.Count && x.All(kv => y.TryGetValue(kv.Key, out var v) && v.AsSpan().SequenceEqual(kv.Value));
            var baseOut = Outs(outDir);
            (int H, int M, string Dir) Run(string tag, string pk, string pf, bool raw, string tools)
            {
                string o = Path.Combine(root, "c_" + tag); VkLib.Build(pk, pf, o, xc, work, raw, cas, tools); return (VkLib.CacheHits, VkLib.CacheMisses, o);
            }
            var r1 = Run("1", pkg, prof, true, "t");
            Check($"⑪ 空仓首次：命中 {r1.H}、翻译 {r1.M}（期望 0 / 4），产物与不带仓那次逐字节相同", r1.H == 0 && r1.M == 4 && Same(Outs(r1.Dir), baseOut));
            var r2 = Run("2", pkg, prof, true, "t");
            Check($"⑪ 同输入再出：命中 {r2.H}、翻译 {r2.M}（期望 4 / 0），产物与 vk_build.tsv 逐字节相同", r2.H == 4 && r2.M == 0 && Same(Outs(r2.Dir), baseOut)
                && File.ReadAllBytes(Path.Combine(r2.Dir, "vk_build.tsv")).AsSpan().SequenceEqual(File.ReadAllBytes(Path.Combine(outDir, "vk_build.tsv"))));
            // 只改顶点键的记录（常量偏移 0x110 → 0x114，键名由控制段算、不变）：只重翻它，产物 = 直接现编这份新记录
            string pkg2 = Path.Combine(root, "pkg2"); Directory.CreateDirectory(pkg2);
            foreach (var f in Directory.GetFiles(pkg)) File.Copy(f, Path.Combine(pkg2, Path.GetFileName(f)));
            const uint store = (1u << 16) | (1u << 26);
            var vs2 = Bundles(Sph(1 | (3 << 5) | (1 << 10) | store, -1), new[] { Ldc(0, 0, 0x114, 5), Ldc(2, 3, 0, 4), Stg32(2, 0, 0), EXIT });
            File.WriteAllBytes(Path.Combine(pkg2, "vs_0.bin"), Record(vs2, fx[0].Ctl));
            var r3 = Run("3", pkg2, prof, true, "t"); string vk = Key(fx[0].Ctl), ref2 = Path.Combine(root, "ref2"); Directory.CreateDirectory(ref2);
            DshVk.CompileWithSpv(vk, "vs", vs2, fx[0].Ctl, ref2, xc, prof, true, work);
            bool vsNew = File.ReadAllBytes(Path.Combine(r3.Dir, vk + "_b.spv")).AsSpan().SequenceEqual(File.ReadAllBytes(Path.Combine(ref2, vk + "_b.spv")));
            bool vsDiff = !File.ReadAllBytes(Path.Combine(r3.Dir, vk + "_b.spv")).AsSpan().SequenceEqual(baseOut[vk + "_b.spv"]);
            Check($"⑪ 只改顶点键记录：命中 {r3.H}、翻译 {r3.M}（期望 3 / 1），顶点产物 = 直接现编新记录、与旧的不同", r3.H == 3 && r3.M == 1 && vsNew && vsDiff);
            string prof2 = Path.Combine(root, "profile2"); Directory.CreateDirectory(prof2);
            foreach (var f in Directory.GetFiles(prof)) File.Copy(f, Path.Combine(prof2, Path.GetFileName(f)));
            File.WriteAllText(Path.Combine(prof2, "extra.tsv"), "x\n");
            var r4 = Run("4", pkg, prof2, true, "t");
            Check($"⑪ 配置档多一个文件：命中 {r4.H}、翻译 {r4.M}（期望 0 / 4）", r4.H == 0 && r4.M == 4);
            var r5 = Run("5", pkg, prof, true, "t2");
            Check($"⑪ 原生工具身份变：命中 {r5.H}、翻译 {r5.M}（期望 0 / 4）", r5.H == 0 && r5.M == 4);
            var r6 = Run("6", pkg, prof, false, "t");
            Check($"⑪ 图像读档位变（true → false）：命中 {r6.H}、翻译 {r6.M}（期望 0 / 4）", r6.H == 0 && r6.M == 4);
            Environment.SetEnvironmentVariable("DMSH_BF", "1"); var r7 = Run("7", pkg, prof, true, "t"); Environment.SetEnvironmentVariable("DMSH_BF", null);
            Check($"⑪ DMSH_BF=1：命中 {r7.H}、翻译 {r7.M}（期望 0 / 4）", r7.H == 0 && r7.M == 4);
            var r8 = Run("8", pkg, prof, true, "t");
            Check($"⑪ 回到原输入：命中 {r8.H}、翻译 {r8.M}（期望 4 / 0，前面几轮没冲掉原条目）", r8.H == 4 && r8.M == 0 && Same(Outs(r8.Dir), baseOut));
        }
        // ⑫ 并行（jobs = 4）：不带仓与带仓命中两种，产物与 vk_build.tsv 都与单路（上面 outDir）逐字节相同
        {
            Dictionary<string, byte[]> All(string d) => Directory.GetFiles(d).ToDictionary(f => Path.GetFileName(f), File.ReadAllBytes, StringComparer.Ordinal);
            bool Eq(Dictionary<string, byte[]> x, Dictionary<string, byte[]> y) => x.Count == y.Count && x.All(kv => y.TryGetValue(kv.Key, out var v) && v.AsSpan().SequenceEqual(kv.Value));
            var single = All(outDir);
            string p1 = Path.Combine(root, "par1"), p2 = Path.Combine(root, "par2"), pc = Path.Combine(root, "parcas");
            var pr = VkLib.Build(pkg, prof, p1, xc, work, true, null, null, jobs: 4);
            Check($"⑫ 并行 4 路不带仓：{pr.Count} 行，产物与 vk_build.tsv 与单路逐字节相同", pr.Count == rows.Count && Eq(All(p1), single));
            VkLib.Build(pkg, prof, Path.Combine(root, "parfill"), xc, work, true, pc, "t", jobs: 4);
            VkLib.Build(pkg, prof, p2, xc, work, true, pc, "t", jobs: 4);
            Check($"⑫ 并行 4 路带仓再出：命中 {VkLib.CacheHits}、翻译 {VkLib.CacheMisses}（期望 4 / 0），与单路逐字节相同", VkLib.CacheHits == 4 && VkLib.CacheMisses == 0 && Eq(All(p2), single));
            // ⑰ 单独翻的顶点 / 曲面细分求值：写到的输出位置一律写满 4 个分量（没写的按 Maxwell 缺省补 (0, 0, 0, 1)，TranslatorContext.S2ASetStandaloneCompleteOutputs）。
            //   不补时苹果端 MSL 把输出清零（w = 0）、Vulkan 端是未定义值，片元读到没写的分量与按实际片元链接的翻译不同（0100F2C0115B6000 开场洞穴：片元读位置 0 的 w）。
            //   夹具：顶点把 0.5 / 0.25 写到通用属性 0 的 x / y（AST 0x80，两个分量），其余不写。期望按规则手写：位置 0 最后写入的 4 个值 = (0.5, 0.25, 0, 1)
            {
                var vsPart = Bundles(Sph(1 | (3 << 5) | (1 << 10), -1), new[] { Mov32i(0, 0x3f000000), Mov32i(1, 0x3e800000), Ast(0, 0x80, 1), EXIT });
                var ctlPart = new byte[0x880]; ctlPart[0x10] = 10; string kp = Key(ctlPart), pPart = Path.Combine(root, "vs_part"); Directory.CreateDirectory(pPart);
                DshVk.CompileWithSpv(kp, "vs", vsPart, ctlPart, pPart, xc, prof, true, work);
                var w = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(File.ReadAllBytes(Path.Combine(pPart, kp + "_b.spv"))).ToArray();
                var loc = new Dictionary<uint, uint>(); var outVars = new HashSet<uint>(); var consts = new Dictionary<uint, uint>(); var chains = new Dictionary<uint, (uint Var, uint Idx)>();
                var last = new Dictionary<uint, uint?>();   // 位置 0 每个分量最后一次写入的值：常量就记它的位模式，不是常量记 null
                for (int i = 5; i < w.Length && (w[i] >> 16) > 0; i += (int)(w[i] >> 16))
                {
                    uint op = w[i] & 0xffff;
                    if (op == 71 && w[i + 2] == 30) loc[w[i + 1]] = w[i + 3];                                   // OpDecorate … Location
                    else if (op == 59 && w[i + 3] == 3) outVars.Add(w[i + 2]);                                  // OpVariable … Output
                    else if (op == 43) consts[w[i + 2]] = w[i + 3];                                             // OpConstant
                    else if (op == 65 && (w[i] >> 16) == 5) chains[w[i + 2]] = (w[i + 3], w[i + 4]);           // OpAccessChain 单下标
                    else if (op == 62 && chains.TryGetValue(w[i + 1], out var c) && outVars.Contains(c.Var) && loc.TryGetValue(c.Var, out uint l) && l == 0 && consts.TryGetValue(c.Idx, out uint comp))
                        last[comp] = consts.TryGetValue(w[i + 2], out uint v) ? v : null;                      // OpStore 指针 值
                }
                uint? G(uint k) => last.TryGetValue(k, out var v) ? v : null;
                string Show(uint k) => !last.ContainsKey(k) ? "没写" : G(k) is uint b ? BitConverter.UInt32BitsToSingle(b).ToString("0.###") : "非常量";
                Check($"⑰ 单独翻的顶点只写属性 0 的 x、y：位置 0 最后写入 ({Show(0)}, {Show(1)}, {Show(2)}, {Show(3)})（期望 0.5, 0.25, 0, 1）",
                      G(0) == 0x3f000000 && G(1) == 0x3e800000 && G(2) == 0u && G(3) == 0x3f800000);
            }
        }
        CheckMeshBatch(root, pkg, prof, work, xc, outDir);
        Console.WriteLine(bad == 0 ? "dsh_vklib 逐键产物：全过" : "dsh_vklib 逐键产物：有不通");
        return bad;
    }
}
