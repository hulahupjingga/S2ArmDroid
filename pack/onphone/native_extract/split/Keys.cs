// 着色器键与 NVN2（Switch 2）控制段：translator/nvn_key.py 与 translator/ns2_shaders.py 的移植（规则见那两份的头注释）。
using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;

using Microsoft.Win32.SafeHandles;

using S2A.OnPhone.Common;

namespace S2A.OnPhone.Extract;

public static class Ns2
{
    public static readonly byte[] CtlMagic = { 0x34, 0x12, 0x76, 0x98 }, CtlVersion = { 0xc9, 0, 0, 0 };
    public static readonly byte[] CtlMagicVer = { 0x34, 0x12, 0x76, 0x98, 0xc9, 0, 0, 0 };
    public static readonly byte[] GlslcMagic = { 0x91, 0x68, 0x86, 0x19 };
    public const uint GlslcVersion = 0x00220015;
    public const int KeyCtl = 0x48;
    static readonly string[] NvnStage = { "vs", "ps", "gs", "hs", "ds", "cs", "ts", "ms" };

    public static bool IsNvn2(Mem ctl) => ctl.N >= KeyCtl && ctl.Eq(0, CtlMagicVer);
    public static byte[] KeyCtlBytes(Mem ctl)
    {
        var c = ctl.Sl(0, KeyCtl).ToArray();
        for (int i = 0x20; i < Math.Min(0x28, c.Length); i++) c[i] = 0;
        for (int i = 0x30; i < Math.Min(0x34, c.Length); i++) c[i] = 0;
        return c;
    }
    public static uint CodeLen(Mem ctl) => ctl.U32(0x44);
    public static string Stage(Mem ctl) => ctl.N > 0x56 && ctl.At(0x56) < NvnStage.Length ? NvnStage[ctl.At(0x56)] : null;
    public static string Check(string st, Mem ctl, Mem code)
    {
        if (!IsNvn2(ctl) || ctl.N < 0x60) return "bad NVN2 control section";
        if (CodeLen(ctl) != code.N) return "control +0x44 does not match the code area length";
        if (Stage(ctl) != st) return $"control +0x56 stage {ctl.At(0x56)} is not {st ?? "None"}";
        if (st != "cs" && code.N < 0x80) return "graphics code area shorter than its 0x80-byte SPH";
        return null;
    }
    public static ((uint x, uint y, uint z), uint sh) ComputeFacts(Mem ctl)
    {
        ctl.Chk(0x58, 12);
        return ((ctl.RU32(0x58), ctl.RU32(0x5c), ctl.RU32(0x60)), ctl.U32(0x64));
    }

    public static List<Sh> GlslcShaders(Mem d, string label)
    {
        var o = new List<Sh>();
        foreach (long h in d.FindAll(GlslcMagic))
        {
            if (h + 0xa8 > d.N || d.U32(h + 8) != GlslcVersion) continue;
            long size = d.U32(h + 0x5c), nsec = d.U32(h + 0x64);
            if (!(0xa8 < size && size <= d.N - h && 0 < nsec && nsec <= 16 && 0xa8 + 0x98 * nsec <= size)) continue;
            List<(Mem, Mem)> secs = new();
            for (long i = 0; i < nsec; i++)
            {
                long s = h + 0xa8 + 0x98 * i;
                d.Chk(s, 12); long ssz = d.RU32(s), soff = d.RU32(s + 4), typ = d.RU32(s + 8);
                if (typ != 0) continue;
                d.Chk(s + 0x30, 16); long co = d.RU32(s + 0x30), ko = d.RU32(s + 0x34), kn = d.RU32(s + 0x38), cn = d.RU32(s + 0x3c);
                if (soff + ssz > size || co + cn > ssz || ko + kn > ssz) { secs = null; break; }
                secs.Add((d.Sl(h + soff + co, h + soff + co + cn), d.Sl(h + soff + ko, h + soff + ko + kn)));
            }
            if (secs == null || secs.Count != 1) continue;
            var (ctl, code) = secs[0];
            string st = Stage(ctl);
            if (st == null || Check(st, ctl, code) != null) continue;
            o.Add(new Sh($"{label}#GLSLC2@{Py.Hx(h)}", st, ctl, code));
        }
        return o;
    }

    // 仅裸程序没有容器给的代码指针。图形 SPH v4 的版本 / 阶段位见 ShaderHeader.cs，任务与网格见 MeshStage.cs。
    static bool BareCode(string st, Mem ctl, Mem code)
    {
        if (st == null || Check(st, ctl, code) != null) return false;
        long start = st == "cs" ? 0 : 0x80, end = ctl.U32(0x38);   // 含 SPH，不含对齐填充与 c1
        long c1 = ctl.U32(0x40);
        if (!(start < end && end <= code.N) || end % 16 != 0) return false;
        if (c1 != 0 && !(end <= c1 && c1 <= code.N)) return false;
        if (start != 0)
        {
            uint w = code.U32(0), sph = (w >> 10) & 15;
            if (sph == 0 && (w & 31) == 1) sph = 1;   // VTG 顶点，同 SphStage
            if (((w >> 5) & 31) != 4) return false;
            bool matches = st switch
            {
                "vs" => sph == 1, "hs" => sph == 2, "ds" => sph == 3, "gs" => sph == 4, "ps" => sph == 5,
                "ts" or "ms" => sph is 1 or 3, _ => false
            };
            if (!matches) return false;
        }
        // DecoderAmpere.AmpereInstSize = 16，AmpereOp.Opcode = Lo & 0xfff，位 12 起是谓词。
        while (end > start)
        {
            end -= 16;
            int op = code.U16(end) & 0xfff;
            if (op != 0x918) return op is 0x94d or 0x947;   // 去掉 NOP 后须为 EXIT / BRA
        }
        return false;
    }

    // 与 translator/ns2_shaders.py bare_programs 同步。短控制段（也见于 BNSH）两侧都判方向，只允许按前置代码输出。
    public static List<Sh> BarePrograms(Mem d, string label, HashSet<string> claimed, Action<string> log = null)
    {
        var blocks = new List<(long c, long end, long n)>();
        foreach (long c in d.FindAll(CtlMagicVer))
        {
            if (c + 0xd8 > d.N) continue;
            long blk = d.U32(c + 0x30), n = d.U32(c + 0x44);
            if (!(0xd8 <= blk && blk < 1 << 20) || !(0 < n && n < 1 << 24) || c + blk > d.N) continue;
            blocks.Add((c, c + blk, n));
        }

        var o = new List<Sh>();
        var run = new List<(long c, long end, long n, string st, Mem ctl)>();
        int skipped = 0, runs = 0;
        bool before = true, after = true, prevRight = false;
        void Emit()
        {
            if (before == after)
            {
                if (before || run.Count > 1) { runs++; skipped += run.Count; }
            }
            else
            {
                foreach (var (c, end, n, st, ctl) in run)
                {
                    if (after && end - c <= 0xe0) continue;
                    long k = before ? c - n : end;
                    o.Add(new Sh($"{label}#NVN2@{Py.Hx(c)}", st, ctl, d.Sl(k, k + n)));
                }
            }
            run.Clear();
            before = after = true;
        }

        for (int i = 0; i < blocks.Count; i++)
        {
            var (c, end, n) = blocks[i];
            Mem ctl = d.Sl(c, Math.Min(end, c + 0xe0));
            if (claimed.Contains(Convert.ToHexString(KeyCtlBytes(ctl))))
            {
                if (run.Count > 0) Emit();
                continue;
            }
            // 切片不能跨过相邻控制段，尤其计算阶段只看指令尾可能误收。
            string st = Stage(ctl);
            long lo = i > 0 ? blocks[i - 1].end : 0, hi = i + 1 < blocks.Count ? blocks[i + 1].c : d.N;
            bool left = c - n >= lo && BareCode(st, ctl, d.Sl(c - n, c));
            // 短控制段右侧的代码也能排除误落在前一支程序里的左侧候选。
            bool right = end + n <= hi && BareCode(st, ctl, d.Sl(end, end + n));
            if (run.Count > 0)
            {
                // 控制块间距须等于前一支（代码后置）或本支（前置）的代码长。相接 / 争用同一片代码的混排整段跳过。
                long gap = c - lo, prev = run[^1].n;
                if (gap == 0 || gap == prev || gap == n || (prevRight && left && gap <= prev + n))
                {
                    before &= gap == n;
                    after &= gap == prev;
                }
                else Emit();
            }
            before &= left;
            after &= right;
            prevRight = right;
            run.Add((c, end, n, st, ctl));
        }
        if (run.Count > 0) Emit();
        if (runs > 0) log?.Invoke($"[WARN] {label}: skipped {skipped} bare NVN2 programs in {runs} ambiguous or inconsistent runs");
        return o;
    }
}

public static class NvnKey
{
    public const int CtlMax = 0x880, CtlMin = 0x760;
    public static int CtlLen(Mem ctl)
    {
        uint n = ctl.U32(0x20);
        return n >= CtlMin && n < CtlMax ? (int)n : CtlMax;
    }
    /// <summary>key_bytes(ctl)（第 2 代：两段易变区清零）。</summary>
    public static byte[] KeyBytes(Mem ctl)
    {
        var b = ctl.ToArray();
        Zero(b, 0x790, 0x798); Zero(b, 0x7d0, 0x7e8);
        return b;
    }
    static void Zero(byte[] b, int lo, int hi) { if (lo < b.Length) Array.Clear(b, lo, Math.Min(hi, b.Length) - lo); }

    /// <summary>skey(ctl, code)：sha256(控制段键字节 + 代码区)[:16]（十六进制前 16 位）。</summary>
    public static string Skey(Mem ctl, Mem code)
    {
        byte[] kc = Ns2.IsNvn2(ctl) ? Ns2.KeyCtlBytes(ctl) : KeyBytes(ctl.Sl(0, CtlLen(ctl)));
        using var h = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        h.AppendData(kc);
        long off = 0;
        while (off < code.N) { int n = (int)Math.Min(code.N - off, 1 << 30); h.AppendData(code.SpanAt(off, n)); off += n; }
        Span<byte> dg = stackalloc byte[32]; h.GetHashAndReset(dg);
        return Convert.ToHexStringLower(dg.Slice(0, 8));
    }
}

/// <summary>一支着色器：(来源, 阶段, 控制段, 代码区)。落盘（Spill）之后控制段 / 代码区每次从暂存文件现读。</summary>
public sealed class Sh
{
    public readonly string Where, St;
    Mem ctl, code; bool owned; ShSpool spool; long at; int nCtl, nCode;
    public Sh(string where, string st, Mem ctl, Mem code) { Where = where; St = st; this.ctl = ctl; this.code = code; }
    public Mem Ctl => spool == null ? ctl : spool.Read(at, nCtl);
    public Mem Code => spool == null ? code : spool.Read(at + nCtl, nCode);
    /// <summary>控制段 / 代码区拷成独立的小数组（放掉大文件的映射 / 解压缓冲）。</summary>
    public Sh Own() { ctl = Mem.Copy(ctl.Span); code = Mem.Copy(code.Span); owned = true; return this; }
    /// <summary>写进暂存文件、当场放掉内存里的独占副本（Own 拷出来的，别处不持有它的切片）；之后 Ctl / Code 从文件现读。</summary>
    public void Spill(ShSpool sp)
    {
        if (spool != null) return;
        nCtl = checked((int)ctl.N); nCode = checked((int)code.N);
        at = sp.Put(ctl.Span, code.Span);
        if (owned) { (ctl.Own as NativeMem)?.Release(); (code.Own as NativeMem)?.Release(); }
        ctl = code = Mem.Empty; spool = sp;
    }
}

/// <summary>着色器暂存文件：直连抽取把收下的每支着色器（控制段 + 代码区）追加写进来，收尾按排好的顺序现读写包，
///   不在内存里攒全部着色器（一款大型 3D 游戏两万多支、约 740 MB；12-09 判官 J=6 实测 malloc 在用 738 MB / 4.9 万块，
///   iOS 的 malloc 释放后也不还系统，足迹整段算）。关闭即删（FileOptions.DeleteOnClose）。</summary>
public sealed class ShSpool : IDisposable
{
    readonly SafeFileHandle h; long end;
    public ShSpool(string path) => h = File.OpenHandle(path, FileMode.Create, FileAccess.ReadWrite, FileShare.None, FileOptions.DeleteOnClose);
    public long Put(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b)
    {
        long o = end;
        RandomAccess.Write(h, a, o); RandomAccess.Write(h, b, o + a.Length);
        end = o + a.Length + b.Length;
        return o;
    }
    public Mem Read(long o, int n)
    {
        var m = Mem.Alloc(n);
        for (int got = 0; got < n;)
        {
            int r = RandomAccess.Read(h, m.W(got, n - got), o + got);
            if (r <= 0) throw new IOException($"着色器暂存文件读短了（@{o}+{got}，要 {n} 字节）");
            got += r;
        }
        return m.M;
    }
    public void Dispose() => h.Dispose();
}
