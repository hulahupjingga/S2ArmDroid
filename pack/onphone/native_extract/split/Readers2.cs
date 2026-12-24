// translator/shader_split.py 的容器读取（后半）：FromSoftware dvdbnd（BHD5 / DCX / BND3）/ MonoGame MGFX / Trinity 包（FlatBuffers）/
//   游戏自带解码器（Oodle / LZ5：手机上起不了 Mac 宿主，按 Python 版「宿主没设」的同一条红行报）/ Unreal（着色器代码存档、内联着色器、UE3 包）/
//   SARC / Yaz0 / scan_blob 与配对规则。
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;

using S2A.OnPhone.Common;

namespace S2A.OnPhone.Extract;

public sealed partial class ShaderSplit
{
    // ---------- FromSoftware ----------
    static readonly byte[] BHD5 = Encoding.ASCII.GetBytes("BHD5"), DCX = Encoding.ASCII.GetBytes("DCX\0"), BND3 = Encoding.ASCII.GetBytes("BND3");

    List<(uint h, long off, long size)> Bhd5Entries(string path)
    {
        string idx = path.Substring(0, Math.Max(0, path.Length - 4)) + ".bhd5";
        if (!path.EndsWith(".bdt", StringComparison.Ordinal) || !Vfs.Exists(idx)) return null;
        var d = Vfs.Read(idx);
        if (!d.Eq(0, new byte[] { (byte)'B', (byte)'H', (byte)'D', (byte)'5', 0xff })) throw Red($"{idx}: not a little-endian BHD5 index");
        d.Chk(0x10, 16); long nb = d.RU32(0x10); long tab = (long)d.RU64(0x18);
        var o = new List<(uint, long, long)>();
        for (long i = 0; i < nb; i++)
        {
            d.Chk(tab + 16 * i, 16); long n = d.RU32(tab + 16 * i); long at = (long)d.RU64(tab + 16 * i + 8);
            var s = d.Sl(at, at + 16 * n);
            if (s.N % 16 != 0) throw PyExc.Struct("iterative unpacking requires a buffer of a multiple of 16 bytes");
            for (long k = 0; k < s.N; k += 16) o.Add((s.RU32(k), (long)s.RU64(k + 8), s.RU32(k + 4)));
        }
        return o;
    }

    (List<Job> jobs, HashSet<string> taken) BdtJobs(List<(string p, string r)> files, int parts = 64)
    {
        var jobs = new List<Job>(); var taken = new HashSet<string>();
        foreach (var (p, r) in files)
        {
            var ents = Bhd5Entries(p);
            if (ents == null) continue;
            taken.Add(p);
            ents = ents.OrderBy(e => e.off).ToList();   // list.sort 是稳定排序，OrderBy 同样稳定
            double step = Sum(ents.Select(e => e.size)) / (double)parts; var cur = new List<(uint, long, long)>(); long size = 0;
            foreach (var e in ents)
            {
                cur.Add(e); size += e.size;
                if (size >= step) { jobs.Add(new Job(p, r) { Bdt = cur }); cur = new(); size = 0; }
            }
            if (cur.Count > 0) jobs.Add(new Job(p, r) { Bdt = cur });
        }
        return (jobs, taken);
    }

    Mem Undcx(Mem d, string label)
    {
        d.Chk(0x1c, 8); long n = d.RU32BE(0x1c), csz = d.RU32BE(0x20);
        if (!d.Eq(0x28, "DFLT"u8) || !d.Eq(0x44, "DCA\0"u8)) throw Red($"{label}: DCX method {PyBytesRepr(d.Sl(0x28, 0x2c))}: only DFLT is known");
        var o = Inflater.Decompress(d.Sl(0x4c, 0x4c + csz));
        if (o.N != n) throw Red($"{label}: DCX holds {Py.Hx(o.N)} bytes, its header says {Py.Hx(n)}");
        return o;
    }

    static Encoding sjis;
    static string ShiftJis(Mem b)
    {
        if (sjis == null)
        {
            Encoding.RegisterProvider(CodePagesEncodingProvider.Instance);
            sjis = Encoding.GetEncoding(932, EncoderFallback.ReplacementFallback, DecoderFallback.ReplacementFallback);
        }
        return sjis.GetString(b.Span);
    }

    IEnumerable<(string name, Mem data)> Bnd3Members(Mem d, string label)
    {
        if (!(d[12] == 0x5c || d[12] == 0x7c) || d[13] != 0) throw Red($"{label}: BND3 format {Py.Hx(d[12])}, big-endian {d[13]}: only formats 0x5c and 0x7c, little-endian, are known");
        int cnt = d.I32(0x10);
        for (int i = 0; i < cnt; i++)
        {
            long b = 0x20 + 28L * i; d.Chk(b, 28);
            long n = d.RI32(b + 4); long off = (long)d.RU64(b + 8); long nm = d.RU32(b + 20); long usz = d.RI32(b + 24);
            if (n != usz) throw Red($"{label}: BND3 entry {i} is compressed ({Py.Hx(n)} of {Py.Hx(usz)} bytes)");
            string name = ShiftJis(d.Sl(nm, d.Index(0, nm))).Replace('\\', '/');
            int k = name.IndexOf("/Source/", StringComparison.Ordinal);
            yield return (k >= 0 ? name.Substring(k + "/Source/".Length) : name, d.Sl(off, off + n));
        }
    }

    void BdtShaders(string path, string rel, List<(uint h, long off, long size)> ents, List<Sh> o)
    {
        using var mv = Vfs.Map(path); var m = Mem.FromView(mv);
        foreach (var (h, off, n) in ents)
        {
            string label = $"/{rel}#{h:x8}"; Mem d = m.Sl(off, off + n);
            if (d.StartsWith(DCX)) d = Undcx(d, label);
            if (!d.StartsWith(BND3) || !d.Contains(GLSLC_MAGIC)) continue;
            foreach (var (nm, b) in Bnd3Members(d, label))
                if (b.StartsWith(GLSLC_MAGIC)) o.AddRange(Owned(GlslcShaders(b, $"{label}/{nm}")));
        }
    }

    /// <summary>Python 的 bytes repr（b'DFLT'），只给红行用。</summary>
    static string PyBytesRepr(Mem b)
    {
        var sb = new StringBuilder("b'");
        foreach (byte c in b.Span)
        {
            if (c == '\\') sb.Append("\\\\"); else if (c == '\'') sb.Append("\\'");
            else if (c == '\t') sb.Append("\\t"); else if (c == '\n') sb.Append("\\n"); else if (c == '\r') sb.Append("\\r");
            else if (c >= 0x20 && c < 0x7f) sb.Append((char)c); else sb.Append("\\x").Append(c.ToString("x2"));
        }
        return sb.Append('\'').ToString();
    }

    // ---------- MonoGame ----------
    static readonly byte[] MGFX = Encoding.ASCII.GetBytes("MGFX");

    sealed class Rd
    {
        public Mem D; public long P;
        public Rd(Mem d, long p) { D = d; P = p; }
        public int U8() { P++; return D[P - 1]; }
        public uint U32() { uint v = D.U32(P); P += 4; return v; }
        public Mem Raw(long n) { P += n; return D.Sl(P - n, P); }
        public Mem Str()
        {
            long n = 0; int sh = 0;
            while (true) { int b = U8(); n |= (long)(b & 0x7f) << sh; sh += 7; if (b < 0x80) return Raw(n); }
        }
    }

    List<Sh> MgfxEffect(Mem d, long p, string label)
    {
        if (!d.Sl(p + 4, p + 5).SeqEq(Mem.Copy(new byte[] { 8 }))) return null;
        var r = new Rd(d, p + 10);
        try
        {
            int nb = r.U8();
            for (int q = 0; q < nb; q++) { r.Str(); r.Raw(2); r.Raw(3 * r.U8()); }
            if (!d.Sl(r.P + 10, r.P + 14).SeqEq(Mem.Copy(CTL_MAGIC))) return null;
        }
        catch (PyExc e) when (e.Name == "IndexError") { return null; }
        void NoAnnotations() { if (r.U8() != 0) throw Red($"{label} MGFX @{Py.Hx(p)}: annotations (MonoGame writes none)"); }
        var o = new List<Sh>();
        int ns = r.U8();
        for (int i = 0; i < ns; i++)
        {
            int vs = r.U8(); long n = r.U32(); Mem bc = r.Raw(n);
            long nctl = bc.U32(0); long ncode = 8 + nctl <= n ? bc.U32(4 + nctl) : -1;
            if (vs > 1 || 8 + nctl + ncode != n) throw Red($"{label} MGFX @{Py.Hx(p)} shader {i}: {Py.Hx(n)} bytes, not a control section and a code area");
            Mem ctl = bc.Sl(4, 4 + nctl), code = bc.Sl(8 + nctl);
            string st = code.StartsWith(GFX_MAGIC) ? SphStage(code) : null;
            string want = vs == 1 ? "vs" : "ps";
            string why = st == want ? Check(label, st, ctl, code) : $"the SPH stage is {st ?? "None"}, the effect says {(vs == 1 ? "vertex" : "pixel")}";
            if (why != null) throw Red($"{label} MGFX @{Py.Hx(p)} shader {i}: {why}");
            o.Add(new Sh($"{label}#MGFX@{Py.Hx(p)}#{i}", st, ctl, code));
            int nsamp = r.U8();
            for (int q = 0; q < nsamp; q++) { r.Raw(3); if (r.U8() != 0) r.Raw(20); r.Str(); r.U8(); }
            r.Raw(r.U8());
            int na = r.U8();
            for (int q = 0; q < na; q++) { r.Str(); r.Raw(4); }
        }
        int Params()
        {
            int n = r.U8();
            for (int q = 0; q < n; q++)
            {
                var t2 = r.Raw(2); int typ = t2[1]; r.Str(); r.Str(); NoAnnotations();
                int rows = r.U8(), cols = r.U8();
                if (Params() + Params() != 0) continue;
                if (typ == 1 || typ == 2 || typ == 3) r.Raw(4 * rows * cols);
                else if (typ == 4) r.Str();
            }
            return n;
        }
        Params();
        int nt = r.U8();
        for (int t = 0; t < nt; t++)
        {
            r.Str(); NoAnnotations();
            int np = r.U8();
            for (int q = 0; q < np; q++)
            {
                r.Str(); NoAnnotations(); int v = r.U8(), f = r.U8();
                if (v != 255 && v >= o.Count || f != 255 && f >= o.Count) throw Red($"{label} MGFX @{Py.Hx(p)}: a pass names shader {v} / {f} of {o.Count}");
                foreach (int k in new[] { 18, 25, 12 }) if (r.U8() != 0) r.Raw(k);
            }
        }
        if (r.P > d.N || label.EndsWith(".xnb", StringComparison.Ordinal) && r.P != d.N) throw Red($"{label} MGFX @{Py.Hx(p)}: the effect ends at {Py.Hx(r.P)}, the file at {Py.Hx(d.N)}");
        return o;
    }

    List<Sh> MgfxShaders(Mem d, string label)
    {
        var o = new List<Sh>();
        foreach (long m in d.FindAll(MGFX)) o.AddRange(MgfxEffect(d, m, label) ?? new List<Sh>());
        if (label.EndsWith(".xnb", StringComparison.Ordinal) && d.Sl(0, 0x200).Contains("EffectReader"u8) && o.Count == 0) throw Red($"{label}: an XNB effect without an MGFX version 8 effect of NVN shaders");
        return o;
    }

    // ---------- FlatBuffers / Trinity ----------
    static readonly byte[] ONEPACK = Encoding.ASCII.GetBytes("ONEPACK\0");
    static long? FbField(Mem d, long t, int i)
    {
        long vt = t - d.I32(t);
        if (4 + 2 * i >= d.U16(vt)) return null;
        long off = d.U16(vt + 4 + 2 * i);
        return off != 0 ? t + off : null;
    }
    static (long st, long n) FbVec(Mem d, long t, int i)
    {
        var p = FbField(d, t, i);
        if (p == null) return (0, 0);
        long q = p.Value + d.U32(p.Value);
        return (q + 4, d.U32(q));
    }
    static List<long> FbRefs(Mem d, long t, int i)
    {
        var (st, n) = FbVec(d, t, i); var o = new List<long>();
        for (long k = 0; k < n; k++) o.Add(st + 4 * k + d.U32(st + 4 * k));
        return o;
    }
    static long FbRoot(Mem d, long at = 0) => at + d.U32(at);

    (List<Job> jobs, HashSet<string> taken) TrpfsJobs(List<(string p, string r)> files, int parts = 64)
    {
        var jobs = new List<Job>(); var taken = new HashSet<string>();
        foreach (var (p, r) in files)
        {
            if (!p.EndsWith(".trpfs", StringComparison.Ordinal) || !Vfs.Exists(p.Substring(0, p.Length - 1) + "d")) continue;
            if (!Vfs.Read(p, 0, 8).SeqEq(Mem.Copy(ONEPACK))) continue;
            var fd = Vfs.Read(p.Substring(0, p.Length - 1) + "d"); long fr = FbRoot(fd);
            var (hs, hn) = FbVec(fd, fr, 0); fd.Chk(hs, (int)(8 * hn));
            var hashes = new List<ulong>(); for (long i = 0; i < hn; i++) hashes.Add(fd.RU64(hs + 8 * i));
            var names = FbRefs(fd, fr, 1).Select(s => Py.DecodeUtf8(fd.Sl(s + 4, s + 4 + fd.U32(s)).Span)).ToList();
            var packOf = new Dictionary<ulong, ulong>(); var infos = FbRefs(fd, fr, 2);
            for (int i = 0; i < Math.Min(hashes.Count, infos.Count); i++) { var f0 = FbField(fd, infos[i], 0); packOf[hashes[i]] = f0 != null ? fd.U64(f0.Value) : 0; }
            var sizes = FbRefs(fd, fr, 3).Select(t => fd.U64(FbField(fd, t, 0) ?? throw new PyExc("TypeError", "unsupported operand type(s)"))).ToList();
            var packs = new List<(long off, string name, ulong size)>();
            using (var mv = Vfs.Map(p))
            {
                var d = Mem.FromView(mv);
                long sr = FbRoot(d, (long)d.U64(8)); var (st, n) = FbVec(d, sr, 1); d.Chk(st, (int)(8 * n));
                for (long k = 0; k < n; k++)
                {
                    long off = (long)d.RU64(st + 8 * k);
                    long pr = FbRoot(d, off); var h0 = FbVec(d, pr, 0);
                    if (h0.n == 0 || !packOf.ContainsKey(d.U64(h0.st))) throw Red($"{r}: the pack at {Py.Hx(off)} has no file the descriptor lists");
                    int i = (int)packOf[d.U64(h0.st)]; packs.Add((off, names[i], sizes[i]));
                }
            }
            ulong tot = 0; foreach (var x in packs) tot += x.size; double step = tot / (double)parts;
            var cur = new List<(long, string)>(); ulong size = 0;
            foreach (var (off, name, s) in packs.OrderBy(x => x.off).ThenBy(x => x.name, Py.StrComparer).ThenBy(x => x.size))
            {
                cur.Add((off, name)); size += s;
                if (size >= step) { jobs.Add(new Job(p, r) { Packs = cur }); cur = new(); size = 0; }
            }
            if (cur.Count > 0) jobs.Add(new Job(p, r) { Packs = cur });
            taken.Add(p); taken.Add(p.Substring(0, p.Length - 1) + "d");
        }
        return (jobs, taken);
    }

    /// <summary>oodle(comp, n, need)：游戏自带解码器。手机上起不了 Mac 宿主（不能起子进程），按 Python 版宿主没设时的同一条红行报（整份文件记跳过）。</summary>
    Mem? Oodle(Mem comp, long n, bool need = true)
    {
        throw Red("Oodle- or LZ5-compressed game files: " + Env("S2A_OODLE_WHY") + " — set DM_OODLE_HOST (the Mac host, make -C dm/host GAME=<id> dmhost) and DM_OODLE_MODULES (the rewritten modules) to decode them with the game's own decoder");
    }

    void TrinityShaders(string path, string rel, List<(long off, string name)> packs, List<Sh> o)
    {
        using var mv = Vfs.Map(path); var d = Mem.FromView(mv);
        foreach (var (off, name) in packs)
        {
            long pr = FbRoot(d, off); var hs = FbVec(d, pr, 0);
            var refs = FbRefs(d, pr, 1);
            for (int k = 0; k < refs.Count; k++)
            {
                long t = refs[k]; var c = FbField(d, t, 1); var ln = FbField(d, t, 3);
                int comp = c != null ? (sbyte)d[c.Value] : 0; long n = ln != null ? (long)d.U64(ln.Value) : 0;
                var (st, sz) = FbVec(d, t, 4);
                Mem data;
                if (comp == 3) data = Oodle(d.Sl(st, st + sz), n).Value;
                else if (sz == n) data = d.Sl(st, st + sz);
                else throw Red($"/{rel}#{name}: file {k} has compression {comp} ({sz} → {n} bytes), which is not known");
                var tmp = new List<Sh>();
                ScanBlob(data, $"/{rel}#{name}#{d.U64(hs.st + 8 * k):x16}", tmp); o.AddRange(Owned(tmp));
            }
        }
    }

    // ---------- Unreal ----------
    static readonly int[] UE_LEGACY_VERSIONS = { 4, 5, 6, 7, 8, 9 };
    static readonly Dictionary<string, string> UE_TAG = new() { ["SV"] = "vs", ["SH"] = "hs", ["SD"] = "ds", ["SG"] = "gs", ["SP"] = "ps", ["SC"] = "cs" };
    static readonly string[] UE_FREQ = { "vs", "hs", "ds", "ps", "gs", "cs" };

    /// <summary>graphics/tools/shbake/unreal_pak.py footer → 版本（不是 pak → null）。</summary>
    static int? PakVersion(string path)
    {
        long size = Vfs.Size(path);
        foreach (int back in new[] { 0x2c, 0xcc, 0xc8, 0xac, 0xcd })
        {
            if (size < back + 1) continue;
            var t = Vfs.Read(path, size - back - 1, back + 1);
            if (t.N != back + 1 || t.RU32(1) != 0x5A6F12E1) continue;
            uint v = t.RU32(5);
            if (back == 0x2c && !(1 <= v && v <= 7)) continue;
            if ((back == 0xcc || back == 0xc8) && v < 8 || back == 0xac && v != 8 || back == 0xcd && v != 9) continue;
            return (int)v;
        }
        return null;
    }
    /// <summary>uepak.unreal_paks(romfs, legacy)：RomFS 下 Unreal 写的 pak。</summary>
    static List<string> UnrealPaks(string romfs, bool? legacy)
    {
        var o = new List<string>();
        foreach (var p in Vfs.WalkFiles(romfs).Where(f => f.EndsWith(".pak", StringComparison.Ordinal)).OrderBy(f => f, Py.StrComparer))
        {
            int? ver;
            try { ver = PakVersion(p); } catch (Exception) { continue; }
            if (ver == null) continue;
            if (legacy == null || UE_LEGACY_VERSIONS.Contains(ver.Value) == legacy.Value) o.Add(p);
        }
        return o;
    }

    /// <summary>旧版 Unreal pak（ue_legacy_jobs）：索引常被 AES 加密、条目多用游戏自带 LZ5 解码。本移植不读旧版 pak 的索引——
    ///   每份旧版 pak 当一个作业，扫描时报红记跳过（同 Python 版「解码器缺」时整份跳过的口径），不影响其余文件。</summary>
    (List<Job> jobs, HashSet<string> paks) UeLegacyJobs(List<(string p, string r)> files)
    {
        var jobs = new List<Job>(); var paks = new HashSet<string>();
        foreach (var (p, r) in files.OrderBy(x => x.r.EndsWith("_P.pak", StringComparison.Ordinal)).ThenBy(x => x.r, Py.StrComparer))
        {
            if (!p.EndsWith(".pak", StringComparison.Ordinal)) continue;
            int? v;
            try { v = PakVersion(p); } catch (Exception) { continue; }
            if (v == null || !UE_LEGACY_VERSIONS.Contains(v.Value)) continue;
            paks.Add(p); jobs.Add(new Job(p, r) { UeLegacy = true });
        }
        return (jobs, paks);
    }

    static (string tag, Mem ctl, Mem code)? Lslg(Mem s)
    {
        if (!s.StartsWith("LSLG"u8)) return null;
        long k = s.Find(CTL_MAGIC);
        if (k < 8 || k + 0x708 > s.N) return null;
        long nctl = s.U32(k - 4), ncode = s.U32(k + 0x704);
        long c = k - 4 - ncode;
        if (ncode == 0 || c < 4 || s.U32(c - 4) != ncode || k + nctl > s.N) return null;
        return (s.Sl(4, 6).Latin1(), s.Sl(k, k + nctl), s.Sl(c, c + ncode));
    }

    static readonly byte[] LSLG = Encoding.ASCII.GetBytes("LSLG");

    void UeInlineShaders(Mem d, string label, List<Sh> o)
    {
        void Take(Mem s, long at)
        {
            var rec = Lslg(s);
            if (rec == null) throw Red($"{label}: the shader record at {Py.Hx(at)} is not an LSLG record of the known layout");
            var (tag, ctl, code) = rec.Value;
            if (!UE_TAG.TryGetValue(tag, out var st)) throw Red($"{label}: the shader record at {Py.Hx(at)} has stage tag {tag}");
            string why = Check(label, st, ctl, code);
            if (why != null) throw Red($"{label}: shader at {Py.Hx(at)} ({st}): {why}");
            o.Add(new Sh($"{label}#UE{Py.X(at)}", st, ctl, code));
        }
        // ZLIB_HEAD = 78 [01 5e 9c da]
        for (long i = d.Find(0x78); i >= 0; i = d.Find(0x78, i + 1))
        {
            if (i + 1 >= d.N) break;
            byte b = d.At(i + 1);
            if (b != 0x01 && b != 0x5e && b != 0x9c && b != 0xda) continue;
            long n = i >= 4 ? d.RU32(i - 4) : 0;
            if (!(2 <= n && n <= d.N - i)) { i++; continue; }
            var z = new Inflater(true); Mem s;
            s = z.Run(d.Sl(i, i + n), 0);
            if (z.Err != null) { i++; continue; }
            if (z.Eof && z.Consumed == n && s.StartsWith(LSLG)) Take(s, i);
            i++;   // 不重叠：下一次从匹配之后找
        }
        // OODLE_HEAD = [8c cc] [06 0a 0b 0c]
        for (long i = 0; i + 1 < d.N; i++)
        {
            byte a = d.At(i);
            if (a != 0x8c && a != 0xcc) { long nx = NextOf(d, i + 1); if (nx < 0) break; i = nx - 1; continue; }
            byte b = d.At(i + 1);
            if (b != 0x06 && b != 0x0a && b != 0x0b && b != 0x0c) continue;
            long at = i; i++;   // 匹配两字节，下一次从其后
            if (at < 12) continue;
            long n = d.RU32(at - 4), raw = (long)d.RU64(at - 12);
            if (!(8 <= n && n <= d.N - at && n < raw && raw <= 1 << 26)) continue;
            if (!OodleFrames(d, at, n, raw)) continue;
            var s = Oodle(d.Sl(at, at + n), raw, need: false);
            if (s != null && s.Value.StartsWith(LSLG)) Take(s.Value, at);
        }
        foreach (long i in d.FindAll(LSLG))
        {
            long n = i >= 4 ? d.RU32(i - 4) : 0;
            if (2 <= n && n <= d.N - i && Lslg(d.Sl(i, i + n)) != null) Take(d.Sl(i, i + n), i);
        }
    }
    static long NextOf(Mem d, long from)
    {
        long a = d.Find(0x8c, from), b = d.Find(0xcc, from);
        return a < 0 ? b : b < 0 ? a : Math.Min(a, b);
    }

    static bool OodleFrames(Mem d, long at, long n, long raw)
    {
        long p = at, end = at + n, left = raw; int kind = -1;
        while (left > 0)
        {
            if (p + 2 > end) return false;
            int b0 = d[p], b1 = d[p + 1];
            if ((b0 & 0xf) != 0xc || (b0 & 0x30) != 0 || !(kind == -1 || kind == (b1 & 0x7f))) return false;
            kind = b1 & 0x7f; int ck = b1 >> 7; p += 2; long blk = Math.Min(left, 0x40000);
            if ((b0 & 0x40) != 0) p += blk;
            else
            {
                if (p + 3 > end) return false;
                long v = (d[p] << 16) | (d[p + 1] << 8) | d[p + 2];
                if ((v & 0x3ffff) == 0x3ffff) { if (v >> 18 != 1) return false; p += 4; }
                else { long c = (v & 0x3ffff) + 1; if (c > blk) return false; p += 3 + 3 * ck + c; }
            }
            left -= blk;
        }
        return p == end;
    }

    // UE3
    const uint UE3_TAG = 0x9E2A83C1;
    static readonly byte[] UE3_DNBC = { (byte)'D', (byte)'N', (byte)'B', (byte)'C', 1, 0, 0, 0 };

    (Mem data, long len) Ue3Chunk(Mem d, long c, string where)
    {
        d.Chk(c, 16); long bs = d.RU32(c + 4), cs = d.RU32(c + 8), us = d.RU32(c + 12);
        if (Ue3Chain(d, c) == 0) throw Red($"{where}: UE3 chunk @{Py.Hx(c)}: header {{block size {Py.Hx(bs)}, stored {Py.Hx(cs)}, uncompressed {Py.Hx(us)}}} or its block table is not a chunk");
        long n = (us + bs - 1) / bs;
        var blocks = new List<(long c, long u)>();
        for (long i = 0; i < n; i++) { d.Chk(c + 16 + 8 * i, 8); blocks.Add((d.RU32(c + 16 + 8 * i), d.RU32(c + 20 + 8 * i))); }
        if (blocks.Sum(b => b.c) != cs || blocks.Sum(b => b.u) != us) throw Red($"{where}: UE3 chunk @{Py.Hx(c)}: its block table does not add up");
        var parts = new List<Mem>(); long o = c + 16 + 8 * n;
        foreach (var (bc, bu) in blocks)
        {
            Mem r = bc == bu ? d.Sl(o, o + bc) : Lz4.Block(d.Sl(o, o + bc), bu);
            if (r.N != bu) throw Red($"{where}: UE3 chunk @{Py.Hx(c)}: a block gave {r.N} of {bu} bytes");
            parts.Add(r); o += bc;
        }
        return (Join(parts), 16 + 8 * n + cs);
    }
    static bool Ue3Head(Mem d, long p)
    {
        if (p + 16 > d.N) return false;
        uint tag = d.RU32(p); long bs = d.RU32(p + 4), cs = d.RU32(p + 8), us = d.RU32(p + 12);
        return tag == UE3_TAG && (bs & (bs - 1)) == 0 && 0x10000 <= bs && bs <= 0x100000 && cs > 0 && us > 0;
    }
    static long Ue3Chain(Mem d, long p)
    {
        if (p + 16 > d.N) return 0;
        uint tag = d.RU32(p); long bs = d.RU32(p + 4), cs = d.RU32(p + 8), us = d.RU32(p + 12);
        if (tag != UE3_TAG || (bs & (bs - 1)) != 0 || !(0x10000 <= bs && bs <= 0x100000) || cs == 0 || us == 0) return 0;
        long n = (us + bs - 1) / bs;
        if (p + 16 + 8 * n > d.N) return 0;
        long sc = 0, su = 0;
        for (long i = 0; i < n; i++) { sc += d.RU32(p + 16 + 8 * i); su += d.RU32(p + 20 + 8 * i); }
        return sc == cs && su == us && p + 16 + 8 * n + cs <= d.N ? 16 + 8 * n + cs : 0;
    }

    Mem Ue3Package(Mem d, string where)
    {
        if (Ue3Chain(d, 0) != 0)
        {
            var parts = new List<Mem>(); long p = 0;
            while (Ue3Chain(d, p) != 0) { var (r, n) = Ue3Chunk(d, p, where); parts.Add(r); p += n; }
            var rest = d.Sl(p);
            foreach (byte b in rest.Span) if (b != 0) throw Red($"{where}: UE3 package compressed whole: {d.N - p} bytes after its last chunk are not a chunk or padding");
            return Join(parts);
        }
        long lim = Math.Min(d.N - 4, 0x100000);
        for (long p = 4; p < lim; p++)
        {
            for (int f = 0; f < 2; f++)
            {
                int w = f == 0 ? 16 : 24;
                long n = d.U32(p);
                if (!(0 < n && n < 4096) || p + 4 + w * n > d.N) continue;
                var e = new List<(long uo, long ul, long c)>();
                for (long i = 0; i < n; i++)
                {
                    long b = p + 4 + w * i;
                    if (f == 0) e.Add((d.RU32(b), d.RU32(b + 4), d.RU32(b + 8)));
                    else e.Add(((long)d.RU64(b), d.RU32(b + 8), (long)d.RU64(b + 12)));
                }
                bool ok = e.All(x => p + 4 + w * n <= x.c && x.c + 16 <= d.N && d.U32(x.c) == UE3_TAG && d.U32(x.c + 12) == x.ul && Ue3Head(d, x.c));
                for (int i = 0; ok && i < n - 1; i++) if (e[i].uo + e[i].ul != e[i + 1].uo) ok = false;
                if (!ok) continue;
                var parts = new List<Mem> { d.Sl(0, e[0].uo) }; long have = parts[0].N;
                foreach (var (uo, ul, c) in e)
                {
                    if (have != uo) throw Red($"{where}: UE3 chunk table: chunk at {Py.Hx(uo)} after {Py.Hx(have)} bytes");
                    var r = Ue3Chunk(d, c, where).data; parts.Add(r); have += r.N;
                }
                return Join(parts);
            }
        }
        return d;
    }

    void Ue3Lz4Shaders(Mem d, string label, List<Sh> o)
    {
        long end = 0;
        for (long i = 0; i + 8 <= d.N; i++)
        {
            // (?=\x00.[\x00-\xff][\x07-\x1f]..[\x00-\x3f]\x00)
            if (d.At(i) != 0 || d.At(i + 7) != 0) continue;
            byte b3 = d.At(i + 3), b6 = d.At(i + 6);
            if (b3 < 0x07 || b3 > 0x1f || b6 > 0x3f) continue;
            long p = i - 4;
            if (p < end) continue;
            long L = d.U32(p); long nctl = d.U16(p + 6), n = d.U16(p + 10); long q = p + 12 + 2 * n;
            if (!(q < p + 4 + L && p + 4 + L <= d.N)) continue;
            Mem b;
            try { b = Lz4.Block(d.Sl(q, p + 4 + L), nctl + 0x200000); } catch (Exception) { continue; }
            long k = b.N - nctl;
            if (k <= 0 || !b.Eq(k, CTL_MAGIC) || b.U32(k + 0x704) != k) continue;
            Mem ctl = b.Sl(k), code = b.Sl(0, k); string st = GlslcStage(ctl.Sl(0, 0x880), code);
            string why = st != null ? Check(label, st, ctl, code) : "no stage in its code area";
            if (why != null) throw Red($"{label}: UE3 LZ4 shader record @{Py.Hx(p)}: {why}");
            o.Add(new Sh($"{label}#LZ4UE3@{Py.Hx(p)}", st, ctl, code)); end = p + 4 + L;
        }
    }

    void Ue3DnbcShaders(Mem d, string label, List<Sh> o)
    {
        long h = d.Find(UE3_DNBC); var seen = new HashSet<long>();
        while (h >= 0)
        {
            bool hit = false;
            foreach (long tok in new[] { h - 1, h - 2, h - 3 })
            {
                if (tok < 8 || seen.Contains(tok)) continue;
                long us = d.RU32(tok - 8), cs = d.RU32(tok - 4);
                if (!(0 < cs && cs <= us && us < 1 << 28) || tok + cs > d.N) continue;
                Mem b;
                try { b = Lz4.Block(d.Sl(tok, tok + cs), us); } catch (Exception) { continue; }
                if (b.N != us || !b.StartsWith(UE3_DNBC)) continue;
                seen.Add(tok); string where = $"{label}@{Py.Hx(tok)}"; long p = 0;
                while (p >= 0)
                {
                    if (p + 0x20 > b.N) throw Red($"{where}: DNBC @{Py.Hx(p)} header runs past the end");
                    b.Chk(p + 8, 24);
                    long a = b.RU32(p + 8), z = b.RU32(p + 12), bb = b.RU32(p + 16), a2 = b.RU32(p + 20), r = b.RU32(p + 24), ab = b.RU32(p + 28);
                    if (z != 0 || a2 != a || ab != a + bb || p + 0x20 + a + bb + r > b.N) throw Red($"{where}: DNBC @{Py.Hx(p)}: header {Py.Hx(a)}/{z}/{Py.Hx(bb)}/{Py.Hx(a2)}/{Py.Hx(r)}/{Py.Hx(ab)} is not a code + control record");
                    Mem code = b.Sl(p + 0x20, p + 0x20 + a), ctl = b.Sl(p + 0x20 + a, p + 0x20 + a + bb);
                    if (!ctl.StartsWith(CTL_MAGIC)) throw Red($"{where}: DNBC @{Py.Hx(p)}: no control magic after the code area");
                    string st = GlslcStage(ctl.Sl(0, 0x880), code);
                    if (st == null) throw Red($"{where}: DNBC @{Py.Hx(p)}: the code area has no stage");
                    ctl = ctl.Sl(0, CtlLen(ctl));
                    string why = Check(where, st, ctl, code);
                    if (why != null) throw Red($"{where}: DNBC @{Py.Hx(p)} {st}: {why}");
                    o.Add(new Sh($"{where}#DNBC@{Py.Hx(p)}", st, ctl, code));
                    p = b.Find(UE3_DNBC, p + 0x20 + a + bb + r);
                }
                h = d.Find(UE3_DNBC, tok + cs); hit = true; break;
            }
            if (!hit) h = d.Find(UE3_DNBC, h + 1);
        }
    }

    /// <summary>uepak.archive：版本 2 的着色器代码存档的表。</summary>
    static (List<(long off, long size, long raw, int fr)> shaders, long code) UeArchive(Mem b)
    {
        long o = 0;
        uint Take() { uint v = b.U32(o); o += 4; return v; }
        if (Take() != 2) throw PyExc.Value("not a version 2 shader code archive");
        long nmap = Take(); o += 20 * nmap; long nsh = Take(); o += 20 * nsh;
        long nm = Take(); for (long i = 0; i < nm; i++) { b.Chk(o, 16); o += 16; }
        long ns = Take(); var sh = new List<(long, long, long, int)>();
        for (long i = 0; i < ns; i++) { b.Chk(o, 17); sh.Add(((long)b.RU64(o), b.RU32(o + 8), b.RU32(o + 12), b.At(o + 16))); o += 17; }
        long np = Take(); o += 16 * np;
        long n = Take(); b.Chk(o, (int)(4 * n)); o += 4 * n;
        return (sh, o);
    }

    List<Sh> UeShaders(Mem d, string label)
    {
        var (shaders, code0) = UeArchive(d); var o = new List<Sh>();
        for (int i = 0; i < shaders.Count; i++)
        {
            var (off, size, raw, fr) = shaders[i];
            if (size != raw) throw Red($"{label}: shader {i} is still compressed (an archive the NSP script has not decoded)");
            var rec = Lslg(d.Sl(code0 + off, code0 + off + size));
            if (rec == null) throw Red($"{label}: shader {i} is not an LSLG record");
            var (tag, ctl, code) = rec.Value; UE_TAG.TryGetValue(tag, out var st);
            string f = fr < UE_FREQ.Length ? UE_FREQ[fr] : null;
            if (st == null || f != st) throw Red($"{label}: shader {i} has tag {tag} but frequency {fr}");
            string why = Check(label, st, ctl, code);
            if (why != null) throw Red($"{label}: shader {i} ({st}): {why}");
            o.Add(new Sh($"{label}#UE{i}", st, ctl, code));
        }
        return o;
    }

    // ---------- SARC / scan_blob ----------
    static IEnumerable<(string name, Mem data)> SarcMembers(Mem data)
    {
        if (data.N < 0x14 || !data.StartsWith("SARC"u8)) throw PyExc.Value("不是 SARC");
        var bom = data.Sl(6, 8);
        bool le = bom.N == 2 && bom.At(0) == 0xff && bom.At(1) == 0xfe;
        if (!le && !(bom.N == 2 && bom.At(0) == 0xfe && bom.At(1) == 0xff)) throw PyExc.Value("SARC 字节序标记无法识别");
        uint U32(long o) { data.Chk(o, 4); return le ? data.RU32(o) : data.RU32BE(o); }
        ushort U16(long o) { data.Chk(o, 2); return le ? data.RU16(o) : data.RU16BE(o); }
        long hs = U16(4), doff = U32(12);
        if (hs < 0x14 || hs + 12 > data.N || !data.Eq(hs, "SFAT"u8)) throw PyExc.Value("SARC 的 SFAT 头不对");
        long count = U16(hs + 6), nodes = hs + 0x0C, sfnt = nodes + 16 * count;
        if (sfnt + 8 > data.N || !data.Eq(sfnt, "SFNT"u8)) throw PyExc.Value("SARC 的 SFNT 头不对");
        if (doff > data.N) throw PyExc.Value("SARC 数据区越界");
        long names = sfnt + 8;
        for (long i = 0; i < count; i++)
        {
            long at = nodes + 16 * i;
            long attr = U32(at + 4), start = U32(at + 8), end = U32(at + 12);
            if (end < start || doff + end > data.N) throw PyExc.Value("SARC 节点越界");
            string name;
            if ((attr >> 24) != 0)
            {
                long off = (attr & 0xFFFFFF) * 4;
                if (names + off > data.N) throw PyExc.Value("SARC 名字越界");
                name = data.Sl(names + off, doff).UntilNul().Utf8Replace();
            }
            else name = "#" + i;
            yield return (name, data.Sl(doff + start, doff + end));
        }
    }

    static readonly byte[] BNSH8 = Encoding.ASCII.GetBytes("BNSH\0\0\0\0");

    void ScanBlob(Mem d, string label, List<Sh> o)
    {
        if (d.StartsWith("Yaz0"u8)) d = Yaz0.Decompress(d);
        if (d.StartsWith("SARC"u8)) { foreach (var (nm, m) in SarcMembers(d)) ScanBlob(m, $"{label}/{nm}", o); return; }
        if (d.StartsWith("BAHS"u8)) { o.AddRange(BahsShaders(d, label)); return; }
        if (d.StartsWith("MSHD"u8)) { o.AddRange(MshdShaders(d, label)); return; }
        if (d.StartsWith("NDSR"u8)) { o.AddRange(NdsrShaders(d, label)); return; }
        var sp = SeadPrimShaders(d, label);
        if (sp.Count > 0) { o.AddRange(sp); return; }
        int n0 = o.Count;
        foreach (long m in d.FindAll(BNSH8))
        {
            long size = d.U32(m + 0x1c);
            if (m + size <= d.N && d.Eq(m + 0x60, "grsc"u8)) o.AddRange(BnshShaders(d, m, label));
        }
        if (d.Contains(MGFX)) o.AddRange(MgfxShaders(d, label));
        if (d.Contains(Ns2.CtlMagicVer))
        {
            foreach (long m in d.FindAll("NDSR"u8.ToArray())) o.AddRange(NdsrShaders(d, $"{label}@{Py.Hx(m)}", m));
            var claimed = new HashSet<string>();
            for (int i = n0; i < o.Count; i++) if (Ns2.IsNvn2(o[i].Ctl)) claimed.Add(Convert.ToHexString(Ns2.KeyCtlBytes(o[i].Ctl)));
            o.AddRange(Ns2.BarePrograms(d, label, claimed, Log));
        }
    }

    string Group(string label)
    {
        if (label.StartsWith("main", StringComparison.Ordinal)) return "main";
        foreach (var (k, g) in Groups) if (label.Contains(k, StringComparison.Ordinal)) return g;
        return "other";
    }

    static HashSet<int> PsInputs(Mem code)
    {
        var s = new HashSet<int>();
        for (int i = 0; i < 32; i++) if (((code.U32(0x30 + 4 * (6 + (i >> 2))) >> ((i & 3) * 8)) & 0xff) != 0) s.Add(i);
        return s;
    }

    static readonly string[] SINGLE_STAGE = { "#GLSLC@", "#UE", "#MTSPK@", "#MGFX@", "#NLG", "#DNBC@", "#LZ4UE3@" };

    static (HashSet<(string, string)> pairs, List<string> cover) SeparablePairs(Dictionary<string, Sh> keys)
    {
        var single = keys.Where(kv => kv.Value.St == "vs" && SINGLE_STAGE.Any(s => kv.Value.Where.Contains(s, StringComparison.Ordinal))).Select(kv => kv.Key).ToList();
        if (single.Count == 0) return (new HashSet<(string, string)>(), new List<string>());
        var ins = new Dictionary<string, HashSet<int>>();
        foreach (var kv in keys) if (kv.Value.St == "ps") ins[kv.Key] = PsInputs(kv.Value.Code);
        var left = new HashSet<int>(); foreach (var v in ins.Values) left.UnionWith(v);
        var cover = new List<string>();
        while (left.Count > 0)
        {
            string best = null; int bestN = -1;
            foreach (var kv in ins)
            {
                int c = kv.Value.Count(x => left.Contains(x));
                if (c > bestN || c == bestN && string.CompareOrdinal(kv.Key, best) < 0) { best = kv.Key; bestN = c; }
            }
            cover.Add(best); left.ExceptWith(ins[best]);
        }
        var pairs = new HashSet<(string, string)>();
        foreach (var v in single) foreach (var p in cover) pairs.Add((v, p));
        return (pairs, cover);
    }

    HashSet<(string, string)> VarPairs(List<Sh> found)
    {
        var var = new Dictionary<string, Dictionary<string, string>>(StringComparer.Ordinal);
        foreach (var s in found)
            if (s.Where.Contains("#var", StringComparison.Ordinal))
            {
                if (!var.TryGetValue(s.Where, out var m)) var[s.Where] = m = new Dictionary<string, string>();
                m[s.St] = Skey(s.Ctl, s.Code);
            }
        var o = new HashSet<(string, string)>();
        foreach (var v in var.Values) if (v.TryGetValue("vs", out var a) && v.TryGetValue("ps", out var b)) o.Add((a, b));
        o.UnionWith(Cur.UnityPairs); Cur.UnityPairs.Clear();
        return o;
    }

    /// <summary>uniq_keys：按键去重（先到先留），同键不同内容报红；留下的拷成独立小数组（放掉映射与解压缓冲）。</summary>
    OrderedKeys UniqKeys(List<Sh> found)
    {
        var u = new OrderedKeys();
        foreach (var s in found)
        {
            string key = Skey(s.Ctl, s.Code);
            if (u.TryGet(key, out var have))
            {
                if (!SameShader(have, s)) throw Red($"key {key} is the same but the control section or code area differs ({s.Where})");
                continue;
            }
            u.Add(key, s.Own());
        }
        return u;
    }

    static unsafe Mem NsoImage(Mem d)
    {
        d.Chk(0xc, 4); uint flags = d.RU32(0xc);
        var segs = new (long fo, long mo, long sz)[3];
        for (int i = 0; i < 3; i++) { d.Chk(0x10 + i * 0x10, 12); segs[i] = (d.RU32(0x10 + i * 0x10), d.RU32(0x14 + i * 0x10), d.RU32(0x18 + i * 0x10)); }
        d.Chk(0x60, 12); long[] csz = { d.RU32(0x60), d.RU32(0x64), d.RU32(0x68) };
        long total = segs[2].mo + segs[2].sz;
        var img = Mem.Alloc(total, zero: true);
        for (int i = 0; i < 3; i++)
        {
            var (fo, mo, sz) = segs[i]; var raw = d.Sl(fo, fo + csz[i]);
            bool lz = ((flags >> i) & 1) != 0;
            // img[mo:mo + sz] = part：长度不等时 Python 会伸缩 bytearray，正常 NSO 不会出现（报错先后同旧版：解压坏先报 LZ4BlockError）
            if (mo + sz > total || !lz && raw.N != sz) { if (lz) Lz4.Block(raw, sz); throw PyExc.Value($"NSO segment {i} does not fit its declared size"); }
            if (lz) Lz4.BlockInto(raw, img.P + mo, sz);   // 按段直接解进镜像，不另开中间缓冲
            else raw.Span.CopyTo(img.W(mo, sz));
        }
        GC.KeepAlive(d.Own);
        return img.M;
    }

    /// <summary>读 NSO 文件出镜像：文件映射着读（压缩件不另读一份），镜像出来当场放映射。空文件同 read() 得 b''。</summary>
    static Mem NsoFile(string p)
    {
        if (Vfs.Size(p) == 0) return NsoImage(Mem.Empty);
        using var mv = Vfs.Map(p);
        return NsoImage(Mem.FromView(mv));
    }

    /// <summary>graphics/nvn/tools/nso_syms.py dynsyms：→ [(名字, 已定义)]。</summary>
    static List<(string name, bool defined)> DynSyms(Mem img)
    {
        long mod0 = img.U32(4);
        if (!img.Eq(mod0, "MOD0"u8)) throw new PyExc("AssertionError", "no MOD0");
        long dyn = mod0 + img.I32(mod0 + 4);
        Dictionary<long, long> Read(bool b64)
        {
            var tags = new Dictionary<long, long>();
            for (int i = 0; i < 4096; i++)
            {
                long t, v;
                if (b64) { img.Chk(dyn + i * 16, 16); t = img.RI64(dyn + i * 16); v = (long)img.RU64(dyn + i * 16 + 8); }
                else { img.Chk(dyn + i * 8, 8); t = img.RI32(dyn + i * 8); v = img.RU32(dyn + i * 8 + 4); }
                if (t == 0) break;
                tags.TryAdd(t, v);
            }
            return tags;
        }
        var tags = Read(true); bool b32 = !tags.ContainsKey(6) || !tags.ContainsKey(5);
        if (b32) tags = Read(false);
        long symtab = tags[6], strtab = tags[5]; int ent = b32 ? 16 : 24;
        long n = tags.ContainsKey(4) ? img.U32(tags[4] + 4) : (strtab - symtab) / ent;
        var o = new List<(string, bool)>();
        for (long i = 1; i < n; i++)
        {
            long name; int shndx;
            if (b32) { img.Chk(symtab + i * 16, 16); name = img.RU32(symtab + i * 16); shndx = img.RU16(symtab + i * 16 + 14); }
            else { img.Chk(symtab + i * 24, 24); name = img.RU32(symtab + i * 24); shndx = img.RU16(symtab + i * 24 + 6); }
            string s = img.Sl(strtab + name, img.Index(0, strtab + name)).Latin1();
            if (s.Length > 0) o.Add((s, shndx != 0));
        }
        return o;
    }
}

/// <summary>按插入顺序的「键 → 着色器」表（Python dict 的迭代顺序）。</summary>
public sealed class OrderedKeys
{
    readonly Dictionary<string, int> idx = new(StringComparer.Ordinal);
    public readonly List<(string key, Sh sh)> Items = new();
    public bool TryGet(string k, out Sh s) { if (idx.TryGetValue(k, out int i)) { s = Items[i].sh; return true; } s = null; return false; }
    public void Add(string k, Sh s) { idx[k] = Items.Count; Items.Add((k, s)); }
    public int Count => Items.Count;
}
