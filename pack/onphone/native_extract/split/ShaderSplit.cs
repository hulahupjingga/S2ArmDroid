// translator/shader_split.py 的主流程（scan_file / scan_plain / scan_counted / main）移植：手机上不能起子进程，进程池换成线程池，
//   并行度 J（环境变量 J → S2A_JOBS → 核数），结果按作业顺序折叠（先到先留），产物与线程数无关、与 Python 版逐字节相同。
//   对外入口：ShaderSplit.Run(args, env, log, progress)，参数与环境变量语义同 Python 版（DM_GAME / DM_GAMES_DIR / DM_GAMES_FIRST / DM_GLSLC_CAPTURE / DM_UE_SHADERS / J）。
//   Python 版的仓内配置档目录（graphics/nvn/games）在这里没有隐含路径：给 S2A_REPO=<仓库根> 才搜它，否则只搜 DM_GAMES_DIR。
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;

using S2A.OnPhone.Common;

namespace S2A.OnPhone.Extract;

public sealed partial class ShaderSplit
{
    // ---------- 作业与每作业上下文 ----------
    sealed class Job
    {
        public readonly string Path, Rel;
        public (long lo, long hi)? Range; public List<KEnt> Kents; public List<(uint h, long off, long size)> Bdt; public List<(long off, string name)> Packs; public bool UeLegacy;
        public Job(string path, string rel) { Path = path; Rel = rel; }
        public bool Extra => Range != null || Kents != null || Bdt != null || Packs != null || UeLegacy;
    }
    sealed class JobCtx { public readonly List<(string where, string why)> Skipped = new(); public readonly HashSet<(string, string)> UnityPairs = new(); }
    [ThreadStatic] static JobCtx cur;
    static JobCtx Cur => cur ??= new JobCtx();

    sealed class Result
    {
        public string Rel; public OrderedKeys Uniq; public HashSet<(string, string)> Pairs; public Dictionary<string, UNode> Trees; public bool Defer;
        public List<(string where, string why)> Sk = new(); public Exception Fatal;
    }
    const string FILE_RED = "\0file_red";
    static readonly byte[] BDF3 = Encoding.ASCII.GetBytes("BDF3"), ZSDIC = { 0x37, 0xa4, 0x30, 0xec };

    // ---------- 实例状态 ----------
    readonly IDictionary<string, string> env; readonly TextWriter log;
    List<(string k, string g)> Groups; string Note; GameProfile Game;
    Dictionary<long, string> Common; bool Second; Dictionary<string, UNode> Trees = new(StringComparer.Ordinal);
    Dictionary<long, byte[]> Zdicts = new();

    ShaderSplit(IDictionary<string, string> env, TextWriter log) { this.env = env; this.log = log; }
    string Env(string k, string def = "") => env.TryGetValue(k, out var v) && v != null ? v : def;
    string EnvOrNull(string k) => env.TryGetValue(k, out var v) && !string.IsNullOrEmpty(v) ? v : null;
    void Log(string s) { lock (log) log.WriteLine(s); }

    // ---------- 路径（posixpath 语义）----------
    static string PathBase(string p) { int k = p.LastIndexOf('/'); return k < 0 ? p : p.Substring(k + 1); }
    static string PathDir(string p)
    {
        int k = p.LastIndexOf('/'); if (k < 0) return "";
        string h = p.Substring(0, k + 1); string t = h.TrimEnd('/');
        return t.Length == 0 ? h : t;
    }
    static string PathJoin(string a, string b) => b.StartsWith('/') ? b : a.Length == 0 || a.EndsWith('/') ? a + b : a + "/" + b;
    static string Abs(string p) { string f = System.IO.Path.GetFullPath(p); return f.Length > 1 ? f.TrimEnd('/') : f; }
    static (string stem, string ext) SplitExt(string p)
    {
        int slash = p.LastIndexOf('/'); int dot = p.LastIndexOf('.');
        if (dot <= slash) return (p, "");
        int fs = slash + 1; while (fs < dot && p[fs] == '.') fs++;
        return fs == dot ? (p, "") : (p.Substring(0, dot), p.Substring(dot));
    }

    // ---------- 配置档（graphics/nvn/games/game.py）----------
    sealed class GameProfile
    {
        public readonly string Dir; readonly List<(string k, string[] v)> rows = new();
        public GameProfile(string dir)
        {
            Dir = dir;
            foreach (var raw in File.ReadAllText(System.IO.Path.Combine(dir, "game.tsv"), Encoding.UTF8).Split('\n'))
            {
                string line = raw.TrimEnd('\r');
                if (line.Trim().Length == 0 || line.TrimStart().StartsWith('#')) continue;
                var c = line.Split('\t'); rows.Add((c[0].Trim(), c.Skip(1).Select(v => v.Trim()).ToArray()));
            }
        }
        public string Get(string key, string def = null)
        {
            foreach (var (k, v) in rows) if (k == key) return string.Join("\t", v);
            if (def == null) throw new PyExc("KeyError", $"'{Dir}/game.tsv has no key {key}'");
            return def;
        }
        public List<string> Words(string key, string def = null) => Py.SplitWs(Get(key, def));
        public List<(string, string)> Pairs(string key) => Words(key).Select(w => { int i = w.IndexOf('='); return i < 0 ? throw PyExc.Value("not enough values to unpack (expected 2, got 1)") : (w.Substring(0, i), w.Substring(i + 1)); }).ToList();
        public string Table(string name) => System.IO.Path.Combine(Dir, name);
    }
    GameProfile LoadGame()
    {
        string name = EnvOrNull("DM_GAME") ?? throw Red("DM_GAME is not set: pick a game profile by base game title ID");
        string here = EnvOrNull("S2A_REPO") is string repo ? System.IO.Path.Combine(repo, "graphics/nvn/games") : null;
        var extra = Env("DM_GAMES_DIR").Split(':').Where(p => p.Length > 0).ToList();
        var dirs = new List<string>();
        if (EnvOrNull("DM_GAMES_FIRST") != null) { dirs.AddRange(extra); if (here != null) dirs.Add(here); }
        else { if (here != null) dirs.Add(here); dirs.AddRange(extra); }
        string d = name.Contains('/') ? name : dirs.Select(x => System.IO.Path.Combine(x, name)).FirstOrDefault(x => File.Exists(System.IO.Path.Combine(x, "game.tsv")))
                   ?? System.IO.Path.Combine(here ?? "", name);
        if (!File.Exists(System.IO.Path.Combine(d, "game.tsv"))) throw Red($"no game profile {System.IO.Path.Combine(d, "game.tsv")} (DM_GAME / GAME take the base game title ID)");
        return new GameProfile(Abs(d));
    }

    // ---------- 入口 ----------
    /// <summary>同 `shader_split.py args...`：返回退出码（0 成功；红行退出 1）。log 收 Python 版的标准输出与标准错误；progress 收 0..1 的进度。</summary>
    public static int Run(string[] args, IDictionary<string, string> env, TextWriter log, Action<double> progress)
    {
        env ??= Environment.GetEnvironmentVariables().Cast<System.Collections.DictionaryEntry>().ToDictionary(e => (string)e.Key, e => (string)e.Value);
        log ??= TextWriter.Null;
        var s = new ShaderSplit(env, log);
        try { s.Main(args, progress); return 0; }
        catch (RedExit e) { s.Log("[RED] " + e.Message); return 1; }
        catch (PyExc e) { s.Log($"Traceback (most recent call last):\n{e.Name}: {e.Message}"); return 1; }
    }

    static List<string> ListArg(string s)
    {
        if (s.StartsWith('@')) return File.ReadAllText(s.Substring(1), Encoding.UTF8).Split('\n').Select(l => l.TrimEnd('\r', '\n')).Where((l, i) => l.Trim().Length > 0).ToList();
        return s.Split(',').ToList();
    }

    sealed class Ticker
    {
        readonly string stage, path; readonly long total; long done; long last; readonly Action<double> cb;
        public Ticker(string stage, long total, string path, Action<double> cb) { this.stage = stage; this.total = Math.Max(total, 0); this.path = path; this.cb = cb; Write(true); }
        public void Step() { done = Math.Min(total, done + 1); Write(done >= total); }
        void Write(bool force)
        {
            long now = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
            if (total == 0 || (!force && now - last < 1)) return;
            last = now;
            cb?.Invoke((double)done / total);
            if (path != null) File.AppendAllText(path, $"{now}\t{stage}\t{done}\t{total}\n", Py.Utf8NoBom);
        }
    }

    void Main(string[] argv, Action<double> progress)
    {
        if (argv.Length < 5) throw PyExc.Value($"not enough values to unpack (expected 5, got {argv.Length})");
        Game = LoadGame(); Groups = Game.Pairs("shader_groups"); Note = Game.Get("shader_note");
        string romfsL = argv[0], mainL = argv[1], pkg = argv[2], mapout = argv[3], factsout = argv[4]; string pairsout = argv.Length > 5 ? argv[5] : null;
        var romfsV = ListArg(romfsL); var mainV = ListArg(mainL);
        if (romfsV.Count != mainV.Count) throw Red($"{romfsV.Count} RomFS and {mainV.Count} main: they must pair one to one");
        var files = new List<(string p, string r)>();
        var nsos = new Dictionary<string, (string id, Mem img, List<Sh> found)>(StringComparer.Ordinal);
        var keys = new Dictionary<string, Sh>(StringComparer.Ordinal); var keyOrder = new List<string>();
        var pairs = new HashSet<(string, string)>(); var skipped = new List<(string where, string why)>(); var fileRed = new List<string>(); var sameKey = new List<string>();
        var trees = new Dictionary<string, UNode>(StringComparer.Ordinal); var defer = new List<string>();
        var perSrc = new Dictionary<string, int>(StringComparer.Ordinal); var perSrcOrder = new List<string>();
        using var spool = new ShSpool(PathJoin(PathDir(Abs(mapout)), ".split_spool"));   // 收下的着色器落盘，收尾现读写包（Keys.cs ShSpool）
        void Fold(Result r)
        {
            if (r.Fatal != null) throw r.Fatal;
            if (r.Defer) { defer.Add(r.Rel); return; }
            if (r.Trees != null) foreach (var kv in r.Trees) trees[kv.Key] = kv.Value;
            pairs.UnionWith(r.Pairs);
            foreach (var x in r.Sk) { if (x.where == FILE_RED) fileRed.Add(x.why); else skipped.Add(x); }
            foreach (var (key, v) in r.Uniq.Items)
            {
                if (keys.TryGetValue(key, out var have))
                {
                    if (!SameShader(have, v)) sameKey.Add($"key {key} is the same but the control section or code area differs ({v.Where} / {have.Where}): kept the first");
                    continue;
                }
                keys[key] = v; keyOrder.Add(key); v.Spill(spool);
                string g = Group(v.Where); if (!perSrc.ContainsKey(g)) { perSrc[g] = 0; perSrcOrder.Add(g); } perSrc[g]++;
            }
        }
        var remaining = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var m in mainV) { string rp = RealPath(m); remaining[rp] = remaining.GetValueOrDefault(rp) + 1; }
        string progPath = EnvOrNull("S2A_PROGRESS");
        new Ticker("直连库·直连抽取", romfsV.Sum(r => (long)Vfs.WalkFiles(r.Length > 1 ? r.TrimEnd('/') : r).Count), progPath, progress);
        for (int i = 0; i < romfsV.Count; i++)
        {
            string romfs = romfsV[i], mainnso = mainV[i];
            string tag = i > 0 ? PathBase(PathDir(Abs(romfs))) : "";
            string top = romfs.Length > 1 ? romfs.TrimEnd('/') : romfs;
            var vf = Vfs.WalkFiles(top).Select(p => (p, (tag.Length > 0 ? tag + "/" : "") + RelPath(p, top))).ToList();
            vf.Sort((a, b) => { int c = Py.Cmp(a.p, b.p); return c != 0 ? c : Py.Cmp(a.Item2, b.Item2); });
            files.AddRange(vf);
            string path = RealPath(mainnso);
            var fi = new FileInfo(mainnso); string identity = fi.Exists ? $"{fi.Length}:{fi.LastWriteTimeUtc.Ticks}" : throw new FileNotFoundException($"[Errno 2] No such file or directory: '{mainnso}'");
            bool reuse = nsos.TryGetValue(path, out var cached) && cached.id == identity;
            Mem img = reuse ? cached.img : NsoFile(mainnso);
            if (i == 0)
            {
                try { Common = UnityFs.CommonStrings(img); } catch (PyExc e) when (e.Name == "ValueError") { Common = null; }
            }
            cur = new JobCtx();
            string mlabel = "main" + (tag.Length > 0 ? "@" + tag : "");
            List<Sh> found;
            if (reuse) found = new List<Sh>(cached.found);
            else
            {
                found = new List<Sh>(); ScanBlob(img, mlabel, found);
                found.AddRange(GlslcShaders(img, mlabel, need: false));
                nsos[path] = (identity, img, new List<Sh>(found));
            }
            string cap = EnvOrNull("DM_GLSLC_CAPTURE") ?? PathJoin(PathDir(Abs(romfs)), "glslc_capture");
            var names = Directory.Exists(cap) ? Directory.EnumerateFileSystemEntries(cap).Select(PathBase).Where(f => f.EndsWith(".glslc", StringComparison.Ordinal) && !f.StartsWith("._", StringComparison.Ordinal)).OrderBy(f => f, Py.StrComparer).ToList() : new List<string>();
            if (names.Count == 0 && img.Count(Encoding.ASCII.GetBytes("#version ")) > 0 && DynSyms(img).Any(s => !s.defined && s.name == "glslcCompile") && GlslcModule(PathDir(Abs(mainnso))) != null)
                Log($"[RED] main holds GLSL sources and imports glslcCompile, but there are no captured GLSLC outputs in {cap}: the shaders the game compiles at run time will have no translation");
            foreach (var nm in names) found.AddRange(GlslcShaders(Vfs.Read(PathJoin(cap, nm)), $"/glslc_capture/{nm}"));
            string ued = EnvOrNull("DM_UE_SHADERS") ?? PathJoin(PathDir(Abs(romfs)), "ue_shaders");
            names = Directory.Exists(ued) ? Directory.EnumerateFileSystemEntries(ued).Select(PathBase).Where(f => f.EndsWith(".ushaderbytecode", StringComparison.Ordinal) && !f.StartsWith("._", StringComparison.Ordinal)).OrderBy(f => f, Py.StrComparer).ToList() : new List<string>();
            if (names.Count == 0 && UnrealPaks(romfs, false).Count > 0) throw Red($"the RomFS has Unreal paks, but there are no decoded shader code archives in {ued} (the NSP script writes them)");
            foreach (var nm in names) found.AddRange(UeShaders(Vfs.Read(PathJoin(ued, nm)), $"/ue_shaders/{nm}"));
            // {skey: (…) for …}：键的位置按首次出现，值取最后一次
            var mk = new OrderedKeys(); var mv = new Dictionary<string, Sh>(StringComparer.Ordinal);
            foreach (var s in found) { string k = Skey(s.Ctl, s.Code); if (!mk.TryGet(k, out _)) mk.Add(k, s); mv[k] = s; }
            var mk2 = new OrderedKeys(); foreach (var (k, _) in mk.Items) mk2.Add(k, mv[k].Own());
            Fold(new Result { Rel = "main", Uniq = mk2, Pairs = VarPairs(found) });
            if (--remaining[path] == 0) { remaining.Remove(path); nsos.Remove(path); }
        }
        foreach (var r in romfsV) foreach (var kv in ZsDicts(r)) Zdicts[kv.Key] = kv.Value;
        int J = 0;
        foreach (var k in new[] { "J", "S2A_JOBS" }) { if (int.TryParse(Env(k).Trim(), out int n) && n > 0) { J = n; break; } }
        if (J == 0) J = int.TryParse(Env("S2A_NCPU").Trim(), out int nc) && nc > 0 ? nc : Math.Max(1, Environment.ProcessorCount);
        var big = new List<Job>();
        foreach (var (p, r) in files) { var lj = LinkdataJobs(p, r); if (lj != null) big.AddRange(lj); }
        var (pakJobs, paks) = KpkaJobs(files);
        var (trJobs, trp) = TrpfsJobs(files);
        var (ueJobs, uep) = UeLegacyJobs(files);
        var (bdJobs, bdts) = BdtJobs(files);
        big.AddRange(pakJobs); big.AddRange(trJobs); big.AddRange(ueJobs); big.AddRange(bdJobs);
        files = files.Where(x => LinkdataJobs(x.p, x.r) == null && !paks.Contains(x.p) && !trp.Contains(x.p) && !uep.Contains(x.p) && !bdts.Contains(x.p)).ToList();
        var jobs1 = new List<Job>(big); jobs1.AddRange(files.Select(x => new Job(x.p, x.r)));
        var tk = new Ticker("直连库·直连抽取", jobs1.Count, progPath, progress);
        Second = false; Trees = new Dictionary<string, UNode>(StringComparer.Ordinal);
        RunOrdered(jobs1, J, r => { Fold(r); tk.Step(); });
        if (defer.Count > 0)
        {
            foreach (var k in UnityFs.KNOWN_TREES.Keys) if (!trees.ContainsKey(k)) trees[k] = UnityFs.KnownTree(k);
            var byrel = new Dictionary<string, string>(StringComparer.Ordinal); foreach (var (p, r) in files) byrel[r] = p;
            var first = new List<string>(defer); defer.Clear();
            Second = true; Trees = trees;
            RunOrdered(first.Select(r => new Job(byrel[r], r)).ToList(), J, r =>
            {
                if (r.Fatal == null && r.Defer) throw Red($"{r.Rel}: Unity serialized file without type trees, no bundle has a Shader type tree of the same hash to borrow, and no layout comes from its Unity version (see the [RED] above)");
                Fold(r);
            });
        }
        if (skipped.Count > 0 && keys.Count == 0) throw Red($"every Unity program block was left out ({skipped.Count}, the first: {skipped[0].where}: {skipped[0].why}): a reader that is wrong for this game, not bad blocks");
        foreach (var m in fileRed) Log("[WARN] skipped: " + m);
        foreach (var m in sameKey) Log("[WARN] " + m);
        WriteDegrade(PathJoin(PathDir(Abs(mapout)), "degrade.tsv"), fileRed, skipped.Select(x => $"{x.where}: {x.why}").ToList(), sameKey);
        foreach (var line in SkipSummary(fileRed, skipped, sameKey)) Log(line);
        var (sp, cover) = SeparablePairs(keys); pairs.UnionWith(sp);
        if (cover.Count > 0) Log($"single-stage programs: {sp.Select(x => x.Item1).Distinct().Count().ToString("N0", CultureInfo.InvariantCulture)} vertex shaders are paired with a cover of {cover.Count} pixel shader(s) ({string.Join(" ", cover)})");
        Directory.CreateDirectory(pkg);
        foreach (var f in Directory.EnumerateFileSystemEntries(pkg).ToList()) if (f.EndsWith(".bin", StringComparison.Ordinal)) File.Delete(f);
        var outs = new Dictionary<string, FileStream>(StringComparer.Ordinal); var nrec = new Dictionary<string, int>(StringComparer.Ordinal);
        var rows = new List<(string name, int idx, string stage, string key, string where)>(); var facts = new SortedDictionary<string, Dictionary<string, object>>(Py.StrComparer); var stat = new SortedDictionary<string, int>(Py.StrComparer);
        var groupOf = keyOrder.ToDictionary(k => k, k => Group(keys[k].Where), StringComparer.Ordinal);
        var sorted = new List<string>(keyOrder);
        sorted.Sort((a, b) => { int c = Py.Cmp(groupOf[a], groupOf[b]); if (c != 0) return c; c = Py.Cmp(keys[a].Where, keys[b].Where); return c != 0 ? c : Py.Cmp(a, b); });
        try
        {
            foreach (var key in sorted)
            {
                var s = keys[key]; string name = $"{s.St}_{groupOf[key]}.bin"; Mem ctl = s.Ctl;   // 落盘的着色器：每取一次现读一次，这里读一次
                if (!outs.TryGetValue(name, out var fs)) outs[name] = fs = new FileStream(PathJoin(pkg, name), FileMode.Create, FileAccess.Write, FileShare.Read, 1 << 20);
                PkgRecord(fs, key, ctl, s.Code);
                int ix = nrec.GetValueOrDefault(name); rows.Add((name, ix, STAGE_NAME[s.St], key, s.Where)); nrec[name] = ix + 1; stat[s.St] = stat.GetValueOrDefault(s.St) + 1;
                if (s.St == "cs")
                {
                    bool nvn2 = Ns2.IsNvn2(ctl); long x, y, z, sh;
                    if (nvn2) { var ((a, b, c), q) = Ns2.ComputeFacts(ctl); x = a; y = b; z = c; sh = q; }
                    else { ctl.Chk(0x748, 12); x = ctl.RU32(0x748); y = ctl.RU32(0x74c); z = ctl.RU32(0x750); sh = ctl.U32(0x754); }
                    if (x == 0 || y == 0 || z == 0) throw Red($"compute shader {key}: control +{Py.Hx(nvn2 ? 0x58 : 0x748)} thread group is 0 ({s.Where})");
                    facts[key] = new Dictionary<string, object> { ["local"] = new List<object> { x, y, z }, ["shared"] = (sh + 15) / 16 * 16 };
                }
            }
        }
        finally { foreach (var f in outs.Values) f.Dispose(); }
        var sb = new StringBuilder();
        bool Any(Func<string, bool> f) => rows.Any(r => f(r.where));
        var kinds = new List<string>();
        foreach (var (k, hit) in new (string, bool)[] {
            ("BNSH / BAHS", Any(w => w.Contains("#BNSH@") || w.Contains("#BAHS@"))),
            ("Unity Shader", Any(w => w.Contains("#var") && !w.Contains("#BNSH@") && !w.Contains("#MSHD#") && !w.Contains("#SDF#"))),
            ("MSHD", Any(w => w.Contains("#MSHD#"))), ("GLSLC", Any(w => w.Contains("#GLSLC@") || w.Contains("#GLSLC2@"))), ("RE Engine SDF", Any(w => w.Contains("#SDF#"))),
            ("MT Framework SPK", Any(w => w.Contains("#MTSPK@"))), ("UE3 DNBC", Any(w => w.Contains("#DNBC@"))), ("UE3 LZ4 records", Any(w => w.Contains("#LZ4UE3@"))), ("MonoGame MGFX", Any(w => w.Contains("#MGFX@"))),
            ("Unreal Engine shader code archives", Any(w => w.Contains("#UE"))) })
            if (hit) kinds.Add(k);
        sb.Append($"# kind: evidence  {Note} ({string.Join(" / ", kinds)} in RomFS + main) → control section + code area keys (dm/gfx/tools/shader_split.py)\n");
        sb.Append("# column 5 records where each key first appears; this game has no PC version to pair with\n");
        sb.Append("package\tindex\tstage\tdm_ctl_sha16\tsource\n");
        foreach (var r in rows) sb.Append(r.name).Append('\t').Append(r.idx.ToString(CultureInfo.InvariantCulture)).Append('\t').Append(r.stage).Append('\t').Append(r.key).Append('\t').Append(r.where).Append('\n');
        File.WriteAllText(mapout, sb.ToString(), Py.Utf8NoBom);
        string manual = Game.Table("shader_facts_manual.tsv");
        if (Vfs.Exists(manual))
            foreach (var raw in File.ReadAllText(manual, Encoding.UTF8).Split('\n'))
            {
                string ln = raw;
                if (Py.Strip(ln).Length == 0 || ln.StartsWith('#')) continue;
                int t = ln.IndexOf('\t'); if (t < 0) throw PyExc.Value("not enough values to unpack (expected 2, got 1)");
                string k = ln.Substring(0, t); var v = MiniJson.Parse(ln.Substring(t + 1)) as Dictionary<string, object> ?? throw new PyExc("TypeError", "'list' object is not a mapping");
                var merged = facts.TryGetValue(k, out var old) ? new Dictionary<string, object>(old) : new Dictionary<string, object>();
                foreach (var kv in v) merged[kv.Key] = kv.Value;
                facts[k] = merged;
            }
        sb.Clear();
        sb.Append("# Answer table for translation queries (generated by dm/gfx/tools/shader_split.py, do not edit): key <TAB> fact JSON. This game has no PC version to pair with: only the thread group / shared memory of compute shaders (taken from the control section); other queries get the translator defaults\n");
        foreach (var kv in facts) sb.Append(kv.Key).Append('\t').Append(MiniJson.Dump(kv.Value)).Append('\n');
        File.WriteAllText(factsout, sb.ToString(), Py.Utf8NoBom);
        if (pairsout != null)
        {
            sb.Clear();
            sb.Append("# kind: evidence  vertex / pixel shader pairs within BNSH variations (generated by dm/gfx/tools/shader_split.py, do not edit): vertex key <TAB> pixel key\n");
            var pl = pairs.ToList(); pl.Sort((a, b) => { int c = Py.Cmp(a.Item1, b.Item1); return c != 0 ? c : Py.Cmp(a.Item2, b.Item2); });
            foreach (var (a, b) in pl) sb.Append(a).Append('\t').Append(b).Append('\n');
            File.WriteAllText(pairsout, sb.ToString(), Py.Utf8NoBom);
        }
        var src = perSrcOrder.Select((g, i) => (g, n: perSrc[g], i)).OrderByDescending(x => x.n).ThenBy(x => x.i).Select(x => $"{x.g} {x.n}");
        Log($"shaders: {rows.Count} (" + string.Join(", ", stat.Select(kv => $"{STAGE_NAME[kv.Key]} {kv.Value}")) + "); sources " + string.Join(", ", src) + $"; compute shader answers {facts.Count} rows"
            + (pairsout != null ? $"; variation pairs {pairs.Count}" : "") + (skipped.Count > 0 ? $"; Unity program blocks left out {skipped.Count}" : ""));
    }

    static string RealPath(string p)
    {
        string f = Abs(p);
        try { var t = new FileInfo(f).ResolveLinkTarget(true); if (t != null) return Abs(t.FullName); } catch (Exception) { }
        return f;
    }
    static string RelPath(string p, string top)
    {
        string a = Abs(p), b = Abs(top);
        return a.StartsWith(b + "/", StringComparison.Ordinal) ? a.Substring(b.Length + 1) : System.IO.Path.GetRelativePath(b, a);
    }

    string GlslcModule(string exefs)
    {
        foreach (var m in Game.Words("modules", "main"))
        {
            string p = PathJoin(exefs, m);
            if (m != "main" && Vfs.Exists(p) && DynSyms(NsoFile(p)).Any(s => s.name == "glslcCompile" && s.defined)) return m;
        }
        return null;
    }

    Dictionary<long, byte[]> ZsDicts(string romfs)
    {
        var o = new Dictionary<long, byte[]>();
        string p = PathJoin(romfs, "Pack/ZsDic.pack.zs");
        if (!Vfs.Exists(p)) return o;
        var d = Zstd.Decompress(Vfs.Read(p));
        foreach (var (_, m) in SarcMembers(d)) if (m.Sl(0, 4).SeqEq(Mem.Copy(ZSDIC))) o[m.U32(4)] = m.ToArray();
        return o;
    }

    Mem Unzs(string path)
    {
        var d = Vfs.Read(path);
        int fhd = d.N > 5 && d.StartsWith(ZSTD_MAGIC) ? d.At(4) : 0;
        int n = new[] { 0, 1, 2, 4 }[fhd & 3]; int o = 6 - (fhd >> 5 & 1);
        long did = 0; var ds = d.Sl(o, o + n);
        for (int i = (int)ds.N - 1; i >= 0; i--) did = (did << 8) | ds.At(i);
        if (did == 0) return Zstd.Decompress(d);
        if (!Zdicts.TryGetValue(did, out var dict)) throw Red($"{path}: a frame needs zstd dictionary {did}, which Pack/ZsDic.pack.zs does not have");
        return Zstd.Decompress(d, dict);
    }

    // ---------- 并行、有序折叠 ----------
    void RunOrdered(List<Job> jobs, int J, Action<Result> fold)
    {
        int n = jobs.Count; if (n == 0) return;
        var results = new Result[n]; int next = 0, folded = 0; int window = Math.Max(4 * J, 16); var gate = new object();
        bool stop = false;
        void Worker()
        {
            while (true)
            {
                int i;
                lock (gate)
                {
                    while (!stop && next < n && next >= folded + window) Monitor.Wait(gate);
                    if (stop || next >= n) return;
                    i = next++;
                }
                Result r;
                try { r = ScanCounted(jobs[i]); }
                catch (Exception e) { r = new Result { Rel = jobs[i].Rel, Fatal = e }; }
                lock (gate) { results[i] = r; Monitor.PulseAll(gate); }
            }
        }
        int nt = Math.Min(J, n); var threads = new Thread[nt];
        for (int t = 0; t < nt; t++) { threads[t] = new Thread(Worker, 64 << 20) { IsBackground = true, Name = "split" + t }; threads[t].Start(); }
        try
        {
            for (int i = 0; i < n; i++)
            {
                Result r;
                lock (gate)
                {
                    while (results[i] == null) Monitor.Wait(gate);
                    r = results[i]; results[i] = null; folded = i + 1; Monitor.PulseAll(gate);
                }
                fold(r);
            }
        }
        finally
        {
            lock (gate) { stop = true; Monitor.PulseAll(gate); }
            foreach (var t in threads) t.Join();
        }
    }

    Result ScanCounted(Job job)
    {
        cur = new JobCtx();
        try
        {
            var r = ScanFile(job);
            r.Sk = new List<(string, string)>(Cur.Skipped);
            return r;
        }
        catch (OutOfMemoryException) { throw; }
        catch (RedExit e) { return Red1(job, $"{job.Rel}: {e.Message}"); }
        catch (PyExc e) { return Red1(job, $"{job.Rel}: {e.Name}: {e.Message}"); }
        catch (FileNotFoundException e) { return Red1(job, $"{job.Rel}: FileNotFoundError: {e.Message}"); }
        catch (Exception e) { return Red1(job, $"{job.Rel}: {e.GetType().Name}: {e.Message}{At(e)}"); }
        finally { cur = null; }
    }
    /// <summary>非 Python 口径的异常（空引用 / 越界等）是移植缺陷、不是文件坏：跳过行带上出错的前两层调用，直接定位（12-09 旧版 pak 头一次在手机上跑，空引用只报了一句话）</summary>
    static string At(Exception e)
    {
        var fr = (e.StackTrace ?? "").Split('\n').Select(l => l.Trim()).Where(l => l.StartsWith("at ", StringComparison.Ordinal)).Take(2).ToList();
        return fr.Count > 0 ? "（" + string.Join(" ← ", fr) + "）" : "";
    }
    static Result Red1(Job job, string msg) => new() { Rel = job.Rel, Uniq = new OrderedKeys(), Pairs = new(), Trees = null, Sk = new() { (FILE_RED, msg) } };

    Result Done(string rel, List<Sh> found, Dictionary<string, UNode> trees) => new() { Rel = rel, Uniq = UniqKeys(found), Pairs = VarPairs(found), Trees = trees };
    static Result Empty(string rel) => new() { Rel = rel, Uniq = new OrderedKeys(), Pairs = new(), Trees = null };

    Result ScanFile(Job j)
    {
        string path = j.Path, rel = j.Rel;
        var (stem, ext) = SplitExt(path);
        if ((ext == ".data" || ext == ".patch" || ext == ".debug" || ext == ".nxpc") && Vfs.Exists(stem + ".dict")) return Empty(rel);
        var head = Vfs.Read(path, 0, 16);
        var found = new List<Sh>(); var trees = new Dictionary<string, UNode>(StringComparer.Ordinal);
        if (head.StartsWith(NLG_DICT)) { NlgShaders(path, "/" + rel, found); return Done(rel, found, trees); }
        if (head.StartsWith(IDRK) || head.StartsWith(PDRK)) { IdrkShaders(path, "/" + rel, found); return Done(rel, found, trees); }
        if (head.StartsWith("MDB1"u8)) return Empty(rel);
        if (j.Extra)
        {
            if (j.Packs != null && head.StartsWith(ONEPACK)) { TrinityShaders(path, rel, j.Packs, found); return Done(rel, found, trees); }
            if (j.UeLegacy) { Oodle(Mem.Empty, 0); return Empty(rel); }
            if (j.Kents != null && head.StartsWith(KPKA)) { KpkaShaders(path, rel, j.Kents, found); return Done(rel, found, trees); }
            if (j.Bdt != null && head.StartsWith(BDF3)) { BdtShaders(path, rel, j.Bdt, found); return Done(rel, found, trees); }
            if (j.Range == null) throw new PyExc("TypeError", "cannot unpack non-iterable object");
            LinkdataShaders(path, rel, j.Range.Value, found); return Done(rel, found, trees);
        }
        if (head.StartsWith(SPKG) || head.StartsWith(new byte[] { 0, 0, 1, 0 }) && path.EndsWith(".gz", StringComparison.Ordinal)) { KtShaders(Vfs.Read(path), "/" + rel, found); return Done(rel, found, trees); }
        if (head.StartsWith(MTARC)) { MtarcShaders(Vfs.Read(path), "/" + rel, found); return Done(rel, found, trees); }
        if (head.StartsWith(SCNE))
        {
            foreach (var (nm, m) in BeaMembers(Vfs.Read(path), "/" + rel)) ScanBlob(m, $"/{rel}/{nm}", found);
            return Done(rel, found, trees);
        }
        if (head.N >= 8 && head.StartsWith(new byte[] { 0, 0, 0, 0 }))
        {
            long size = Vfs.Size(path); long need = 8 + 0x50L * head.RU32(4);
            if (0 < need && need <= size)
            {
                MappedView mv = size > BIG ? Vfs.Map(path) : null;
                try
                {
                    var d = mv != null ? Mem.FromView(mv) : Vfs.Read(path);
                    var entries = FalcomPkg(d);
                    if (entries == null) return ScanPlain(path, rel, d, found, trees);
                    FalcomPkgShaders(d, entries, "/" + rel, found);
                    return Done(rel, found, trees);
                }
                finally { mv?.Dispose(); }
            }
        }
        if (head.StartsWith(ZSTD_MAGIC)) return ScanPlain(path, rel, Unzs(path), found, trees);
        if (Vfs.Size(path) > BIG)
        {
            using var mv = Vfs.Map(path);
            return ScanPlain(path, rel, Mem.FromView(mv), found, trees);
        }
        return ScanPlain(path, rel, Vfs.Read(path), found, trees);
    }

    static readonly byte[] UE3_TAG_LE = { 0xC1, 0x83, 0x2A, 0x9E }, NUL3 = { 0, 0, 0 };

    Result ScanPlain(string path, string rel, Mem d, List<Sh> found, Dictionary<string, UNode> trees)
    {
        if (d.StartsWith("Yaz0"u8)) d = Yaz0.Decompress(d);
        if (path.EndsWith(".xxx", StringComparison.Ordinal) && d.StartsWith(UE3_TAG_LE) || d.Contains(UE3_DNBC) || d.StartsWith("BMSG"u8))
        {
            var u = path.EndsWith(".xxx", StringComparison.Ordinal) ? Ue3Package(d, "/" + rel) : d;
            Ue3DnbcShaders(u, "/" + rel, found); Ue3Lz4Shaders(u, "/" + rel, found);
            return Done(rel, found, trees);
        }
        if (d.StartsWith("UnityFS\0"u8) || (d.Sl(8, 11).SeqEq(Mem.Copy(NUL3)) && UnityFs.IsSerialized(d)))
        {
            try { UnityShaders(d, "/" + rel, found, Trees.Count == 0 ? trees : new Dictionary<string, UNode>(Trees, StringComparer.Ordinal)); }
            catch (NoTree e)
            {
                if (Second) Log($"[RED] /{rel}: {e.Message}");
                return new Result { Rel = rel, Uniq = new OrderedKeys(), Pairs = new(), Defer = true };
            }
        }
        else if (!d.Contains(BNSH8) && !d.Contains("BAHS"u8) && !d.StartsWith("MSHD"u8) && !d.StartsWith("NDSR"u8) && !d.Contains(Ns2.CtlMagicVer) && !(d.StartsWith("SARC"u8) && d.Contains("Yaz0"u8)) && !d.Contains(GLSLC_MAGIC) && !d.Contains(MGFX))
            return Empty(rel);
        else
        {
            string label = "/" + rel;
            ScanBlob(d, label, found);
            // 裸命中不能排除同文件的 GLSLC 输出。同键优先取有明确段表的那一支，MSHD 已自行读取。
            if ((found.Count == 0 || found.Exists(sh => sh.Where.Contains("#NVN2@", StringComparison.Ordinal)))
                && !d.StartsWith("MSHD"u8) && d.Contains(GLSLC_MAGIC))
                found.InsertRange(0, GlslcShaders(d, label, need: false));
        }
        return Done(rel, found, trees);
    }

    // ---------- 包记录、降级表 ----------
    void PkgRecord(Stream fs, string key, Mem ctl, Mem code)
    {
        var headb = new byte[0x38]; "BTCDBTCD"u8.CopyTo(headb);
        BitConverter.TryWriteBytes(headb.AsSpan(0x28), (uint)ctl.N); BitConverter.TryWriteBytes(headb.AsSpan(0x2c), (uint)code.N);
        long total = 0x38 + code.N + ctl.N;
        var rec = Mem.Alloc(total); headb.CopyTo(rec.W(0, 0x38)); code.Span.CopyTo(rec.W(0x38, code.N)); ctl.Span.CopyTo(rec.W(0x38 + code.N, ctl.N));
        var m = rec.M;
        if (m.Find(CTL_MAGIC) != 0x38 + code.N) Log($"[WARN] key {key}: the control magic also appears in the code area; readers cut by the header lengths, kept");
        if (m.Count(Encoding.ASCII.GetBytes("BTCDBTCD")) != 1) throw Red($"key {key}: the record separator appears inside the record");
        fs.Write(rec.All);
    }

    const int DEGRADE_ROWS_CAP = 50;
    static string Clean(string m, int n) => Py.Cut(Py.JoinWs(m), n);
    static void WriteDegrade(string path, List<string> fileRed, List<string> blocks, List<string> sameKey, int cap = DEGRADE_ROWS_CAP)
    {
        var kinds = new (string kind, string what, List<string> items)[] {
            ("split:file_skipped", "直连抽取跳过读不了的文件（里面的着色器运行时首遇现编）", fileRed),
            ("split:block_skipped", "直连抽取丢了 Unity 程序块（这支着色器不进映射表、运行时首遇现编）", blocks),
            ("split:same_key", "同键不同内容，留先到的那份", sameKey) };
        var sb = new StringBuilder();
        foreach (var (kind, what, items) in kinds)
        {
            foreach (var m in items.Take(cap)) sb.Append($"extract\t{kind}\t1\t\t{what}：{Clean(m, 300)}\n");
            if (items.Count > cap) sb.Append($"extract\t{kind}\t{items.Count - cap}\t\t{what}：另有 {items.Count - cap} 条未逐列（见 split.log）\n");
        }
        File.WriteAllText(path, sb.ToString(), Py.Utf8NoBom);
    }
    static List<string> SkipSummary(List<string> fileRed, List<(string, string)> skipped, List<string> sameKey, int show = 3)
    {
        var o = new List<string>();
        if (fileRed.Count > 0) o.Add($"【红】直连抽取：{fileRed.Count} 个文件读不了、整份没抽（前 {Math.Min(show, fileRed.Count)} 个：{string.Join("；", fileRed.Take(show).Select(m => Clean(m, 200)))}），其余照抽；这些文件里的着色器运行时首遇现编，逐条见上方 [WARN]");
        if (skipped.Count > 0 || sameKey.Count > 0) o.Add($"【黄】直连抽取：丢了程序块 {skipped.Count} 个、同键不同内容 {sameKey.Count} 处（留先到的），其余照抽；逐条见上方 [WARN] / [RED]");
        return o;
    }
}

/// <summary>shader_facts_manual.tsv 的 JSON：解析，与 json.dumps(sort_keys=True, separators=(',', ':')) 同样输出（ensure_ascii）。</summary>
static class MiniJson
{
    public static object Parse(string s)
    {
        int p = 0; var v = Val(s, ref p); Ws(s, ref p);
        if (p != s.Length) throw new PyExc("JSONDecodeError", $"Extra data: line 1 column {p + 1} (char {p})");
        return v;
    }
    static void Ws(string s, ref int p) { while (p < s.Length && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) p++; }
    static PyExc Bad(int p) => new("JSONDecodeError", $"Expecting value: line 1 column {p + 1} (char {p})");
    static object Val(string s, ref int p)
    {
        Ws(s, ref p); if (p >= s.Length) throw Bad(p);
        char c = s[p];
        if (c == '{')
        {
            p++; var d = new Dictionary<string, object>(); Ws(s, ref p);
            if (p < s.Length && s[p] == '}') { p++; return d; }
            while (true)
            {
                Ws(s, ref p); if (p >= s.Length || s[p] != '"') throw Bad(p);
                string k = Str(s, ref p); Ws(s, ref p); if (p >= s.Length || s[p] != ':') throw Bad(p); p++;
                d[k] = Val(s, ref p); Ws(s, ref p);
                if (p < s.Length && s[p] == ',') { p++; continue; }
                if (p < s.Length && s[p] == '}') { p++; return d; }
                throw Bad(p);
            }
        }
        if (c == '[')
        {
            p++; var l = new List<object>(); Ws(s, ref p);
            if (p < s.Length && s[p] == ']') { p++; return l; }
            while (true)
            {
                l.Add(Val(s, ref p)); Ws(s, ref p);
                if (p < s.Length && s[p] == ',') { p++; continue; }
                if (p < s.Length && s[p] == ']') { p++; return l; }
                throw Bad(p);
            }
        }
        if (c == '"') return Str(s, ref p);
        if (string.CompareOrdinal(s, p, "true", 0, 4) == 0) { p += 4; return true; }
        if (string.CompareOrdinal(s, p, "false", 0, 5) == 0) { p += 5; return false; }
        if (string.CompareOrdinal(s, p, "null", 0, 4) == 0) { p += 4; return null; }
        int st = p; if (p < s.Length && s[p] == '-') p++;
        while (p < s.Length && (char.IsAsciiDigit(s[p]) || s[p] == '.' || s[p] == 'e' || s[p] == 'E' || s[p] == '+' || s[p] == '-')) p++;
        string num = s.Substring(st, p - st); if (num.Length == 0) throw Bad(st);
        if (num.IndexOfAny(new[] { '.', 'e', 'E' }) < 0 && long.TryParse(num, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long iv)) return iv;
        return double.Parse(num, CultureInfo.InvariantCulture);
    }
    static string Str(string s, ref int p)
    {
        p++; var sb = new StringBuilder();
        while (true)
        {
            if (p >= s.Length) throw new PyExc("JSONDecodeError", "Unterminated string");
            char c = s[p++];
            if (c == '"') return sb.ToString();
            if (c != '\\') { sb.Append(c); continue; }
            char e = s[p++];
            switch (e)
            {
                case 'n': sb.Append('\n'); break; case 't': sb.Append('\t'); break; case 'r': sb.Append('\r'); break; case 'b': sb.Append('\b'); break; case 'f': sb.Append('\f'); break;
                case 'u': sb.Append((char)Convert.ToInt32(s.Substring(p, 4), 16)); p += 4; break;
                default: sb.Append(e); break;
            }
        }
    }
    public static string Dump(object v)
    {
        var sb = new StringBuilder(); W(sb, v); return sb.ToString();
    }
    static void W(StringBuilder sb, object v)
    {
        switch (v)
        {
            case null: sb.Append("null"); break;
            case bool b: sb.Append(b ? "true" : "false"); break;
            case long l: sb.Append(l.ToString(CultureInfo.InvariantCulture)); break;
            case int i: sb.Append(i.ToString(CultureInfo.InvariantCulture)); break;
            case double d:
                {
                    string r = d.ToString("R", CultureInfo.InvariantCulture);
                    if (double.IsNaN(d)) r = "NaN"; else if (double.IsInfinity(d)) r = d > 0 ? "Infinity" : "-Infinity";
                    else if (r.Contains('E')) { int k = r.IndexOf('E'); string ex = r.Substring(k + 1); string sign = ex.StartsWith('-') ? "-" : "+"; ex = ex.TrimStart('+', '-'); if (ex.Length < 2) ex = "0" + ex; r = r.Substring(0, k) + "e" + sign + ex; }
                    else if (!r.Contains('.')) r += ".0";
                    sb.Append(r); break;
                }
            case string s: Str(sb, s); break;
            case List<object> l2: sb.Append('['); for (int i = 0; i < l2.Count; i++) { if (i > 0) sb.Append(','); W(sb, l2[i]); } sb.Append(']'); break;
            case Dictionary<string, object> d2:
                {
                    sb.Append('{'); bool first = true;
                    foreach (var k in d2.Keys.OrderBy(x => x, Py.StrComparer)) { if (!first) sb.Append(','); first = false; Str(sb, k); sb.Append(':'); W(sb, d2[k]); }
                    sb.Append('}'); break;
                }
            default: sb.Append(Convert.ToString(v, CultureInfo.InvariantCulture)); break;
        }
    }
    static void Str(StringBuilder sb, string s)
    {
        sb.Append('"');
        foreach (char c in s)
        {
            switch (c)
            {
                case '"': sb.Append("\\\""); break; case '\\': sb.Append("\\\\"); break; case '\n': sb.Append("\\n"); break; case '\r': sb.Append("\\r"); break;
                case '\t': sb.Append("\\t"); break; case '\b': sb.Append("\\b"); break; case '\f': sb.Append("\\f"); break;
                default: if (c < 0x20 || c > 0x7e) sb.Append("\\u").Append(((int)c).ToString("x4")); else sb.Append(c); break;
            }
        }
        sb.Append('"');
    }
}
