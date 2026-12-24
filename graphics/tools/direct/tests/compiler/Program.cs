// C2 主机验收：合成 VS/FS/CS 走真实 Ryujinx 翻译器；离线编译器与 NativeAOT 用的是同一
// DirectShaderCompiler。合成 shader 只用于测试，不是运行时占位 shader。
using Ryujinx.Graphics.Gpu.Shader;
using Ryujinx.Graphics.Shader;
using Ryujinx.Graphics.Shader.Translation;
using S2A.Android.Aot;
using S2A.AdvancedBlend;
using S2A.DirectCompiler;
using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Threading;

internal static unsafe class Program
{
    private static int _checks, _failures;
    private static void Check(bool ok, string what)
    {
        _checks++;
        if (!ok) { Console.Error.WriteLine("FAIL " + what); _failures++; }
    }
    private static void Throws(string code, Action action, string what)
    {
        _checks++;
        try { action(); }
        catch (DirectCompileException error)
        {
            if (code != null && error.Code != code)
            { Console.Error.WriteLine($"FAIL {what}: code={error.Code} want={code} ({error.Message})"); _failures++; }
            return;
        }
        catch (Exception error) { Console.Error.WriteLine($"FAIL {what}: {error.GetType().Name} {error.Message}"); _failures++; return; }
        // 该抛没抛也算失败（原先这三条路只打印 FAIL、不计数，整份照样报 ok）
        Console.Error.WriteLine("FAIL " + what + ": no exception"); _failures++;
    }

    private const ulong Sched = 0x001F8000FC0007E0UL, Exit = 0xE30000000007000FUL;
    // 合成 Maxwell 指令；布局/编解码沿用 graphics/vulkan/runtime/varying-tests 的受控生成器。
    // NVN 高级混合公式的两套运算（S2AAdvancedBlend 对运算泛型）：浮点求值（单测）与 MSL 语句（生成苹果端 nvn_advblend_gen.inc）。
    //   浮点那套与下面的用例照 S2Harmony #65（高级混合公式与单测）搬来；MSL 那套与 PINLIGHT / HSL 是 S2Arm 补的
    private sealed class S2ABlendFloat : IS2ABlendOps<float, bool>
    {
        public float C(float v) => v;
        public float Add(float a, float b) => a + b;
        public float Sub(float a, float b) => a - b;
        public float Mul(float a, float b) => a * b;
        public float Div(float a, float b) => a / b;
        public float Min(float a, float b) => MathF.Min(a, b);
        public float Max(float a, float b) => MathF.Max(a, b);
        public float Abs(float a) => MathF.Abs(a);
        public float Sqrt(float a) => MathF.Sqrt(a);
        public bool Le(float a, float b) => a <= b;
        public bool Lt(float a, float b) => a < b;
        public bool Gt(float a, float b) => a > b;
        public bool Ge(float a, float b) => a >= b;
        public bool And(bool a, bool b) => a && b;
        public float Select(bool c, float t, float f) => c ? t : f;
    }
    // 每个中间量落成一个临时变量（HSL 的 SetLumSat → SetLum → ClipColor 层层引用，直接拼表达式会按引用次数展开到几十 KB）
    private sealed class S2ABlendMsl : IS2ABlendOps<string, string>
    {
        public readonly List<string> Lines = new();
        private int _n;
        private string T(string type, string expr) { string v = "t" + _n++; Lines.Add($"{type} {v} = {expr};"); return v; }
        // 只留结果实际用到的临时变量（F 开头先算好的公共量，很多模式用不上），按原顺序
        public string Body(params string[] results)
        {
            var need = new HashSet<string>();
            void Use(string e) { foreach (System.Text.RegularExpressions.Match m in System.Text.RegularExpressions.Regex.Matches(e, @"\bt\d+\b")) need.Add(m.Value); }
            foreach (string r in results) Use(r);
            var keep = new bool[Lines.Count];
            for (int i = Lines.Count - 1; i >= 0; i--)
            {
                string name = Lines[i].Split(' ')[1];
                if (!need.Contains(name)) continue;
                keep[i] = true; Use(Lines[i][(Lines[i].IndexOf('=') + 1)..]);
            }
            return string.Join(" ", Lines.Where((_, i) => keep[i]));
        }
        public string C(float v) => v.ToString("0.0######", System.Globalization.CultureInfo.InvariantCulture) + "f";
        public string Add(string a, string b) => T("float", $"{a} + {b}");
        public string Sub(string a, string b) => T("float", $"{a} - {b}");
        public string Mul(string a, string b) => T("float", $"{a} * {b}");
        public string Div(string a, string b) => T("float", $"{a} / {b}");
        public string Min(string a, string b) => T("float", $"min({a}, {b})");
        public string Max(string a, string b) => T("float", $"max({a}, {b})");
        public string Abs(string a) => T("float", $"abs({a})");
        public string Sqrt(string a) => T("float", $"sqrt({a})");
        public string Le(string a, string b) => T("bool", $"{a} <= {b}");
        public string Lt(string a, string b) => T("bool", $"{a} < {b}");
        public string Gt(string a, string b) => T("bool", $"{a} > {b}");
        public string Ge(string a, string b) => T("bool", $"{a} >= {b}");
        public string And(string a, string b) => T("bool", $"{a} && {b}");
        public string Select(string c, string t, string f) => T("float", $"{c} ? {t} : {f}");
    }

    // nvn_advblend_gen.inc：苹果端高级混合变体（graphics/nvn/gfx/nvn/nvn_advblend.inc）的逐模式公式。由 S2AAdvancedBlend 生成，公式只有这一份。
    //   变体只带它那一种模式：每种模式一行 {模式, 种类, MSL}。种类 0 = Table X.2 逐分量（s2a_adv_f + s2a_adv_xyz），1 = Table X.3 HSL（s2a_adv_hsl，用公共的
    //   k_advb_hsl：SetLum / SetLumSat），2 = Table X.4（s2a_adv_x4，s 已按预乘形式、d 预乘）。重叠 / 去预乘 / 通用式在 nvn_advblend.inc 里按规范拼
    private static string AdvBlendMsl()
    {
        static string CStr(string msl)
        {
            var c = new StringBuilder();
            foreach (string line in msl.TrimEnd('\n').Split('\n')) c.Append("    \"").Append(line.Replace("\\", "\\\\").Replace("\"", "\\\"")).Append("\\n\"\n");
            return c.ToString();
        }
        var sb = new StringBuilder("// 生成文件，勿手改：graphics/tools/direct/tests/compiler/Program.cs AdvBlendMsl（S2A_WRITE_ADVBLEND=1 重写），公式见 graphics/nvn/advblend/S2AAdvancedBlend.cs\n");
        {
            var o = new S2ABlendMsl(); string[] r = S2AAdvancedBlend.SetLum(o, new[] { "b.x", "b.y", "b.z" }, new[] { "l.x", "l.y", "l.z" });
            string h = $"static inline float3 s2a_adv_setlum(float3 b, float3 l) {{ {o.Body(r)} return float3({r[0]}, {r[1]}, {r[2]}); }}\n";
            o = new S2ABlendMsl(); r = S2AAdvancedBlend.SetLumSat(o, new[] { "b.x", "b.y", "b.z" }, new[] { "s.x", "s.y", "s.z" }, new[] { "l.x", "l.y", "l.z" });
            h += $"static inline float3 s2a_adv_setlumsat(float3 b, float3 s, float3 l) {{ {o.Body(r)} return float3({r[0]}, {r[1]}, {r[2]}); }}\n";
            sb.Append("static const char k_advb_hsl[] =\n").Append(CStr(h)).Append(";\n");
        }
        sb.Append("static const struct { uint8_t mode, kind; const char *msl; } k_advb_gen[] = {\n");
        for (int m = S2AAdvancedBlend.Zero; m <= S2AAdvancedBlend.HslLuminosity; m++)
        {
            string msl; int kind;
            if (S2AAdvancedBlend.IsTableX4(m))
            {
                var o = new S2ABlendMsl(); string[] r = S2AAdvancedBlend.TableX4(o, m, true, new[] { "s.x", "s.y", "s.z", "s.w" }, new[] { "d.x", "d.y", "d.z", "d.w" });
                msl = $"static inline float4 s2a_adv_x4(float4 s, float4 d) {{ {o.Body(r)} return float4({r[0]}, {r[1]}, {r[2]}, {r[3]}); }}\n"; kind = 2;
            }
            else if (S2AAdvancedBlend.IsHsl(m))
            {
                (bool lumSat, int b, int s2, int l) = S2AAdvancedBlend.HslPlan(m);
                string[] arg = { "cs", "cd" };
                msl = $"static inline float3 s2a_adv_hsl(float3 cs, float3 cd) {{ return {(lumSat ? $"s2a_adv_setlumsat({arg[b]}, {arg[s2]}, {arg[l]})" : $"s2a_adv_setlum({arg[b]}, {arg[l]})")}; }}\n"; kind = 1;
            }
            else
            {
                var o = new S2ABlendMsl(); string r = S2AAdvancedBlend.F(o, m, "cs", "cd");
                (float x, float y, float z) = S2AAdvancedBlend.Xyz(m);
                msl = $"static inline float s2a_adv_f(float cs, float cd) {{ {o.Body(r)} return {r}; }}\n" +
                      $"static inline float3 s2a_adv_xyz() {{ return float3({x:0.0}f, {y:0.0}f, {z:0.0}f); }}\n"; kind = 0;
            }
            sb.Append($"  {{0x{m:x2}, {kind},\n").Append(CStr(msl)).Append("  },\n");
        }
        sb.Append("};\n");
        return sb.ToString();
    }

    private static string FindRepoRoot()
    {
        for (string d = AppContext.BaseDirectory; !string.IsNullOrEmpty(d); d = Path.GetDirectoryName(d)!)
            if (Directory.Exists(Path.Combine(d, "graphics/dsx")) && Directory.Exists(Path.Combine(d, "compat"))) return d;
        return Directory.GetCurrentDirectory();
    }

    private static ulong Ast(int location, int component = 0, int reg = 0) =>
        0xEFF0000000000000UL | (0xFFUL << 39) | ((ulong)(0x80 + location * 16 + component * 4) << 20) | (7UL << 16) | (0xFFUL << 8) | (uint)reg;
    private static ulong Ald(int location, int component = 0, int reg = 0) =>
        0xEFD8000000000000UL | (0xFFUL << 39) | ((ulong)(0x80 + location * 16 + component * 4) << 20) | (7UL << 16) | (0xFFUL << 8) | (uint)reg;
    // FADD32I Rd, RZ, imm：用于合成“片元输出常量”的已实现 Maxwell 指令（不是占位 shader）。
    private static ulong Fadd32i(int dest, float value) =>
        0x0800000000000000UL | ((ulong)BitConverter.SingleToUInt32Bits(value) << 20) | (7UL << 16) | (0xFFUL << 8) | (uint)dest;
    // FADD Rd, Ra, Rb（Maxwell 顶层 opcode 0101110001011，SrcB 在 bit20、谓词在 bit16）。
    // 多纹理合成需要寄存器相加：两次采样写在不同寄存器，再逐通道相加。
    private static ulong FaddR(int dest, int a, int b) =>
        0x5C58000000000000UL | ((ulong)b << 20) | (7UL << 16) | ((ulong)a << 8) | (uint)dest;
    // LDC Rd, c[slot][offset]：B32 常量加载（LsSize=4），SrcA=RZ 表示只用立即偏移。
    private static ulong Ldc(int dest, int offset, int slot = 0, int srcA = 0xFF) =>
        0xEF90000000000000UL | (4UL << 48) | ((ulong)slot << 36) | ((ulong)(offset & 0xFFFF) << 20) |
        (7UL << 16) | ((ulong)srcA << 8) | (uint)dest;
    // LOP.OR Rd, Ra, Rb: exact Maxwell opcode and fields from InstTable / InstLopR.
    private static ulong LopOr(int dest, int a, int b) =>
        0x5C40000000000000UL | (7UL << 48) | (1UL << 41) | ((ulong)b << 20) | (7UL << 16) | ((ulong)a << 8) | (uint)dest;
    // LOP32I.OR Rd, Ra, imm32：顶层 opcode 000001（bit 58）、逻辑运算在 bit 53..54（1 = OR）、32 位立即数在 bit 20..51（InstTable / InstLop32i）。
    // LOP32I.AND Rd, Ra, imm32：同上，逻辑运算字段 0 = AND。
    private static ulong Lop32iAnd(int dest, int a, uint imm) =>
        0x0400000000000000UL | ((ulong)imm << 20) | (7UL << 16) | ((ulong)a << 8) | (uint)dest;
    private static ulong Lop32iOr(int dest, int a, uint imm) =>
        0x0400000000000000UL | (1UL << 53) | ((ulong)imm << 20) | (7UL << 16) | ((ulong)a << 8) | (uint)dest;
    // FMNMX Rd, Ra, Rb（寄存器形式 0x5c60，谓词 bit 39 = PT 取 MIN、bit 42 取反 = MAX；编码同 tests/shader_cases/run.py）。
    private static ulong FmnmxR(int dest, int a, int b, bool max) =>
        0x5C60000000000000UL | ((ulong)b << 20) | ((max ? 1UL : 0UL) << 42) | (7UL << 39) | (7UL << 16) | ((ulong)a << 8) | (uint)dest;
    private static ulong Ald4(int location) =>
        0xEFD8000000000000UL | (0xFFUL << 39) | (3UL << 47) | ((ulong)(0x80 + location * 16) << 20) | (7UL << 16) | (0xFFUL << 8);
    // TEX R0, R2, texture0：2D、坐标 R2/R3、写 RGBA。
    private static ulong Tex2D(int dest, int coord, int tid = 0) =>
        0xC000000000000000UL | (7UL << 16) | (2UL << 28) | (0xFUL << 31) |
        ((ulong)tid << 36) | ((ulong)coord << 8) | (uint)dest;
    // TEX.B: SrcB supplies a runtime texture/sampler handle (InstTexB decoder).
    private static ulong TexBindless2D(int dest, int coord, int handle) =>
        0xDE80000000000000UL | (7UL << 16) | (2UL << 28) | (0xFUL << 31) |
        ((ulong)handle << 20) | ((ulong)coord << 8) | (uint)dest;
    // TLD.B：绑定句柄的纹素缓冲读（Dim 0 = 1D，bindless + IntCoords 按纹理缓冲解释；InstTldB 顶层操作码 0xDD）
    private static ulong TldB1D(int dest, int coord, int handle) =>
        0xDD00000000000000UL | (7UL << 16) | (0xFUL << 31) |
        ((ulong)handle << 20) | ((ulong)coord << 8) | (uint)dest;
    private static ulong Ast4Pos(int reg) =>
        0xEFF0000000000000UL | (0xFFUL << 39) | (3UL << 47) | (0x70UL << 20) | (7UL << 16) | (0xFFUL << 8) | (uint)reg;
    private static byte[] Guest(bool fragment, ulong[] ops, int[] reads = null)
    {
        int blocks = (ops.Length + 1 + 2) / 3;
        byte[] b = new byte[0x50 + blocks * 32];
        BinaryPrimitives.WriteUInt32LittleEndian(b, fragment ? 2u | (3u << 5) | (5u << 10) : 1u | (3u << 5) | (1u << 10));
        if (fragment)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(b.AsSpan(72), 15);
            foreach (int location in reads ?? Array.Empty<int>()) b[24 + location] = 0xAA;
        }
        for (int i = 0; i < blocks * 4; i++)
        {
            int oi = i / 4 * 3 + i % 4 - 1;
            ulong op = i % 4 == 0 ? Sched : oi < ops.Length ? ops[oi] : Exit;
            BinaryPrimitives.WriteUInt64LittleEndian(b.AsSpan(0x50 + i * 8), op);
        }
        return b;
    }
    // STS / LDS [RZ + imm], B32（InstSts / InstLds：Rd 0..7、Ra 8..15、Imm24 20..43、LsSize 48..50 = B32 4）；BAR.SYNC 0（InstBar，BarOp Sync = 0）
    private static ulong Sts(int reg, int offset) => 0xEF58000000000000UL | (4UL << 48) | ((ulong)offset << 20) | (7UL << 16) | (0xFFUL << 8) | (uint)reg;
    private static ulong Lds(int reg, int offset) => 0xEF48000000000000UL | (4UL << 48) | ((ulong)offset << 20) | (7UL << 16) | (0xFFUL << 8) | (uint)reg;
    private const ulong BarSync = 0xF0A8000000000000UL | (7UL << 16) | (0xFFUL << 8);
    // 计算核（没有着色器头）：每 3 条指令前一个调度字，末尾 EXIT 加自跳转
    private static byte[] ComputeOps(params ulong[] ops)
    {
        var all = new List<ulong>(ops) { Exit, 0xE2400FFFFF07000FUL };
        var words = new List<ulong>();
        for (int i = 0; i < all.Count; i += 3) { words.Add(Sched); for (int j = 0; j < 3; j++) words.Add(i + j < all.Count ? all[i + j] : 0x50B0000000070F00UL); }
        return MemoryMarshal.AsBytes(words.ToArray().AsSpan()).ToArray();
    }
    private static byte[] ComputeGuest() => MemoryMarshal.AsBytes(new ulong[] { Sched, Exit, 0x50B0000000070F00UL, 0xE2400FFFFF07000FUL }.AsSpan()).ToArray();

    // 原创合成 Maxwell GS：普通（非 passthrough）几何阶段，读写 loc0，发出顶点并结束图元。
    // OUT 的 opcode / 类型域分别来自 InstTable 和 InstOutR，不依赖游戏输入。
    private static byte[] GeometryGuest(bool viewportIndex = false, bool omitVaryingOutput = false, bool uniform = false, bool viewportMask = false)
    {
        ulong emit = 0xFBE0000000000000UL | (1UL << 39) | (0xFFUL << 20) | (7UL << 16) | (0xFFUL << 8) | 0xFFUL;
        ulong emitAndCut = 0xFBE0000000000000UL | (3UL << 39) | (0xFFUL << 20) | (7UL << 16) | (0xFFUL << 8) | 0xFFUL;
        var ops = new List<ulong> {
            Ald(0), Ast(0), Fadd32i(4, -1), Fadd32i(5, -1), Fadd32i(6, 0), Fadd32i(7, 1), Ast4Pos(4), emit,
            Fadd32i(4, 3), Ast4Pos(4), emit, Fadd32i(4, -1), Fadd32i(5, 3), Ast4Pos(4), emitAndCut,
        };
        // 仍把读到的 loc0 写到 loc1，防止编译器因读值未使用而合法消掉 GS 输入。
        if (omitVaryingOutput) ops[1] = Ast(1);
        if (uniform) ops.Insert(1, Ldc(0, 0));
        // Maxwell AttributeConsts.ViewportIndex = 0x068；写到 GS 输出，不能以默认为 viewport 0 冒充。
        if (viewportIndex) ops.Insert(2, (Ast(0) & ~(0x7ffUL << 20)) | (0x68UL << 20));
        // Maxwell a[0x3A0] = ViewportMask：几何阶段写视口掩码（#2897 尼尔机械纪元 370 条几何着色器）。
        if (viewportMask) ops.Insert(2, (Ast(0) & ~(0x7ffUL << 20)) | (0x3A0UL << 20));
        byte[] code = Guest(false, ops.ToArray());
        BinaryPrimitives.WriteUInt32LittleEndian(code, 1u | (3u << 5) | (4u << 10));
        BinaryPrimitives.WriteUInt32LittleEndian(code.AsSpan(8), 1u << 24);
        BinaryPrimitives.WriteUInt32LittleEndian(code.AsSpan(12), 7u << 24);
        BinaryPrimitives.WriteUInt32LittleEndian(code.AsSpan(16), 3);
        return code;
    }

    // 模块里有没有这条 OpExecutionMode（操作码 16，第 3 字是模式号；EarlyFragmentTests = 9）
    private static bool SpvHasExecutionMode(JsonElement stage, uint mode)
    {
        uint[] words = MemoryMarshal.Cast<byte, uint>(stage.GetProperty("spirv").GetBytesFromBase64()).ToArray();
        for (int i = 5; i < words.Length;)
        {
            int count = (int)(words[i] >> 16);
            if (count == 0 || i + count > words.Length) throw new InvalidDataException("invalid SPIR-V instruction");
            if ((words[i] & 0xffff) == 16 && count >= 3 && words[i + 2] == mode) return true;
            i += count;
        }
        return false;
    }

    // 从实际模块的 Location/OpVariable/类型声明读跨阶段接口；GS 输入按 SPIR-V 规则多一层顶点数组。
    private static Dictionary<uint, string> ShaderInterface(JsonElement stage, uint storage, bool stripVertexArray = false)
    {
        uint[] words = MemoryMarshal.Cast<byte, uint>(stage.GetProperty("spirv").GetBytesFromBase64()).ToArray();
        var instructions = new List<uint[]>();
        for (int i = 5; i < words.Length;)
        {
            int count = (int)(words[i] >> 16);
            if (count == 0 || i + count > words.Length) throw new InvalidDataException("invalid SPIR-V instruction");
            instructions.Add(words[i..(i + count)]); i += count;
        }
        var types = instructions.Where(x => (x[0] & 0xffff) is 21 or 22 or 23 or 28 or 32).ToDictionary(x => x[1]);
        var locations = instructions.Where(x => (x[0] & 0xffff) == 71 && x.Length >= 4 && x[2] == 30)
            .ToDictionary(x => x[1], x => x[3]);
        string Signature(uint id)
        {
            uint[] t = types[id];
            return (t[0] & 0xffff) switch
            {
                21 => $"int{t[2]}:{t[3]}", 22 => $"float{t[2]}",
                23 => $"vec{t[3]}<{Signature(t[2])}>",
                _ => throw new InvalidDataException("unexpected SPIR-V interface type " + (t[0] & 0xffff)),
            };
        }
        var result = new Dictionary<uint, string>();
        foreach (uint[] v in instructions.Where(x => (x[0] & 0xffff) == 59 && x.Length >= 4 && x[3] == storage))
        {
            if (!locations.TryGetValue(v[2], out uint loc)) continue;
            uint[] pointer = types[v[1]];
            if ((pointer[0] & 0xffff) != 32 || pointer[2] != storage) throw new InvalidDataException("invalid interface pointer");
            uint typeId = pointer[3];
            if (stripVertexArray)
            {
                uint[] array = types[typeId];
                if ((array[0] & 0xffff) != 28) throw new InvalidDataException("GS input is not a vertex array");
                typeId = array[2];
            }
            result.Add(loc, Signature(typeId));
        }
        return result;
    }

    private static HashSet<(uint set, uint binding)> ShaderBindings(JsonElement stage)
    {
        uint[] words = MemoryMarshal.Cast<byte, uint>(stage.GetProperty("spirv").GetBytesFromBase64()).ToArray();
        var sets = new Dictionary<uint, uint>();
        var bindings = new Dictionary<uint, uint>();
        for (int i = 5; i < words.Length;)
        {
            int count = (int)(words[i] >> 16);
            if (count == 0 || i + count > words.Length) throw new InvalidDataException("invalid SPIR-V instruction");
            if ((words[i] & 0xffff) == 71 && count >= 4)
            {
                if (words[i + 2] == 34) sets[words[i + 1]] = words[i + 3];
                if (words[i + 2] == 33) bindings[words[i + 1]] = words[i + 3];
            }
            i += count;
        }
        return sets.Where(p => bindings.ContainsKey(p.Key)).Select(p => (p.Value, bindings[p.Key])).ToHashSet();
    }

    private static uint GeometryInputArrayLength(JsonElement stage, uint location)
    {
        uint[] words = MemoryMarshal.Cast<byte, uint>(stage.GetProperty("spirv").GetBytesFromBase64()).ToArray();
        var instructions = new List<uint[]>();
        for (int i = 5; i < words.Length;)
        {
            int count = (int)(words[i] >> 16);
            if (count == 0 || i + count > words.Length) throw new InvalidDataException("invalid SPIR-V instruction");
            instructions.Add(words[i..(i + count)]); i += count;
        }
        var locations = instructions.Where(x => (x[0] & 0xffff) == 71 && x.Length >= 4 && x[2] == 30 && x[3] == location)
            .Select(x => x[1]).ToHashSet();
        uint[] variable = instructions.Single(x => (x[0] & 0xffff) == 59 && x.Length >= 4 && x[3] == 1 && locations.Contains(x[2]));
        uint[] pointer = instructions.Single(x => (x[0] & 0xffff) == 32 && x[1] == variable[1]);
        uint[] array = instructions.Single(x => (x[0] & 0xffff) == 28 && x[1] == pointer[3]);
        uint[] constant = instructions.Single(x => (x[0] & 0xffff) == 43 && x[2] == array[3]);
        return constant[3];
    }

    // 原创合成 CS，不来自游戏：编码依据本仓 Ryujinx.Graphics.Shader 的
    // Decoders/InstTable.cs、InstDecoders.cs 及 Instructions/InstEmitMemory.cs。
    // LDC.64 R0:R1,c[0][offset]; LDG.E.32 R2,[R0]; STG.E.32 [R0+4],R2;
    // MOV32I R3,42; STG.E.32 [R0+8],R3; EXIT。独立语义：复制 word0 到 word1，word2=42。
    // 每 32 B 的零 scheduler 仅供软件 Decoder 跳过，不宣称可直接在 Maxwell 硬件运行。
    // 顶点写存储（顶点存储拆分夹具）：LDC.64 R0 = c0[0x110]（存储缓冲 0 的地址），MOV32I R3 = 0x2A，STG.32 [R0 + 8] = R3；
    //   readBack 时改成 LDG.32 R2 = [R0]、STG.32 [R0 + 8] = R2（读回自己写的绑定 → 拆分前提不满足）。着色器头置「写全局内存」位（同 dsh_vklib 夹具 vs2）
    private static byte[] VertexStoreGuest(bool readBack = false)
    {
        var ops = new List<ulong> { 0xEF9500000007FF00UL | (0x110UL << 20) };
        if (readBack) { ops.Add(0xEED4200000070002UL); ops.Add(0xEEDC200000870002UL); }   // 读到的值写回 [R0 + 8]：读是真依赖，删不掉
        else { ops.Add(0x0100000002A7F003UL); ops.Add(0xEEDC200000870003UL); }
        byte[] b = Guest(false, ops.ToArray());
        BinaryPrimitives.WriteUInt32LittleEndian(b, BinaryPrimitives.ReadUInt32LittleEndian(b) | (1u << 16) | (1u << 26));
        return b;
    }

    // 顶点窄写存储（8 / 16 位）：LDC.64 R0 = c0[0x110]，MOV32I R3 = 0x2A，STG.U8 / STG.U16 [R0 + 8] = R3（STG 的 LsSize 位 48..50：0 = U8、2 = U16、4 = 32）。
    //   GlobalToStorage 把窄写翻成辅助函数里的比较交换循环，主函数里只剩一条调用（#506 MateBook 5ffc67a3 / 7dd3a282 去写版漏扫的就是这类）
    private static byte[] VertexNarrowStoreGuest(int bits)
    {
        ulong stg = bits == 8 ? 0xEED8200000870003UL : 0xEEDA200000870003UL;
        byte[] b = Guest(false, new[] { 0xEF9500000007FF00UL | (0x110UL << 20), 0x0100000002A7F003UL, stg });
        BinaryPrimitives.WriteUInt32LittleEndian(b, BinaryPrimitives.ReadUInt32LittleEndian(b) | (1u << 16) | (1u << 26));
        return b;
    }

    // 顶点存储原子（拆分放行「结果没人用」的原子）：LDC.64 R0 = c0[0x110]，MOV32I R3 = 1，ATOM.ADD.U32 Rd = [R0 + 8], R3；
    //   resultUsed 时把 Rd（R2）写回 [R0 + 16]（结果有真用处 → 拒）；否则 Rd 留着不用
    private static byte[] VertexAtomicGuest(bool resultUsed = false)
    {
        var ops = new List<ulong> { 0xEF9500000007FF00UL | (0x110UL << 20), 0x010000000017F003UL, 0xED01000080370002UL };
        if (resultUsed) ops.Add(0xEEDC200001070002UL);   // STG.32 [R0 + 16] = R2
        byte[] b = Guest(false, ops.ToArray());
        BinaryPrimitives.WriteUInt32LittleEndian(b, BinaryPrimitives.ReadUInt32LittleEndian(b) | (1u << 16) | (1u << 26));
        return b;
    }

    private static byte[] ComputeStorageGuest(int cbOffset, bool prefix = false)
    {
        var ops = new List<ulong> {
            0xEF9500000007FF00UL | ((ulong)cbOffset << 20),
            0xEED4200000070002UL, 0xEEDC200000470002UL,
            0x0100000002A7F003UL, prefix ? 0xEEDC200000070003UL : 0xEEDC200000870003UL, Exit,
        };
        // Original IADD32I R0, R0, -4: force an actual prefix offset calculation.
        if (prefix) ops.Insert(1, 0x1C0FFFFFFFC70000UL);
        byte[] code = new byte[((ops.Count + 2) / 3) * 32];
        for (int i = 0; i < ops.Count; i++)
            BinaryPrimitives.WriteUInt64LittleEndian(code.AsSpan((i / 3 * 4 + i % 3 + 1) * 8), ops[i]);
        return code;
    }

    // Original SPIR-V analysis fixtures: exact Uniform struct/array/vector ABI,
    // not claimed to be executable modules. IDs/literals are deliberately disjoint.
    private static byte[] C0ReadFixture(int offset, bool vectorLoad = false, bool dynamic = false,
        bool load = true, bool escape = false)
    {
        var w = new List<uint> { 0x07230203, 0x10000, 0, 2000, 0 };
        void Emit(uint op, params uint[] args) { w.Add(((uint)args.Length + 1) << 16 | op); w.AddRange(args); }
        Emit(17, 120); // Literal deliberately equals the later access-chain pointer ID.
        Emit(71, 100, 33, 1); Emit(71, 100, 34, 0);
        Emit(71, 103, 6, 16); Emit(72, 104, 0, 35, 0);
        Emit(21, 101, 32, 0); Emit(23, 102, 101, 4);
        Emit(43, 101, 110, 4096); Emit(28, 103, 102, 110);
        Emit(30, 104, 103); Emit(32, 105, 2, 104);
        Emit(32, 106, 2, 101); Emit(32, 107, 2, 102);
        Emit(43, 101, 111, 0); Emit(43, 101, 112, (uint)offset / 16);
        Emit(43, 101, 113, (uint)offset % 16 / 4);
        Emit(59, 105, 100, 2);
        if (vectorLoad) Emit(65, 107, 120, 100, 111, dynamic ? 199u : 112u);
        else Emit(65, 106, 120, 100, 111, dynamic ? 199u : 112u, 113);
        if (load) Emit(61, vectorLoad ? 102u : 101u, 121, 120);
        if (escape) Emit(83, 106, 122, 120);
        return MemoryMarshal.AsBytes(w.ToArray().AsSpan()).ToArray();
    }

    // 非常量下标读 c0（boundDynamic，图形阶段）：照 Ryujinx 翻 LDC c[0][Rx + imm] 的形状
    //   a = x & mask; addr = a + imm; wo = addr >> 2; vec = wo >> 2; elem = wo & 3; OpAccessChain %c0 0 vec elem
    // x 来自输入变量（取值不可证）。变体：
    //   and / reach / above：mask、imm 不同（证得的 vec 区间分别在 0x644 所在第 100 个之前 / 含它 / 之后）
    //   unmasked：没有 & mask；huge：mask 大到 vec 上界 ≥ 数组长度；local：a 先存进函数局部变量再读回；
    //   local-escape：局部变量的指针另有用法；local-two：局部变量还存过不可证的 x；
    //   loop：下标是循环 phi（i = phi(0, i + 1)）；sclamp：clamp(x, 0, 63)；smin：min(x, 63)（有符号，x 可能为负）
    private static byte[] C0DynFixture(string v, uint mask = 0x3F0, uint imm = 0)
    {
        var w = new List<uint> { 0x07230203, 0x10000, 0, 2000, 0 };
        void Emit(uint op, params uint[] args) { w.Add(((uint)args.Length + 1) << 16 | op); w.AddRange(args); }
        Emit(17, 1);
        Emit(11, 190, 0x4C534C47, 0x6474732E, 0x3035342E, 0);   // OpExtInstImport "GLSL.std.450"
        Emit(71, 100, 33, 1); Emit(71, 100, 34, 0);
        Emit(71, 103, 6, 16); Emit(72, 104, 0, 35, 0);
        Emit(21, 101, 32, 0); Emit(23, 102, 101, 4);
        Emit(43, 101, 110, 4096); Emit(28, 103, 102, 110);
        Emit(30, 104, 103); Emit(32, 105, 2, 104);
        Emit(32, 106, 2, 101); Emit(32, 108, 1, 101); Emit(32, 160, 7, 101);
        Emit(43, 101, 111, 0); Emit(43, 101, 150, mask); Emit(43, 101, 151, imm); Emit(43, 101, 152, 2); Emit(43, 101, 153, 3);
        Emit(43, 101, 154, 63); Emit(43, 101, 155, 1);
        Emit(59, 105, 100, 2);
        Emit(59, 108, 109, 1);                 // 输入变量：读出的 x 取值不可证
        Emit(61, 101, 140, 109);
        uint vec, elem;
        if (v is "loop" or "sclamp" or "smin")
        {
            if (v == "loop") { Emit(245, 101, 170, 111, 1, 171, 2); Emit(128, 101, 171, 170, 155); vec = 170; }
            else if (v == "sclamp") { Emit(12, 101, 146, 190, 45, 140, 111, 154); vec = 146; }
            else { Emit(12, 101, 146, 190, 39, 140, 154); vec = 146; }
            elem = 111;
        }
        else
        {
            uint a = 141;
            if (v == "unmasked") a = 140; else Emit(199, 101, 141, 140, 150);
            if (v is "local" or "local-escape" or "local-two")
            {
                Emit(59, 160, 161, 7); Emit(62, 161, 141);
                if (v == "local-two") Emit(62, 161, 140);
                if (v == "local-escape") Emit(83, 160, 163, 161);
                Emit(61, 101, 162, 161); a = 162;
            }
            Emit(128, 101, 142, a, 151); Emit(194, 101, 143, 142, 152); Emit(194, 101, 144, 143, 152); Emit(199, 101, 145, 143, 153);
            vec = 144; elem = 145;
        }
        Emit(65, 106, 120, 100, 111, vec, elem);
        Emit(61, 101, 121, 120);
        return MemoryMarshal.AsBytes(w.ToArray().AsSpan()).ToArray();
    }

    // 实机 cs-1-1-7069 结构的合成等价物（无游戏数据）：c0 变量在 (set0,binding1)
    // 读 4 个 vec4 下标共 6 个分量区间；另一个 UBO（仿 cp_s1）在 (set1,binding1)
    // 按非常量下标动态索引——同 binding 号、不同描述符集。粗闸门缺 set 维度时
    // 会借后者的 dynamic 把 c0Reads 判成 null。
    private static byte[] C0ReadSetCollisionFixture()
    {
        var w = new List<uint> { 0x07230203, 0x10000, 0, 2000, 0 };
        void Emit(uint op, params uint[] args) { w.Add(((uint)args.Length + 1) << 16 | op); w.AddRange(args); }
        Emit(17, 120);
        Emit(71, 100, 33, 1); Emit(71, 100, 34, 0);   // c0：binding 1 / set 0
        Emit(71, 200, 33, 1); Emit(71, 200, 34, 1);   // 第二个 UBO：同 binding 1 / set 1
        Emit(71, 103, 6, 16); Emit(72, 104, 0, 35, 0);
        Emit(21, 101, 32, 0); Emit(23, 102, 101, 4);
        Emit(43, 101, 110, 4096); Emit(28, 103, 102, 110);
        Emit(30, 104, 103); Emit(32, 105, 2, 104);
        Emit(32, 106, 2, 101);
        Emit(43, 101, 111, 0);   // member 0
        Emit(43, 101, 112, 41); Emit(43, 101, 114, 46); Emit(43, 101, 115, 49); Emit(43, 101, 116, 53);
        Emit(43, 101, 113, 0); Emit(43, 101, 117, 1);   // component 0 / 1
        Emit(59, 105, 100, 2);   // c0 变量
        Emit(59, 105, 200, 2);   // 第二个 UBO 变量（同一指针类型）
        uint id = 120;
        foreach (var (index, component) in new[] { (112u, 113u), (114u, 113u), (114u, 117u),
                                                 (115u, 113u), (116u, 113u), (116u, 117u) })
        {
            Emit(65, 106, id, 100, 111, index, component);
            Emit(61, 101, id + 1, id);
            id += 2;
        }
        Emit(65, 106, 140, 200, 111, 199);   // data[动态]：下标 id 199 不是常量
        Emit(61, 101, 141, 140);
        return MemoryMarshal.AsBytes(w.ToArray().AsSpan()).ToArray();
    }

    // Original heterogeneous std140 SupportBuffer analysis fixture, not executable.
    // Independent layout: 12 members, scalar arrays padded to stride 16, vec4s 16 B.
    private static byte[] SupportReadFixture(int member, int index = 0, bool load = true,
        bool dynamic = false, bool escape = false, bool vectorLoad = false,
        uint stride = 16, bool forwardEscape = false, bool integerScale = false, uint scaleCount = 73)
    {
        var w = new List<uint> { 0x07230203, 0x10300, 0, 2000, 0 };
        void Emit(uint op, params uint[] args) { w.Add(((uint)args.Length + 1) << 16 | op); w.AddRange(args); }
        Emit(17, 120); // Capability literal is deliberately equal to the access-chain ID.
        Emit(71, 100, 33, 0); Emit(71, 100, 34, 0);
        Emit(21, 101, 32, 0); Emit(22, 102, 32); Emit(23, 103, 101, 4); Emit(23, 104, 102, 4);
        Emit(43, 101, 110, 8); Emit(43, 101, 111, scaleCount);
        Emit(28, 105, 101, 110); Emit(28, 106, integerScale ? 101u : 102u, 111);
        Emit(71, 105, 6, stride); Emit(71, 106, 6, stride);
        uint[] members = { 101, 105, 104, 104, 101, 106, 103, 101, 103, 103, 103, 106 };
        uint[] offsets = { 0, 16, 144, 160, 176, 192, 1360, 1376, 1392, 1408, 1424, 1440 };
        Emit(30, new uint[] { 107 }.Concat(members).ToArray());
        for (uint i = 0; i < offsets.Length; i++) Emit(72, 107, i, 35, offsets[i]);
        Emit(32, 108, 2, 107); Emit(59, 108, 100, 2);
        bool array = member == 1 || member == 5 || member == 11;
        bool vector = member == 2 || member == 3 || member == 6 || member >= 8 && member <= 10;
        uint leaf = array ? (member == 1 ? 101u : 102u) : members[member];
        if (vector && !vectorLoad) leaf = member == 2 || member == 3 ? 102u : 101u;
        Emit(32, 109, 2, leaf);
        Emit(43, 101, 112, (uint)member); Emit(43, 101, 113, (uint)index);
        if (forwardEscape) Emit(83, 109, 122, 120);
        var chain = new List<uint> { 109, 120, 100, 112 };
        if (array || vector && !vectorLoad) chain.Add(dynamic ? 199u : 113u);
        Emit(65, chain.ToArray());
        if (load) Emit(61, leaf, 121, 120);
        if (escape) Emit(83, 109, 123, 120);
        return MemoryMarshal.AsBytes(w.ToArray().AsSpan()).ToArray();
    }

    // 计算模块里唯一一个存储图像（OpTypeImage Sampled = 2）的声明：(Image Format 操作数, Sampled Type 是否 uint)
    private static (uint format, bool uintSampled, int images) StorageImageDecl(JsonElement stage)
    {
        uint[] words = MemoryMarshal.Cast<byte, uint>(stage.GetProperty("spirv").GetBytesFromBase64()).ToArray();
        var ints = new Dictionary<uint, uint>(); uint format = 99, sampledType = 0; int images = 0;
        for (int i = 5; i < words.Length;)
        {
            int count = (int)(words[i] >> 16); uint op = words[i] & 0xffff;
            if (count == 0 || i + count > words.Length) throw new InvalidDataException("invalid SPIR-V instruction");
            if (op == 21 && count >= 4) ints[words[i + 1]] = words[i + 3];
            if (op == 25 && count >= 9 && words[i + 7] == 2) { images++; format = words[i + 8]; sampledType = words[i + 2]; }
            i += count;
        }
        return (format, ints.TryGetValue(sampledType, out uint signed) && signed == 0, images);
    }

    private static bool SampledImageType(byte[] spv, int wantedOp, int wantedSigned)
    {
        var types = new Dictionary<uint, (int Op, int Signed)>(); int images = 0, match = 0;
        for (int i = 5; i * 4 < spv.Length;)
        {
            uint w0 = BitConverter.ToUInt32(spv, i * 4); int op = (int)(w0 & 0xffff), n = (int)(w0 >> 16);
            if (n == 0 || (i + n) * 4 > spv.Length) throw new InvalidDataException("invalid SPIR-V instruction");
            if (op == 21) types[BitConverter.ToUInt32(spv, (i + 1) * 4)] = (21, (int)BitConverter.ToUInt32(spv, (i + 3) * 4));
            if (op == 22) types[BitConverter.ToUInt32(spv, (i + 1) * 4)] = (22, -1);
            if (op == 25) { images++; if (types.TryGetValue(BitConverter.ToUInt32(spv, (i + 2) * 4), out var t) && t.Op == wantedOp && t.Signed == wantedSigned) match++; }
            i += n;
        }
        return images == 1 && match == 1;
    }

    // 原创合成 Maxwell CS：R0 = c0[0x310]（存储缓冲地址），R4 = R5 = 0，SULD.D.B32 R2, [R4]（二维、图像句柄 c2 字 74，按位读），STG [R0], R2。
    //   SULD.D 的字段来自 InstSuldD（目的 0..7、坐标 8..15、谓词 16..18、大小 20..22 = B32、目的谓词 30..32、维度 33..35 = 2D、句柄 36..48）。
    private static byte[] ComputeRawImageLoadGuest()
    {
        ulong[] ops = { 0xEF9500310007FF00UL, 0x1C0000000007FF04UL, 0x1C0000000007FF05UL, 0xEB1804A7C0470402UL, 0xEEDC200000070002UL, Exit };
        byte[] code = new byte[((ops.Length + 2) / 3) * 32];
        for (int i = 0; i < ops.Length; i++)
            BinaryPrimitives.WriteUInt64LittleEndian(code.AsSpan((i / 3 * 4 + i % 3 + 1) * 8), ops[i]);
        return code;
    }
    // SULD / SUST（按分量，Rgba）：InstTable 0xEB0/0xEB2 顶层模式；Dest 0..7、SrcA 8..15、谓词 16..18、Rgba 20..23、
    //   目的谓词 30..32、Dim 33..35（3 = 2D）、句柄 36..48。源：坐标 R0/R1、数据 R4..R7，二维图像句柄 72（槽 0）。
    private static ulong SuldRgba(int dest, int srcA, int tid, int dim = 3) =>
        0xEB08000000000000UL | ((ulong)tid << 36) | ((ulong)dim << 33) | (7UL << 30) | (0xFUL << 20) | (7UL << 16) | ((ulong)srcA << 8) | (uint)dest;
    private static ulong SustRgba(int src, int srcA, int tid, int dim = 3) =>
        0xEB28000000000000UL | ((ulong)tid << 36) | ((ulong)dim << 33) | (0xFUL << 20) | (7UL << 16) | ((ulong)srcA << 8) | (uint)src;
    private static byte[] ComputeImageLoadStoreGuest() => ComputeOps(
        Fadd32i(0, 0f), Fadd32i(1, 0f), SuldRgba(4, 0, 72), Fadd32i(0, 0f), Fadd32i(1, 0f), SustRgba(4, 0, 72));
    // OpVectorShuffle 结果分量恰为 [2,1,0,3] 的条数（R/B 互换）。
    // 计算着色器 SPIR-V 的子组事实：原生子组运算（OpGroupNonUniform* 333–366）+ 车道号 / 车道掩码输入（BuiltIn 41、4416–4420）的条数，OpControlBarrier 用到的执行范围（2 工作组、3 子组）
    private static (int native, SortedSet<uint> scopes) WarpFacts(byte[] result)
    {
        using JsonDocument doc = ParseResult(result);
        uint[] w = MemoryMarshal.Cast<byte, uint>(doc.RootElement.GetProperty("content").GetProperty("stages")[0].GetProperty("spirv").GetBytesFromBase64()).ToArray();
        var consts = new Dictionary<uint, uint>();
        int native = 0;
        var scopeIds = new List<uint>();
        for (int i = 5; i < w.Length && (w[i] >> 16) != 0; i += (int)(w[i] >> 16))
        {
            uint op = w[i] & 0xffff, wc = w[i] >> 16;
            if (op == 43 && wc == 4) consts[w[i + 2]] = w[i + 3];
            if (op >= 333 && op <= 366) native++;
            if (op == 71 && wc >= 4 && w[i + 2] == 11 && (w[i + 3] == 41 || (w[i + 3] >= 4416 && w[i + 3] <= 4420))) native++;
            if (op == 224) scopeIds.Add(w[i + 1]);
        }
        return (native, new SortedSet<uint>(scopeIds.Select(id => consts.TryGetValue(id, out uint v) ? v : uint.MaxValue)));
    }

    private static int CountRbSwapShuffles(byte[] spv)
    {
        uint[] w = MemoryMarshal.Cast<byte, uint>(spv.AsSpan()).ToArray();
        int n = 0;
        for (int i = 5; i < w.Length;)
        {
            int count = (int)(w[i] >> 16), op = (int)(w[i] & 0xffff);
            if (count == 0 || i + count > w.Length) throw new InvalidDataException("invalid SPIR-V instruction");
            if (op == 79 && count >= 9 && w[i + 5] == 2 && w[i + 6] == 1 && w[i + 7] == 0 && w[i + 8] == 3) n++;
            i += count;
        }
        return n;
    }

    private static byte[] ComputeTextureGuest()
    {
        ulong[] ops = { 0xEF9500310007FF00UL, Fadd32i(4, 0.5f), Fadd32i(5, 0.5f),
            Tex2D(2, 4), 0xEEDC200000070002UL, Exit };
        byte[] code = new byte[((ops.Length + 2) / 3) * 32];
        for (int i = 0; i < ops.Length; i++)
            BinaryPrimitives.WriteUInt64LittleEndian(code.AsSpan((i / 3 * 4 + i % 3 + 1) * 8), ops[i]);
        return code;
    }

    // 两张纹理：TEX 2（红）写 R0-R3、TEX 3（绿）写 R4-R7；R/G 逐通道相加得黄，B/A 直接写常量。
    // 注意 TEX 会覆盖坐标寄存器 R2/R3，所以第二次采样前要重设 UV。
    // NVN 保留纹理池 0 号为 null（引擎也按 id==0 判空），1 号槽被单纹理例占用，双纹理用 2/3 号。
    private static byte[] FsTwoTextures() => Guest(true, new[]
    {
        Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), Tex2D(0, 2, 2),
        Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), Tex2D(4, 2, 3),
        FaddR(0, 0, 4), FaddR(1, 1, 5), Fadd32i(2, 0.0f), Fadd32i(3, 1.0f),
    });
    private const string TwoTextureFacts =
        "[{\"stage\":\"fs\",\"handle\":2,\"cbufSlot\":-1,\"samplerType\":\"2d\",\"format\":\"R8G8B8A8Unorm\",\"isBuffer\":false,\"normalized\":true,\"separate\":false,\"arrayLength\":1}," +
        "{\"stage\":\"fs\",\"handle\":3,\"cbufSlot\":-1,\"samplerType\":\"2d\",\"format\":\"R8G8B8A8Unorm\",\"isBuffer\":false,\"normalized\":true,\"separate\":false,\"arrayLength\":1}]";

    // 从 guest 常量缓冲 c[0] 读两个 32 位字当 R/G：UBO 绑 1.0f/1.0f 时出黄，绑 0 时出黑。
    // 位型与数值两种译法在 1.0f 上都得到 1.0，所以颜色不依赖翻译器选哪种转换。
    private static byte[] FsUniform() => Guest(true, new[]
    {
        Ldc(0, 0x00), Ldc(1, 0x04), Fadd32i(2, 0.0f), Fadd32i(3, 1.0f),
    });

    private static readonly string[] AttributeTypes = { "Float", "Uint", "Sint", "Sscaled", "Uscaled" };
    private static readonly string[] FragmentTypes = { "Float", "Uint", "Sint" };

    private static byte[] ProfileJson(string profileHash = null, uint maxTextures = 64,
        string closure = null, bool transformFeedback = false, bool? vertexStores = null, int computeInvocations = 0, int subgroupSize = 32)
    {
        SupportLayout support = SupportLayout.Compile();
        using var stream = new MemoryStream();
        using (var w = new Utf8JsonWriter(stream))
        {
            w.WriteStartObject();
            w.WriteString("schema", DirectProfile.Schema);
            w.WriteString("profileHash", profileHash ?? "sha256-" + new string('a', 64));
            w.WriteNumber("directABI", 1);
            w.WriteString("translatorClosure", closure ?? DirectBuildIdentity.TranslatorClosure);
            w.WriteString("runtimeCompilerABI", DirectProfile.CompilerAbi);
            w.WriteString("apiVersion", "1.1");
            w.WriteString("spirvVersion", DirectProfile.SpirvVersion);
            w.WriteString("targetEnv", DirectProfile.TargetEnv);
            w.WriteStartObject("supportLayout");
            w.WriteNumber("requiredSize", support.RequiredSize);
            w.WriteNumber("binding", support.Binding);
            w.WriteString("hash", support.Hash);
            w.WriteEndObject();
            w.WriteStartObject("capabilities");
            w.WriteString("vendorName", "synthetic-adreno730");
            w.WriteString("memoryType", "unified");
            bool[] flags =
            {
                false, false, false, false, // frontfacing, vector index, frag output spec, reduce precision
                true, true, true, true, true, true, true, false, false, // astc bc123 bc45 bc67 etc2 3d bgra r4g4 r4g4b4a4
                true, true, true, false, true, false, true, false, false, false, // scaled, snorm, 5bit, sparse, blend adv, interlock, ordering, gs, gs passthrough, gs occ query
                transformFeedback, true, false, true, true, true, true, true, true, // tf, image load, layer tess, mismatching view, cubemap, nonconst offset, quads, separate sampler, ballot
                false, false, false, true, true, true, false, false, true, true, false, // barrier, f64, nonuniform, gather offsets, shadow lod, vertex stores, viewport index tess, viewport mask, swizzle, indirect, depth clip
                false, // s2aVertexPull
            };
            string[] keys =
            {
                "hasFrontFacingBug", "hasVectorIndexingBug", "needsFragmentOutputSpecialization", "reduceShaderPrecision",
                "supportsAstcCompression", "supportsBc123Compression", "supportsBc45Compression", "supportsBc67Compression",
                "supportsEtc2Compression", "supports3DTextureCompression", "supportsBgraFormat", "supportsR4G4Format",
                "supportsR4G4B4A4Format", "supportsScaledVertexFormats", "supportsSnormBufferTextureFormat",
                "supports5BitComponentFormat", "supportsSparseBuffer", "supportsBlendEquationAdvanced",
                "supportsFragmentShaderInterlock", "supportsFragmentShaderOrderingIntel", "supportsGeometryShader",
                "supportsGeometryShaderPassthrough", "supportsGeometryShaderOcclusionQuery", "supportsTransformFeedback", "supportsImageLoadFormatted",
                "supportsLayerVertexTessellation", "supportsMismatchingViewFormat", "supportsCubemapView",
                "supportsNonConstantTextureOffset", "supportsQuads", "supportsSeparateSampler", "supportsShaderBallot",
                "supportsShaderBarrierDivergence", "supportsShaderFloat64", "supportsShaderNonUniformIndexing",
                "supportsTextureGatherOffsets", "supportsTextureShadowLod", "supportsVertexStoreAndAtomics",
                "supportsViewportIndexVertexTessellation", "supportsViewportMask", "supportsViewportSwizzle",
                "supportsIndirectParameters", "supportsDepthClipControl", "s2aVertexPull",
            };
            if (vertexStores != null) flags[Array.IndexOf(keys, "supportsVertexStoreAndAtomics")] = vertexStores.Value;
            for (int i = 0; i < keys.Length; i++) w.WriteBoolean(keys[i], flags[i]);
            if (computeInvocations > 0) w.WriteNumber("s2aMaximumComputeWorkGroupInvocations", computeInvocations);   // 同 DirectProfileComposer：只在放不下 32×32 时写
            w.WriteNumber("uniformBufferSetIndex", 0);
            w.WriteNumber("storageBufferSetIndex", 1);
            w.WriteNumber("textureSetIndex", 2);
            w.WriteNumber("imageSetIndex", 3);
            w.WriteNumber("extraSetBaseIndex", 4);
            w.WriteNumber("maximumExtraSets", 0);
            w.WriteNumber("maximumUniformBuffersPerStage", 18);
            w.WriteNumber("maximumStorageBuffersPerStage", 16);
            w.WriteNumber("maximumTexturesPerStage", maxTextures);
            w.WriteNumber("maximumImagesPerStage", 16);
            w.WriteNumber("maximumComputeSharedMemorySize", 32768);
            w.WriteNumber("maximumSupportedAnisotropy", 16);
            w.WriteNumber("shaderSubgroupSize", subgroupSize);
            w.WriteNumber("storageBufferOffsetAlignment", 16);
            w.WriteNumber("textureBufferOffsetAlignment", 16);
            w.WriteNumber("gatherBiasPrecision", 0);
            w.WriteNumber("maximumGpuMemory", 0);
            w.WriteEndObject();
            w.WriteEndObject();
        }
        return stream.ToArray();
    }

    // 真机 Adreno 730 的实测形态用于合成测试（值是可解释的合成输入，不是从设备读的；真机同字节
    // 比对由 CLI profile 与设备日志的 caps 完成）。geometry/interlock 用来证明"硬件支持 ≠ enabled"。
    // C1：在 CapsJson 的稳定输出里插 descriptorIndexing 对象（不改 CapsJson 签名，基线测试要能原样编译）。
    // enabled=false 时全部七位为 false；enabled=true 时按 storage 参数造「四位齐」或「缺存储位」。
    private static byte[] CapsJsonWithDescriptorIndexing(bool enabled, bool storage)
    {
        string text = Encoding.UTF8.GetString(CapsJson());
        string objectText = "\"descriptorIndexing\":{\"enabled\":" + (enabled ? "true" : "false") +
            ",\"runtimeArray\":" + (enabled ? "true" : "false") +
            ",\"partiallyBound\":" + (enabled ? "true" : "false") +
            ",\"sampledImageArrayNonUniformIndexing\":" + (enabled ? "true" : "false") +
            ",\"storageImageArrayNonUniformIndexing\":" + (enabled && storage ? "true" : "false") +
            ",\"variableDescriptorCount\":false,\"sampledImageUpdateAfterBind\":false},";
        text = text.Replace("\"formats\":", objectText + "\"formats\":", StringComparison.Ordinal);
        return Encoding.UTF8.GetBytes(text);
    }

    // C1：造一段最小 SPIR-V（头 + 能力 / 扩展前导段 + OpMemoryModel），只给能力核对用。
    private static uint[] SpvDescriptorIndexing(bool ext, bool shaderNonUniform, bool sampled, bool storage)
    {
        var words = new List<uint> { 0x07230203, 0x00010300, 0, 1, 0 };
        words.Add((2u << 16) | 17); words.Add(1);   // OpCapability Shader
        if (ext)
        {
            const string name = "SPV_EXT_descriptor_indexing";
            int count = (name.Length + 1 + 3) / 4;
            words.Add(((uint)count + 1) << 16 | 10);   // OpExtension
            uint word = 0;
            for (int i = 0; i <= count * 4; i++)
            {
                byte b = i < name.Length ? (byte)name[i] : (byte)0;
                word |= (uint)b << ((i % 4) * 8);
                if (i % 4 == 3) { words.Add(word); word = 0; }
            }
        }
        void Cap(uint cap) { words.Add((2u << 16) | 17); words.Add(cap); }
        if (shaderNonUniform) Cap(5301);
        if (sampled) Cap(5307);
        if (storage) Cap(5309);
        words.Add((3u << 16) | 14); words.Add(0); words.Add(1);   // OpMemoryModel Logical GLSL450
        return words.ToArray();
    }

    private static byte[] CapsJson(bool geometry = false, bool interlock = false, uint sampledImages = 64,
        string schema = null, string duplicateField = null, bool gsOccQuery = false, ulong deviceLocalBytes = 12884901888UL,
        uint storageBuffers = 4)
    {
        using var stream = new MemoryStream();
        using (var w = new Utf8JsonWriter(stream))
        {
            w.WriteStartObject();
            w.WriteString("schema", schema ?? DirectDeviceCaps.Schema);
            if (duplicateField != null) w.WriteString(duplicateField, "duplicate");
            w.WriteString("apiVersion", "1.1.128");
            w.WriteNumber("driverVersion", 2150002783);
            w.WriteNumber("vendorId", 20803);
            w.WriteNumber("deviceId", 117637122);
            w.WriteNumber("deviceType", 2);
            w.WriteString("deviceName", "Adreno (TM) 730");
            w.WriteString("driverName", "Adreno (TM) 730");
            w.WriteStartObject("limits");
            w.WriteNumber("maxPerStageDescriptorSamplers", 16);
            w.WriteNumber("maxPerStageDescriptorSampledImages", sampledImages);
            w.WriteNumber("maxPerStageDescriptorUniformBuffers", 12);
            w.WriteNumber("maxPerStageDescriptorStorageBuffers", storageBuffers);
            w.WriteNumber("maxPerStageDescriptorStorageImages", 4);
            w.WriteNumber("maxUniformBufferRange", 65536);
            w.WriteNumber("maxStorageBufferRange", 134217728);
            w.WriteNumber("maxComputeSharedMemorySize", 32768);
            w.WriteNumber("maxComputeWorkGroupInvocations", 1024);
            w.WriteNumber("maxSamplerAnisotropy", 16.0);
            w.WriteNumber("minUniformBufferOffsetAlignment", 16);
            w.WriteNumber("minStorageBufferOffsetAlignment", 16);
            w.WriteNumber("minTexelBufferOffsetAlignment", 16);
            w.WriteNumber("subgroupSize", 64);
            w.WriteEndObject();
            w.WriteStartObject("features");
            w.WriteBoolean("geometryShader", geometry);
            // #1456 capprobe 能力位是独立设备事实（9000：硬件 GS 有、判定不通过 → 位假）。
            w.WriteBoolean("geometryShaderOcclusionQuery", gsOccQuery);
            w.WriteBoolean("tessellationShader", false);
            w.WriteBoolean("imageCubeArray", true);
            w.WriteBoolean("shaderFloat64", false);
            w.WriteBoolean("shaderInt64", false);
            w.WriteBoolean("fragmentStoresAndAtomics", true);
            w.WriteBoolean("vertexPipelineStoresAndAtomics", true);
            w.WriteBoolean("textureCompressionASTC_LDR", true);
            w.WriteBoolean("textureCompressionBC", true);
            w.WriteBoolean("textureCompressionETC2", true);
            w.WriteBoolean("shaderStorageImageExtendedFormats", true);
            w.WriteBoolean("independentBlend", true);
            w.WriteBoolean("depthClamp", false);
            w.WriteBoolean("multiViewport", false);
            w.WriteBoolean("samplerAnisotropy", true);
            w.WriteBoolean("shaderImageGatherExtended", true);
            w.WriteBoolean("shaderStorageImageReadWithoutFormat", true);
            w.WriteEndObject();
            w.WriteStartObject("formats");
            w.WriteBoolean("bc123", true);
            w.WriteBoolean("bc45", true);
            w.WriteBoolean("bc67", true);
            w.WriteBoolean("etc2", true);
            w.WriteBoolean("astc", true);
            w.WriteBoolean("fiveBit", true);
            w.WriteBoolean("r4g4b4a4", true);
            w.WriteBoolean("scaledVertex", true);
            w.WriteEndObject();
            w.WriteStartObject("memory");
            w.WriteNumber("deviceLocalBytes", deviceLocalBytes);
            w.WriteNumber("heapCount", 1);
            w.WriteNumber("memoryTypeCount", 3);
            w.WriteBoolean("deviceLocalHostVisible", true);
            w.WriteEndObject();
            w.WriteStartArray("enabledExtensions");
            w.WriteStringValue("VK_KHR_swapchain");
            w.WriteStringValue("VK_EXT_swapchain_maintenance1");
            if (interlock) w.WriteStringValue("VK_EXT_fragment_shader_interlock");
            w.WriteEndArray();
            w.WriteNumber("subgroupSize", 64);
            w.WriteEndObject();
        }
        return stream.ToArray();
    }

    private static byte[] RequestJson(byte[] profile, string kind, ulong session, ulong generation, string requestId,
        byte[] vs = null, byte[] fs = null, byte[] cs = null, string fragmentType = "Float",
        string textureFacts = null, bool transformFeedback = false, uint localSize = 1,
        byte[] overrideCode = null, int controlX = -1, uint fsCbUse = 0, string closure = null,
        string textureBufferLengths = null, uint csCbUse = 0, uint sharedBytes = 0, string[] attributeTypes = null,
        bool linked = false, byte[] vsControl = null, string stageTextureBufferLengths = null,
        uint vsCbUse = 0)
    {
        using var stream = new MemoryStream();
        using (var w = new Utf8JsonWriter(stream))
        {
            w.WriteStartObject();
            w.WriteString("schema", DirectShaderCompiler.RequestSchema);
            if (linked) w.WriteBoolean("requiresLinkedVaryingInterface", true);
            w.WriteNumber("session", session);
            w.WriteNumber("generation", generation);
            w.WriteString("requestId", requestId);
            w.WriteNumber("directABI", 1);
            w.WriteString("translatorClosure", closure ?? DirectBuildIdentity.TranslatorClosure);
            w.WriteString("runtimeCompilerABI", DirectProfile.CompilerAbi);
            w.WriteNumber("sourceParserVersion", 1);
            w.WritePropertyName("profile"); w.WriteRawValue(profile);
            w.WriteStartObject("program");
            w.WriteString("kind", kind);
            w.WriteStartArray("stages");
            if (kind == "graphics")
            {
                WriteStage(w, "vs", overrideCode ?? vs, vsCbUse, vsControl);
                if (fs != null || overrideCode != null) WriteStage(w, "fs", overrideCode ?? fs, fsCbUse);   // fs 不给 = 只有顶点阶段的程序
            }
            else
            {
                byte[] control = new byte[0x800];
                uint cx = controlX < 0 ? localSize : (uint)controlX;
                BinaryPrimitives.WriteUInt32LittleEndian(control.AsSpan(0x748), cx);
                BinaryPrimitives.WriteUInt32LittleEndian(control.AsSpan(0x74C), 1);
                BinaryPrimitives.WriteUInt32LittleEndian(control.AsSpan(0x750), 1);
                BinaryPrimitives.WriteUInt32LittleEndian(control.AsSpan(0x754), sharedBytes);
                // 让 controlX=0 明确产生非法控制段；其它情况如实填写。
                WriteStage(w, "cs", overrideCode ?? cs, csCbUse, control);
            }
            w.WriteEndArray();
            if (kind == "graphics")
            {
                w.WriteStartObject("graphicsState");
                w.WriteBoolean("earlyZForce", false);
                w.WriteString("topology", "Triangles");
                w.WriteBoolean("tessCw", false);
                w.WriteString("tessPatchType", "Triangles");
                w.WriteString("tessSpacing", "EqualSpacing");
                w.WriteBoolean("alphaToCoverageEnable", false);
                w.WriteBoolean("alphaToCoverageDitherEnable", false);
                w.WriteBoolean("viewportTransformDisable", false);
                w.WriteBoolean("depthMode", false);
                w.WriteBoolean("programPointSizeEnable", false);
                w.WriteNumber("pointSize", 1);
                w.WriteString("alphaTestCompare", "Always");
                w.WriteNumber("alphaTestReference", 0);
                w.WriteStartArray("attributeTypes");
                for (int i = 0; i < 32; i++) w.WriteStringValue(attributeTypes != null && i < attributeTypes.Length ? attributeTypes[i] : AttributeTypes[0]);
                w.WriteEndArray();
                w.WriteBoolean("hasConstantBufferDrawParameters", false);
                w.WriteStartArray("fragmentOutputTypes");
                for (int i = 0; i < 8; i++) w.WriteStringValue(i == 0 ? fragmentType : "Float");
                w.WriteEndArray();
                w.WriteBoolean("dualSourceBlendEnable", false);
                w.WriteBoolean("yNegateEnabled", false);
                w.WriteBoolean("originUpperLeft", true);
                w.WriteBoolean("halvePrimitiveId", false);
                w.WriteBoolean("hasUnalignedStorageBuffer", false);
                w.WriteEndObject();
            }
            else
            {
                w.WriteStartObject("computeState");
                w.WriteStartArray("localSize");
                w.WriteNumberValue(localSize); w.WriteNumberValue(1); w.WriteNumberValue(1);
                w.WriteEndArray();
                w.WriteNumber("localMemoryBytes", 0);
                w.WriteNumber("sharedMemoryBytes", (sharedBytes + 15) / 16 * 16);
                w.WriteBoolean("hasUnalignedStorageBuffer", false);
                w.WriteEndObject();
            }
            if (textureFacts == null) { w.WriteStartArray("textures"); w.WriteEndArray(); }
            else { w.WritePropertyName("textures"); w.WriteRawValue(textureFacts); }
            if (textureBufferLengths != null)
            {
                w.WritePropertyName("textureBufferLengths");
                w.WriteRawValue(textureBufferLengths);
            }
            if (stageTextureBufferLengths != null)
            {
                w.WritePropertyName("stageTextureBufferLengths");
                w.WriteRawValue(stageTextureBufferLengths);
            }
            w.WriteNumber("samplerArrayLength", 8);
            w.WriteNumber("textureArrayLength", 64);
            w.WriteBoolean("transformFeedbackEnabled", transformFeedback);
            w.WriteEndObject();
            w.WriteEndObject();
        }
        return stream.ToArray();
    }

    private static void WriteStage(Utf8JsonWriter w, string stage, byte[] code, uint cbUse, byte[] control = null)
    {
        w.WriteStartObject();
        w.WriteString("stage", stage);
        w.WriteBase64String("code", code);
        w.WriteBase64String("control", control ?? new byte[0x800]);
        w.WriteBase64String("c1", Array.Empty<byte>());
        w.WriteNumber("constantBufferUse", cbUse);
        w.WriteEndObject();
    }

    // DirectAdvancedBlend 改写出的片元：从最后一个 OpReturn 往回找「读回输出 0」那条 OpLoad，到 OpReturn 前那条写回为止逐条解释。
    //   只认改写会插入的指令；输出 0 的读回给 src，快照取纹素给 dst，FragCoord 给 (0.5, 0.5, 0, 1)。认不出的指令返回 null
    private static float[] AdvInterpret(byte[] spv, float[] src, float[] dst)
    {
        if (spv == null) return null;
        uint[] w = new uint[spv.Length / 4]; Buffer.BlockCopy(spv, 0, w, 0, spv.Length);
        var ins = new List<(int at, uint op, int n)>();
        for (int i = 5; i < w.Length;) { int n = (int)(w[i] >> 16); if (n == 0) return null; ins.Add((i, w[i] & 0xffff, n)); i += n; }
        var val = new Dictionary<uint, object>();
        uint glsl = 0;
        foreach (var x in ins)
        {
            if (x.op == 43 && x.n == 4) val[w[x.at + 2]] = BitConverter.UInt32BitsToSingle(w[x.at + 3]);   // OpConstant（int 0 也当 0f，只作 Lod）
            if (x.op == 11) glsl = w[x.at + 1];
        }
        int ret = ins.FindLastIndex(x => x.op == 253);
        if (ret < 1 || ins[ret - 1].op != 62) return null;
        uint outVar = w[ins[ret - 1].at + 1];
        int start = ins.FindLastIndex(ret, x => x.op == 61 && w[x.at + 3] == outVar);
        if (start < 0) return null;
        float S(uint id) => (float)val[id];
        for (int k = start; k < ret; k++)
        {
            var (at, op, n) = ins[k];
            uint r = n > 2 ? w[at + 2] : 0;
            switch (op)
            {
                case 61: val[r] = w[at + 3] == outVar ? (object)(float[])src.Clone() : new float[] { 0.5f, 0.5f, 0f, 1f }; break;   // OpLoad：输出 0 / FragCoord / 快照（快照取到的值不用）
                case 79: case 110: case 100: val[r] = 0f; break;                                    // OpVectorShuffle / OpConvertFToS / OpImage：坐标、图像，不参与结果
                case 95: val[r] = (float[])dst.Clone(); break;                                       // OpImageFetch：目标色
                case 81: val[r] = ((float[])val[w[at + 3]])[w[at + 4]]; break;                       // OpCompositeExtract
                case 129: val[r] = S(w[at + 3]) + S(w[at + 4]); break;
                case 131: val[r] = S(w[at + 3]) - S(w[at + 4]); break;
                case 133: val[r] = S(w[at + 3]) * S(w[at + 4]); break;
                case 136: val[r] = S(w[at + 3]) / S(w[at + 4]); break;
                case 184: val[r] = S(w[at + 3]) < S(w[at + 4]); break;
                case 186: val[r] = S(w[at + 3]) > S(w[at + 4]); break;
                case 188: val[r] = S(w[at + 3]) <= S(w[at + 4]); break;
                case 190: val[r] = S(w[at + 3]) >= S(w[at + 4]); break;
                case 167: val[r] = (bool)val[w[at + 3]] && (bool)val[w[at + 4]]; break;
                case 169: val[r] = (bool)val[w[at + 3]] ? val[w[at + 4]] : val[w[at + 5]]; break;
                case 12:
                    if (w[at + 3] != glsl) return null;
                    val[r] = w[at + 4] switch
                    {
                        4 => MathF.Abs(S(w[at + 5])),
                        31 => MathF.Sqrt(S(w[at + 5])),
                        37 => MathF.Min(S(w[at + 5]), S(w[at + 6])),
                        40 => MathF.Max(S(w[at + 5]), S(w[at + 6])),
                        _ => float.NaN,
                    };
                    break;
                case 80: val[r] = new[] { S(w[at + 3]), S(w[at + 4]), S(w[at + 5]), S(w[at + 6]) }; break;   // OpCompositeConstruct
                case 62: if (w[at + 1] == outVar) return (float[])val[w[at + 2]]; return null;       // OpStore 输出 0：结果
                default: return null;
            }
        }
        return null;
    }

    private static JsonDocument ParseResult(byte[] result) => JsonDocument.Parse(result);

    private static byte[] Content(JsonDocument document)
    {
        using var stream = new MemoryStream();
        using (var w = new Utf8JsonWriter(stream)) document.RootElement.GetProperty("content").WriteTo(w);
        return stream.ToArray();
    }

    [ThreadStatic]
    private static byte[] _emitted;

    [UnmanagedCallersOnly]
    private static int Emit(nint sink, DirectBytes result)
    {
        if (sink != 0 || result.Data == 0 || result.Bytes == 0) return -1;
        _emitted = new ReadOnlySpan<byte>((void*)result.Data, checked((int)result.Bytes)).ToArray();
        return 0;
    }

    private static void CheckNativeParallel(byte[] graphicsRequest, byte[] computeRequest)
    {
        byte[][] requests = { graphicsRequest, computeRequest };
        byte[][] expected = requests.Select(request => DirectShaderCompiler.Compile(request)).ToArray();
        using var start = new Barrier(requests.Length);
        var failures = new string[requests.Length];
        var threads = new Thread[requests.Length];
        for (int index = 0; index < requests.Length; index++)
        {
            int lane = index;
            threads[lane] = new Thread(() =>
            {
                try
                {
                    var entry = (delegate* unmanaged<ulong, ulong, DirectBytes, nint, nint, int>)&DirectCompileNative.Compile;
                    var emit = (delegate* unmanaged<nint, DirectBytes, int>)&Emit;
                    byte[] request = requests[lane];
                    for (int attempt = 0; attempt < 16; attempt++)
                    {
                        if (!start.SignalAndWait(TimeSpan.FromSeconds(5)))
                        {
                            failures[lane] = $"lane {lane} could not enter compile round {attempt}";
                            return;
                        }
                        _emitted = null;
                        int rc;
                        fixed (byte* requestData = request)
                            rc = entry((ulong)lane + 1, 1,
                                new DirectBytes { Data = (nint)requestData, Bytes = (ulong)request.Length }, (nint)emit, 0);
                        if (rc != 0 || _emitted == null || !_emitted.SequenceEqual(expected[lane]))
                        {
                            failures[lane] = $"lane {lane} round {attempt} returned rc={rc} or different result";
                            return;
                        }
                    }
                }
                catch (Exception error)
                {
                    failures[lane] = $"lane {lane} failed: {error}";
                }
            }, 64 << 20);
            threads[lane].Start();
        }
        foreach (Thread thread in threads) thread.Join();
        Check(failures.All(failure => failure == null),
            "unmanaged provider returns both reference results across 16 parallel rounds " + string.Join(" ", failures));
    }

    private static void Main(string[] args)
    {
        string sampledSpvDir = args.Length == 2 && args[0] == "--emit-sampled" ? Path.GetFullPath(args[1]) : null;
        if (sampledSpvDir != null) Directory.CreateDirectory(sampledSpvDir);
        // GPU oracle: transform the exact reference shader with production code.
        if (args.Length == 4 && args[0] == "--spill-spirv")
        {
            try
            {
                int limit = int.Parse(args[3]);
                var spillResult = DirectSharedSpill.Rewrite(File.ReadAllBytes(args[1]), limit, 0, 1);
                if (spillResult == null) throw new DirectCompileException("UNSUPPORTED_PROGRAM", "fixture did not require a spill");
                // 重新解析产物，不能只信选择器自己的 remaining 账本：留在 Workgroup 的数组必须真的不超过设备上限。
                int measured = DirectSharedSpill.WorkgroupBytes(spillResult.Spirv);
                if (measured < 0 || measured != spillResult.RemainingSharedBytes || measured > limit)
                    throw new DirectCompileException("RESOURCE_LIMIT", $"spill retained workgroup bytes {measured}, reported {spillResult.RemainingSharedBytes}, limit {limit}");
                File.WriteAllBytes(args[2], spillResult.Spirv);
                Console.WriteLine($"spill bytes/group={spillResult.BytesPerGroup} remaining={spillResult.RemainingSharedBytes} measured={measured} set={spillResult.Set} binding={spillResult.Binding}");
                return;
            }
            catch (DirectCompileException e) { Console.Error.WriteLine($"{e.Code}: {e.Message}"); Environment.Exit(1); }
        }
        byte[] profile = ProfileJson();
        using (JsonDocument profileDoc = JsonDocument.Parse(profile))
        {
            var limits = DirectProfile.Parse(profileDoc.RootElement, "spill-profile");
            Check(limits.Caps.MaximumComputeSharedMemorySize == 32768 && limits.TranslationCaps.MaximumComputeSharedMemorySize == 49152,
                  "spill keeps physical 32 KiB separate from translation 48 KiB");
        }
        using (JsonDocument largeProfileDoc = JsonDocument.Parse(Encoding.UTF8.GetString(profile).Replace("\"maximumComputeSharedMemorySize\":32768", "\"maximumComputeSharedMemorySize\":65536")))
        {
            var limits = DirectProfile.Parse(largeProfileDoc.RootElement, "large-spill-profile");
            Check(limits.Caps.MaximumComputeSharedMemorySize == 65536 && limits.TranslationCaps.MaximumComputeSharedMemorySize == 65536,
                  "translation limit preserves devices above 48 KiB");
        }
        byte[] vs = Guest(false, new[] { Ast(0) });
        byte[] fs = Guest(true, new[] { Ald(0) }, new[] { 0 });
        byte[] cs = ComputeGuest();

        if (args.Length == 1 && args[0] == "--native-parallel")
        {
            CheckNativeParallel(RequestJson(profile, "graphics", 1, 1, "parallel-graphics", vs, fs),
                RequestJson(profile, "compute", 2, 1, "parallel-compute", cs: cs));
            Console.WriteLine($"direct-compiler native parallel: {_checks} checks, {_failures} failures");
            Environment.ExitCode = _failures == 0 ? 0 : 1;
            return;
        }

        // 端到端：真编译器（DirectShaderCompiler.Compile）编一段读两个输入分量、做 FMNMX.MIN / MAX 的片元程序（读输入免得被常量折叠），
        // 出来的片元 SPIR-V 必须有 GLSL NMin + NMax、没有 FMin / FMax（共用翻译器的 Clamp / Maximum / Minimum 若回到 F 版，这一项必红）。
        {
            using JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "nan-minmax",
                Guest(false, new[] { Ald4(0), Ast4Pos(0) }),
                Guest(true, new[] { Ald(0, 0, 4), Ald(0, 1, 5), FmnmxR(0, 4, 5, false), FmnmxR(1, 4, 5, true), Fadd32i(2, 0f), Fadd32i(3, 1f) }, new[] { 0 }))));
            byte[] spv = doc.RootElement.GetProperty("content").GetProperty("stages")[1].GetProperty("spirv").GetBytesFromBase64();
            var ops = new List<uint>(); var glsl = new HashSet<uint>();
            for (int i = 5; i < spv.Length / 4;)
            {
                uint head = BinaryPrimitives.ReadUInt32LittleEndian(spv.AsSpan(i * 4)); int n = (int)(head >> 16); if (n == 0) break;
                if ((head & 0xffff) == 11 && Encoding.ASCII.GetString(spv, (i + 2) * 4, (n - 2) * 4).TrimEnd('\0') == "GLSL.std.450") glsl.Add(BinaryPrimitives.ReadUInt32LittleEndian(spv.AsSpan((i + 1) * 4)));
                if ((head & 0xffff) == 12 && glsl.Contains(BinaryPrimitives.ReadUInt32LittleEndian(spv.AsSpan((i + 3) * 4)))) ops.Add(BinaryPrimitives.ReadUInt32LittleEndian(spv.AsSpan((i + 4) * 4)));
                i += n;
            }
            Check(ops.Contains(79) && ops.Contains(80) && !ops.Contains(37) && !ops.Contains(40),
                  "real compile: FMNMX emits GLSL NMin / NMax, no FMin / FMax (GLSL ops " + string.Join(",", ops) + ")");
        }

        // #2750：Maxwell 64 位归约 RED.E.ADD.U64 不再拒编。LDC.64 R0:R1 = c0[0x510]（片元存储缓冲 0 地址）、
        //   RED.E.ADD.U64 [R0:R1], R2:R3，两字落到存储缓冲的两个 32 位 OpAtomicIAdd。
        {
            ulong ldc64 = 0xEF9500000007FF00UL | (0x510UL << 20);
            ulong red64 = 0xEBF8000000000000UL | (7UL << 16) | (2UL << 20) | 2UL | (1UL << 48);
            byte[] fsRed64 = Guest(true, new[] { ldc64, red64, Fadd32i(0, 1f), Fadd32i(1, 0f), Fadd32i(2, 0f), Fadd32i(3, 1f) });
            try
            {
                using JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "red-u64",
                    Guest(false, new[] { Ald4(0), Ast4Pos(0) }), fsRed64, fsCbUse: 1)));
                byte[] spv = doc.RootElement.GetProperty("content").GetProperty("stages")[1].GetProperty("spirv").GetBytesFromBase64();
                uint[] words = MemoryMarshal.Cast<byte, uint>(spv).ToArray();
                int addAtomics = 0;
                for (int i = 5; i < words.Length && (words[i] >> 16) != 0; i += (int)(words[i] >> 16))
                    if ((words[i] & 0xffff) == 234) addAtomics++;   // OpAtomicIAdd
                Check(addAtomics == 2, "real compile: Maxwell RED.E.ADD.U64 emits two OpAtomicIAdd, got " + addAtomics);
            }
            catch (Exception e)
            {
                Check(false, "real compile: Maxwell RED.E.ADD.U64 rejected: " + e.Message);
            }
        }

        // Switch 2（NVN2）程序：控制段是 NVN2 的（魔数 0x98761234、版本 0xc9、0xd8 字节）时现编器开 Ampere 前端，答三个 Ampere 查询、计算阶段按 NVN2 控制段核线程组。
        //   机器码按公开编码手写（同 tests/ampere_isa/cases.py：NAK sm70_encode.rs 字段，128 位指令），期望值不跑被测实现就能写出：
        //   片元四条 MOV 立即数写出的位型必须作为常量出现在片元 SPIR-V 里；计算阶段读 c[0] 驱动常量时 c0 布局按控制段字节逐项手算。
        //   负对照：改动前的编译器把这些字节当 Maxwell 解（片元 / 顶点翻不过）、计算阶段按 Switch 1 控制段要 ≥ 0x758 字节（MISSING_FACT）
        {
            static byte[] A(params UInt128[] ins)
            {
                var b = new List<byte>();
                foreach (UInt128 i in ins) { var w = new byte[16]; BinaryPrimitives.WriteUInt128LittleEndian(w, i); b.AddRange(w); }
                return b.ToArray();
            }
            // 守卫 PT（12..15）、停 1 拍、不设读写屏障（同 cases.py inst）
            static UInt128 Ins(uint op12, params (int lo, ulong val)[] f)
            {
                UInt128 v = (UInt128)op12 | (UInt128)7u << 12 | (UInt128)1u << 105 | (UInt128)7u << 110 | (UInt128)7u << 113;
                foreach (var (lo, val) in f) v |= (UInt128)val << lo;
                return v;
            }
            static UInt128 Movi(int rd, uint imm) => Ins(0x002 | 4u << 9, (16, (ulong)rd), (24, 255), (32, imm), (72, 0xf));                  // MOV Rd, imm32
            static UInt128 MovC(int rd, int bank, int word) => Ins(0x002 | 5u << 9, (16, (ulong)rd), (24, 255), (38, (ulong)(4 * word)), (54, (ulong)bank), (72, 0xf));   // MOV Rd, c[bank][4·word]
            UInt128 exit = Ins(0x94d, (87, 7));
            // 代码区 = [SPH 0x80（图形阶段）] + 指令 + EXIT，补齐到 0x80 的倍数；后面接 0x40 字节 c1（+0x40 / +0x44 指它），现编器只能把前 +0x38 字节交翻译器
            static (byte[] code, byte[] ctl, byte[] c1) Nvn2(byte[] sph, byte[] ins, int stage, Action<byte[]> more = null)
            {
                var body = new List<byte>(sph ?? Array.Empty<byte>()); body.AddRange(ins);
                while (body.Count % 0x80 != 0) body.Add(0);
                int ilen = body.Count;
                byte[] c1 = Enumerable.Range(0, 0x40).Select(i => (byte)(0xc0 + i)).ToArray();
                body.AddRange(c1);
                byte[] ctl = new byte[0xd8];
                BinaryPrimitives.WriteUInt32LittleEndian(ctl, 0x98761234u); BinaryPrimitives.WriteUInt32LittleEndian(ctl.AsSpan(4), 0xc9u);
                BinaryPrimitives.WriteUInt32LittleEndian(ctl.AsSpan(0x38), (uint)ilen);
                BinaryPrimitives.WriteUInt32LittleEndian(ctl.AsSpan(0x40), (uint)ilen); BinaryPrimitives.WriteUInt32LittleEndian(ctl.AsSpan(0x44), (uint)(ilen + c1.Length));
                ctl[0x56] = (byte)stage;
                more?.Invoke(ctl);
                return (body.ToArray(), ctl, c1);
            }
            static byte[] Sph(uint word0, bool fragment)
            {
                byte[] h = new byte[0x80]; BinaryPrimitives.WriteUInt32LittleEndian(h, word0);
                if (fragment) BinaryPrimitives.WriteUInt32LittleEndian(h.AsSpan(18 * 4), 0xf);   // 目标 0 的 RGBA 输出
                return h;
            }
            static byte[] Patch(byte[] request, params (int index, byte[] code, byte[] ctl, byte[] c1)[] stages)
            {
                var root = System.Text.Json.Nodes.JsonNode.Parse(request);
                foreach (var (index, code, ctl, c1) in stages)
                {
                    var st = root["program"]["stages"][index];
                    st["code"] = Convert.ToBase64String(code); st["control"] = Convert.ToBase64String(ctl); st["c1"] = Convert.ToBase64String(c1);
                }
                return Encoding.UTF8.GetBytes(root.ToJsonString());
            }
            static string Fail(byte[] request) { try { DirectShaderCompiler.Compile(request); return null; } catch (DirectCompileException e) { return e.Code + ": " + e.Message; } }

            uint[] colors = { 0x3e800000u, 0x3f000000u, 0x3f400000u, 0x3f800000u };   // 0.25 / 0.5 / 0.75 / 1.0
            var vs2 = Nvn2(Sph(1u | 3u << 5 | 1u << 10, false), A(exit), 0);
            var fs2 = Nvn2(Sph(2u | 3u << 5 | 5u << 10, true), A(Movi(0, colors[0]), Movi(1, colors[1]), Movi(2, colors[2]), Movi(3, colors[3]), exit), 1);
            byte[] gfxReq = Patch(RequestJson(profile, "graphics", 1, 1, "nvn2-graphics", vs, fs), (0, vs2.code, vs2.ctl, vs2.c1), (1, fs2.code, fs2.ctl, fs2.c1));
            string gfxFail = Fail(gfxReq);
            Check(gfxFail == null, "NVN2 vs + fs compiles through the Ampere frontend" + (gfxFail == null ? "" : ": " + gfxFail));
            if (gfxFail == null)
            {
                using JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(gfxReq));
                byte[] spv = doc.RootElement.GetProperty("content").GetProperty("stages")[1].GetProperty("spirv").GetBytesFromBase64();
                var consts = new HashSet<uint>();
                for (int i = 5; i < spv.Length / 4;)
                {
                    uint head = BinaryPrimitives.ReadUInt32LittleEndian(spv.AsSpan(i * 4)); int n = (int)(head >> 16); if (n == 0) break;
                    if ((head & 0xffff) == 43 && n == 4) consts.Add(BinaryPrimitives.ReadUInt32LittleEndian(spv.AsSpan((i + 3) * 4)));   // OpConstant 的值
                    i += n;
                }
                Check(colors.All(consts.Contains), "NVN2 fs: the four MOV immediates reach the fragment SPIR-V as constants (" + string.Join(",", colors.Where(c => !consts.Contains(c)).Select(c => c.ToString("x"))) + " missing)");
            }

            // 推常量：片元读 c[26][4]（NVN2 推常量槽 2 = 常量库 24 + 2，nvn2_cmd.h）→ 结果里片元要有一条 uniform 绑定、slot = 26（安卓布局按它映到 NVN_RB_PUSH 槽 2，nvk_shader.c layout_ent）
            {
                var fsPush = Nvn2(Sph(2u | 3u << 5 | 5u << 10, true), A(MovC(0, 26, 1), MovC(1, 26, 1), MovC(2, 26, 1), MovC(3, 26, 1), exit), 1);
                byte[] pushReq = Patch(RequestJson(profile, "graphics", 1, 1, "nvn2-push", vs, fs), (0, vs2.code, vs2.ctl, vs2.c1), (1, fsPush.code, fsPush.ctl, fsPush.c1));
                string pushFail = Fail(pushReq);
                Check(pushFail == null, "NVN2 fs reading push slot 2 (c[26]) compiles" + (pushFail == null ? "" : ": " + pushFail));
                if (pushFail == null)
                {
                    using JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(pushReq));
                    var slots = doc.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray()
                        .Where(b => b.GetProperty("kind").GetString() == "uniform" && b.TryGetProperty("slot", out _))
                        .Select(b => b.GetProperty("stage").GetString() + ":" + b.GetProperty("slot").GetInt32()).ToList();
                    Check(slots.Contains("fs:26"), "NVN2 fs push read: a uniform binding with slot 26 (got " + string.Join(",", slots) + ")");
                }
            }

            // 计算：c[0][0x10] 读驱动常量 → 翻译器问 c0 布局。控制段 +0xb1/+0xb2/+0xb3 = 1/2/3、+0xba = 0x100、+0xa9 = 4（×4 = 16）、+0xb4/+0xb5 = 5/6、+0xaa = 2（×4 = 8）
            //   → 期望 "1,2,3,256,16,5,6,8"（Dsh.cs Nvn2Job nvn2_cs 的同一顺序）；线程组 +0x58 = 64、共享 +0x64 = 0x100
            Action<byte[]> csFacts = c =>
            {
                BinaryPrimitives.WriteUInt32LittleEndian(c.AsSpan(0x58), 64); BinaryPrimitives.WriteUInt32LittleEndian(c.AsSpan(0x5c), 1);
                BinaryPrimitives.WriteUInt32LittleEndian(c.AsSpan(0x60), 1); BinaryPrimitives.WriteUInt32LittleEndian(c.AsSpan(0x64), 0x100);
                c[0xb1] = 1; c[0xb2] = 2; c[0xb3] = 3; BinaryPrimitives.WriteUInt16LittleEndian(c.AsSpan(0xba), 0x100); c[0xa9] = 4; c[0xb4] = 5; c[0xb5] = 6; c[0xaa] = 2;
            };
            var cs2 = Nvn2(null, A(MovC(0, 0, 4), exit), 5, csFacts);
            byte[] csReq = Patch(RequestJson(profile, "compute", 2, 1, "nvn2-compute", cs: cs, localSize: 64, sharedBytes: 0x100), (0, cs2.code, cs2.ctl, cs2.c1));
            string csFail = Fail(csReq);
            Check(csFail == null, "NVN2 compute compiles (control 0xd8 bytes, thread group from +0x58)" + (csFail == null ? "" : ": " + csFail));
            if (csFail == null)
            {
                using JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(csReq));
                var layout = doc.RootElement.GetProperty("content").GetProperty("dependencies").EnumerateArray()
                    .Where(d => d.GetProperty("method").GetString() == "QueryAmpereComputeC0Layout").Select(d => d.GetProperty("value").GetString()).ToArray();
                Check(layout.Length >= 1 && layout.All(v => v == "1,2,3,256,16,5,6,8"), "NVN2 compute c0 layout read from its control (" + string.Join(" | ", layout) + ")");
            }
            var hmmaCode = Enumerable.Range(0, 8).Select(i => MovC(i + 4, 0, i)).ToList();
            hmmaCode.Add(Ins(0x23c, (16, 0), (24, 4), (32, 8), (64, 10), (75, 1)));
            hmmaCode.Add(Ins(0xb82, (16, 12), (24, 255), (38, 0x10), (73, 5)));
            hmmaCode.Add(Ins(0x386, (24, 12), (73, 4), (76, 1)));
            hmmaCode.Add(Ins(0x386, (24, 12), (32, 1), (40, 4), (73, 4), (76, 1)));
            hmmaCode.Add(exit);
            var hmmaStage = Nvn2(null, A(hmmaCode.ToArray()), 5, csFacts);
            byte[] hmmaReq = Patch(RequestJson(profile, "compute", 2, 1, "nvn2-hmma", cs: cs, localSize: 64, sharedBytes: 0x100),
                (0, hmmaStage.code, hmmaStage.ctl, hmmaStage.c1));
            using (JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(hmmaReq)))
            {
                uint[] words = MemoryMarshal.Cast<byte, uint>(doc.RootElement.GetProperty("content")
                    .GetProperty("stages")[0].GetProperty("spirv").GetBytesFromBase64()).ToArray();
                HashSet<uint> unsignedTypes = [], rowTypes = [];
                int loads = 0;
                for (int i = 5; i < words.Length; i += (int)(words[i] >> 16))
                {
                    uint op = words[i] & 0xffff;
                    if (op == 21 && words[i + 2] == 32 && words[i + 3] == 0) unsignedTypes.Add(words[i + 1]);
                    if (op == 23 && words[i + 3] == 4 && unsignedTypes.Contains(words[i + 2])) rowTypes.Add(words[i + 1]);
                    if (op == 61 && rowTypes.Contains(words[i + 1])) loads++;
                }
                Check(loads == 8, $"NVN2 runtime HMMA: expected eight packed row loads, got {loads}");
            }

            // Ampere 的 REDUX / MATCH 在宽于 32 的宿主子组上（Adreno 是 64）：一个子组装两个 warp，第 w 个 warp 在 32w .. 32w + 31 道。
            //   每道读「本 warp 的第 k 道」（读源 = (道号 & 0x60) | k）、活跃掩码取本 warp 那个字，同 SHFL / VOTE 的宽度处理。
            //   修前读物理道 0..31、ballot 只取第 0 字：64 宽机器上每个子组后半个 warp 规约的是前半个 warp 的值（一款大型 3D 游戏测光整片发白）。
            //   期望不跑被测实现就能写出：两条指令各对 32 道逐道交换，共 64 次 → 宿主 32 宽：64 个常量读源、只取 ballot 第 0 字（行为不变）；
            //   宿主 64 / 128 宽：常量读源 0、64 个读源都是 (道号 & ~31) | k，ballot 取到第 0..1 / 0..3 字；宿主 16 宽：具名编译失败。负对照：修前 64 宽 64 个常量读源、只取第 0 字。
            {
                var warpCode = new List<UInt128> { MovC(0, 0, 4), MovC(3, 0, 5) };
                warpCode.Add(Ins(0x3a1, (16, 1), (24, 3), (79, 1)));                         // MATCH.ANY R1, R3
                warpCode.Add(Ins(0x3c4, (16, 4), (24, 0), (78, 3)));                         // REDUX.SUM UR4, R0
                warpCode.Add(Ins(0x002 | 6u << 9, (16, 2), (24, 255), (32, 4), (72, 0xf)));  // MOV R2, UR4
                warpCode.Add(Ins(0xb82, (16, 12), (24, 255), (38, 0x10), (73, 5)));          // R12:R13 = c[0][0x10]（存储槽 0 地址）
                warpCode.Add(Ins(0x386, (24, 12), (32, 1), (73, 4), (76, 1)));               // STG [R12], R1
                warpCode.Add(Ins(0x386, (24, 12), (32, 2), (40, 4), (73, 4), (76, 1)));      // STG [R12 + 4], R2
                warpCode.Add(exit);
                var warpStage = Nvn2(null, A(warpCode.ToArray()), 5, csFacts);
                byte[] WarpReq(int hostLanes) => Patch(RequestJson(ProfileJson(subgroupSize: hostLanes), "compute", 2, 1, "nvn2-warp-" + hostLanes, cs: cs, localSize: 64, sharedBytes: 0x100),
                    (0, warpStage.code, warpStage.ctl, warpStage.c1));
                // 交换读源为常量的个数 / 交换总数 / 读源经过 & ~31（0xffffffe0）的个数 / 从 ballot 结果取到的字号
                (int constIdx, int total, int based, SortedSet<uint> wordsTaken) Shuffles(int hostLanes)
                {
                    using JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(WarpReq(hostLanes)));
                    uint[] words = MemoryMarshal.Cast<byte, uint>(doc.RootElement.GetProperty("content")
                        .GetProperty("stages")[0].GetProperty("spirv").GetBytesFromBase64()).ToArray();
                    HashSet<uint> consts = [], ballots = [], baseIds = [], maskConst = [];
                    SortedSet<uint> taken = [];
                    var orOf = new Dictionary<uint, (uint a, uint b)>();
                    var alias = new Dictionary<uint, uint>();   // OpBitcast / OpCopyObject / 读局部变量的结果 → 源（翻译器经局部变量周转、int / uint 之间转一次）
                    var stored = new Dictionary<uint, uint>();  // 局部变量 → 最近一次存进去的值（这段是直线代码）
                    uint Root(uint id) { while (alias.TryGetValue(id, out uint s)) id = s; return id; }
                    int ci = 0, n = 0, nb = 0;
                    for (int i = 5; i < words.Length; i += (int)(words[i] >> 16))
                    {
                        uint op = words[i] & 0xffff, wc = words[i] >> 16;
                        if (op == 43) { consts.Add(words[i + 2]); if (words[i + 3] == 0xffffffe0u) maskConst.Add(words[i + 2]); }   // OpConstant
                        if (op == 339) ballots.Add(words[i + 2]);                                                                   // OpGroupNonUniformBallot
                        if (op == 81 && wc == 5 && ballots.Contains(words[i + 3])) taken.Add(words[i + 4]);                        // OpCompositeExtract <ballot> w
                        if ((op == 124 || op == 83) && wc == 4) alias[words[i + 2]] = words[i + 3];                                 // OpBitcast / OpCopyObject
                        if (op == 62) stored[words[i + 1]] = words[i + 2];                                                          // OpStore
                        if (op == 61 && wc == 4 && stored.TryGetValue(words[i + 3], out uint sv)) alias[words[i + 2]] = sv;         // OpLoad
                        if (op == 199 && (maskConst.Contains(Root(words[i + 3])) || maskConst.Contains(Root(words[i + 4])))) baseIds.Add(words[i + 2]);   // OpBitwiseAnd x, ~31
                        if (op == 197) orOf[words[i + 2]] = (Root(words[i + 3]), Root(words[i + 4]));                               // OpBitwiseOr
                        if (op == 345 && wc == 6)                                                                                   // OpGroupNonUniformShuffle
                        {
                            n++; uint src = Root(words[i + 5]);
                            if (consts.Contains(src)) ci++;
                            if (baseIds.Contains(src) || orOf.TryGetValue(src, out var o) && (baseIds.Contains(o.a) || baseIds.Contains(o.b))) nb++;   // k = 0 时 | 0 被折掉
                        }
                    }
                    return (ci, n, nb, taken);
                }
                foreach (int lanes in new[] { 32, 64, 128 })
                {
                    var r = Shuffles(lanes);
                    int warps = lanes / 32;
                    bool ok = warps == 1
                        ? r.constIdx == 64 && r.total == 64 && r.based == 0 && r.wordsTaken.SetEquals(new uint[] { 0 })
                        : r.constIdx == 0 && r.total == 64 && r.based == 64 && r.wordsTaken.SetEquals(Enumerable.Range(0, warps).Select(w => (uint)w));
                    Check(ok, $"REDUX / MATCH on a {lanes}-lane host: " + (warps == 1 ? "64 shuffles from constant lanes, ballot word 0 only (as before)" : $"every shuffle reads lane (host lane & ~31) | k, active mask from words 0..{warps - 1}")
                        + $" (constant sources {r.constIdx}, total {r.total}, warp-based {r.based}, ballot words {string.Join(",", r.wordsTaken)})");
                }
                // #2918：宿主 16 宽（天玑 Mali）。计算着色器按 32 道形态出码、由 S2ANarrowWarp 按工作组序号 + 共享内存 + 工作组屏障模拟（它的逐线程语义对照在
                //   tests/narrow_warp）：编译成功，SPIR-V 里不剩原生子组运算（OpGroupNonUniform* 333–366）和车道号 / 车道掩码输入（BuiltIn 41、4416–4420），有工作组屏障。
                //   修前：具名失败「host subgroup of 16 lanes」（D-2WD4 / D-J9GX 张量核层就是这样没了）。图形阶段没有共享内存：仍具名失败，不出半个 warp 的错值
                string narrow = Fail(WarpReq(16));
                Check(narrow == null, "REDUX / MATCH in a compute shader on a 16-lane host compiles through the 32-lane emulation" + (narrow == null ? "" : ": " + narrow));
                if (narrow == null)
                {
                    var f = WarpFacts(DirectShaderCompiler.Compile(WarpReq(16)));
                    Check(f.native == 0 && f.scopes.Contains(2) && !f.scopes.Contains(3),
                        $"REDUX / MATCH on a 16-lane host: no native subgroup op or lane input left, workgroup barriers only (native {f.native}, barrier scopes {string.Join(",", f.scopes)})");
                }
                var fsWarp = Nvn2(Sph(2u | 3u << 5 | 5u << 10, true), A(MovC(0, 0, 4), MovC(3, 0, 5), Ins(0x3a1, (16, 1), (24, 3), (79, 1)), Movi(0, colors[0]), Movi(2, colors[2]), Movi(3, colors[3]), exit), 1);
                string gfxNarrow = Fail(Patch(RequestJson(ProfileJson(subgroupSize: 16), "graphics", 1, 1, "nvn2-warp-fs-16", vs, fs), (0, vs2.code, vs2.ctl, vs2.c1), (1, fsWarp.code, fsWarp.ctl, fsWarp.c1)));
                Check(gfxNarrow != null && gfxNarrow.Contains("host subgroup of 16 lanes") && gfxNarrow.Contains("compute shaders"),
                    "MATCH in a fragment shader on a 16-lane host fails by name (no shared memory for the emulation): " + gfxNarrow);
                string gfxWide = Fail(Patch(RequestJson(ProfileJson(subgroupSize: 32), "graphics", 1, 1, "nvn2-warp-fs-32", vs, fs), (0, vs2.code, vs2.ctl, vs2.c1), (1, fsWarp.code, fsWarp.ctl, fsWarp.c1)));
                Check(gfxWide == null, "the same fragment shader on a 32-lane host compiles (the failure above is the narrow host, not the shader): " + gfxWide);

                // HMMA.16816 f16（安卓走 SPIR-V 直出的有序辅助函数，块读写之间有屏障）：16 宽上一个 warp 跨两个子组，块屏障要是工作组屏障；32 宽照旧子组屏障
                byte[] HmmaReq(int hostLanes) => Patch(RequestJson(ProfileJson(subgroupSize: hostLanes), "compute", 2, 1, "nvn2-hmma-" + hostLanes, cs: cs, localSize: 64, sharedBytes: 0x100),
                    (0, hmmaStage.code, hmmaStage.ctl, hmmaStage.c1));
                // 结果依赖里「问宿主子组宽度」的条数（直连编译器每问一次记一条、不去重；设备端按有没有这条判程序用没用 warp 指令，nvn_vk_warp_lanes.h）：
                //   宽宿主与改前同样——HMMA.16816 问 2 次（改前 ALaneId 一次、S2ANarrowWarp 入口一次）、没有 warp 指令的图形程序 0 次（改前只在计算阶段问）
                static int WidthQueries(byte[] result)
                {
                    using JsonDocument d = ParseResult(result);
                    return d.RootElement.GetProperty("content").GetProperty("dependencies").EnumerateArray().Count(q => q.GetProperty("method").GetString() == "QueryHostSubgroupSize");
                }
                foreach (int lanes in new[] { 32, 64 })
                {
                    int hq = WidthQueries(DirectShaderCompiler.Compile(HmmaReq(lanes)));
                    int gq = WidthQueries(DirectShaderCompiler.Compile(Patch(RequestJson(ProfileJson(subgroupSize: lanes), "graphics", 1, 1, "nvn2-graphics-" + lanes, vs, fs), (0, vs2.code, vs2.ctl, vs2.c1), (1, fs2.code, fs2.ctl, fs2.c1))));
                    Check(hq == 2 && gq == 0, $"{lanes}-lane host: width queries recorded as before (HMMA.16816 {hq}, want 2; graphics without warp ops {gq}, want 0)");
                }
                foreach (int lanes in new[] { 16, 32 })
                {
                    string hf = Fail(HmmaReq(lanes));
                    Check(hf == null, $"HMMA.16816 on a {lanes}-lane host compiles" + (hf == null ? "" : ": " + hf));
                    if (hf != null) continue;
                    var f = WarpFacts(DirectShaderCompiler.Compile(HmmaReq(lanes)));
                    bool ok = lanes == 16 ? f.native == 0 && f.scopes.SetEquals(new uint[] { 2 }) : f.scopes.SetEquals(new uint[] { 3 });
                    Check(ok, $"HMMA.16816 on a {lanes}-lane host: block barriers {(lanes == 16 ? "workgroup (2), no native lane input" : "subgroup (3), as before")} (native {f.native}, barrier scopes {string.Join(",", f.scopes)})");
                }
            }

            // 控制段 +0x58 是 64、请求说 32：按 NVN2 控制段核出不一致（读的是 +0x58，不是 Switch 1 的 +0x748）
            string mismatch = Fail(Patch(RequestJson(profile, "compute", 2, 1, "nvn2-compute-mismatch", cs: cs, localSize: 32, sharedBytes: 0x100), (0, cs2.code, cs2.ctl, cs2.c1)));
            Check(mismatch != null && mismatch.StartsWith("CONTROL_MISMATCH") && mismatch.Contains("control 64x1x1 shared 256"), "NVN2 compute control facts come from +0x58 / +0x64: " + mismatch);
            // 指令区越过代码区：具名拒绝，不翻半截
            byte[] badCtl = (byte[])cs2.ctl.Clone(); BinaryPrimitives.WriteUInt32LittleEndian(badCtl.AsSpan(0x38), (uint)cs2.code.Length + 0x80);
            string tooLong = Fail(Patch(RequestJson(profile, "compute", 2, 1, "nvn2-compute-ilen", cs: cs, localSize: 64, sharedBytes: 0x100), (0, cs2.code, badCtl, cs2.c1)));
            Check(tooLong != null && tooLong.StartsWith("CONTROL_INVALID"), "NVN2 instruction bytes past the code area are rejected: " + tooLong);
            // 版本字不是 0xc9 = 不是 NVN2：照 Switch 1 控制段要 ≥ 0x758 字节（行为不变）
            byte[] notNvn2 = (byte[])cs2.ctl.Clone(); notNvn2[4] = 1;
            string v1 = Fail(Patch(RequestJson(profile, "compute", 2, 1, "nvn2-compute-v1", cs: cs, localSize: 64, sharedBytes: 0x100), (0, cs2.code, notNvn2, cs2.c1)));
            Check(v1 != null && v1.Contains("control segment is shorter than 0x758"), "a non-NVN2 short control keeps the Switch 1 rule: " + v1);

            // 安卓 HMMA 读取合并（android/native/nvn/nvn_vk_hmma_gather.h，standalone/hmma-gather.sh）的料：真编译器出的计算 SPIR-V，
            //   里面是翻译器自己生成的 dmsh_hmma16816_f16（HelperFunctionManager.GenerateHmma16816F16）。改写只认这个辅助函数的规范化指纹，
            //   所以料必须来自翻译器本身，不能用手写 GLSL 仿造；翻译器改了这个函数，安卓那边的判据就红。
            //   三份：shared = 第二次 HMMA 与第一次共用 A / B（R4..R9），C 取第一次的结果；changed = 第二次的 B 换成 R14 / R15；
            //   wide = shared 换成 128 线程的线程组（4 个子组，共享暂存块按线程组放大），指纹不该随它变
            if (args.Length == 2 && args[0] == "--emit-hmma")
            {
                // HMMA.16816.F16（0x23c，同 tests/ampere_isa/cases.py）：Rd = D 两字、Ra = A 四字、Rb = B 两字、Rc = C 两字，75 位 = 16816
                static UInt128 Hmma(int rd, int ra, int rb, int rc) => Ins(0x23c, (16, (ulong)rd), (24, (ulong)ra), (32, (ulong)rb), (64, (ulong)rc), (75, 1));
                // 结果经 STG 写进存储槽 0（c[0][0x10] 是它的地址，同 cases.py LDC64 / STG32），HMMA 才不会被当死代码删
                static UInt128 Ldc64(int rd, int off) => Ins(0xb82, (16, (ulong)rd), (24, 255), (38, (ulong)off), (73, 5));
                static UInt128 Stg32(int ra, int rb, int off) => Ins(0x386, (24, (ulong)ra), (32, (ulong)rb), (40, (ulong)off), (72, 1), (73, 4));
                // 线程组 threads×1×1；c[0] 布局：存储项 1（+0xb2）、大小 0x20（+0xba = 0x10 + 存储项 0x10，同 cases.py cs_shader）
                static Action<byte[]> Group(uint threads) => c =>
                {
                    BinaryPrimitives.WriteUInt32LittleEndian(c.AsSpan(0x58), threads); BinaryPrimitives.WriteUInt32LittleEndian(c.AsSpan(0x5c), 1);
                    BinaryPrimitives.WriteUInt32LittleEndian(c.AsSpan(0x60), 1);
                    c[0xb2] = 1; BinaryPrimitives.WriteUInt16LittleEndian(c.AsSpan(0xba), 0x20);
                };
                var inputs = Enumerable.Range(4, 12).Select(r => Movi(r, 0x3c003c00u + (uint)r)).ToList();   // 各寄存器一个不同的 f16 对
                var stores = new[] { Ldc64(20, 0x10), Stg32(20, 0, 0), Stg32(20, 1, 4), Stg32(20, 12, 8), Stg32(20, 13, 12) };
                Directory.CreateDirectory(args[1]);
                foreach (var (name, second, threads) in new[] { ("shared", Hmma(12, 4, 8, 0), 32u), ("changed", Hmma(12, 4, 14, 0), 32u), ("wide", Hmma(12, 4, 8, 0), 128u) })
                {
                    var prog = Nvn2(null, A(inputs.Concat(new[] { Hmma(0, 4, 8, 10), second }).Concat(stores).Append(exit).ToArray()), 5, Group(threads));
                    byte[] req = Patch(RequestJson(profile, "compute", 2, 1, "hmma-" + name, cs: cs, localSize: threads, csCbUse: 1), (0, prog.code, prog.ctl, prog.c1));
                    using JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(req));
                    byte[] spirv = doc.RootElement.GetProperty("content").GetProperty("stages")[0].GetProperty("spirv").GetBytesFromBase64();
                    if (Encoding.ASCII.GetString(spirv).Split("dmsh_hmma16816_f16").Length != 2)
                        throw new InvalidOperationException("hmma fixture " + name + ": the helper dmsh_hmma16816_f16 is missing from the SPIR-V");
                    File.WriteAllBytes(Path.Combine(args[1], $"cs_hmma_{name}.spv"), spirv);
                }
                return;
            }
        }

        if (args.Length == 1 && args[0] == "--legacy-artifact")
        {
            byte[] request = RequestJson(profile, "graphics", 1, 1, "legacy-artifact", vs, FsTwoTextures(), textureFacts: TwoTextureFacts);
            Console.WriteLine(Encoding.UTF8.GetString(DirectShaderCompiler.Compile(request)));
            return;
        }

        // 安卓高级混合 lavapipe 夹具（android/tests/vk/standalone/adv-blend.sh）的料：真编译器出带 / 不带 advancedBlend 的片元 SPIR-V，
        //   片元写常量源色 (1, 0.5, 0, 0.5)；每份写 fs_<事实十六进制>.spv 与 .bind（目标快照的 set binding，没有为空），不带事实的叫 fs_0。
        //   期望值由 android/tests/vk/adv_blend_want.py 用独立参照 nv_blend_advanced_ref.py 算，不在这里算
        if (args.Length == 2 && args[0] == "--emit-adv")
        {
            Directory.CreateDirectory(args[1]);
            foreach (int adv in new[] { 0, 0x17, 0x116, 0x21B, 0x2A, 0x31, 0x1D, 0x12, 0x417 })
            {
                var req = System.Text.Json.Nodes.JsonNode.Parse(Encoding.UTF8.GetString(RequestJson(profile, "graphics", 1, 1, "adv-emit-" + adv,
                    Guest(false, new[] { Ald4(0), Ast4Pos(0) }),
                    Guest(true, new[] { Fadd32i(0, 1f), Fadd32i(1, 0.5f), Fadd32i(2, 0f), Fadd32i(3, 0.5f) }))));
                if (adv != 0) req["program"]["graphicsState"]["advancedBlend"] = adv;
                using JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(req.ToJsonString())));
                JsonElement content = doc.RootElement.GetProperty("content");
                var fsBindings = content.GetProperty("bindings").EnumerateArray().Where(b => b.GetProperty("stage").GetString() == "fs").ToList();
                if (fsBindings.Any(b => b.GetProperty("kind").GetString() != "framebuffer"))
                    throw new InvalidOperationException("adv fixture fragment has bindings other than the color snapshot");
                string bind = string.Join("\n", fsBindings.Select(b => b.GetProperty("set").GetInt32() + " " + b.GetProperty("binding").GetInt32()));
                File.WriteAllBytes(Path.Combine(args[1], $"fs_{adv:x}.spv"), content.GetProperty("stages")[1].GetProperty("spirv").GetBytesFromBase64());
                File.WriteAllText(Path.Combine(args[1], $"fs_{adv:x}.bind"), bind);
            }
            return;
        }
        if (args.Length == 2 && args[0] == "--emit-requests")
        {
            string directory = Path.GetFullPath(args[1]);
            if (Directory.Exists(directory) || File.Exists(directory))
                throw new InvalidOperationException("request output already exists: " + directory);
            Directory.CreateDirectory(directory);
            File.WriteAllBytes(Path.Combine(directory, "profile.json"), profile);
            File.WriteAllBytes(Path.Combine(directory, "graphics.json"),
                RequestJson(profile, "graphics", 1, 1, "cli-graphics", vs, fs));
            File.WriteAllBytes(Path.Combine(directory, "compute.json"),
                RequestJson(profile, "compute", 2, 1, "cli-compute", cs: cs));
            File.WriteAllBytes(Path.Combine(directory, "compute-storage-aligned.json"),
                RequestJson(profile, "compute", 2, 1, "c0-aligned", cs: ComputeStorageGuest(0x310), csCbUse: 1));
            File.WriteAllText(Path.Combine(directory, "compute-storage-prefix.json"),
                Encoding.UTF8.GetString(RequestJson(profile, "compute", 2, 1, "c0-prefix",
                    cs: ComputeStorageGuest(0x310, prefix: true), csCbUse: 1))
                    .Replace("\"hasUnalignedStorageBuffer\":false", "\"hasUnalignedStorageBuffer\":true"));
            const string csTexFact = "[{\"stage\":\"cs\",\"handle\":0,\"cbufSlot\":-1,\"samplerType\":\"2d\",\"format\":\"R8G8B8A8Unorm\",\"isBuffer\":false,\"normalized\":true,\"separate\":false,\"arrayLength\":1}]";
            File.WriteAllBytes(Path.Combine(directory, "compute-support-texture.json"),
                RequestJson(profile, "compute", 2, 1, "support-texture", cs: ComputeTextureGuest(),
                    csCbUse: 1, textureFacts: csTexFact));
            byte[] fsRed = Guest(true, new[] { Fadd32i(0, 1.0f), Fadd32i(1, 0.0f), Fadd32i(2, 0.0f), Fadd32i(3, 1.0f) });
            File.WriteAllBytes(Path.Combine(directory, "c2draw.json"),
                RequestJson(profile, "graphics", 1, 1, "c2draw", vs, fsRed));
            File.WriteAllBytes(Path.Combine(directory, "c2vs.json"),
                RequestJson(profile, "graphics", 1, 1, "c2vs", Guest(false, Array.Empty<ulong>()), fsRed));
            byte[] vsPos = Guest(false, new[] { Ald4(0), Ast4Pos(0) });
            File.WriteAllBytes(Path.Combine(directory, "c2vspos.json"),
                RequestJson(profile, "graphics", 1, 1, "c2vspos", vsPos, fsRed));
            byte[] fsGreen = Guest(true, new[] { Fadd32i(0, 0.0f), Fadd32i(1, 1.0f), Fadd32i(2, 0.0f), Fadd32i(3, 1.0f) });
            File.WriteAllBytes(Path.Combine(directory, "c2green.json"),
                RequestJson(profile, "graphics", 1, 1, "c2green", vsPos, fsGreen));
            byte[] fsTex = Guest(true, new[] { Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), Tex2D(0, 2) });
            const string texFact = "[{\"stage\":\"fs\",\"handle\":0,\"cbufSlot\":-1,\"samplerType\":\"2d\",\"format\":\"R8G8B8A8Unorm\",\"isBuffer\":false,\"normalized\":true,\"separate\":false,\"arrayLength\":1}]";
            File.WriteAllBytes(Path.Combine(directory, "c2tex.json"),
                RequestJson(profile, "graphics", 1, 1, "c2tex", vsPos, fsTex, textureFacts: texFact));
            byte[] fsTex1 = Guest(true, new[] { Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), Tex2D(0, 2, 1) });
            const string texFact1 = "[{\"stage\":\"fs\",\"handle\":1,\"cbufSlot\":-1,\"samplerType\":\"2d\",\"format\":\"R8G8B8A8Unorm\",\"isBuffer\":false,\"normalized\":true,\"separate\":false,\"arrayLength\":1}]";
            File.WriteAllBytes(Path.Combine(directory, "c2tex1.json"),
                RequestJson(profile, "graphics", 1, 1, "c2tex1", vsPos, fsTex1, textureFacts: texFact1));
            // 两张纹理同时采样：R 取纹理0、G 取纹理1（红+绿=黄），证明多纹理槽位/绑定。
            File.WriteAllBytes(Path.Combine(directory, "c2tex2.json"),
                RequestJson(profile, "graphics", 1, 1, "c2tex2", vsPos, FsTwoTextures(), textureFacts: TwoTextureFacts));
            // guest UBO：fs 用 c[0]，constantBufferUse 置 bit0。
            File.WriteAllBytes(Path.Combine(directory, "c2ubo.json"),
                RequestJson(profile, "graphics", 1, 1, "c2ubo", vsPos, FsUniform(), fsCbUse: 1));
            Console.WriteLine("wrote synthetic requests to " + directory);
            return;
        }

        if (args.Length == 2 && args[0] == "--emit-caps")
        {
            string directory = Path.GetFullPath(args[1]);
            if (Directory.Exists(directory) || File.Exists(directory))
                throw new InvalidOperationException("caps output already exists: " + directory);
            Directory.CreateDirectory(directory);
            File.WriteAllBytes(Path.Combine(directory, "caps.json"), CapsJson());
            Console.WriteLine("wrote synthetic device caps to " + directory);
            return;
        }

        // 计算共享内存（#1592）：48 KiB 内请求交给翻译后 spill 判断；超过上限 / 负数仍是坏请求。
        {
            string csRaw = Encoding.UTF8.GetString(RequestJson(profile, "compute", 2, 1, "shared-limit", cs: cs));
            Func<int, byte[]> withShared = n => Encoding.UTF8.GetBytes(csRaw.Replace("\"sharedMemoryBytes\":0", "\"sharedMemoryBytes\":" + n));
            // 等于上限过得了上限检查（之后按控制块核对 1x1x1 shared 0 不符才拒，那是另一道检查）
            try { DirectShaderCompiler.Compile(withShared(32768)); Check(true, "shared 32768 passes the device limit check"); }
            catch (Exception error) { Check(!error.Message.Contains("exceeds"), "shared 32768 = device limit passes the limit check: " + error.Message); }
            using var csFacts = JsonDocument.Parse("{\"localSize\":[1,1,1],\"localMemoryBytes\":0,\"sharedMemoryBytes\":40960,\"hasUnalignedStorageBuffer\":false}");
            using var profileDoc = JsonDocument.Parse(profile);
            var facts = DirectComputeFacts.Parse(csFacts.RootElement, "compute", DirectProfile.Parse(profileDoc.RootElement, "profile"));
            Check(facts.SharedMemoryBytes == 40960, "shared 40960 passes parsing for spill on a 32768-byte device");
            Throws("MISSING_FIELD", () => DirectShaderCompiler.Compile(withShared(49153)), "shared above Maxwell 48 KiB is a bad request");
            Throws("MISSING_FIELD", () => DirectShaderCompiler.Compile(withShared(-1)), "negative shared is a bad request");
        }

        // 真实编译器输出：采样图像的 OpTypeImage Sampled Type 应与绑定视图数值类型一致。
        foreach (var test in new[] { (Format: "R16G16Uint", Op: 21, Signed: 0), (Format: "R16G16Sint", Op: 21, Signed: 1),
                                     (Format: "R16G16Float", Op: 22, Signed: -1), (Format: "R16G16Unorm", Op: 22, Signed: -1) })
        {
            string fact = "[{\"stage\":\"fs\",\"handle\":0,\"cbufSlot\":-1,\"samplerType\":\"2d\",\"format\":\"" + test.Format + "\",\"isBuffer\":false,\"normalized\":true,\"separate\":false,\"arrayLength\":1}]";
            using JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "sampled-" + test.Format,
                Guest(false, new[] { Ald4(0), Ast4Pos(0) }), Guest(true, new[] { Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), Tex2D(0, 2) }), textureFacts: fact)));
            byte[] spv = Convert.FromBase64String(doc.RootElement.GetProperty("content").GetProperty("stages")[1].GetProperty("spirv").GetString());
            if (sampledSpvDir != null) File.WriteAllBytes(Path.Combine(sampledSpvDir, test.Format + ".spv"), spv);
            Check(SampledImageType(spv, test.Op, test.Signed), "sampled texture " + test.Format + " declares its numeric type");
            var formatQueries = doc.RootElement.GetProperty("content").GetProperty("dependencies").EnumerateArray()
                .Where(d => d.GetProperty("method").GetString() == "QueryS2ASampledTextureFormat").ToArray();
            Check(formatQueries.Length == 1 && formatQueries[0].GetProperty("value").GetString() == test.Format,
                "sampled texture " + test.Format + " records its format dependency");
        }
        {
            // 分离贴图表的 c2 字 0x5c：与日志里的 fp_t_tcb_5C 相同的句柄坐标。
            const string fact = "[{\"stage\":\"fs\",\"handle\":92,\"cbufSlot\":2,\"samplerType\":\"2d\",\"format\":\"R16G16Uint\",\"isBuffer\":false,\"normalized\":true,\"separate\":true,\"arrayLength\":1}]";
            using JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "sampled-separate-c2-5c",
                Guest(false, new[] { Ald4(0), Ast4Pos(0) }), Guest(true, new[] { Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), Tex2D(0, 2, 92) }), textureFacts: fact)));
            var deps = doc.RootElement.GetProperty("content").GetProperty("dependencies").EnumerateArray()
                .Where(d => d.GetProperty("method").GetString() == "QueryS2ASampledTextureFormat").ToArray();
            Check(deps.Length == 1 && deps[0].GetProperty("value").GetString() == "R16G16Uint",
                "sampled c2 separate word 0x5c uses its uint format fact");
            // 端到端：真编译路径出来的结果里带探查记录（宿主按它算事实复用的探查键）——查过的分离表字 92（cbuf 2）记为 hit
            var probesE2e = doc.RootElement.GetProperty("content").GetProperty("dependencies").EnumerateArray()
                .Where(d => d.GetProperty("method").GetString() == "ProbeTexture").Select(d => d.GetProperty("source").GetString() + "=" + d.GetProperty("value").GetString()).ToArray();
            Console.WriteLine("e2e probes: " + string.Join(" ", probesE2e));
            Check(probesE2e.Contains("texture-probe:fs:92:2=hit"), "compiled result carries the probe for the sampled separate word (texture-probe:fs:92:2=hit)");
            byte[] spv = doc.RootElement.GetProperty("content").GetProperty("stages")[1].GetProperty("spirv").GetBytesFromBase64();
            Check(SampledImageType(spv, 21, 0), "sampled c2 separate word 0x5c declares uint");
            if (sampledSpvDir != null) File.WriteAllBytes(Path.Combine(sampledSpvDir, "c2-5c.spv"), spv);
        }

        // 顶点阶段写视口号（Maxwell 属性 0x068）：直连后端只有 1 个视口，翻译器读回 0 / 丢写入，整条管线照常出（12-02 01006A800016E000 黑屏）。
        //   期望手写：编译成功；顶点 SPIR-V 不带 BuiltIn ViewportIndex（内建号 10）；记一条具名的丢写入依赖
        {
            ulong astViewport = (Ast(0) & ~(0x7ffUL << 20)) | (0x68UL << 20);
            byte[] vsViewport = Guest(false, new[] { Ald4(0), Ast4Pos(0), Fadd32i(1, 1.0f), astViewport | 1UL });
            byte[] fsRedVp = Guest(true, new[] { Fadd32i(0, 1.0f), Fadd32i(1, 0.0f), Fadd32i(2, 0.0f), Fadd32i(3, 1.0f) });
            try
            {
                using JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "vs-viewport-index",
                    vsViewport, fsRedVp)));
                JsonElement content = doc.RootElement.GetProperty("content");
                uint[] words = MemoryMarshal.Cast<byte, uint>(content.GetProperty("stages")[0].GetProperty("spirv").GetBytesFromBase64()).ToArray();
                bool builtinViewport = false;
                for (int i = 5; i < words.Length;)
                {
                    int count = (int)(words[i] >> 16), opcode = (int)(words[i] & 0xFFFF);
                    if (count == 0) break;
                    if ((opcode == 71 && count >= 4 && words[i + 2] == 11 && words[i + 3] == 10) ||
                        (opcode == 72 && count >= 5 && words[i + 3] == 11 && words[i + 4] == 10)) builtinViewport = true;
                    i += count;
                }
                Check(!builtinViewport, "vertex viewport index write is dropped (single viewport), no ViewportIndex builtin");
                bool named = content.GetProperty("dependencies").EnumerateArray().Any(d =>
                    d.GetProperty("method").GetString() == "Log" && (d.GetProperty("value").GetString() ?? "").Contains("(ViewportIndex)"));
                Check(named, "vertex viewport index drop is recorded as a named dependency");
            }
            catch (DirectCompileException ex)
            {
                Console.Error.WriteLine("vertex viewport index rejected: " + ex.Code + " " + ex.Message);
                Check(false, "vertex viewport index write compiles on a single-viewport backend");
            }
        }

        // 顶点阶段写 a[0x5C]（Switch 2 编译器加的未知输出，Maxwell 属性表没有）：丢写入、整条管线照常出（12-06 安卓整屏黑）。
        //   期望手写：顶点写 0x5C 编译成功并记一条具名依赖；片元读 0x5C 仍按诊断拒（只放顶点前段的写）
        {
            ulong ast5c = (Ast(0) & ~(0x7ffUL << 20)) | (0x5CUL << 20);
            byte[] vs5c = Guest(false, new[] { Ald4(0), Ast4Pos(0), Fadd32i(1, 1.0f), ast5c | 1UL });
            byte[] fsRed5c = Guest(true, new[] { Fadd32i(0, 1.0f), Fadd32i(1, 0.0f), Fadd32i(2, 0.0f), Fadd32i(3, 1.0f) });
            try
            {
                using JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "vs-attr-5c",
                    vs5c, fsRed5c)));
                bool named = doc.RootElement.GetProperty("content").GetProperty("dependencies").EnumerateArray().Any(d =>
                    d.GetProperty("method").GetString() == "Log" && (d.GetProperty("value").GetString() ?? "") == "Attribute offset 0x5C is not valid.");
                Check(named, "vertex a[0x5C] write drop is recorded as a named dependency");
            }
            catch (DirectCompileException ex)
            {
                Console.Error.WriteLine("vertex a[0x5C] rejected: " + ex.Code + " " + ex.Message);
                Check(false, "vertex a[0x5C] write compiles");
            }
            ulong ald5c = (Ald(0) & ~(0x7ffUL << 20)) | (0x5CUL << 20);
            byte[] fsRead5c = Guest(true, new[] { ald5c, Fadd32i(1, 0.0f), Fadd32i(2, 0.0f), Fadd32i(3, 1.0f) });
            Throws("TRANSLATION_DIAGNOSTIC", () => DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "fs-attr-5c",
                Guest(false, new[] { Ald4(0), Ast4Pos(0) }), fsRead5c)), "fragment a[0x5C] read stays a fatal diagnostic");
        }

        // A large pool must not prevent a program with constant texture handles from compiling.
        {
            byte[] fsConstant = Guest(true, new[] { Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), Tex2D(0, 2) });
            const string texFact = "[{\"stage\":\"fs\",\"handle\":0,\"cbufSlot\":-1,\"samplerType\":\"2d\",\"format\":\"R8G8B8A8Unorm\",\"isBuffer\":false,\"normalized\":true,\"separate\":false,\"arrayLength\":1}]";
            string raw = Encoding.UTF8.GetString(RequestJson(profile, "graphics", 1, 1, "large-pool", vs, fsConstant, textureFacts: texFact));
            foreach (int length in new[] { 524288, 1048576 })
            {
                string request = raw.Replace("\"textureArrayLength\":64", "\"textureArrayLength\":" + length)
                                    .Replace("\"samplerArrayLength\":8", "\"samplerArrayLength\":" + length);
                try
                {
                    using JsonDocument largeResult = ParseResult(DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(request)));
                    var textures = largeResult.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray()
                        .Where(b => b.GetProperty("kind").GetString() == "texture").ToArray();
                    Check(textures.Length == 1 && textures[0].GetProperty("count").GetInt32() == 1,
                        "large pool " + length + " compiles constant handle as one descriptor");
                }
                catch (Exception error) { Check(false, "large pool " + length + " constant handle: " + error.Message); }
            }
            string tooLarge = raw.Replace("\"textureArrayLength\":64", "\"textureArrayLength\":1048577");
            Throws("MISSING_FIELD", () => DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(tooLarge)), "texture pool above cap rejected");
            tooLarge = raw.Replace("\"samplerArrayLength\":8", "\"samplerArrayLength\":1048577");
            Throws("MISSING_FIELD", () => DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(tooLarge)), "sampler pool above cap rejected");

            // The real translator produces a runtime pool array, but this input currently hits
            // the independent cbuf-slot limitation before a program result is emitted.
            byte[] fsDynamic = Guest(true, new[] { Ald(1, 0, 4), Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), TexBindless2D(0, 2, 4) }, new[] { 1 });
            string dynamicRequest = Encoding.UTF8.GetString(RequestJson(profile, "graphics", 1, 1, "runtime-pool", vs, fsDynamic, textureFacts: texFact))
                .Replace("\"textureArrayLength\":64", "\"textureArrayLength\":524288");
            try
            {
                DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(dynamicRequest));
                Check(false, "runtime handle must not claim an unsupported cbuf layout is usable");
            }
            catch (DirectCompileException error) {
                string reqSha = Convert.ToHexStringLower(Sha256.HashData(Encoding.UTF8.GetBytes(dynamicRequest)));
                Check(error.Code == "UNSUPPORTED_PROGRAM" && error.Message.Contains("texture handle from cbuf slot 0") &&
                      error.Message.Contains("handle=") && error.Message.Contains("arrayLength=") &&
                      error.Message.Contains("count=") && error.Message.Contains("request=" + reqSha),
                    "runtime handle reports its actual upstream cbuf limitation with shape and request sha: " + error.Message);
                // #999：请求的 requestId 经 Compile → 分配器 → 被拒消息，原样出现在末尾「[kind=… key=…]」里（真实翻译器、真实请求）；
                //   #1488 的基础消息已带 handle= / arrayLength= / count= / request=<sha>，现场不再重复写这三项
                Check(error.Message.Contains(" [kind=texture word=0 word2=0 type=4 key=runtime-pool]") && error.Message.EndsWith("]") &&
                      !error.Message.Contains("] [") && error.Message.IndexOf(" [kind=", StringComparison.Ordinal) > error.Message.IndexOf("request=" + reqSha + ")", StringComparison.Ordinal),
                    "the request's requestId reaches the reject message through the real compile path, after the shape facts: " + error.Message);
                Check(error.Message.Length <= 245, "the real-path reject message stays inside the host's 245-char limit (" + error.Message.Length + ")");
            }
        }

        // 整池数组（追不到槽的句柄回退，安卓整池 N=0）：同一支「句柄来自属性」的片元，池长在 16 位布局能表达的范围内时编得出，
        //   结果里是两条 pool 绑定（贴图池长 64、采样器池长 8），不带 slot / samp_slot；池长 524288 时（上面那例）照旧具名拒
        {
            byte[] fsPool = Guest(true, new[] { Ald(1, 0, 4), Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), TexBindless2D(0, 2, 4) }, new[] { 1 });
            const string poolFact = "[{\"stage\":\"fs\",\"handle\":0,\"cbufSlot\":-1,\"samplerType\":\"2d\",\"format\":\"R8G8B8A8Unorm\",\"isBuffer\":false,\"normalized\":true,\"separate\":false,\"arrayLength\":1}]";
            byte[] poolReq = RequestJson(profile, "graphics", 1, 1, "pool-array", vs, fsPool, textureFacts: poolFact);
            try
            {
                using JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(poolReq));
                JsonElement[] binds = doc.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray().ToArray();
                JsonElement[] texPool = binds.Where(b => b.TryGetProperty("pool", out JsonElement p) && p.GetString() == "texture").ToArray();
                JsonElement[] sampPool = binds.Where(b => b.TryGetProperty("pool", out JsonElement p) && p.GetString() == "sampler").ToArray();
                Check(texPool.Length == 1 && texPool[0].GetProperty("count").GetInt32() == 64 && texPool[0].GetProperty("stage").GetString() == "fs" &&
                      !texPool[0].TryGetProperty("slot", out _), "texture pool array: one fs binding, count = texture pool length 64, no slot");
                Check(sampPool.Length == 1 && sampPool[0].GetProperty("count").GetInt32() == 8 && !sampPool[0].TryGetProperty("slot", out _) &&
                      !sampPool[0].TryGetProperty("samp_slot", out _), "sampler pool array: one binding, count = sampler pool length 8, no slot");
                // 整池贴图已读标记（S2APoolReadMark，回放层按读回收）：读整池的片元带一条 poolMark 存储绑定（只这一个阶段），
                //   片元除了写标记没有别的副作用 → 强制提前做片元测试（写标记不该关掉提前深度测试）；顶点阶段不读池，不带标记、不改执行模式
                JsonElement[] marks = binds.Where(b => b.GetProperty("kind").GetString() == "poolMark").ToArray();
                Check(marks.Length == 1 && marks[0].GetProperty("stage").GetString() == "fs" && marks[0].GetProperty("count").GetInt32() == 1,
                      "pool read mark: exactly one fs poolMark binding (" + string.Join(" ", binds.Select(b => b.GetRawText())) + ")");
                JsonElement[] stages = doc.RootElement.GetProperty("content").GetProperty("stages").EnumerateArray().ToArray();
                Check(stages.Length == 2 && SpvHasExecutionMode(stages[1], 9) && !SpvHasExecutionMode(stages[0], 9),
                      "pool read mark: the marking fragment keeps early fragment tests (EarlyFragmentTests on fs only)");
            }
            catch (Exception error) { Check(false, "pool array compiles to two pool bindings: " + error.Message); }
            // 负对照：池长到 16 位布局表达不了（65535）时不收成池绑定，照旧具名拒
            string bigPool = Encoding.UTF8.GetString(poolReq).Replace("\"textureArrayLength\":64", "\"textureArrayLength\":65535");
            Throws("UNSUPPORTED_PROGRAM", () => DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(bigPool)), "texture pool of 65535 entries is not taken as a pool binding");
        }

        // 纹素缓冲句柄追不到槽（TLD.B 的句柄来自属性）：整池回退不能拿伪句柄 0x40000000 / cbufSlot 0 去查贴图格式，
        //   也不生成普通贴图池：编译结果是一条整池纹素缓冲（pool = "buffer-texture"，声明值类浮点）+ 采样器池（同 GenerateBindlessAccess）。
        {
            byte[] fsTbufPool = Guest(true, new[] { Ald(1, 0, 4), Fadd32i(2, 0f), TldB1D(0, 2, 4) }, new[] { 1 });
            try
            {
                using JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "tbuf-pool-array", vs, fsTbufPool)));
                JsonElement[] binds = doc.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray().ToArray();
                JsonElement[] tbufPool = binds.Where(b => b.TryGetProperty("pool", out JsonElement p) && p.GetString() == "buffer-texture").ToArray();
                JsonElement[] sampPool = binds.Where(b => b.TryGetProperty("pool", out JsonElement p) && p.GetString() == "sampler").ToArray();
                Check(tbufPool.Length == 1 && tbufPool[0].GetProperty("stage").GetString() == "fs" &&
                      tbufPool[0].GetProperty("source").GetString() == "buffer-texture" &&
                      tbufPool[0].GetProperty("count").GetInt32() == 64 && !tbufPool[0].TryGetProperty("slot", out _),
                      "buffer texture pool array: one fs binding, source buffer-texture, count 64, no slot (" + string.Join(" ", binds.Select(b => b.GetRawText())) + ")");
                Check(sampPool.Length == 1 && sampPool[0].GetProperty("count").GetInt32() == 8,
                      "buffer texture pool array keeps the sampler pool binding (" + string.Join(" ", binds.Select(b => b.GetRawText())) + ")");
                Check(!doc.RootElement.GetProperty("content").GetProperty("dependencies").EnumerateArray().Any(d =>
                      d.GetProperty("method").GetString() == "QueryTextureFormat" && d.GetProperty("arguments").GetString().Contains("1073741824")),
                      "buffer texture pool array does not query legacy QueryTextureFormat for the pool pseudo-handle");
            }
            catch (Exception error) { Check(false, "buffer texture pool array compiles to pool bindings: " + error.Message); }
        }

        // 句柄数组在游戏自己的 UBO 里、按运行时下标取（LDC R4 = c[9][R5 + 0x40]，R5 来自属性、取值不可证）：#3109 一款 Switch 2 游戏片头的片元
        //   读几百项的句柄表。上游 BindlessToArray 会把它改成「c9 起 N 个句柄」的数组（要游戏 UBO 长度事实，展开后每项一个绑定，
        //   一个阶段几百项，撞后端每阶段 64 项绑定的上限）。安卓直连宿主有整池描述符数组（NVN_RB_TEXP / SAMPP），句柄留给着色器按池查：
        //   结果必须是两条 pool 绑定（贴图池长 64、采样器池长 8），不是贴图数组，也不要 UBO 长度事实
        {
            byte[] fsUboArr = Guest(true, new[] { Ald(1, 0, 5), Ldc(4, 0x40, 9, 5), Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), TexBindless2D(0, 2, 4) }, new[] { 1 });
            const string arrFact = "[{\"stage\":\"fs\",\"handle\":0,\"cbufSlot\":-1,\"samplerType\":\"2d\",\"format\":\"R8G8B8A8Unorm\",\"isBuffer\":false,\"normalized\":true,\"separate\":false,\"arrayLength\":1}]";
            try
            {
                using JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "ubo-handle-array", vs, fsUboArr, textureFacts: arrFact, fsCbUse: 1u << 9)));
                JsonElement[] binds = doc.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray().ToArray();
                JsonElement[] texPool = binds.Where(b => b.TryGetProperty("pool", out JsonElement p) && p.GetString() == "texture").ToArray();
                JsonElement[] sampPool = binds.Where(b => b.TryGetProperty("pool", out JsonElement p) && p.GetString() == "sampler").ToArray();
                JsonElement[] texArr = binds.Where(b => b.GetProperty("kind").GetString() == "texture" && !b.TryGetProperty("pool", out _)).ToArray();
                Check(texPool.Length == 1 && texPool[0].GetProperty("count").GetInt32() == 64 && texPool[0].GetProperty("stage").GetString() == "fs" &&
                      sampPool.Length == 1 && sampPool[0].GetProperty("count").GetInt32() == 8 && texArr.Length == 0,
                      "UBO handle array at a runtime index: texture pool 64 + sampler pool 8, no per-element texture binding (" + string.Join(" ", binds.Select(b => b.GetRawText())) + ")");
            }
            catch (Exception error) { Check(false, "UBO handle array at a runtime index compiles to two pool bindings: " + error.Message); }
        }

        // 句柄在游戏自己的 UBO 里（认领 #999）：LDC Rh, c[4][off]; TEX.B Rd, Rcoord, Rh。真实编译器、真实 BindlessElimination。
        //   A：字偏移 8（字节 0x20）正好等于组合槽 0 的句柄位置（8 + 2 × 槽）。请求只带运行时照常给的组合槽事实（handle 8 / cbufSlot −1）。
        //      这个句柄来自 c4、不是 c2 句柄表，不许当成组合槽 0 绑——修前「同 handle 事实回退」放行，绑到组合槽 0，读错图还不报。
        //   B：字节 0x400（字偏移 256，和组合区不重叠），请求带精确事实（handle 256 / cbufSlot 4）。第 2 片起编出贴图绑定，来源是
        //      uboSlot 1（NVN UBO 号 = cbuf − 3）/ uboOffset 1024（句柄字的字节偏移），不带 slot（slot 只指 c2 组合槽）。
        {
            byte[] fsUboA = Guest(true, new[] { Ldc(4, 0x20, 4), Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), TexBindless2D(0, 2, 4) });
            const string comboFact = "[{\"stage\":\"fs\",\"handle\":8,\"cbufSlot\":-1,\"samplerType\":\"2d\",\"format\":\"R8G8B8A8Unorm\",\"isBuffer\":false,\"normalized\":true,\"separate\":false,\"arrayLength\":1}]";
            string misbind = "";
            try
            {
                using JsonDocument r = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "ubo-handle-a", vs, fsUboA, textureFacts: comboFact, fsCbUse: 1u << 4)));
                foreach (var b in r.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray())
                    if (b.GetProperty("kind").GetString() == "texture" && !b.TryGetProperty("uboSlot", out _)) misbind += b.GetRawText();
            }
            catch (DirectCompileException) { }
            Check(misbind.Length == 0, "c4 handle at word 8 is not bound as combined texture slot 0: " + misbind);

            static string UboFact(int handle, int cbufSlot) =>
                "{\"stage\":\"fs\",\"handle\":" + handle + ",\"cbufSlot\":" + cbufSlot +
                ",\"samplerType\":\"2d\",\"format\":\"R8G8B8A8Unorm\",\"isBuffer\":false,\"normalized\":true,\"separate\":false,\"arrayLength\":1}";
            // 编出的贴图绑定逐个列成「uboSlot/uboOffset/slot」，不带的字段写 -
            string UboTextures(string id, byte[] fs, string facts, uint cbUse)
            {
                try
                {
                    using JsonDocument r = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, id, vs, fs, textureFacts: facts, fsCbUse: cbUse)));
                    string Field(JsonElement b, string name) => b.TryGetProperty(name, out JsonElement f) ? f.GetInt32().ToString() : "-";
                    return string.Join(";", r.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray()
                        .Where(b => b.GetProperty("kind").GetString() == "texture")
                        .Select(b => Field(b, "uboSlot") + "/" + Field(b, "uboOffset") + "/" + Field(b, "slot")).OrderBy(x => x, StringComparer.Ordinal));
                }
                catch (DirectCompileException error) { return error.Code + " " + error.Message; }
            }

            byte[] fsUboB = Guest(true, new[] { Ldc(4, 0x400, 4), Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), TexBindless2D(0, 2, 4) });
            string got = UboTextures("ubo-handle-b", fsUboB, "[" + UboFact(256, 4) + "]", 1u << 4);
            Check(got == "1/1024/-", "c4 handle at byte 0x400 compiles to uboSlot 1 / uboOffset 1024 without a combined slot: " + got);

            // UBO 号的两端：c3 = NVN UBO 0、c18 = NVN UBO 15
            byte[] fsUboC3 = Guest(true, new[] { Ldc(4, 0, 3), Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), TexBindless2D(0, 2, 4) });
            got = UboTextures("ubo-handle-c3", fsUboC3, "[" + UboFact(0, 3) + "]", 1u << 3);
            Check(got == "0/0/-", "c3 handle at byte 0 compiles to uboSlot 0 / uboOffset 0: " + got);
            byte[] fsUboC18 = Guest(true, new[] { Ldc(4, 0x7FFC, 18), Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), TexBindless2D(0, 2, 4) });
            got = UboTextures("ubo-handle-c18", fsUboC18, "[" + UboFact(0x7FFC / 4, 18) + "]", 1u << 18);
            Check(got == "15/32764/-", "c18 handle at byte 0x7FFC compiles to uboSlot 15 / uboOffset 32764: " + got);

            // 同一个片元着色器两张 UBO 句柄贴图（c4 0x400、c6 0x10）：各自的来源，不串
            byte[] fsUboTwo = Guest(true, new[] {
                Ldc(4, 0x400, 4), Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), TexBindless2D(8, 2, 4),
                Ldc(5, 0x10, 6), TexBindless2D(12, 2, 5),
                FaddR(0, 8, 12), FaddR(1, 9, 13), FaddR(2, 10, 14), FaddR(3, 11, 15) });
            got = UboTextures("ubo-handle-two", fsUboTwo, "[" + UboFact(256, 4) + "," + UboFact(4, 6) + "]", (1u << 4) | (1u << 6));
            Check(got == "1/1024/-;3/16/-", "two user-UBO handles keep their own uboSlot / uboOffset: " + got);

            // 缺精确事实：如实报 MISSING_FACT，坐标是「这个 UBO 句柄」（宿主按它读 UBO 补事实）；
            //   同 handle 的组合槽事实、别的 UBO 里同偏移的事实都不借
            got = UboTextures("ubo-handle-missing", fsUboB,
                "[{\"stage\":\"fs\",\"handle\":256,\"cbufSlot\":-1,\"samplerType\":\"2d\",\"format\":\"R8G8B8A8Unorm\",\"isBuffer\":false,\"normalized\":true,\"separate\":false,\"arrayLength\":1}," +
                UboFact(256, 5) + "]", 1u << 4);
            Check(got.StartsWith("MISSING_FACT ", StringComparison.Ordinal) && got.EndsWith("has no source (stage=fs,handle=256,cbufSlot=4)", StringComparison.Ordinal),
                "a c4 handle without its exact fact is MISSING_FACT at (fs, 256, 4): " + got);

            // 文明六双用户 UBO 分离句柄（c15 字节 0x10 / 字 4、c16 字节 0x18 / 字 6，LOP.OR 拼成 SeparateSamplerHandle）：
            //   打包坐标：cbufSlot = PackSlots(15, 16) = 1114127 (0x11000F)，handle = PackOffsets(4, 6, SeparateSamplerHandle) = 268533764 (0x10018004)。
            //   必须走完整 DirectShaderCompiler.Compile（含 DirectProgram.Parse → 翻译 → ResolvePoolSlots → JSON 输出），不绕过请求解析。
            {
                int sepSlots = TextureHandle.PackSlots(15, 16);
                int sepHandle = TextureHandle.PackOffsets(4, 6, TextureHandleType.SeparateSamplerHandle);
                uint cbUse1516 = (1u << 15) | (1u << 16);
                byte[] fsSep2D = Guest(true, new[] {
                    Ldc(6, 0x10, 15), Ldc(7, 0x18, 16), LopOr(4, 6, 7),
                    Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), TexBindless2D(0, 2, 4) });
                string missSep = UboTextures("ubo-sep-missing", fsSep2D, "[]", cbUse1516);
                Check(missSep.StartsWith("MISSING_FACT ", StringComparison.Ordinal) &&
                      missSep.EndsWith("has no source (stage=fs,handle=4,cbufSlot=15)", StringComparison.Ordinal),
                    "c15/c16 separate handle without fact reports unpacked MISSING_FACT: " + missSep);

                string sep2DFact = "[" + UboFact(sepHandle, sepSlots) + "]";
                using JsonDocument sep2DResult = ParseResult(DirectShaderCompiler.Compile(
                    RequestJson(profile, "graphics", 1, 1, "ubo-sep-2d", vs, fsSep2D, textureFacts: sep2DFact, fsCbUse: cbUse1516)));
                JsonElement b2d = sep2DResult.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray()
                    .Single(b => b.GetProperty("kind").GetString() == "texture");
                Check(!b2d.TryGetProperty("slot", out _) && !b2d.TryGetProperty("uboSlot", out _) &&
                      b2d.GetProperty("uboHandle").GetProperty("slot").GetInt32() == 12 &&
                      b2d.GetProperty("uboHandle").GetProperty("offset").GetInt32() == 16 &&
                      b2d.GetProperty("uboHandle").GetProperty("pair").GetProperty("slot").GetInt32() == 13 &&
                      b2d.GetProperty("uboHandle").GetProperty("pair").GetProperty("offset").GetInt32() == 24 &&
                      !b2d.GetProperty("uboHandle").GetProperty("pair").GetProperty("sid").GetBoolean() &&
                      b2d.GetProperty("sampler").GetProperty("source").GetString() == "ubo" &&
                      b2d.GetProperty("sampler").GetProperty("handle").GetProperty("slot").GetInt32() == 12 &&
                      b2d.GetProperty("sampler").GetProperty("handle").GetProperty("offset").GetInt32() == 16 &&
                      b2d.GetProperty("sampler").GetProperty("handle").GetProperty("pair").GetProperty("slot").GetInt32() == 13 &&
                      b2d.GetProperty("sampler").GetProperty("handle").GetProperty("pair").GetProperty("offset").GetInt32() == 24,
                    "c15/c16 separate 2D compiles end-to-end to uboHandle(pair) + sampler(ubo): " + b2d.GetRawText());

                // TLD 纹素缓冲（buffer-texture）：走同样的 c15/c16 分离句柄，输出 uboHandle(pair) 且不带 sampler
                ulong tldBindless1D = 0xdd00000000000000UL | (7UL << 16) | (15UL << 31) | (4UL << 20) | (2UL << 8) | 0UL;
                byte[] fsSepTbuf = Guest(true, new[] {
                    Ldc(6, 0x10, 15), Ldc(7, 0x18, 16), LopOr(4, 6, 7),
                    Fadd32i(2, 0.0f), tldBindless1D });
                string sepTbufFact = "[{\"stage\":\"fs\",\"handle\":" + sepHandle + ",\"cbufSlot\":" + sepSlots +
                    ",\"samplerType\":\"buffer\",\"format\":\"R8G8B8A8Unorm\",\"isBuffer\":true,\"normalized\":false,\"separate\":false,\"arrayLength\":1}]";
                using JsonDocument sepTbufResult = ParseResult(DirectShaderCompiler.Compile(
                    RequestJson(profile, "graphics", 1, 1, "ubo-sep-tbuf", vs, fsSepTbuf, textureFacts: sepTbufFact, fsCbUse: cbUse1516)));
                JsonElement btb = sepTbufResult.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray()
                    .Single(b => b.GetProperty("kind").GetString() == "texture");
                Check(btb.GetProperty("source").GetString() == "buffer-texture" &&
                      !btb.TryGetProperty("slot", out _) && !btb.TryGetProperty("uboSlot", out _) &&
                      !btb.TryGetProperty("sampler", out _) &&
                      btb.GetProperty("uboHandle").GetProperty("slot").GetInt32() == 12 &&
                      btb.GetProperty("uboHandle").GetProperty("offset").GetInt32() == 16 &&
                      btb.GetProperty("uboHandle").GetProperty("pair").GetProperty("slot").GetInt32() == 13 &&
                      btb.GetProperty("uboHandle").GetProperty("pair").GetProperty("offset").GetInt32() == 24,
                    "c15/c16 separate buffer-texture compiles end-to-end to uboHandle(pair) without sampler: " + btb.GetRawText());

                // 负对照：非法打包句柄（类型 4 或 cbuf 越界 c19）仍被 DirectProgram.Parse 按 MISSING_FIELD 拒收
                int badTypeHandle = TextureHandle.PackOffsets(4, 6, TextureHandleType.Direct);
                int badSlot = TextureHandle.PackSlots(15, 19);
                Throws("MISSING_FIELD", () => DirectShaderCompiler.Compile(
                    RequestJson(profile, "graphics", 1, 1, "ubo-sep-bad-type", vs, fsSep2D, textureFacts: "[" + UboFact(badTypeHandle, sepSlots) + "]", fsCbUse: cbUse1516)),
                    "DirectProgram.Parse rejects invalid packed handle type 4");
                Throws("MISSING_FIELD", () => DirectShaderCompiler.Compile(
                    RequestJson(profile, "graphics", 1, 1, "ubo-sep-bad-slot", vs, fsSep2D, textureFacts: "[" + UboFact(sepHandle, badSlot) + "]", fsCbUse: cbUse1516)),
                    "DirectProgram.Parse rejects packed cbufSlot outside c3..c18");
            }
        }

        // C2 探针：c2 句柄表里的运行时句柄（先看现实现拒在哪一句）。
        {
            byte[] fsC2 = Guest(true, new[] { Ldc(4, 0x20, 2), Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), TexBindless2D(0, 2, 4) });
            const string c2Fact = "[{\"stage\":\"fs\",\"handle\":8,\"cbufSlot\":2,\"samplerType\":\"2d\",\"format\":\"R8G8B8A8Unorm\",\"isBuffer\":false,\"normalized\":true,\"separate\":false,\"arrayLength\":1}]";
            try
            {
                using JsonDocument r = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "c2-runtime-handle", vs, fsC2, textureFacts: c2Fact)));
                JsonElement c2Binding = r.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray()
                    .First(b => b.GetProperty("kind").GetString() == "texture");
                Check(c2Binding.GetProperty("slot").GetInt32() == 8 && c2Binding.GetProperty("count").GetInt32() == 1,
                    "c2 handle-table single texture binds by handle value: " + c2Binding.GetRawText());
            }
            catch (DirectCompileException error)
            {
                Check(false, "c2 handle-table single texture binds by handle value: " + error.Code + " " + error.Message);
            }
        }

        // 1) 接口全覆盖（接口新增方法时这里先红）。
        var interfaceMethods = typeof(IGpuAccessor).GetMethods().Where(m => m.DeclaringType == typeof(IGpuAccessor)).ToList();
        var classMethods = typeof(DirectGpuAccessor).GetMethods().Where(m => m.DeclaringType == typeof(DirectGpuAccessor))
            .ToDictionary(m => m.Name + "/" + string.Join(",", m.GetParameters().Select(p => p.ParameterType.Name)), StringComparer.Ordinal);
        foreach (var method in interfaceMethods)
        {
            string key = method.Name + "/" + string.Join(",", method.GetParameters().Select(p => p.ParameterType.Name));
            Check(classMethods.ContainsKey(key), "DirectGpuAccessor overrides " + key);
        }
        Check(interfaceMethods.Count >= 50, "interface method inventory saw " + interfaceMethods.Count);

        // 1b) enabled profile 合成：设备 caps + 编译器常量/哈希。硬件支持不等于 enabled，
        //     同一 caps 必须给出同一 profileHash，且合成结果能被请求消费者 DirectProfile.Parse 接受。
        {
            const string closure = "synthetic-closure-v1";
            byte[] caps = CapsJson();
            byte[] composed = DirectProfileComposer.Compose(caps, closure);
            using (JsonDocument oldProfile = JsonDocument.Parse(composed))
            {
                var oldCaps = DirectProfile.Parse(oldProfile.RootElement, "legacy profile").Caps;
                Check(!oldCaps.RequiresLinkedVaryingInterface && oldCaps.MaximumVertexOutputComponents == 0 &&
                    oldCaps.MaximumFragmentInputComponents == 0, "old profile missing linked fields keeps legacy policy");
            }
            using (JsonDocument legacy = JsonDocument.Parse(caps))
            {
                var parsed = DirectDeviceCaps.Parse(legacy.RootElement, "legacy caps");
                Check(parsed.MaxVertexOutputComponents == null && parsed.MaxFragmentInputComponents == null,
                    "legacy missing varying limits remain unknown, not zero");
            }
            var measured = System.Text.Json.Nodes.JsonNode.Parse(caps);
            measured["limits"]["maxVertexOutputComponents"] = 64;
            measured["limits"]["maxFragmentInputComponents"] = 128;
            using (JsonDocument current = JsonDocument.Parse(measured.ToJsonString()))
            {
                var parsed = DirectDeviceCaps.Parse(current.RootElement, "measured caps");
                Check(parsed.MaxVertexOutputComponents == 64 && parsed.MaxFragmentInputComponents == 128,
                    "measured varying limits retain exact device values");
            }
            byte[] factProfile = DirectProfileComposer.Compose(Encoding.UTF8.GetBytes(measured.ToJsonString()), closure);
            Check(!composed.SequenceEqual(factProfile), "new measured limits intentionally change global profile bytes");
            using (JsonDocument facts = JsonDocument.Parse(factProfile))
            using (JsonDocument old = JsonDocument.Parse(composed))
            {
                var parsed = DirectProfile.Parse(facts.RootElement, "global fact profile").Caps;
                Check(!parsed.RequiresLinkedVaryingInterface && parsed.MaximumVertexOutputComponents == 64 &&
                    parsed.MaximumFragmentInputComponents == 128, "global profile retains facts but never enables linked policy");
                Check(facts.RootElement.GetProperty("profileHash").GetString() != old.RootElement.GetProperty("profileHash").GetString(),
                    "new measured limits intentionally invalidate global profile hash once");
                Check(!facts.RootElement.GetProperty("capabilities").TryGetProperty("requiresLinkedVaryingInterface", out _),
                    "linked request property is absent from global profile");
            }
            var globalLinked = System.Text.Json.Nodes.JsonNode.Parse(factProfile);
            globalLinked["capabilities"]["requiresLinkedVaryingInterface"] = true;
            Throws("INVALID_JSON", () => {
                using JsonDocument doc = JsonDocument.Parse(globalLinked.ToJsonString());
                DirectProfile.Parse(doc.RootElement, "invalid global linked policy");
            }, "global profile rejects per-request linked policy");
            foreach (string field in new[] { "maxVertexOutputComponents", "maxFragmentInputComponents" })
            {
                string duplicate = measured.ToJsonString().Replace("\"" + field + "\":",
                    "\"" + field + "\":32,\"" + field + "\":");
                Throws("DUPLICATE_KEY", () => DirectProfileComposer.Compose(
                    Encoding.UTF8.GetBytes(duplicate), closure), "reject duplicate varying limit " + field);
                var partial = measured.DeepClone();
                partial["limits"].AsObject().Remove(field);
                using JsonDocument doc = JsonDocument.Parse(partial.ToJsonString());
                var parsed = DirectDeviceCaps.Parse(doc.RootElement, "partial varying caps");
                Check(field == "maxVertexOutputComponents"
                    ? parsed.MaxVertexOutputComponents == null && parsed.MaxFragmentInputComponents == 128
                    : parsed.MaxFragmentInputComponents == null && parsed.MaxVertexOutputComponents == 64,
                    "missing one varying limit does not erase the other " + field);
            }
            foreach (string field in new[] { "maxVertexOutputComponents", "maxFragmentInputComponents" })
            foreach (string invalid in new[] { "0", "-1", "4294967296", "null", "\"64\"", "1.5" })
            {
                var broken = measured.DeepClone();
                broken["limits"][field] = System.Text.Json.Nodes.JsonNode.Parse(invalid);
                Throws("MISSING_FIELD", () => {
                    using JsonDocument doc = JsonDocument.Parse(broken.ToJsonString());
                    DirectDeviceCaps.Parse(doc.RootElement, "invalid varying caps");
                }, "reject invalid measured varying limit " + field + "=" + invalid);
            }
            foreach (string field in new[] { "maxVertexOutputComponents", "maxFragmentInputComponents" })
            {
                var tooWide = measured.DeepClone();
                tooWide["limits"][field] = 2147483648L;
                Throws("UNSUPPORTED_PROFILE", () => DirectProfileComposer.Compose(
                    Encoding.UTF8.GetBytes(tooWide.ToJsonString()), closure),
                    "composer rejects uint limit outside translator int range " + field);
            }
            using (JsonDocument doc = JsonDocument.Parse(composed))
            {
                JsonElement root = doc.RootElement;
                Check(root.GetProperty("schema").GetString() == DirectProfile.Schema, "composed profile schema");
                string hash = root.GetProperty("profileHash").GetString();
                Check(hash.Length == 71 && hash.StartsWith("sha256-", StringComparison.Ordinal),
                    "composed profileHash is sha256-<64hex>");
                Check(root.GetProperty("supportLayout").GetProperty("hash").GetString() == SupportLayout.Compile().Hash,
                    "composed supportLayout.hash is this translator closure's layout");
                Check(root.GetProperty("runtimeCompilerABI").GetString() == DirectProfile.CompilerAbi, "composed compiler ABI");
                Check(root.GetProperty("translatorClosure").GetString() == closure, "composed translator closure");
                Check(root.GetProperty("targetEnv").GetString() == DirectProfile.TargetEnv, "composed target env");
                Check(root.GetProperty("apiVersion").GetString() == "1.1", "composed apiVersion");
                JsonElement profileCaps = root.GetProperty("capabilities");
                Check(profileCaps.GetProperty("hasVectorIndexingBug").GetBoolean(), "qualcomm vector indexing bug is enabled");
                Check(!profileCaps.GetProperty("supportsGeometryShader").GetBoolean(), "geometry is not enabled");
                Check(!profileCaps.GetProperty("supportsFragmentShaderInterlock").GetBoolean(),
                    "interlock is not enabled when the extension is absent");
                Check(profileCaps.GetProperty("maximumUniformBuffersPerStage").GetUInt32() == 12,
                    "descriptor limits follow the device");
                Check(profileCaps.GetProperty("maximumTexturesPerStage").GetUInt32() == 64, "texture limit clamped to the layout");
                DirectProfile.Parse(root, "composed");
            }
            Check(composed.SequenceEqual(DirectProfileComposer.Compose(CapsJson(), closure)),
                "same caps compose the same profile bytes");
            // Two heap sizes reported by the same 9400 in the warm-seed incident.
            const ulong firstHeap = 16157020160UL, secondHeap = 16157024256UL;
            byte[] firstHeapProfile = DirectProfileComposer.Compose(CapsJson(deviceLocalBytes: firstHeap), closure);
            byte[] secondHeapProfile = DirectProfileComposer.Compose(CapsJson(deviceLocalBytes: secondHeap), closure);
            byte[] fewerTexturesProfile = DirectProfileComposer.Compose(
                CapsJson(sampledImages: 32, deviceLocalBytes: firstHeap), closure);
            using (JsonDocument first = JsonDocument.Parse(firstHeapProfile))
            using (JsonDocument second = JsonDocument.Parse(secondHeapProfile))
            using (JsonDocument fewerTextures = JsonDocument.Parse(fewerTexturesProfile))
            {
                string profileHash = first.RootElement.GetProperty("profileHash").GetString();
                byte[] seedHash = SHA256.HashData(firstHeapProfile);
                Check(first.RootElement.GetProperty("capabilities").GetProperty("maximumGpuMemory").GetUInt64() == 0,
                    "compiler profile v1 keeps maximumGpuMemory at zero");
                Check(firstHeapProfile.SequenceEqual(secondHeapProfile), "heap-size drift preserves exact profile bytes");
                Check(profileHash == second.RootElement.GetProperty("profileHash").GetString(),
                    "heap-size drift preserves offline profileHash");
                Check(seedHash.SequenceEqual(SHA256.HashData(secondHeapProfile)),
                    "heap-size drift preserves the full profile digest used by warm seeds");
                Check(profileHash != fewerTextures.RootElement.GetProperty("profileHash").GetString() &&
                      !seedHash.SequenceEqual(SHA256.HashData(fewerTexturesProfile)),
                    "a changed descriptor limit still changes both profile digests");
            }
            byte[] gsEnabled = DirectProfileComposer.Compose(CapsJson(geometry: true), closure);
            Check(!composed.SequenceEqual(gsEnabled), "enabled geometry changes the profile");
            using (JsonDocument enabled = JsonDocument.Parse(gsEnabled))
                Check(DirectProfile.Parse(enabled.RootElement, "gs profile").Caps.SupportsGeometryShader,
                    "enabled geometry reaches compiler profile");
            // #1456：capprobe 位是写进 profile 的设备事实——同 caps 不同判定必须产出不同 profileHash。
            byte[] gsOcc = DirectProfileComposer.Compose(CapsJson(geometry: true, gsOccQuery: true), closure);
            Check(!composed.SequenceEqual(gsOcc), "gs occlusion-query bit must change the profile");
            Check(JsonDocument.Parse(gsOcc).RootElement.GetProperty("capabilities")
                .GetProperty("supportsGeometryShaderOcclusionQuery").GetBoolean(),
                "gs occlusion-query bit recorded in profile capabilities");
            byte[] interlock = DirectProfileComposer.Compose(CapsJson(interlock: true), closure);
            Check(!composed.SequenceEqual(interlock), "enabling the interlock extension changes the profile");
            Check(JsonDocument.Parse(interlock).RootElement.GetProperty("capabilities")
                .GetProperty("supportsFragmentShaderInterlock").GetBoolean(), "interlock follows the enabled extension");
            Check(!composed.SequenceEqual(DirectProfileComposer.Compose(CapsJson(sampledImages: 32), closure)),
                "different device limits compose a different profile");
            Check(JsonDocument.Parse(DirectProfileComposer.Compose(CapsJson(sampledImages: 32), closure))
                .RootElement.GetProperty("capabilities").GetProperty("maximumTexturesPerStage").GetUInt32() == 32,
                "texture limit follows a smaller device limit");
            // 真机（Adreno 730）报 maxPerStageDescriptorSampledImages=524288；设备上限高于布局时按布局封顶。
            Check(JsonDocument.Parse(DirectProfileComposer.Compose(CapsJson(sampledImages: 524288), closure))
                .RootElement.GetProperty("capabilities").GetProperty("maximumTexturesPerStage").GetUInt32() == 64,
                "a device limit above the descriptor layout clamps to 64");
            // 存储缓冲：翻译器每阶段最多 32 个槽（NVN 存储表 16 + 计算 UBO 指针表 16）；设备报 524288 时按布局封顶 32。
            byte[] storage32Profile = DirectProfileComposer.Compose(CapsJson(storageBuffers: 524288), closure);
            using (JsonDocument storageProfile = JsonDocument.Parse(storage32Profile))
            {
                Check(storageProfile.RootElement.GetProperty("capabilities").GetProperty("maximumStorageBuffersPerStage").GetUInt32() == 32,
                    "compute storage descriptor layout admits all 32 translator slots");
                var storageAllocator = new DirectAllocator(DirectProfile.Parse(storageProfile.RootElement, "storage allocator"));
                for (int i = 0; i < 32; i++) storageAllocator.Storage("cs", i);
                Throws("RESOURCE_LIMIT", () => storageAllocator.Storage("cs", 32),
                    "33rd per-stage storage descriptor exceeds the 32-slot layout");
            }
            Throws("UNSUPPORTED_PROFILE", () => DirectProfileComposer.Compose(CapsJson(schema: "s2a-device-caps-v2"), closure),
                "unknown caps schema rejected");
            Throws("DUPLICATE_KEY", () => DirectProfileComposer.Compose(
                Encoding.UTF8.GetBytes("{\"schema\":\"s2a-device-caps-v1\",\"schema\":\"s2a-device-caps-v1\"}"), closure),
                "duplicate caps key rejected");
            Throws("MISSING_FIELD", () => DirectProfileComposer.Compose(
                Encoding.UTF8.GetBytes("{\"schema\":\"s2a-device-caps-v1\"}"), closure), "caps without fields rejected");
            Throws("UNSUPPORTED_PROFILE", () => DirectProfileComposer.Compose(caps, "bad closure"), "invalid closure rejected");

            // C1：descriptorIndexing 关闭时 profile 必须与「caps 里没有这个对象」逐字节相同；
            // 四位齐才开；缺存储位保持 false；SPIR-V 能力声明必须与 profile 一致。
            byte[] capsOff = CapsJsonWithDescriptorIndexing(enabled: false, storage: true);
            byte[] capsOn = CapsJsonWithDescriptorIndexing(enabled: true, storage: true);
            byte[] capsNoStorage = CapsJsonWithDescriptorIndexing(enabled: true, storage: false);
            byte[] profileOff = DirectProfileComposer.Compose(capsOff, closure);
            Check(composed.SequenceEqual(profileOff),
                "all-false descriptor-indexing bits compose the same profile as their absence");
            Check(profileOff.SequenceEqual(DirectProfileComposer.Compose(capsOff, closure)),
                "descriptor-indexing caps compose deterministically");
            byte[] profileOn = DirectProfileComposer.Compose(capsOn, closure);
            Check(!composed.SequenceEqual(profileOn), "enabling non-uniform indexing changes the profile");
            using (JsonDocument onDoc = JsonDocument.Parse(profileOn))
                Check(onDoc.RootElement.GetProperty("capabilities").GetProperty("supportsShaderNonUniformIndexing").GetBoolean(),
                    "four descriptor-indexing bits enable non-uniform indexing");
            using (JsonDocument noStoreDoc = JsonDocument.Parse(DirectProfileComposer.Compose(capsNoStorage, closure)))
                Check(!noStoreDoc.RootElement.GetProperty("capabilities").GetProperty("supportsShaderNonUniformIndexing").GetBoolean(),
                    "a missing storage non-uniform bit keeps non-uniform indexing disabled");
            string buildClosure = DirectBuildIdentity.TranslatorClosure;
            byte[] buildProfileAbsent = DirectProfileComposer.Compose(CapsJson(), buildClosure);
            byte[] buildProfileOff = DirectProfileComposer.Compose(CapsJsonWithDescriptorIndexing(false, true), buildClosure);
            Check(buildProfileAbsent.SequenceEqual(buildProfileOff),
                "descriptor-indexing bits off compose the same build profile");
            byte[] requestAbsent = RequestJson(buildProfileAbsent, "graphics", 1, 1, "dx-off", vs, fs);
            byte[] requestOff = RequestJson(buildProfileOff, "graphics", 1, 1, "dx-off", vs, fs);
            Check(DirectShaderCompiler.Compile(requestAbsent).SequenceEqual(DirectShaderCompiler.Compile(requestOff)),
                "profile without descriptor indexing compiles byte-identical to the pre-C1 caps");
            using (JsonDocument offDoc = JsonDocument.Parse(profileOff))
            using (JsonDocument onDoc2 = JsonDocument.Parse(profileOn))
            {
                DirectProfile profOff = DirectProfile.Parse(offDoc.RootElement, "caps-off");
                DirectProfile profOn = DirectProfile.Parse(onDoc2.RootElement, "caps-on");
                Throws("SPIRV_INVALID", () => DirectShaderCompiler.ValidateDescriptorIndexing("fs", SpvDescriptorIndexing(true, true, true, true), profOff),
                    "descriptor indexing with profile disabled is rejected");
                DirectShaderCompiler.ValidateDescriptorIndexing("fs", SpvDescriptorIndexing(false, false, false, false), profOff);
                DirectShaderCompiler.ValidateDescriptorIndexing("fs", SpvDescriptorIndexing(true, true, true, true), profOn);
                Throws("SPIRV_INVALID", () => DirectShaderCompiler.ValidateDescriptorIndexing("fs", SpvDescriptorIndexing(true, true, false, true), profOn),
                    "incomplete descriptor indexing declaration with profile enabled is rejected");
                Throws("SPIRV_INVALID", () => DirectShaderCompiler.ValidateDescriptorIndexing("fs", SpvDescriptorIndexing(true, true, true, false), profOn),
                    "missing storage capability with profile enabled is rejected");
            }
        }

        // 1c) 翻译闭包身份（W2.1）：构建期嵌入的闭包是唯一来源，请求里的字符串必须等于它。
        {
            string closure = DirectBuildIdentity.TranslatorClosure;
            Check(DirectBuildIdentity.Rule == "s2a-direct-closure-v2", "closure rule version");
            // v2：构建选项必须进身份（工程文件已在 targets 的输入清单里）。
            Check(DirectBuildIdentity.CompilerOptions.Contains("DefineConstants="), "closure records build options");
            Check(closure.StartsWith("s2a-dc1-", StringComparison.Ordinal) && closure.Length == 8 + 64 &&
                closure.AsSpan(8).ToString().All(c => c is >= '0' and <= '9' or >= 'a' and <= 'f'),
                "translator closure is s2a-dc1-<64 lowercase hex> (" + closure + ")");
            Check(DirectBuildIdentity.SourceCount > 0 && DirectBuildIdentity.SourceBytes > 0,
                "closure covers " + DirectBuildIdentity.SourceCount + " sources");
            Check(DirectIdentity.TranslatorClosure == closure, "identity accessor reads the embedded value");
            using (JsonDocument identity = JsonDocument.Parse(DirectIdentity.Json()))
            {
                JsonElement root = identity.RootElement;
                Check(root.GetProperty("schema").GetString() == DirectIdentity.Schema, "identity JSON schema");
                Check(root.GetProperty("translatorClosure").GetString() == closure,
                    "identity JSON carries the embedded closure");
                Check(root.GetProperty("sourcesDigest").GetString() == DirectBuildIdentity.SourcesDigest,
                    "identity JSON carries the sources digest");
                string mvid = root.GetProperty("moduleVersionId").GetString();
                Check(mvid != null && mvid.Length == 32 && mvid.All(c => c is >= '0' and <= '9' or >= 'a' and <= 'f'),
                    "identity JSON carries a lowercase 32-hex module version id (" + mvid + ")");
                Check(mvid == DirectIdentity.ModuleVersionId, "module version id is this build's");
                Check(!root.GetProperty("sourcesDigest").GetString().Contains(mvid),
                    "binary identity is reported separately from the source closure");
                Check(root.GetProperty("supportLayout").GetString() == SupportLayout.Compile().Hash,
                    "identity JSON carries this build's support layout");
            }
            // 旧的自洽假身份必须被拒绝：请求与 profile 都写同一个按游戏手写的值也不放行。
            byte[] staleProfile = ProfileJson(closure: "synthetic-closure-v1");
            Throws("IDENTITY", () => DirectShaderCompiler.Compile(
                RequestJson(staleProfile, "graphics", 1, 1, "x", vs, fs, closure: "synthetic-closure-v1")),
                "self-consistent but non-build closure rejected");
            Throws("IDENTITY", () => DirectShaderCompiler.Compile(
                RequestJson(profile, "graphics", 1, 1, "x", vs, fs, closure: "synthetic-closure-v1")),
                "request closure differing from the build rejected");
        }

        // 2) 合成 VS/FS 编译；SPIR-V/反射/依赖/支持缓冲。
        byte[] graphicsRequest = RequestJson(profile, "graphics", 1, 1, "req-graphics-1", vs, fs);
        // 先在真实请求解析器证明第三阶段不是被静默丢弃：没有替身解析器、没有游戏数据。
        // 红线在 program.stages 的 GS 拒绝；后续还须经真实翻译检验接口与拓扑。
        {
            byte[] gs = GeometryGuest();
            using var stageStream = new MemoryStream();
            using (var w = new Utf8JsonWriter(stageStream)) WriteStage(w, "gs", gs, 0);
            var requestNode = System.Text.Json.Nodes.JsonNode.Parse(graphicsRequest);
            var oldStages = requestNode["program"]["stages"].AsArray();
            requestNode["program"]["stages"] = new System.Text.Json.Nodes.JsonArray(
                oldStages[0].DeepClone(), oldStages[1].DeepClone(),
                System.Text.Json.Nodes.JsonNode.Parse(stageStream.ToArray()), null, null);
            requestNode["schema"] = DirectShaderCompiler.GraphicsRequestSchemaV2;
            string request = requestNode.ToJsonString();
            using JsonDocument requestDoc = JsonDocument.Parse(request);
            using JsonDocument profileDoc = JsonDocument.Parse(profile);
            try
            {
                DirectProfile parsedProfile = DirectProfile.Parse(profileDoc.RootElement, "profile");
                DirectProgram parsed = DirectProgram.Parse(requestDoc.RootElement.GetProperty("program"), "program", parsedProfile, 2);
                Check(parsed.Stages.Length == 3 && parsed.StageOf("gs") != null &&
                    parsed.StageOf("gs").Code.SequenceEqual(gs), "GS request preserves all three stages and exact GS code");
            }
            catch (DirectCompileException ex)
            {
                Console.Error.WriteLine("GS request rejected: " + ex.Code + " " + ex.Message);
                Check(false, "GS request preserves all three stages and exact GS code");
            }

            Throws("UNSUPPORTED_PROGRAM", () => DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(request)),
                "GS request rejected when geometry is not enabled");
            // 选层几何折叠（设备没有几何着色器）：几何只做「位置、loc0 照搬，Layer = 输入 loc1.w」，翻译器折掉几何、只出 VS + FS，
            //   片元读 loc1.w（平插）不等于特化常量 1026 就丢弃；结果带 layerSelect。上一条（几何算位置、不写层）照旧拒收 = 负对照
            {
                static ulong AldAt(int addr, int reg, bool four = false) =>
                    0xEFD8000000000000UL | (0xFFUL << 39) | ((four ? 3UL : 0UL) << 47) | ((ulong)addr << 20) | (7UL << 16) | (0xFFUL << 8) | (uint)reg;
                static ulong AstAt(int addr, int reg) =>
                    0xEFF0000000000000UL | (0xFFUL << 39) | ((ulong)addr << 20) | (7UL << 16) | (0xFFUL << 8) | (uint)reg;
                ulong emitOne = 0xFBE0000000000000UL | (1UL << 39) | (0xFFUL << 20) | (7UL << 16) | (0xFFUL << 8) | 0xFFUL;
                ulong emitCut = 0xFBE0000000000000UL | (3UL << 39) | (0xFFUL << 20) | (7UL << 16) | (0xFFUL << 8) | 0xFFUL;
                var lops = new List<ulong>();
                for (int v = 0; v < 3; v++)
                    lops.AddRange(new[] { AldAt(0x70, 4, true), Ast4Pos(4), Ald(0, 0, 0), Ast(0, 0, 0), Ald(1, 3, 1), AstAt(0x64, 1), v == 2 ? emitCut : emitOne });
                byte[] lgs = Guest(false, lops.ToArray());
                BinaryPrimitives.WriteUInt32LittleEndian(lgs, 1u | (3u << 5) | (4u << 10));
                BinaryPrimitives.WriteUInt32LittleEndian(lgs.AsSpan(8), 1u << 24);
                BinaryPrimitives.WriteUInt32LittleEndian(lgs.AsSpan(12), 7u << 24);
                BinaryPrimitives.WriteUInt32LittleEndian(lgs.AsSpan(16), 3);
                byte[] lvs = Guest(false, new[] { Ast(0), Ast(1, 3, 0) });
                var layerReq = System.Text.Json.Nodes.JsonNode.Parse(request);
                layerReq["program"]["stages"][0]["code"] = Convert.ToBase64String(lvs);
                layerReq["program"]["stages"][2]["code"] = Convert.ToBase64String(lgs);
                static uint[] Spv(JsonElement st) => MemoryMarshal.Cast<byte, uint>(st.GetProperty("spirv").GetBytesFromBase64()).ToArray();
                try
                {
                    using JsonDocument folded = ParseResult(DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(layerReq.ToJsonString())));
                    JsonElement content = folded.RootElement.GetProperty("content");
                    JsonElement sel = content.GetProperty("layerSelect");
                    Check(sel.GetProperty("location").GetInt32() == 1 && sel.GetProperty("component").GetInt32() == 3 && sel.GetProperty("specId").GetInt32() == 1026,
                        "layer-select GS folds: layerSelect names input loc1.w and spec constant 1026");
                    JsonElement st = content.GetProperty("stages");
                    Check(st.GetArrayLength() == 2 && st[0].GetProperty("stage").GetString() == "vs" && st[1].GetProperty("stage").GetString() == "fs",
                        "folded layer-select program has only VS + FS");
                    uint[] w = Spv(st[1]);
                    bool spec1026 = false, kill = false; var flat = new HashSet<uint>(); var loc1 = new HashSet<uint>(); var inputs = new HashSet<uint>();
                    for (int i = 5; i < w.Length;)
                    {
                        int n = (int)(w[i] >> 16), op = (int)(w[i] & 0xffff);
                        if (n == 0 || i + n > w.Length) throw new InvalidDataException("invalid SPIR-V instruction");
                        if (op == 71 && n >= 4 && w[i + 2] == 1 && w[i + 3] == 1026) spec1026 = true;   // OpDecorate SpecId 1026
                        if (op == 71 && n >= 3 && w[i + 2] == 14) flat.Add(w[i + 1]);                 // Flat
                        if (op == 71 && n >= 4 && w[i + 2] == 30 && w[i + 3] == 1) loc1.Add(w[i + 1]); // Location 1
                        if (op == 59 && n >= 4 && w[i + 3] == 1) inputs.Add(w[i + 2]);                 // OpVariable Input
                        if (op is 252 or 4416 or 5380) kill = true;                                      // OpKill / OpTerminateInvocation / OpDemoteToHelperInvocation
                        i += n;
                    }
                    Check(spec1026 && kill, "folded FS discards against spec constant 1026");
                    Check(loc1.Overlaps(inputs) && loc1.Where(inputs.Contains).All(flat.Contains), "folded FS reads the layer at input location 1 with flat interpolation");
                }
                catch (DirectCompileException ex) { Console.Error.WriteLine("layer-select GS fold rejected: " + ex.Code + " " + ex.Message); Check(false, "layer-select GS folds: layerSelect names input loc1.w and spec constant 1026"); }
                // 负对照：设备有几何着色器时不折（三段照出、没有 layerSelect）
                var layerEnabled = layerReq.DeepClone();
                layerEnabled["profile"] = System.Text.Json.Nodes.JsonNode.Parse(DirectProfileComposer.Compose(CapsJson(geometry: true), DirectBuildIdentity.TranslatorClosure));
                try
                {
                    using JsonDocument kept = ParseResult(DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(layerEnabled.ToJsonString())));
                    JsonElement content = kept.RootElement.GetProperty("content");
                    Check(!content.TryGetProperty("layerSelect", out _) && content.GetProperty("stages").GetArrayLength() == 3,
                        "layer-select GS is not folded when the profile has geometry shaders");
                }
                catch (DirectCompileException ex) { Console.Error.WriteLine("layer-select GS with geometry rejected: " + ex.Code + " " + ex.Message); Check(false, "layer-select GS is not folded when the profile has geometry shaders"); }
                // 负对照：层号不是输入属性（写成 loc0 拷贝之外的常量寄存器）→ 不折、照旧拒收
                var layerConst = layerReq.DeepClone();
                var cops = new List<ulong>(lops); cops.Insert(0, Fadd32i(2, 5)); for (int i = 0; i < cops.Count; i++) if (cops[i] == AstAt(0x64, 1)) cops[i] = AstAt(0x64, 2);
                byte[] cgs = Guest(false, cops.ToArray());
                BinaryPrimitives.WriteUInt32LittleEndian(cgs, 1u | (3u << 5) | (4u << 10));
                BinaryPrimitives.WriteUInt32LittleEndian(cgs.AsSpan(8), 1u << 24);
                BinaryPrimitives.WriteUInt32LittleEndian(cgs.AsSpan(12), 7u << 24);
                BinaryPrimitives.WriteUInt32LittleEndian(cgs.AsSpan(16), 3);
                layerConst["program"]["stages"][2]["code"] = Convert.ToBase64String(cgs);
                Throws("UNSUPPORTED_PROGRAM", () => DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(layerConst.ToJsonString())),
                    "GS whose layer is computed (not an input attribute) is not folded");
                // 负对照：选层几何带按数据剔除（读输入 loc1.x，非 0 就跳过全部发射）——条件发射，折掉会把该剔的图元画出来，不折、照旧拒收
                {
                    static int GSlot(int oi) => oi / 3 * 4 + oi % 3 + 1;
                    static ulong GBra(int from, int to, int pred) => 0xE240000000000000UL | ((ulong)((GSlot(to) - GSlot(from) - 1) * 8 & 0xFFFFFF) << 20) | ((ulong)pred << 16) | 0xFUL;
                    const ulong IsetpNeP0R1 = 0x3660000000000000UL | (5UL << 49) | (7UL << 39) | (7UL << 16) | (1UL << 8) | 7UL;   // ISETP.NE.AND P0, PT, R1, 0, PT
                    var kops = new List<ulong> { Ald(1, 0, 1), IsetpNeP0R1, 0 };
                    kops.AddRange(lops);
                    kops[2] = GBra(2, kops.Count, 0);   // @P0 BRA 到末尾（Guest 在指令之后补 EXIT）
                    byte[] kgs = Guest(false, kops.ToArray());
                    BinaryPrimitives.WriteUInt32LittleEndian(kgs, 1u | (3u << 5) | (4u << 10));
                    BinaryPrimitives.WriteUInt32LittleEndian(kgs.AsSpan(8), 1u << 24);
                    BinaryPrimitives.WriteUInt32LittleEndian(kgs.AsSpan(12), 7u << 24);
                    BinaryPrimitives.WriteUInt32LittleEndian(kgs.AsSpan(16), 3);
                    var layerCull = layerReq.DeepClone();
                    layerCull["program"]["stages"][2]["code"] = Convert.ToBase64String(kgs);
                    try
                    {
                        DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(layerCull.ToJsonString()));
                        Check(false, "layer-select GS with data-dependent culling is not folded");
                    }
                    catch (DirectCompileException ex)
                    {
                        Check(ex.Code == "UNSUPPORTED_PROGRAM" && ex.Message.Contains("branches on data"), "layer-select GS with data-dependent culling is not folded");
                        if (!ex.Message.Contains("branches on data")) Console.Error.WriteLine("cull GS rejected for another reason: " + ex.Message);
                    }
                }
            }
            byte[] enabledProfile = DirectProfileComposer.Compose(CapsJson(geometry: true), DirectBuildIdentity.TranslatorClosure);
            requestNode["profile"] = System.Text.Json.Nodes.JsonNode.Parse(enabledProfile);
            byte[] enabledRequest = Encoding.UTF8.GetBytes(requestNode.ToJsonString());
            var linkedGeometry = requestNode.DeepClone();
            linkedGeometry["requiresLinkedVaryingInterface"] = true;
            Throws("UNSUPPORTED_PROGRAM", () => DirectShaderCompiler.Compile(
                Encoding.UTF8.GetBytes(linkedGeometry.ToJsonString())), "linked request rejects VS->GS->FS");
            {
                var badSlot = requestNode.DeepClone();
                var badStages = badSlot["program"]["stages"].AsArray();
                (badStages[1], badStages[2]) = (badStages[2].DeepClone(), badStages[1].DeepClone());
                Throws("INVALID_JSON", () => DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(badSlot.ToJsonString())),
                    "v2 rejects a stage in the wrong NVN slot");
                var shortSlots = requestNode.DeepClone();
                shortSlots["program"]["stages"].AsArray().RemoveAt(4);
                Throws("INVALID_JSON", () => DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(shortSlots.ToJsonString())),
                    "v2 requires all five slots including null slots");
                var wrongHeader = requestNode.DeepClone();
                wrongHeader["program"]["stages"][2]["code"] = Convert.ToBase64String(vs);
                Throws("INVALID_JSON", () => DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(wrongHeader.ToJsonString())),
                    "v2 rejects a GS slot containing a VS header");
                var missingFs = requestNode.DeepClone();
                missingFs["program"]["stages"][1] = null;
                Throws("UNSUPPORTED_PROGRAM", () => DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(missingFs.ToJsonString())),
                    "v2 rejects VS+GS without FS");
                // 几何阶段 SPIR-V 的执行模式与发顶点数（OpExecutionMode = 16、OpEmitVertex = 218）
                static (HashSet<uint> modes, int emits) GsSpirv(byte[] result)
                {
                    using JsonDocument doc = JsonDocument.Parse(result);
                    JsonElement st = doc.RootElement.GetProperty("content").GetProperty("stages");
                    var modes = new HashSet<uint>(); int emits = 0;
                    foreach (JsonElement s in st.EnumerateArray())
                    {
                        if (s.GetProperty("stage").GetString() != "gs") continue;
                        uint[] w = MemoryMarshal.Cast<byte, uint>(s.GetProperty("spirv").GetBytesFromBase64()).ToArray();
                        for (int i = 5; i < w.Length;)
                        {
                            int n = (int)(w[i] >> 16); if (n == 0 || i + n > w.Length) throw new InvalidDataException("invalid SPIR-V instruction");
                            if ((w[i] & 0xffff) == 16 && n >= 3) modes.Add(w[i + 2]);
                            if ((w[i] & 0xffff) == 218) emits++;
                            i += n;
                        }
                    }
                    return (modes, emits);
                }
                // 邻接三角形：编得出，GS 的输入执行模式是 InputTrianglesAdjacency（23），不是普通三角形（22）
                var adjacent = requestNode.DeepClone();
                adjacent["program"]["graphicsState"]["topology"] = "TrianglesAdjacency";
                try
                {
                    var (am, _) = GsSpirv(DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(adjacent.ToJsonString())));
                    Check(am.Contains(23) && !am.Contains(22), "GS adjacency compiles with the InputTrianglesAdjacency execution mode");
                }
                catch (DirectCompileException ex) { Console.Error.WriteLine("GS adjacency rejected: " + ex.Code + " " + ex.Message); Check(false, "GS adjacency compiles with the InputTrianglesAdjacency execution mode"); }
                var oldVersion = requestNode.DeepClone();
                oldVersion["schema"] = DirectShaderCompiler.RequestSchema;
                Throws("UNSUPPORTED_PROGRAM", () => DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(oldVersion.ToJsonString())),
                    "v1 does not silently accept geometry");
                // 直通型几何头：profile 不支持 NV passthrough（同安卓设备），翻译器生成等价的普通 GS——编得出、三段齐、GS 里有发顶点
                var passthrough = requestNode.DeepClone();
                byte[] pt = GeometryGuest(); pt[3] |= 1;
                passthrough["program"]["stages"][2]["code"] = Convert.ToBase64String(pt);
                try
                {
                    byte[] pr = DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(passthrough.ToJsonString()));
                    var (_, pe) = GsSpirv(pr);
                    Check(pe >= 1, "GS passthrough header compiles to an emulated GS that emits vertices");
                }
                catch (DirectCompileException ex) { Console.Error.WriteLine("GS passthrough rejected: " + ex.Code + " " + ex.Message); Check(false, "GS passthrough header compiles to an emulated GS that emits vertices"); }
                var viewport = requestNode.DeepClone();
                viewport["program"]["stages"][2]["code"] = Convert.ToBase64String(GeometryGuest(viewportIndex: true));
                Throws("UNSUPPORTED_PROGRAM", () => DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(viewport.ToJsonString())),
                    "GS viewport index remains unsupported");
                // 几何阶段写视口掩码（#2897）：直连回放只有 1 个视口，翻译器照 Ryujinx 无视口数组扩展宿主的语义丢掉写入；
                //   期望手写：编得出、GS 照常发 3 个顶点、依赖里记一条具名的 ViewportMask。视口号（上一条）仍拒，不因此放宽
                var mask = requestNode.DeepClone();
                mask["program"]["stages"][2]["code"] = Convert.ToBase64String(GeometryGuest(viewportMask: true));
                try
                {
                    byte[] mr = DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(mask.ToJsonString()));
                    var (_, me) = GsSpirv(mr);
                    Check(me == 3, "GS viewport mask write compiles and still emits three vertices");
                    using JsonDocument md = ParseResult(mr);
                    Check(md.RootElement.GetProperty("content").GetProperty("dependencies").EnumerateArray().Any(d =>
                        d.GetProperty("method").GetString() == "Log" && (d.GetProperty("value").GetString() ?? "") ==
                        "Attribute offset 0x3A0 (ViewportMask) is not supported by the host for stage Geometry."),
                        "GS viewport mask drop is recorded as a named dependency");
                }
                catch (DirectCompileException ex) { Console.Error.WriteLine("GS viewport mask rejected: " + ex.Code + " " + ex.Message); Check(false, "GS viewport mask write compiles and still emits three vertices"); }
            }
            try
            {
                using JsonDocument translated = ParseResult(DirectShaderCompiler.Compile(enabledRequest));
                JsonElement stages = translated.RootElement.GetProperty("content").GetProperty("stages");
                Check(stages.GetArrayLength() == 3 && stages[0].GetProperty("stage").GetString() == "vs" &&
                    stages[1].GetProperty("stage").GetString() == "gs" && stages[2].GetProperty("stage").GetString() == "fs",
                    "GS compilation uses VS->GS->FS execution order");
                if (stages.GetArrayLength() == 3)
                {
                    uint[] words = MemoryMarshal.Cast<byte, uint>(stages[1].GetProperty("spirv").GetBytesFromBase64()).ToArray();
                    var instructions = new List<uint[]>();
                    for (int i = 5; i < words.Length;)
                    {
                        int count = (int)(words[i] >> 16);
                        if (count == 0 || i + count > words.Length) throw new InvalidDataException("invalid SPIR-V instruction");
                        instructions.Add(words[i..(i + count)]); i += count;
                    }
                    Check(instructions.Any(x => (x[0] & 0xffff) == 15 && x[1] == 3), "GS SPIR-V entry execution model Geometry");
                    bool Mode(uint mode, uint? value = null) => instructions.Any(x => (x[0] & 0xffff) == 16 && x.Length >= 3 &&
                        x[2] == mode && (!value.HasValue || x.Length >= 4 && x[3] == value.Value));
                    Check(Mode(22) && Mode(29) && Mode(26, 3) && Mode(0, 1),
                        "GS topology is triangles -> triangle strip, max 3 vertices, one invocation");
                    Check(instructions.Count(x => (x[0] & 0xffff) == 218) == 3 && instructions.Count(x => (x[0] & 0xffff) == 219) == 1,
                        "GS emits three vertices and ends one primitive");
                    var locations = instructions.Where(x => (x[0] & 0xffff) == 71 && x.Length >= 4 && x[2] == 30)
                        .ToDictionary(x => x[1], x => x[3]);
                    var variables = instructions.Where(x => (x[0] & 0xffff) == 59 && x.Length >= 4).ToArray();
                    Check(variables.Any(x => x[3] == 1 && locations.TryGetValue(x[2], out uint loc) && loc == 0) &&
                        variables.Any(x => x[3] == 3 && locations.TryGetValue(x[2], out uint loc) && loc == 0),
                        "GS consumes and produces location 0");
                    var vsOut = ShaderInterface(stages[0], 3);
                    var gsIn = ShaderInterface(stages[1], 1, stripVertexArray: true);
                    var gsOut = ShaderInterface(stages[1], 3);
                    var fsIn = ShaderInterface(stages[2], 1);
                    Check(gsOut.Count == 1 && gsOut.ContainsKey(0),
                        "native GS output follows actual FS inputs instead of all 32 independent-stage varyings");
                    Check(vsOut.TryGetValue(0, out string vsType) && gsIn.TryGetValue(0, out string gsInType) && vsType == gsInType,
                        "VS output matches GS input location 0 and type");
                    Check(gsOut.TryGetValue(0, out string gsOutType) && fsIn.TryGetValue(0, out string fsType) && gsOutType == fsType,
                        "GS output matches FS input location 0 and type");
                    if (args.Length == 2 && args[0] == "--emit-gs")
                    {
                        Directory.CreateDirectory(args[1]);
                        foreach (JsonElement s in stages.EnumerateArray())
                            File.WriteAllBytes(Path.Combine(args[1], s.GetProperty("stage").GetString() + ".spv"),
                                s.GetProperty("spirv").GetBytesFromBase64());
                    }
                }
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine("GS compile failed: " + ex);
                Check(false, "GS real compiler translation succeeds");
            }
            // VS 与 GS 都没有显式写 location 0，而各自的下游阶段要读它。
            // 只有正确 SetNextStage，翻译器才会在两个生产者补出接口与缺省输出。
            try
            {
                var missingOutputs = requestNode.DeepClone();
                missingOutputs["program"]["stages"][0]["code"] = Convert.ToBase64String(Guest(false, Array.Empty<ulong>()));
                missingOutputs["program"]["stages"][2]["code"] = Convert.ToBase64String(GeometryGuest(omitVaryingOutput: true));
                using JsonDocument linked = ParseResult(DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(missingOutputs.ToJsonString())));
                JsonElement linkedStages = linked.RootElement.GetProperty("content").GetProperty("stages");
                var vsDefaults = ShaderInterface(linkedStages[0], 3);
                var gsNeeds = ShaderInterface(linkedStages[1], 1, stripVertexArray: true);
                var gsDefaults = ShaderInterface(linkedStages[1], 3);
                var fsNeeds = ShaderInterface(linkedStages[2], 1);
                Check(vsDefaults.TryGetValue(0, out string v) && gsNeeds.TryGetValue(0, out string gi) && v == gi,
                    "GS input causes unwritten VS location 0 interface to be synthesized");
                Check(gsDefaults.TryGetValue(0, out string g) && fsNeeds.TryGetValue(0, out string f) && g == f,
                    "FS input causes unwritten GS location 0 interface to be synthesized");
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine("GS linked defaults failed: " + ex);
                Check(false, "GS linked default interface synthesis succeeds");
            }
            // 每个阶段都独立读取客体 c[0]。共享分配器必须在同一个 set 内分配不同 binding，
            // 反射记录与各自实际模块的 DescriptorSet/Binding 必须一致。
            try
            {
                var resources = requestNode.DeepClone();
                var slots = resources["program"]["stages"];
                slots[0]["code"] = Convert.ToBase64String(Guest(false, new[] { Ldc(0, 0), Ast(0) }));
                slots[1]["code"] = Convert.ToBase64String(FsUniform());
                slots[2]["code"] = Convert.ToBase64String(GeometryGuest(uniform: true));
                for (int i = 0; i < 3; i++) slots[i]["constantBufferUse"] = 1;
                using JsonDocument compiled = ParseResult(DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(resources.ToJsonString())));
                JsonElement content = compiled.RootElement.GetProperty("content");
                JsonElement[] stageResults = content.GetProperty("stages").EnumerateArray().ToArray();
                JsonElement[] uniformBindings = content.GetProperty("bindings").EnumerateArray()
                    .Where(b => b.GetProperty("kind").GetString() == "uniform").ToArray();
                Check(uniformBindings.Length == 3 && uniformBindings.Select(b => b.GetProperty("binding").GetUInt32()).Distinct().Count() == 3,
                    "VS, GS and FS uniforms have distinct bindings");
                foreach (string name in new[] { "vs", "gs", "fs" })
                {
                    JsonElement binding = uniformBindings.Single(b => b.GetProperty("stage").GetString() == name);
                    JsonElement stage = stageResults.Single(s => s.GetProperty("stage").GetString() == name);
                    uint set = binding.GetProperty("set").GetUInt32(), index = binding.GetProperty("binding").GetUInt32();
                    Check(set == 0 && binding.GetProperty("slot").GetInt32() == 0 && ShaderBindings(stage).Contains((set, index)),
                        name + " uniform reflection matches its actual SPIR-V set/binding and guest slot");
                }
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine("GS resource fixture failed: " + ex);
                Check(false, "GS per-stage uniform compilation succeeds");
            }

            // 输入图元由请求事实决定；几何头仍固定输出三角带。
            foreach (var (topology, mode, vertices) in new[] { ("Points", 19u, 1), ("Lines", 20u, 2), ("Triangles", 22u, 3) })
            {
                try
                {
                    var variant = requestNode.DeepClone();
                    variant["program"]["graphicsState"]["topology"] = topology;
                    using JsonDocument compiled = ParseResult(DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(variant.ToJsonString())));
                    JsonElement stage = compiled.RootElement.GetProperty("content").GetProperty("stages")[1];
                    uint[] spv = MemoryMarshal.Cast<byte, uint>(stage.GetProperty("spirv").GetBytesFromBase64()).ToArray();
                    bool found = false;
                    for (int i = 5; i < spv.Length; i += (int)(spv[i] >> 16))
                        if ((spv[i] & 0xffff) == 16 && (spv[i] >> 16) >= 3 && spv[i + 2] == mode) found = true;
                    Check(found && GeometryInputArrayLength(stage, 0) == vertices &&
                        stage.GetProperty("info").GetProperty("geometryVerticesPerPrimitive").GetInt32() == 3,
                        "GS " + topology + " input matches SPIR-V mode and input array size; output primitive size is 3");
                    if (args.Length == 2 && args[0] == "--emit-gs")
                        File.WriteAllBytes(Path.Combine(args[1], "gs-" + topology + ".spv"), stage.GetProperty("spirv").GetBytesFromBase64());
                }
                catch (Exception ex)
                {
                    Console.Error.WriteLine("GS " + topology + " fixture failed: " + ex);
                    Check(false, "GS " + topology + " topology compilation succeeds");
                }
            }
        }
        byte[] result = DirectShaderCompiler.Compile(graphicsRequest);
        using (JsonDocument doc = ParseResult(result))
        {
            JsonElement root = doc.RootElement;
            Check(root.GetProperty("schema").GetString() == DirectShaderCompiler.ResultSchema, "result schema");
            JsonElement content = root.GetProperty("content");
            Check(content.GetProperty("contract").GetString() == DirectShaderCompiler.ContentContract, "content contract");
            Check(!content.TryGetProperty("hasUnalignedStorageBuffer", out _), "graphics omits compute alignment reflection");
            Check(!content.TryGetProperty("c0Reads", out _), "graphics omits compute c0 reflection");
            Check(!content.TryGetProperty("supportReads", out _) && !content.TryGetProperty("supportScaleRanges", out _), "graphics omits compute support reflection");
            JsonElement stages = content.GetProperty("stages");
            Check(stages.GetArrayLength() == 2, "two stages");
            Check(stages[0].GetProperty("stage").GetString() == "vs" && stages[1].GetProperty("stage").GetString() == "fs", "stage order");
            foreach (JsonElement stage in stages.EnumerateArray())
            {
                byte[] spv = stage.GetProperty("spirv").GetBytesFromBase64();
                Check(spv.Length > 20 && BitConverter.ToUInt32(spv, 0) == 0x07230203, "SPIR-V magic " + stage.GetProperty("stage").GetString());
                Check(BitConverter.ToUInt32(spv, 4) == 0x00010300, "SPIR-V 1.3 " + stage.GetProperty("stage").GetString());
                Check(stage.GetProperty("spirvSha256").GetString() == Convert.ToHexStringLower(SHA256.HashData(spv)), "SPIR-V digest");
            }
            JsonElement support = content.GetProperty("supportLayout");
            Check(support.GetProperty("binding").GetInt32() == 0 && support.GetProperty("requiredSize").GetInt32() > 0, "support buffer layout");
            Check(support.GetProperty("hash").GetString().StartsWith("sha256-"), "support layout hash");
            JsonElement bindings = content.GetProperty("bindings");
            Check(bindings[0].GetProperty("kind").GetString() == "support" && bindings[0].GetProperty("set").GetInt32() == 0 &&
                  bindings[0].GetProperty("binding").GetInt32() == 0, "support binding first");
            Check(content.GetProperty("dependencies").GetArrayLength() > 10, "query dependencies recorded");
            Check(root.GetProperty("contentHash").GetString().StartsWith("sha256-"), "content hash");
        }

        // #696: exercise the real paired compiler rather than a synthetic SPIR-V pass.
        // Global limits are facts; only the paired request opts into compaction.
        var pairedCaps = System.Text.Json.Nodes.JsonNode.Parse(CapsJson());
        pairedCaps["limits"]["maxVertexOutputComponents"] = 64;
        pairedCaps["limits"]["maxFragmentInputComponents"] = 128;
        byte[] pairedProfile = DirectProfileComposer.Compose(Encoding.UTF8.GetBytes(pairedCaps.ToJsonString()),
            DirectBuildIdentity.TranslatorClosure);
        byte[] absentLinkedRequest = RequestJson(pairedProfile, "graphics", 1, 1, "legacy-linked-omitted", vs, fs);
        var explicitFalse = System.Text.Json.Nodes.JsonNode.Parse(absentLinkedRequest);
        explicitFalse["requiresLinkedVaryingInterface"] = false;
        string duplicatedLinked = explicitFalse.ToJsonString().Replace(
            "\"requiresLinkedVaryingInterface\":false",
            "\"requiresLinkedVaryingInterface\":false,\"requiresLinkedVaryingInterface\":true");
        Throws("DUPLICATE_KEY", () => DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(duplicatedLinked)),
            "linked request rejects duplicate policy keys");
        Check(DirectShaderCompiler.Compile(absentLinkedRequest).SequenceEqual(DirectShaderCompiler.Compile(
            Encoding.UTF8.GetBytes(explicitFalse.ToJsonString()))),
            "explicit false and absent linked request produce identical complete result bytes");
        foreach (string invalid in new[] { "null", "0", "1", "\"true\"", "{}", "[]" })
        {
            var malformed = explicitFalse.DeepClone();
            malformed["requiresLinkedVaryingInterface"] = System.Text.Json.Nodes.JsonNode.Parse(invalid);
            Throws("INVALID_JSON", () => DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(malformed.ToJsonString())),
                "linked request rejects nonboolean " + invalid);
        }
        // Unknown limits do not prevent linking; measured positive limits still constrain it.
        using (JsonDocument unknown = ParseResult(DirectShaderCompiler.Compile(RequestJson(
            profile, "graphics", 1, 1, "linked-unknown-limits", vs, fs, linked: true))))
            Check(unknown.RootElement.GetProperty("content").GetProperty("stages").GetArrayLength() == 2,
                "linked accepts legacy profile with both limits unknown");
        foreach (string field in new[] { "maxVertexOutputComponents", "maxFragmentInputComponents" })
        {
            var partial = pairedCaps.DeepClone();
            partial["limits"].AsObject().Remove(field);
            byte[] partialProfile = DirectProfileComposer.Compose(Encoding.UTF8.GetBytes(partial.ToJsonString()),
                DirectBuildIdentity.TranslatorClosure);
            using JsonDocument partialLinkedResult = ParseResult(DirectShaderCompiler.Compile(RequestJson(
                partialProfile, "graphics", 1, 1, "linked-partial", vs, fs, linked: true)));
            Check(partialLinkedResult.RootElement.GetProperty("content").GetProperty("stages").GetArrayLength() == 2,
                "linked accepts missing device limit " + field);
        }
        foreach (string field in new[] { "maxVertexOutputComponents", "maxFragmentInputComponents" })
        {
            var constrained = pairedCaps.DeepClone();
            constrained["limits"][field] = 1;
            byte[] constrainedProfile = DirectProfileComposer.Compose(Encoding.UTF8.GetBytes(constrained.ToJsonString()),
                DirectBuildIdentity.TranslatorClosure);
            bool rejectedByBudget = false;
            try
            {
                DirectShaderCompiler.Compile(RequestJson(constrainedProfile, "graphics", 1, 1, "linked-over-budget",
                    Guest(false, new[] { Ast(0), Ast(1) }),
                    Guest(true, new[] { Ald(0), Ald(1, reg: 1), FaddR(0, 0, 1) }, new[] { 0, 1 }), linked: true));
            }
            catch (DirectCompileException error)
            {
                rejectedByBudget = error.Code == "TRANSLATION" &&
                    error.Message.Contains("interface requires") && error.Message.Contains("host limit 1");
            }
            Check(rejectedByBudget, "known positive limit still rejects actual over-budget interface " + field);
        }
        Throws("UNSUPPORTED_PROGRAM", () => DirectShaderCompiler.Compile(RequestJson(
            pairedProfile, "graphics", 1, 1, "linked-vs-only", vs, linked: true)), "linked rejects VS-only");
        Throws("UNSUPPORTED_PROGRAM", () => DirectShaderCompiler.Compile(RequestJson(
            pairedProfile, "compute", 1, 1, "linked-compute", cs: cs, linked: true)), "linked rejects compute");
        foreach (bool sparse in new[] { false, true })
        foreach (bool unwritten in new[] { false, true })
        {
            int[] reads = sparse ? new[] { 0, 31 } : new[] { 0 };
            ulong[] vertexOps = sparse ? new[] { Ast(0), Ast(31) } : new[] { Ast(0) };
            // Downstream reads must still synthesize an interface when the VS
            // does not write it; declarations alone do not prove default values.
            if (unwritten) vertexOps = Array.Empty<ulong>();
            ulong[] fragmentOps = sparse
                ? new[] { Ald(0, reg: 0), Ald(31, reg: 1), FaddR(0, 0, 1) }
                : new[] { Ald(0) };
            using JsonDocument paired = ParseResult(DirectShaderCompiler.Compile(RequestJson(
                pairedProfile, "graphics", 1, 1, "paired-varyings-" + sparse + "-unwritten-" + unwritten,
                Guest(false, vertexOps), Guest(true, fragmentOps, reads), linked: true)));
            JsonElement pairedStages = paired.RootElement.GetProperty("content").GetProperty("stages");
            var producer = ShaderInterface(pairedStages[0], 3);
            var consumer = ShaderInterface(pairedStages[1], 1);
            Check(producer.Count == reads.Length && consumer.Count == reads.Length,
                "paired VS->FS has only actual varying locations; sparse=" + sparse + "; unwritten=" + unwritten);
            foreach (int location in Enumerable.Range(0, reads.Length))
                Check(producer.TryGetValue((uint)location, out string outputType) &&
                    consumer.TryGetValue((uint)location, out string inputType) && outputType == inputType,
                    "paired VS->FS matches location and type " + location);
        }
        // 配对接口表诊断（linkMapDiag）：信封外层带两侧实际发射的 [逻辑, 宿主]，content / contentHash 与不带时逐字节相同。
        // 手算期望（AttributeUsage.LinkedLocations）：共用掩码 = FS 实际读 {3,7} ∪ VS 最终 IR 声明的输出 {0,3,7}，
        // 宿主号 = 掩码里比它小的位数 → VS 0→0、3→1、7→2；FS 3→1、7→2（VS 多写的 0 照发射，两侧同号对上）。
        {
            byte[] mapVs = Guest(false, new[] { Ast(0), Ast(3), Ast(7) });
            byte[] mapFs = Guest(true, new[] { Ald(3, reg: 0), Ald(7, reg: 1), FaddR(0, 0, 1) }, new[] { 3, 7 });
            byte[] plain = RequestJson(pairedProfile, "graphics", 1, 1, "link-map", mapVs, mapFs, linked: true);
            var diagNode = System.Text.Json.Nodes.JsonNode.Parse(plain);
            diagNode["linkMapDiag"] = true;
            byte[] withMap = DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(diagNode.ToJsonString()));
            byte[] withoutMap = DirectShaderCompiler.Compile(plain);
            using JsonDocument a = ParseResult(withMap), b = ParseResult(withoutMap);
            string Side(string side) => a.RootElement.TryGetProperty("linkMap", out var m)
                ? string.Join(",", m.GetProperty(side).EnumerateArray().Select(x => x[0].GetInt32() + ">" + x[1].GetInt32())) : "(missing)";
            Check(Side("vs") == "0>0,3>1,7>2" && Side("fs") == "3>1,7>2",
                "link map diag reports both sides logical>host: vs=" + Side("vs") + " fs=" + Side("fs"));
            Check(!b.RootElement.TryGetProperty("linkMap", out _), "link map is absent unless requested");
            Check(a.RootElement.GetProperty("content").GetRawText() == b.RootElement.GetProperty("content").GetRawText() &&
                a.RootElement.GetProperty("contentHash").GetString() == b.RootElement.GetProperty("contentHash").GetString(),
                "link map diag leaves content and contentHash byte-identical");
            var unlinked = System.Text.Json.Nodes.JsonNode.Parse(RequestJson(pairedProfile, "graphics", 1, 1, "link-map-unlinked", mapVs, mapFs));
            unlinked["linkMapDiag"] = true;
            Throws("UNSUPPORTED_PROGRAM", () => DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(unlinked.ToJsonString())),
                "link map diag without linked request rejected");
        }

        // 2b) 图形阶段的 c0Reads：回放按它决定间接绘制要不要把 GPU 侧的 base instance 拷进 c0 + 0x644。
        //     真实翻译器（DrawParametersReplace）：cbdp 真时 VS 对 c0 + 0x644 / 0x640 的立即读换成内建，读集里不再有；
        //     cbdp 假时照实列出；寄存器下标读 c0 分析不出 → null（未知，回放照旧拷）。
        {
            JsonElement[] C0Stages(ulong[] vsOps, bool cbdp, out string error)
            {
                error = null;
                var node = System.Text.Json.Nodes.JsonNode.Parse(graphicsRequest);
                node["program"]["stages"][0]["code"] = Convert.ToBase64String(Guest(false, vsOps));
                node["program"]["stages"][0]["constantBufferUse"] = 1;
                node["program"]["graphicsState"]["hasConstantBufferDrawParameters"] = cbdp;
                try
                {
                    using JsonDocument d = ParseResult(DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(node.ToJsonString())));
                    return d.RootElement.GetProperty("content").GetProperty("stages").EnumerateArray().Select(x => x.Clone()).ToArray();
                }
                catch (Exception ex) { error = ex.Message; return null; }
            }
            JsonValueKind Kind(JsonElement stage) => stage.TryGetProperty("c0Reads", out var r) ? r.ValueKind : JsonValueKind.Undefined;
            bool Covers(JsonElement stage, int offset) => stage.TryGetProperty("c0Reads", out var reads) && reads.ValueKind == JsonValueKind.Array &&
                reads.EnumerateArray().Any(r => r[0].GetInt32() < offset + 4 && r[0].GetInt32() + r[1].GetInt32() > offset);
            string Show(JsonElement[] st, string err) => err ?? string.Join(" / ", st.Select(x => x.GetProperty("stage").GetString() + "=" +
                (x.TryGetProperty("c0Reads", out var r) ? r.GetRawText() : "(missing)")));
            JsonElement[] binstOff = C0Stages(new[] { Ldc(0, 0x644), Ldc(1, 0x610), FaddR(0, 0, 1), Ast(0) }, false, out string e1);
            Check(binstOff != null && Covers(binstOff[0], 0x644) && Covers(binstOff[0], 0x610),
                "cbdp false: VS c0Reads lists the base-instance word 0x644 and 0x610: " + Show(binstOff, e1));
            JsonElement[] binstOn = C0Stages(new[] { Ldc(0, 0x644), Ldc(1, 0x610), FaddR(0, 0, 1), Ast(0) }, true, out string e2);
            Check(binstOn != null && Kind(binstOn[0]) == JsonValueKind.Array && !Covers(binstOn[0], 0x644) && Covers(binstOn[0], 0x610),
                "cbdp true: VS base-instance read becomes the builtin, c0Reads keeps 0x610 and drops 0x644: " + Show(binstOn, e2));
            JsonElement[] dynamic = C0Stages(new[] { Ald(0, 0, 1), Ldc(0, 0x644, 0, 1), Ast(0) }, true, out string e3);   // 下标来自顶点属性：翻译器折不成常量
            Check(dynamic != null && Kind(dynamic[0]) == JsonValueKind.Null,
                "register-indexed c0 read is unknown (null), never an empty read set: " + Show(dynamic, e3));
            // 下标先 & 0x3f0：真实翻译器的形状（(R1 + imm) >> 2 >> 2、& 3）按取值界证得读 data[lo..hi]
            JsonElement[] masked = C0Stages(new[] { Ald(0, 0, 1), Lop32iAnd(1, 1, 0x3F0), Ldc(0, 0, 0, 1), Ast(0) }, true, out string e4);
            Check(masked != null && Kind(masked[0]) == JsonValueKind.Array && Covers(masked[0], 0x3F0) && !Covers(masked[0], 0x644),
                "masked register index: c0Reads is data[0..63], proven not to read 0x644: " + Show(masked, e4));
            Check(masked != null && masked[0].TryGetProperty("c0ReadsStatic", out var maskedStatic) && maskedStatic.ValueKind == JsonValueKind.Null,
                "bounded dynamic has separate unknown static read set for switch off");
            Check(binstOn != null && binstOn[0].TryGetProperty("c0ReadsStatic", out var staticReads) && staticReads.ValueKind == JsonValueKind.Array &&
                  staticReads.EnumerateArray().Any(r => r[0].GetInt32() <= 0x610 && r[0].GetInt32() + r[1].GetInt32() > 0x610),
                "constant c0 reads retain their static proof when dynamic bounds are off");
            JsonElement[] maskedReach = C0Stages(new[] { Ald(0, 0, 1), Lop32iAnd(1, 1, 0x3F0), Ldc(0, 0x600, 0, 1), Ast(0) }, true, out string e5);
            Check(maskedReach != null && Covers(maskedReach[0], 0x644),
                "negative control: masked register index that can reach 0x644 is a read: " + Show(maskedReach, e5));
            Check(binstOn != null && binstOn.All(x => x.TryGetProperty("c0Reads", out _)), "every graphics stage carries c0Reads");
        }

        // 3) 同快照逐字节一致；transport 不进入内容键。
        byte[] again = DirectShaderCompiler.Compile(graphicsRequest);
        using (JsonDocument a = ParseResult(result)) using (JsonDocument b = ParseResult(again))
            Check(Content(a).SequenceEqual(Content(b)), "same snapshot content bytes identical");
        byte[] otherTransport = RequestJson(profile, "graphics", 99, 7, "req-other", vs, fs);
        using (JsonDocument a = ParseResult(result)) using (JsonDocument b = ParseResult(DirectShaderCompiler.Compile(otherTransport)))
        {
            Check(Content(a).SequenceEqual(Content(b)), "transport excluded from content");
            Check(a.RootElement.GetProperty("contentHash").GetString() == b.RootElement.GetProperty("contentHash").GetString(),
                "content hash transport independent");
        }

        // 4) 附件类型变体：同一代码、不同片元输出类型 -> 新内容键。
        byte[] variantRequest = RequestJson(profile, "graphics", 1, 1, "req-graphics-1", vs, fs, fragmentType: "Sint");
        using (JsonDocument a = ParseResult(result)) using (JsonDocument b = ParseResult(DirectShaderCompiler.Compile(variantRequest)))
            Check(a.RootElement.GetProperty("contentHash").GetString() != b.RootElement.GetProperty("contentHash").GetString(),
                "attachment variant changes content hash");

        // 5) 合成 CS。
        // 只有顶点阶段的图形程序（只写深度的绘制）：结果里一个阶段，就是 vs，带 SPIR-V
        using (JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(
                   RequestJson(profile, "graphics", 1, 1, "req-vs-only", Guest(false, new[] { Ald4(0), Ast4Pos(0) })))))
        {
            JsonElement content = doc.RootElement.GetProperty("content");
            Check(content.GetProperty("kind").GetString() == "graphics", "vs-only kind is graphics");
            JsonElement stages = content.GetProperty("stages");
            Check(stages.GetArrayLength() == 1 && stages[0].GetProperty("stage").GetString() == "vs", "vs-only: exactly one stage, vs");
        }
        // SUST.B 的句柄来自寄存器 R8（CS 的线程号或 FS 输入），不能追到一个固定槽。
        {
            // 对照 JSON 的逻辑容量 64，模块里必须有 65 项且下标上界为 64，不能把越界写夹到真实的第 63 号。
            static bool HasImageTail(JsonElement stage)
            {
                var w = MemoryMarshal.Cast<byte, uint>(stage.GetProperty("spirv").GetBytesFromBase64());
                var constants = new Dictionary<uint, uint>();
                uint image = 0;
                bool array = false, clamp = false;
                for (int i = 5; i < w.Length && w[i] >> 16 != 0; i += (int)(w[i] >> 16))
                {
                    uint op = w[i] & 0xffff, wc = w[i] >> 16;
                    if (op == 43 && wc == 4) constants[w[i + 2]] = w[i + 3];
                    if (op == 25 && w[i + 7] == 2) image = w[i + 1];   // OpTypeImage, Sampled = 2
                    if (op == 28 && w[i + 2] == image && constants.GetValueOrDefault(w[i + 3]) == 65) array = true;
                    if (op == 12 && wc == 7 && w[i + 4] == 38 && constants.GetValueOrDefault(w[i + 6]) == 64) clamp = true;   // GLSL.std.450 UMin
                }
                return array && clamp;
            }
            ulong Store(int dim) => (SustRgba(4, 0, 0, dim) & ~(1UL << 51)) | (8UL << 39);
            byte[] StoreRequest(int dim) => RequestJson(profile, "compute", 2, 1, "image-pool",
                cs: ComputeOps(0xF0C8000002170008UL, Fadd32i(0, 0f), Fadd32i(1, 0f), Store(dim)));
            try
            {
                byte[] store = DirectShaderCompiler.Compile(StoreRequest(3));
                using JsonDocument doc = ParseResult(store);
                var content = doc.RootElement.GetProperty("content");
                var b = content.GetProperty("bindings").EnumerateArray().Single(x => x.GetProperty("kind").GetString() == "image");
                Check(b.GetProperty("pool").GetString() == "image" && b.GetProperty("stage").GetString() == "cs" &&
                      b.GetProperty("count").GetInt32() == 64 && b.GetProperty("rw").GetBoolean() &&
                      !b.TryGetProperty("slot", out _) && StorageImageDecl(content.GetProperty("stages")[0]).images == 1,
                      "compute storage image pool preserves write access, declaration and count");
                Check(HasImageTail(content.GetProperty("stages")[0]), "imageStore out of range goes to dummy slot 64");
            }
            catch (Exception e) { Check(false, "compute storage image pool: " + e.Message); }
            try
            {
                // SULD.B 的结果写到存储缓冲，只读图像不应记成写池。
                ulong load = (SuldRgba(2, 4, 0) & ~(1UL << 51)) | (8UL << 39);
                byte[] read = DirectShaderCompiler.Compile(RequestJson(profile, "compute", 2, 1, "image-pool-read",
                    cs: ComputeOps(0xEF9500310007FF00UL, 0xF0C8000002170008UL, Fadd32i(4, 0f), Fadd32i(5, 0f), load, 0xEEDC200000070002UL),
                    csCbUse: 1));
                using JsonDocument doc = ParseResult(read);
                var b = doc.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray().Single(x => x.GetProperty("kind").GetString() == "image");
                Check(b.GetProperty("pool").GetString() == "image" && !b.GetProperty("rw").GetBoolean(), "read-only compute storage image pool");
                Check(HasImageTail(doc.RootElement.GetProperty("content").GetProperty("stages")[0]), "imageLoad out of range goes to dummy slot 64");
            }
            catch (Exception e) { Check(false, "read-only storage image pool: " + e.Message); }
            try
            {
                // 同一支 CS 先按句柄采样再写图像。两张贴图表都给尾项，采样器的独立长度查询不应跟着变。
                byte[] mixed = DirectShaderCompiler.Compile(RequestJson(profile, "compute", 2, 1, "image-pool-mixed",
                    cs: ComputeOps(0xF0C8000002170008UL, Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), TexBindless2D(4, 2, 8),
                                   Fadd32i(0, 0f), Fadd32i(1, 0f), Store(3))));
                using JsonDocument doc = ParseResult(mixed);
                var content = doc.RootElement.GetProperty("content");
                var pools = content.GetProperty("bindings").EnumerateArray().Where(x => x.TryGetProperty("pool", out _))
                    .ToDictionary(x => x.GetProperty("pool").GetString(), x => x.GetProperty("count").GetInt32());
                Check(pools["image"] == 64 && pools["texture"] == 64 && pools["sampler"] == 8 &&
                      HasImageTail(content.GetProperty("stages")[0]), "mixed image, texture and sampler pools");
            }
            catch (Exception e) { Check(false, "mixed compute pools: " + e.Message); }
            void RejectImagePool(byte[] request, string reason)
            {
                try { DirectShaderCompiler.Compile(request); Check(false, "accepted " + reason); }
                catch (DirectCompileException e)
                { Check(e.Code == "UNSUPPORTED_PROGRAM" && e.Message.Contains(reason), reason + ": " + e.Code + " " + e.Message); }
            }
            string large = Encoding.UTF8.GetString(StoreRequest(3)).Replace("\"textureArrayLength\":64", "\"textureArrayLength\":65535");
            RejectImagePool(Encoding.UTF8.GetBytes(large), "invalid storage image pool length");
            RejectImagePool(StoreRequest(1), "buffer storage image pool");
            RejectImagePool(RequestJson(profile, "graphics", 1, 1, "fs-image-pool", vs,
                Guest(true, new[] { Ald(1, 0, 8), Store(3) }, new[] { 1 })), "graphics storage image pool");
        }
        // 按位读（SULD.D）浮点贴图的存储图像：设备支持无格式读时声明 Unknown + uint（回放按贴图字节数绑 uint 视图），
        //   不支持时保留按读大小的 R32ui（回放按声明格式能建就建、建不了报名跳过）。读的是 1x1 RG32F 曝光那一类（空轨 2nd update 核同形）。
        {
            const string rawFact = "[{\"stage\":\"cs\",\"handle\":74,\"cbufSlot\":-1,\"samplerType\":\"2d\",\"format\":\"R32G32Float\",\"isBuffer\":false,\"normalized\":false,\"separate\":false,\"arrayLength\":1}]";
            string on = Encoding.UTF8.GetString(profile), off = on.Replace("\"supportsImageLoadFormatted\":true", "\"supportsImageLoadFormatted\":false");
            Check(on != off, "profile carries supportsImageLoadFormatted");
            foreach (bool formatless in new[] { true, false })
            {
                byte[] req = RequestJson(Encoding.UTF8.GetBytes(formatless ? on : off), "compute", 2, 1, "suld-raw", cs: ComputeRawImageLoadGuest(), csCbUse: 1, textureFacts: rawFact);
                using JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(req));
                (uint format, bool uintSampled, int images) = StorageImageDecl(doc.RootElement.GetProperty("content").GetProperty("stages")[0]);
                Check(images == 1 && uintSampled && format == (formatless ? 0u : 33u),
                    $"raw SULD.D of an RG32F image: {(formatless ? "Unknown" : "R32ui")} with uint sampled type (got format {format}, uint {uintSampled}, images {images})");
            }
        }
        // 存储图像格式覆盖：BGRA8 家族贴图（格式事实 Bgra8Unorm）由编译器声明 Rgba8 并在 imageLoad / imageStore 互换 R/B；
        //   同形 RGBA8 事实仍走无格式声明、不插互换（行为不变）。对应安卓真机 Adreno B8G8R8A8 不能当存储图像（#2662）。
        {
            string reqJson(string format) =>
                "[{\"stage\":\"cs\",\"handle\":72,\"cbufSlot\":-1,\"samplerType\":\"2d\",\"format\":\"" + format +
                "\",\"isBuffer\":false,\"normalized\":true,\"separate\":false,\"arrayLength\":1}]";
            using (JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(
                       RequestJson(profile, "compute", 2, 1, "img-bgra", cs: ComputeImageLoadStoreGuest(), textureFacts: reqJson("Bgra8Unorm")))))
            {
                JsonElement stage = doc.RootElement.GetProperty("content").GetProperty("stages")[0];
                (uint format, bool uintSampled, int images) = StorageImageDecl(stage);
                byte[] spv = stage.GetProperty("spirv").GetBytesFromBase64();
                Check(images == 1 && !uintSampled && format == 4,
                    $"Bgra8Unorm storage image declares SPIR-V Rgba8 (format 4) with float sampled type (got format {format}, uint {uintSampled}, images {images})");
                Check(CountRbSwapShuffles(spv) == 2, $"Bgra8Unorm image load + store each swap R/B (shuffles {CountRbSwapShuffles(spv)})");
                var fmtDeps = doc.RootElement.GetProperty("content").GetProperty("dependencies").EnumerateArray()
                    .Where(d => d.GetProperty("method").GetString() == "QueryS2AStorageImageFormat").ToArray();
                Check(fmtDeps.Length >= 1 && fmtDeps.Any(d => d.GetProperty("value").GetString() == "Bgra8Unorm"),
                    "Bgra8Unorm storage image records the format override dependency");
            }
            foreach (string other in new[] { "R8G8B8A8Unorm", "Unknown" })
            {
                using JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(
                    RequestJson(profile, "compute", 2, 1, "img-other", cs: ComputeImageLoadStoreGuest(), textureFacts: reqJson(other))));
                JsonElement stage = doc.RootElement.GetProperty("content").GetProperty("stages")[0];
                (uint format, _, int images) = StorageImageDecl(stage);
                byte[] spv = stage.GetProperty("spirv").GetBytesFromBase64();
                Check(images == 1 && format == 0 && CountRbSwapShuffles(spv) == 0,
                    $"{other} storage image keeps the upstream formatless declaration without R/B swap (format {format}, shuffles {CountRbSwapShuffles(spv)})");
            }
        }
        byte[] computeRequest = RequestJson(profile, "compute", 2, 1, "req-compute", cs: cs);
        using (JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(computeRequest)))
        {
            JsonElement content = doc.RootElement.GetProperty("content");
            Check(content.GetProperty("kind").GetString() == "compute", "compute kind");
            Check(content.GetProperty("c0Reads").GetArrayLength() == 0, "compute no c0 actual reads");
            Check(content.GetProperty("supportReads").GetArrayLength() == 0, "compute declared support but no actual loads");
            Check(content.GetProperty("stages").GetArrayLength() == 1 &&
                  content.GetProperty("stages")[0].GetProperty("stage").GetString() == "cs", "compute stage");
        }

        // 5b) 共享内存超过设备上限（profile 32 KB）：最大的线程组数组挪到存储缓冲（DirectSharedSpill，同 iOS SpillFix）。
        //     真实 decoder / translator：STS 写到 0x9000（超出 32 KB）、BAR.SYNC、LDS 读回、再 STS 留住结果。
        {
            byte[] sharedCs = ComputeOps(Fadd32i(0, 1.0f), Sts(0, 0x9000), BarSync, Lds(1, 0x9000), Sts(1, 0x10));
            (JsonElement content, string error) SharedCompile(uint bytes)
            {
                try
                {
                    using JsonDocument d = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "compute", 2, 1, "shared-" + bytes, cs: sharedCs, sharedBytes: bytes)));
                    return (d.RootElement.GetProperty("content").Clone(), null);
                }
                catch (Exception ex) { return (default, ex.Message); }
            }
            uint[] Words(JsonElement content) => MemoryMarshal.Cast<byte, uint>(content.GetProperty("stages")[0].GetProperty("spirv").GetBytesFromBase64()).ToArray();
            IEnumerable<uint[]> Insts(uint[] w) { for (int i = 5; i < w.Length; i += (int)(w[i] >> 16)) yield return w[i..(i + (int)(w[i] >> 16))]; }
            bool HasWorkgroupVar(uint[] w) => Insts(w).Any(x => (x[0] & 0xFFFF) == 59 && x[3] == 4);
            var (big, bigErr) = SharedCompile(40960);
            if (bigErr != null) Check(false, "40 KB shared compute compiles with a spill: " + bigErr);
            else
            {
                uint[] w = Words(big);
                JsonElement[] spills = big.GetProperty("bindings").EnumerateArray().Where(b => b.GetProperty("kind").GetString() == "spill").ToArray();
                Check(spills.Length == 1 && spills[0].GetProperty("set").GetInt32() == 1 && spills[0].GetProperty("bytesPerGroup").GetInt32() == 40960 &&
                      spills[0].GetProperty("stage").GetString() == "cs", "40 KB shared: one spill binding in set 1, 40960 bytes per group");
                Check(!HasWorkgroupVar(w), "40 KB shared: no workgroup variable left in the SPIR-V");
                var consts = Insts(w).Where(x => (x[0] & 0xFFFF) == 43 && x.Length == 4).ToDictionary(x => x[2], x => x[3]);
                var builtins = Insts(w).Where(x => (x[0] & 0xFFFF) == 71 && x.Length == 4 && x[2] == 11).Select(x => x[3]).ToHashSet();
                Check(builtins.Contains(26) && builtins.Contains(24), "spill index uses WorkgroupId and NumWorkgroups");
                // 溢出缓冲的成员带 Coherent（组内调用经 barrier 互相看得见写，同 Workgroup 内存的语义）
                Check(Insts(w).Any(x => (x[0] & 0xFFFF) == 72 && x.Length == 4 && x[2] == 0 && x[3] == 23),
                      "spill buffer member is Coherent so writes are visible across the workgroup after barriers");
                // 每个指向溢出缓冲的访问链：最后一个下标 = OpIAdd(OpIMul(组号, 10240 字), 原下标)
                var defs = new Dictionary<uint, uint[]>();
                foreach (uint[] x in Insts(w)) if ((x[0] & 0xFFFF) is 128 or 132 && x.Length == 5 || (x[0] & 0xFFFF) == 169 && x.Length == 6) defs[x[2]] = x;
                bool Decorated(uint id, uint dec, int value) => Insts(w).Any(x => (x[0] & 0xFFFF) == 71 && x.Length == 4 && x[1] == id && x[2] == dec && x[3] == (uint)value);
                uint spillVar = Insts(w).Where(v => (v[0] & 0xFFFF) == 59 && v[3] == 2).Select(v => v[2]).FirstOrDefault(id =>
                    Decorated(id, 34, spills[0].GetProperty("set").GetInt32()) && Decorated(id, 33, spills[0].GetProperty("binding").GetInt32()));
                uint[][] spillChains = Insts(w).Where(x => (x[0] & 0xFFFF) is 65 or 66 && x.Length >= 5 && x[3] == spillVar).ToArray();
                bool Scaled(uint id) => defs.TryGetValue(id, out var add) && (add[0] & 0xFFFF) == 128 &&
                    new[] { add[3], add[4] }.Any(o => defs.TryGetValue(o, out var mul) && (mul[0] & 0xFFFF) == 132 &&
                        (consts.GetValueOrDefault(mul[3]) == 10240 || consts.GetValueOrDefault(mul[4]) == 10240));
                Check(spillVar != 0 && spillChains.Length >= 3 && spillChains.All(x => Scaled(x[^1])),
                      "every spill access indexes slice (flat group id x 10240 words) + original index: chains " + spillChains.Length);
                // 下标夹在本组片内：加到基址上的那一项 = OpSelect(idx < 10240, idx, 10239)
                bool Clamped(uint id) => defs.TryGetValue(id, out var add) && (add[0] & 0xFFFF) == 128 &&
                    new[] { add[3], add[4] }.Any(o => defs.TryGetValue(o, out var sel) && (sel[0] & 0xFFFF) == 169 && consts.GetValueOrDefault(sel[5]) == 10239);
                Check(spillChains.All(x => Clamped(x[^1])), "every spill index is clamped to the group's slice (select idx < 10240 ? idx : 10239)");
                // 组号基址每个函数算一次：读 WorkgroupId 的次数不随访问次数涨（3 处访问、1 个函数 → 1 次）
                uint gidVar = Insts(w).Where(x => (x[0] & 0xFFFF) == 71 && x.Length == 4 && x[2] == 11 && x[3] == 26).Select(x => x[1]).First();
                int gidLoads = Insts(w).Count(x => (x[0] & 0xFFFF) == 61 && x.Length >= 4 && x[3] == gidVar);
                Check(gidLoads == 1, "the group base is computed once per function, not per access: WorkgroupId loads " + gidLoads);
                var barriers = Insts(w).Where(x => (x[0] & 0xFFFF) == 224).ToArray();
                Check(barriers.Length > 0 && barriers.All(x => (consts.GetValueOrDefault(x[3]) & 0x140) == 0x140),
                      "workgroup barriers also order uniform (spill buffer) memory");
                string spvPath = Path.Combine(Path.GetTempPath(), "s2a-spill-" + Environment.ProcessId + ".spv");
                File.WriteAllBytes(spvPath, big.GetProperty("stages")[0].GetProperty("spirv").GetBytesFromBase64());
                string val = Environment.GetEnvironmentVariable("SPIRV_VAL") ?? "spirv-val";
                try
                {
                    using var proc = System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(val, "--target-env vulkan1.1 \"" + spvPath + "\"")
                        { RedirectStandardError = true, RedirectStandardOutput = true });
                    string msg = proc.StandardError.ReadToEnd() + proc.StandardOutput.ReadToEnd(); proc.WaitForExit();
                    Check(proc.ExitCode == 0, "spilled SPIR-V passes spirv-val (vulkan1.1): " + msg.Trim());
                }
                catch (System.ComponentModel.Win32Exception) { Console.WriteLine("NOTE spirv-val not found: spilled SPIR-V not validated by SPIRV-Tools (set SPIRV_VAL)"); }
                finally { File.Delete(spvPath); }
            }
            var (small, smallErr) = SharedCompile(16384);
            Check(smallErr == null && !small.GetProperty("bindings").EnumerateArray().Any(b => b.GetProperty("kind").GetString() == "spill") && HasWorkgroupVar(Words(small)),
                  "16 KB shared stays in workgroup memory without a spill binding: " + smallErr);
            byte[] noStorageProfile = Encoding.UTF8.GetBytes(Encoding.UTF8.GetString(profile).Replace("\"maximumStorageBuffersPerStage\":16", "\"maximumStorageBuffersPerStage\":0"));
            try {
                DirectShaderCompiler.Compile(RequestJson(noStorageProfile, "compute", 2, 1, "spill-no-storage", cs: sharedCs, sharedBytes: 40960));
                Check(false, "spill without storage descriptors must fail");
            } catch (DirectCompileException error) {
                Check(error.Code == "RESOURCE_LIMIT" && error.Message.Contains("sharedMemoryBytes 40960") && error.Message.Contains("limit 32768"),
                      "failed spill retains reason and reports shared request / device limit: " + error.Code + " " + error.Message);
            }
            var (maxGuest, maxGuestErr) = SharedCompile(48 * 1024);
            Check(maxGuestErr == null && maxGuest.GetProperty("bindings").EnumerateArray().Any(b => b.GetProperty("kind").GetString() == "spill"),
                  "48 KiB guest shared memory is accepted and spilled: " + maxGuestErr);
            var (_, overGuestErr) = SharedCompile(48 * 1024 + 1);
            Check(overGuestErr != null, "guest shared memory over 48 KiB is rejected");
        }

        // 真实 decoder -> translator -> Info.SBuffers -> JSON 反射，补足下方 mapper 单测。
        // 预期来自维护合同 #1111/6531250423：c0 SSBO 表 0x310、UBO 指针表 0x210，步长 16 B。
        // 特意让唯一资源的 translator slot 都为 0，而 0x320 的 NVN slot 必须为 1。
        foreach (var v in new[] { (Offset: 0x310, Nvn: 0, Ptr: -1),
                                 (Offset: 0x320, Nvn: 1, Ptr: -1),
                                 (Offset: 0x220, Nvn: -1, Ptr: 1) })
        {
            using JsonDocument storageDoc = ParseResult(DirectShaderCompiler.Compile(
                RequestJson(profile, "compute", 2, 1, "real-storage-" + v.Offset,
                    cs: ComputeStorageGuest(v.Offset), csCbUse: 1)));
            JsonElement content = storageDoc.RootElement.GetProperty("content");
            JsonElement buffers = content.GetProperty("stages")[0].GetProperty("info").GetProperty("sbuffers");
            Check(buffers.GetArrayLength() == 1, "real CS one translated storage buffer " + v.Offset);
            JsonElement descriptor = buffers[0];
            Check(descriptor.GetProperty("slot").GetInt32() == 0 &&
                  descriptor.GetProperty("sbCbSlot").GetInt32() == 0 &&
                  descriptor.GetProperty("sbCbOffset").GetInt32() == v.Offset / 4,
                "real CS translator ordinal and CB word offset " + v.Offset);
            JsonElement binding = content.GetProperty("bindings").EnumerateArray()
                .Single(b => b.GetProperty("kind").GetString() == "storage");
            Check(binding.GetProperty("stage").GetString() == "cs" &&
                  binding.GetProperty("set").GetInt32() == descriptor.GetProperty("set").GetInt32() &&
                  binding.GetProperty("binding").GetInt32() == descriptor.GetProperty("binding").GetInt32(),
                "real CS descriptor joined by stage/set/binding " + v.Offset);
            Check(!binding.TryGetProperty("slot", out _) &&
                  binding.GetProperty("cbSlot").GetInt32() == 0 &&
                  binding.GetProperty("cbOffset").GetInt32() == v.Offset,
                "real CS runtime CB byte facts without ordinal slot " + v.Offset);
            Check(binding.GetProperty("rw").GetBoolean(), "real CS write flag " + v.Offset);
            int OptionalInt(string name) => binding.TryGetProperty(name, out JsonElement field) ? field.GetInt32() : -1;
            Check(OptionalInt("nvnSlot") == v.Nvn && OptionalInt("uboPtr") == v.Ptr &&
                  OptionalInt("uboSlot") == -1 && OptionalInt("uboOffset") == -1,
                "real CS runtime mapping " + v.Offset);
            // 原封保留系统 c0 声明；这些编译测试不冒充 runtime/parser/真机验证。
            Check(content.GetProperty("bindings").EnumerateArray().Any(b =>
                b.GetProperty("kind").GetString() == "uniform" && b.GetProperty("slot").GetInt32() == 0),
                "real CS preserves system c0 binding " + v.Offset);
        }

        // Precise byte ranges preserve ABI boundaries; runtime decides support/refusal.
        foreach (int offset in new[] { 0x200, 0x204, 0x208, 0x20c, 0x210, 0x310, 0x610, 0x644 })
        {
            int[][] reads = DirectComputeC0Reads.Analyze(C0ReadFixture(offset), 0, 1);
            Check(reads != null && reads.Length == 1 && reads[0].SequenceEqual(new[] { offset, 4 }),
                "exact c0 scalar range " + offset);
        }
        Check(DirectComputeC0Reads.Analyze(C0ReadFixture(0x200, vectorLoad: true), 0, 1)?[0]
            .SequenceEqual(new[] { 0x200, 16 }) == true, "cross-boundary vec4 not narrowed to 12");
        Check(DirectComputeC0Reads.Analyze(C0ReadFixture(0x200, dynamic: true), 0, 1) == null,
            "dynamic c0 read unknown not empty");
        // 非常量下标按取值界（boundDynamic，只给图形阶段）：证得的 vec4 整段记为读；证不了照旧 null。
        {
            string Dyn(int[][] r) => r == null ? "null" : "[" + string.Join(",", r.Select(x => "[0x" + x[0].ToString("x") + "," + x[1] + "]")) + "]";
            bool Hits(int[][] r, int off) => r != null && r.Any(x => x[0] < off + 4 && x[0] + x[1] > off);
            int[][] D(string v, uint mask = 0x3F0, uint imm = 0, bool bound = true) => DirectComputeC0Reads.Analyze(C0DynFixture(v, mask, imm), 0, 1, bound);
            int[][] and = D("and");
            Check(and != null && and.Length == 1 && and[0].SequenceEqual(new[] { 0, 0x400 }) && !Hits(and, 0x644),
                "masked dynamic index (x & 0x3f0) >> 4 is data[0..63]: proven not to read 0x644: " + Dyn(and));
            int[][] reach = D("and", imm: 0x600);
            Check(reach != null && reach[0].SequenceEqual(new[] { 0x600, 0x400 }) && Hits(reach, 0x644),
                "negative control: dynamic index that can reach data[100] reads 0x644: " + Dyn(reach));
            int[][] above = D("and", imm: 0x650);
            Check(above != null && above[0].SequenceEqual(new[] { 0x650, 0x400 }) && !Hits(above, 0x644),
                "lower bound counts too: data[101..164] does not read 0x644: " + Dyn(above));
            Check(D("unmasked") == null, "unmasked register index stays unknown: " + Dyn(D("unmasked")));
            Check(D("and", mask: 0xFFFF0) == null, "upper bound past the array length stays unknown: " + Dyn(D("and", mask: 0xFFFF0)));
            int[][] local = D("local");
            Check(local != null && local[0].SequenceEqual(new[] { 0, 0x400 }), "bounded value through a function local: " + Dyn(local));
            Check(D("local-escape") == null, "local whose pointer escapes stays unknown: " + Dyn(D("local-escape")));
            Check(D("local-two") == null, "local that also stores an unbounded value stays unknown: " + Dyn(D("local-two")));
            Check(D("loop") == null, "loop phi index stays unknown: " + Dyn(D("loop")));
            int[][] clamp = D("sclamp");
            Check(clamp != null && clamp[0].SequenceEqual(new[] { 0, 63 * 16 + 4 }), "sclamp(x, 0, 63) bounds the index (component 0 of data[0..63]): " + Dyn(clamp));
            Check(D("smin") == null, "signed min(x, 63) with possibly negative x stays unknown: " + Dyn(D("smin")));
            Check(D("and", bound: false) == null, "compute (no boundDynamic) keeps dynamic index unknown");
            Check(DirectComputeC0Reads.Analyze(C0ReadFixture(0x200, dynamic: true), 0, 1, true) == null,
                "undefined index id stays unknown with boundDynamic");
            Check(DirectComputeC0Reads.Analyze(C0ReadFixture(0x644), 0, 1, true)?[0].SequenceEqual(new[] { 0x644, 4 }) == true,
                "constant index unchanged with boundDynamic (real 0x644 read is a read)");
        }
        Check(DirectComputeC0Reads.Analyze(C0ReadFixture(0x200, load: false), 0, 1)?.Length == 0,
            "unused access chain is not a load");
        Check(DirectComputeC0Reads.Analyze(C0ReadFixture(0x200, escape: true), 0, 1) == null,
            "escaped c0 pointer unknown not empty");
        Check(DirectComputeC0Reads.Analyze(C0ReadFixture(0x200), 1, 1) == null,
            "descriptor set must match");
        {
            // 实机 cs-1-1-7069 等价物：c0 (set0,binding1) 可证，cp_s1 仿品
            // (set1,binding1) 动态索引。粗闸门只比 binding 号会借后者把 c0Reads 判 null。
            int[][] collision = DirectComputeC0Reads.Analyze(C0ReadSetCollisionFixture(), 0, 1);
            Check(collision != null && collision.Select(r => (r[0], r[1])).SequenceEqual(
                new[] { (656, 4), (736, 4), (740, 4), (784, 4), (848, 4), (852, 4) }),
                "same-binding-number dynamic UBO in another set must not poison c0 reads");
            Check(DirectComputeC0Reads.Analyze(C0ReadSetCollisionFixture(), 1, 1) == null,
                "dynamic index on that same (set,binding) is still unknown");
        }
        // 先从槽 0 取一对地址字，再经它取数或写回槽 0：走池表哨兵槽 0xff（偏移 0 只读池表，偏移 1 写日志位图）。
        //   写在源码 / 回放层同样降成池表内偏移，写日志随后按位回写；不再整条拒编。
        foreach (bool store in new[] { false, true })
        {
            ulong[] words = { 0, 0xEF9500003107FF00UL, 0xEED5200000070002UL,
                store ? 0xEEDC200000070204UL : 0xEED4200000070204UL, 0, 0xEEDC200000870004UL, Exit, 0 };
            byte[] code = new byte[words.Length * 8];
            for (int i = 0; i < words.Length; i++) BinaryPrimitives.WriteUInt64LittleEndian(code.AsSpan(i * 8), words[i]);
            byte[] request = RequestJson(profile, "compute", 2, 1, "pool-indirect", cs: code, csCbUse: 1);
            using JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(request));
            var pools = doc.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray()
                .Where(b => b.TryGetProperty("cbSlot", out var slot) && slot.GetInt32() == 255).ToArray();
            var map = pools.Single(b => b.GetProperty("cbOffset").GetInt32() == 0);
            Check(!map.GetProperty("rw").GetBoolean() &&
                  !map.TryGetProperty("uboSlot", out _) && !map.TryGetProperty("nvnSlot", out _),
                  "池表绑定不冒充用户常量缓冲或存储槽");
            Check(pools.Length == (store ? 2 : 1) &&
                  (store ? pools.Single(b => b.GetProperty("cbOffset").GetInt32() == 4).GetProperty("rw").GetBoolean() : true),
                  store ? "间接写带可写写日志绑定（偏移 4）" : "间接读只声明池表、不声明写日志");
        }
        using (JsonDocument alignedDoc = ParseResult(DirectShaderCompiler.Compile(
            RequestJson(profile, "compute", 2, 1, "aligned-c0", cs: ComputeStorageGuest(0x310), csCbUse: 1))))
            Check(alignedDoc.RootElement.GetProperty("content").GetProperty("c0Reads").GetArrayLength() == 0,
                "real aligned CS declared c0 but no loads");
        foreach (bool prefix in new[] { false, true })
        {
            string unalignedC0 = Encoding.UTF8.GetString(RequestJson(profile, "compute", 2, 1, "unaligned-c0",
                cs: ComputeStorageGuest(0x310, prefix: prefix), csCbUse: 1)).Replace("\"hasUnalignedStorageBuffer\":false", "\"hasUnalignedStorageBuffer\":true");
            using (JsonDocument unalignedDoc = ParseResult(DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(unalignedC0))))
            {
                JsonElement reads = unalignedDoc.RootElement.GetProperty("content").GetProperty("c0Reads");
                Check(reads.ValueKind == JsonValueKind.Array && reads.GetArrayLength() == 1 &&
                    reads[0][0].GetInt32() == 0x310 && reads[0][1].GetInt32() == 4,
                    "real unaligned CS reads only c0 address low32 prefix=" + prefix);
            }
        }

        foreach (var r in new[] { (0, 0, 0), (5, 0, 192),
                                   (5, 1, 208), (5, 72, 1344), (11, 0, 1440),
                                   (11, 72, 2592), (8, 1, 1396), (2, 3, 156) })
        {
            int[][] reads = DirectComputeSupportReads.Analyze(SupportReadFixture(r.Item1, r.Item2), 0, 0, 2608);
            Check(reads != null && reads.Length == 1 && reads[0].SequenceEqual(new[] { r.Item3, 4 }),
                "heterogeneous support actual byte read " + r.Item3);
        }
        DirectComputeSupportReads.Analyze(SupportReadFixture(5), 0, 0, 2608, out var scaleRanges);
        Check(scaleRanges != null && scaleRanges.SequenceEqual(new[] {
            ("render_scale", 192, 16, 73, 4), ("render_scale_y", 1440, 16, 73, 4) }),
            "support scale semantics proven against actual FP32 array layout");
        int[][] absentReads = DirectComputeSupportReads.Analyze(SupportReadFixture(5), 0, 99, 2608, out var absentRanges);
        Check(absentReads?.Length == 0 && absentRanges == null, "absent support root proves no reads but not a layout");
        DirectComputeSupportReads.Analyze(SupportReadFixture(5, stride: 4), 0, 0, 2608, out var packedRanges);
        Check(packedRanges == null, "support packed scalar arrays cannot claim std140 scale mapping");
        DirectComputeSupportReads.Analyze(SupportReadFixture(5, integerScale: true), 0, 0, 2608, out var integerRanges);
        Check(integerRanges == null, "support integer array cannot claim floating scale semantics");
        DirectComputeSupportReads.Analyze(SupportReadFixture(5, scaleCount: 72), 0, 0, 2608, out var shortRanges);
        Check(shortRanges == null, "support shortened array cannot claim complete scale mapping");
        Check(DirectComputeSupportReads.Analyze(SupportReadFixture(8, vectorLoad: true), 0, 0, 2608)?[0]
            .SequenceEqual(new[] { 1392, 16 }) == true, "support whole vector not narrowed");
        Check(DirectComputeSupportReads.Analyze(SupportReadFixture(5, load: false), 0, 0, 2608)?.Length == 0,
            "unused support access is not load");
        Check(DirectComputeSupportReads.Analyze(SupportReadFixture(5, dynamic: true), 0, 0, 2608) == null,
            "support dynamic array unknown");
        Check(DirectComputeSupportReads.Analyze(SupportReadFixture(5, escape: true), 0, 0, 2608) == null,
            "support pointer escape unknown");
        Check(DirectComputeSupportReads.Analyze(SupportReadFixture(5, forwardEscape: true), 0, 0, 2608) == null,
            "support forward pointer escape unknown");
        Check(DirectComputeSupportReads.Analyze(SupportReadFixture(5, 73), 0, 0, 2608) == null,
            "support array bounds checked");
        Check(DirectComputeSupportReads.Analyze(SupportReadFixture(5, 2, stride: uint.MaxValue), 0, 0, 2608) == null,
            "support stride overflow rejected");
        Check(DirectComputeSupportReads.Analyze(SupportReadFixture(5, -2, stride: uint.MaxValue, scaleCount: uint.MaxValue), 0, 0, 2608) == null,
            "support unsigned index times stride cannot overflow signed long");
        Check(DirectComputeSupportReads.Analyze(SupportReadFixture(5, stride: 0), 0, 0, 2608) == null,
            "support missing stride proof rejected");
        Check(DirectComputeSupportReads.Analyze(SupportReadFixture(11, 72), 0, 0, 2595) == null,
            "support required size checked");
        Check(DirectComputeSupportReads.Analyze(new byte[21], 0, 0, 2608) == null,
            "support malformed binary unknown not empty");

        // 6) 错误输入：坏 JSON/重复键/未知字段/版本/阶段/TF/支持布局。
        Throws("INVALID_JSON", () => DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes("{not json")), "bad json");
        Throws("DUPLICATE_KEY", () => DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes("{\"a\":1,\"a\":2}")), "duplicate key");
        Throws(null, () => DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes("{\"schema\":\"x\"}")), "missing fields");
        using (JsonDocument doc = ParseResult(graphicsRequest))
        {
            string json = doc.RootElement.GetRawText().Replace("\"sourceParserVersion\":1", "\"sourceParserVersion\":1,\"unknown\":0");
            Throws("INVALID_JSON", () => DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(json)), "unknown field");
        }
        Throws(null, () => DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "x", vs, fs, transformFeedback: true)), "transform feedback");
        // 变换反馈（安卓直连）：设备启用了 VK_EXT_transform_feedback 时按顶点阶段控制段的布局出 Xfb。期望手写：
        //   控制段 +0x6dc 缓冲 0 步长 4、+0x6e8 项数 1、+0xdc 输出位置 0x20（通用输出 0）、+0x4dc 分量 1、+0x2dc 起始分量 0；
        //   顶点写通用输出 0 的 x → SPIR-V 有 OpExecutionMode Xfb(11)、该输出变量 XfbBuffer 0 / XfbStride 4 / Offset 0
        {
            byte[] tfProfile = ProfileJson(transformFeedback: true);
            byte[] ctl = new byte[0x800];
            BinaryPrimitives.WriteUInt16LittleEndian(ctl.AsSpan(0x6dc), 4); ctl[0x6e8] = 1; ctl[0xdc] = 0x20; ctl[0x4dc] = 1; ctl[0x2dc] = 0;
            byte[] vsTf = Guest(false, new[] { Ald4(0), Ast4Pos(0), Fadd32i(1, 2.0f), Ast(0, 0, 1) });
            try
            {
                using JsonDocument doc = ParseResult(DirectShaderCompiler.Compile(RequestJson(tfProfile, "graphics", 1, 1, "tf-vs", vsTf, fs,
                    transformFeedback: true, vsControl: ctl)));
                uint[] w = MemoryMarshal.Cast<byte, uint>(doc.RootElement.GetProperty("content").GetProperty("stages")[0].GetProperty("spirv").GetBytesFromBase64()).ToArray();
                bool xfbMode = false; var deco = new Dictionary<uint, Dictionary<uint, uint>>();
                for (int i = 5; i < w.Length;)
                {
                    int count = (int)(w[i] >> 16), op = (int)(w[i] & 0xFFFF);
                    if (count == 0) break;
                    if (op == 16 && count >= 3 && w[i + 2] == 11) xfbMode = true;   // OpExecutionMode Xfb
                    if (op == 71 && count >= 4 && (w[i + 2] == 35 || w[i + 2] == 36 || w[i + 2] == 37))   // OpDecorate Offset / XfbBuffer / XfbStride
                    {
                        if (!deco.TryGetValue(w[i + 1], out var d)) deco[w[i + 1]] = d = new Dictionary<uint, uint>();
                        d[w[i + 2]] = w[i + 3];
                    }
                    i += count;
                }
                Check(xfbMode, "transform feedback vertex stage declares OpExecutionMode Xfb");
                Check(deco.Values.Any(d => d.TryGetValue(36, out uint b) && b == 0 && d.TryGetValue(37, out uint st) && st == 4 && d.TryGetValue(35, out uint o) && o == 0),
                    "transform feedback output decorated XfbBuffer 0 / XfbStride 4 / Offset 0");
            }
            catch (DirectCompileException ex)
            {
                Console.Error.WriteLine("transform feedback vertex rejected: " + ex.Code + " " + ex.Message);
                Check(false, "transform feedback vertex compiles when the device supports it");
            }
            // 布局不认识（步长对不上分量总数）：具名拒绝，不猜
            byte[] badCtl = (byte[])ctl.Clone(); BinaryPrimitives.WriteUInt16LittleEndian(badCtl.AsSpan(0x6dc), 8);
            Throws("TRANSLATION_DIAGNOSTIC", () => DirectShaderCompiler.Compile(RequestJson(tfProfile, "graphics", 1, 1, "tf-bad", vsTf, fs,
                transformFeedback: true, vsControl: badCtl)), "transform feedback layout of unknown form is rejected by name");
        }
        Throws(null, () => DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(
            Encoding.UTF8.GetString(graphicsRequest).Replace("\"vs\"", "\"gs\""))), "unsupported stage");
        Throws(null, () => DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "x", new byte[0x20], fs)), "short header");
        Throws(null, () => DirectShaderCompiler.Compile(RequestJson(profile, "compute", 1, 1, "x", cs: cs, localSize: 0)), "bad local size");
        Throws("CONTROL_MISMATCH", () => DirectShaderCompiler.Compile(
            RequestJson(profile, "compute", 1, 1, "x", cs: cs, localSize: 1, controlX: 2)), "control/computeState mismatch");
        Throws("CONTROL_INVALID", () => DirectShaderCompiler.Compile(
            RequestJson(profile, "compute", 1, 1, "x", cs: cs, localSize: 1, controlX: 0)), "zero control local size");
        byte[] badProfile = Encoding.UTF8.GetBytes(Encoding.UTF8.GetString(profile).Replace(SupportLayout.Compile().Hash, "sha256-" + new string('b', 64)));
        Throws("IDENTITY", () => DirectShaderCompiler.Compile(RequestJson(badProfile, "graphics", 1, 1, "x", vs, fs)), "support layout mismatch");

        // 7) Accessor 事实来源：GetCode/CB1 越界、纹理变体、四 set 分配器。
        using (JsonDocument profileDoc = JsonDocument.Parse(profile))
        {
            DirectProfile parsedProfile = DirectProfile.Parse(profileDoc.RootElement, "profile");
            string textures = "[{\"stage\":\"fs\",\"handle\":3,\"cbufSlot\":2,\"samplerType\":\"2d-array\",\"format\":\"R8G8B8A8Unorm\",\"isBuffer\":false,\"normalized\":true,\"separate\":false,\"arrayLength\":4}," +
                "{\"stage\":\"fs\",\"handle\":10,\"cbufSlot\":-1,\"samplerType\":\"2d\",\"format\":\"Unknown\",\"isBuffer\":false,\"normalized\":true,\"separate\":false,\"arrayLength\":1}]";   // 10-31 暗黑3 安卓：DXT1 / DXT5 采样贴图
            byte[] texturedRequest = RequestJson(profile, "graphics", 1, 1, "tex", vs, fs, textureFacts: textures);
            using JsonDocument doc = JsonDocument.Parse(texturedRequest);
            DirectProgram program = DirectProgram.Parse(doc.RootElement.GetProperty("program"), "program", parsedProfile);
            var queries = new List<DirectQuery>();
            var allocator = new DirectAllocator(parsedProfile);
            var accessor = new DirectGpuAccessor(parsedProfile, program, program.StageOf("fs"), 5, allocator, queries);
            Check(accessor.QueryHostRequiresLinkedVaryingInterface() == parsedProfile.Caps.RequiresLinkedVaryingInterface &&
                  queries.Last().Source == "profile:" + parsedProfile.ProfileHash &&
                  queries.Last().Value == (parsedProfile.Caps.RequiresLinkedVaryingInterface ? "true" : "false"),
                  "omitted linked accessor keeps exact profile value and recorded source");
            var explicitUnlinked = new DirectGpuAccessor(parsedProfile, program, program.StageOf("fs"), 5, allocator, queries, false);
            Check(explicitUnlinked.QueryHostRequiresLinkedVaryingInterface() == parsedProfile.Caps.RequiresLinkedVaryingInterface &&
                  queries.Last().Source == "profile:" + parsedProfile.ProfileHash,
                  "explicit false linked accessor retains profile fallback");
            var explicitLinked = new DirectGpuAccessor(parsedProfile, program, program.StageOf("fs"), 5, allocator, queries, true);
            Check(explicitLinked.QueryHostRequiresLinkedVaryingInterface() &&
                  queries.Last().Source == "request:requiresLinkedVaryingInterface" && queries.Last().Value == "true",
                  "explicit linked accessor returns request value and source");
            Check(!accessor.QueryHostStorageWindowClamp() && !accessor.QueryHostStorageOobRecord(), "direct-v1 keeps uninstrumented storage policy");
            foreach (ShaderStage stage in Enum.GetValues<ShaderStage>())
                Check(accessor.CreateS2AStorageOobRecordBinding(stage) == new SetBindingPair(-1, -1), "no undeclared OOB binding for " + stage);
            Check(accessor.QuerySamplerType(3, 2) == (SamplerType.Texture2D | SamplerType.Array), "sampler type fact");
            Check(accessor.QueryTextureFormat(3, 2) == TextureFormat.R8G8B8A8Unorm, "texture format fact");
            // 探查记录（12-12）：每次查贴图事实都记 ProbeTexture，查到 hit / 没有 miss，同一 (阶段, 句柄, cbuf) 只记一次——宿主据此算复用键，
            //   漏记一次就会把「查过的位置」当成没查过，换贴图时错误复用。
            {
                var pq = new List<DirectQuery>();
                var pa = new DirectGpuAccessor(parsedProfile, program, program.StageOf("fs"), 5, allocator, pq);
                bool hit1 = pa.HasTextureFact(3, 2), hit2 = pa.HasTextureFact(3, 2), miss = pa.HasTextureFact(90, 2), direct = pa.HasDirectTextureFact(10, 2);
                var probes = pq.Where(x => x.Method == "ProbeTexture").ToList();
                Check(hit1 && hit2 && !miss && direct && probes.Count == 3 &&
                      probes[0].Source == "texture-probe:fs:3:2" && probes[0].Value == "hit" &&
                      probes[1].Source == "texture-probe:fs:90:2" && probes[1].Value == "miss" &&
                      probes[2].Source == "texture-probe:fs:10:-1" && probes[2].Value == "hit",
                      "texture probes: hit / miss recorded once per (stage, handle, cbuf), HasDirectTextureFact probes the -1 fact");
                var sq = new List<DirectQuery>();
                var sa = new DirectGpuAccessor(parsedProfile, program, program.StageOf("fs"), 5, allocator, sq);
                sa.QuerySamplerType(3, 2);
                int ip = sq.FindIndex(x => x.Method == "ProbeTexture" && x.Source == "texture-probe:fs:3:2"), iq = sq.FindIndex(x => x.Method == "QuerySamplerType");
                Check(ip >= 0 && iq > ip, "texture probes: a fact query records its probe before the query itself");
            }
            // 安全地基：程序的贴图事实表只经 FindTexture 读（它先记探查）。别处直接读这张表就是绕开探查的旁路，宿主的复用键会漏掉它——
            //   源码核对：DirectGpuAccessor.cs 里「_program.Textures」只许出现在 FindTexture 里那一处。
            {
                string src = File.ReadAllText(Path.Combine(FindRepoRoot(), "graphics/tools/direct/compiler/DirectGpuAccessor.cs"));
                int count = 0; for (int at = src.IndexOf("_program.Textures", StringComparison.Ordinal); at >= 0; at = src.IndexOf("_program.Textures", at + 1, StringComparison.Ordinal)) count++;
                int find = src.IndexOf("private DirectTextureFact FindTexture(int handle, int cbufSlot)", StringComparison.Ordinal);
                int body = find < 0 ? -1 : src.IndexOf("_program.Textures", find, StringComparison.Ordinal);
                int probe = find < 0 ? -1 : src.IndexOf("Probe(handle, cbufSlot, fact != null);", find, StringComparison.Ordinal);
                int end = find < 0 ? -1 : src.IndexOf("\n        }", find, StringComparison.Ordinal);
                Check(count == 1 && body > find && probe > body && end > probe, $"texture facts: the program fact table is read only inside FindTexture, which records the probe (occurrences={count})");
            }
            Check(accessor.QueryTextureCoordNormalized(3, 2) && !accessor.QueryTextureIsBuffer(3, 2), "normalized/non-buffer fact");
            Throws("MISSING_FACT", () => accessor.QuerySamplerType(4, 2), "unbound texture is a missing fact");
            Check(accessor.QueryTextureCoordNormalized(10, -1) && accessor.QuerySamplerType(10, -1) == SamplerType.Texture2D, "sampled-only texture (format Unknown) answers sampler type and normalization");
            Throws("MISSING_FACT", () => accessor.QueryTextureFormat(10, -1), "format Unknown has no image format");
            Throws("MISSING_FACT", () => accessor.GetCode(1u << 20, 8), "GetCode out of range");
            Throws("MISSING_FACT", () => accessor.ConstantBuffer1Read(4), "empty C1 out of range");
            Check(allocator.Uniform("vs", 0) == new SetBindingPair(0, 1), "UBO set0 binding1 after support");
            Check(allocator.Storage("vs", 0) == new SetBindingPair(1, 0), "SSBO set1 from 0");
            Check(allocator.Bindings.Last().Slot == -1, "graphics storage slot remains absent");
            allocator.Storage("cs", 7);
            Check(allocator.Bindings.Last().Slot == -1, "compute allocator index is not a runtime slot");
            Check(allocator.Texture("fs", 4, false) == new SetBindingPair(2, 0), "texture set2 from 0");
            Check(allocator.Image("fs", 1, false) == new SetBindingPair(3, 0), "image set3 from 0");
            Check(accessor.CreateExtraSet() == -1, "no extra set");
        }

        // Exercise the production descriptor mapping, not an independently rewritten mapper.
        var mapStorage = typeof(DirectShaderCompiler).GetMethod("ApplyComputeStorageDescriptor",
            System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic);
        Check(mapStorage != null, "production compute storage mapper exists");
        foreach (var v in new[] {
            (Cb:0, Off:0x310, Nvn:0, Ptr:-1, Ubo:-1, Uoff:-1),
            (Cb:0, Off:0x320, Nvn:1, Ptr:-1, Ubo:-1, Uoff:-1),
            (Cb:0, Off:0x220, Nvn:-1, Ptr:1, Ubo:-1, Uoff:-1),
            (Cb:0, Off:0x314, Nvn:-1, Ptr:-1, Ubo:-1, Uoff:-1),
            (Cb:0, Off:0x410, Nvn:-1, Ptr:-1, Ubo:-1, Uoff:-1),
            (Cb:1, Off:0x310, Nvn:-1, Ptr:-1, Ubo:-1, Uoff:-1),
            (Cb:3, Off:0x38, Nvn:-1, Ptr:-1, Ubo:0, Uoff:0x38),
            (Cb:5, Off:0x40, Nvn:-1, Ptr:-1, Ubo:2, Uoff:0x40),
            // NVN2 推常量槽 c[24 + k] 里的地址（SBUFQ）：不是用户 UBO，不映 uboSlot（原先成 21..28、安卓按 < 16 拒）；结果按 cbSlot / cbOffset 写 pushSlot / pushOffset
            (Cb:25, Off:0x10, Nvn:-1, Ptr:-1, Ubo:-1, Uoff:-1),
            (Cb:31, Off:0xf0, Nvn:-1, Ptr:-1, Ubo:-1, Uoff:-1),
            (Cb:18, Off:0x20, Nvn:-1, Ptr:-1, Ubo:15, Uoff:0x20) })
        {
            var binding = new DirectBinding("cs", "storage", "guestSSBO[7]", 1, 2, 1, 7);
            mapStorage.Invoke(null, new object[] { binding, new BufferDescriptor(1, 2, 7, v.Cb, v.Off / 4, BufferUsageFlags.None) });
            Check(binding.CbSlot == v.Cb && binding.CbOffset == v.Off && binding.Slot == -1,
                "compute source byte facts " + v);
            Check(binding.NvnSlot == v.Nvn && binding.UboPtr == v.Ptr && binding.UboSlot == v.Ubo && binding.UboOffset == v.Uoff,
                "compute storage mapping " + v);
        }

        // #1403: graphics storage bindings use the same provenance mapper. The
        // runtime first-draw path consumes nvnSlot / uboSlot+uboOffset / rw.
        // c0 table bases are per NVN stage: vs 0x110, fs 0x510, gs 0x410,
        // tcs 0x210, tes 0x310 (compute 0x310 separately above).
        foreach (var v in new[] {
            (Stage:"vs", Cb:0, Off:0x110, Nvn:0, Ubo:-1, Uoff:-1, Rw:false),
            (Stage:"vs", Cb:0, Off:0x120, Nvn:1, Ubo:-1, Uoff:-1, Rw:true),
            (Stage:"fs", Cb:0, Off:0x510, Nvn:0, Ubo:-1, Uoff:-1, Rw:false),
            (Stage:"gs", Cb:0, Off:0x410, Nvn:0, Ubo:-1, Uoff:-1, Rw:false),
            (Stage:"tcs", Cb:0, Off:0x210, Nvn:0, Ubo:-1, Uoff:-1, Rw:false),
            (Stage:"tes", Cb:0, Off:0x310, Nvn:0, Ubo:-1, Uoff:-1, Rw:false),
            (Stage:"vs", Cb:0, Off:0x310, Nvn:-1, Ubo:-1, Uoff:-1, Rw:false),
            (Stage:"vs", Cb:3, Off:0x38, Nvn:-1, Ubo:0, Uoff:0x38, Rw:true) })
        {
            var binding = new DirectBinding(v.Stage, "storage", "guestSSBO[0]", 1, 0, 1);
            BufferUsageFlags flags = v.Rw ? BufferUsageFlags.Write : BufferUsageFlags.None;
            mapStorage.Invoke(null, new object[] { binding, new BufferDescriptor(1, 0, 0, v.Cb, v.Off / 4, flags) });
            Check(binding.CbSlot == v.Cb && binding.CbOffset == v.Off &&
                  binding.NvnSlot == v.Nvn && binding.UboSlot == v.Ubo && binding.UboOffset == v.Uoff &&
                  binding.Writable == v.Rw,
                "graphics storage provenance " + v);
        }

        // Join by actual (set,binding), never translator allocation order.
        using (JsonDocument mapProfileDoc = JsonDocument.Parse(profile))
        using (JsonDocument mapRequestDoc = JsonDocument.Parse(RequestJson(profile, "compute", 1, 1, "storage-map", cs: cs)))
        {
            DirectProfile mapProfile = DirectProfile.Parse(mapProfileDoc.RootElement, "profile");
            DirectProgram mapProgram = DirectProgram.Parse(mapRequestDoc.RootElement.GetProperty("program"), "program", mapProfile);
            var mapAllocator = new DirectAllocator(mapProfile);
            mapAllocator.Storage("cs", 9); mapAllocator.Storage("cs", 2);
            ShaderProgram MakeStorageInfo(BufferDescriptor[] descriptors) => new(new ShaderProgramInfo(
                Array.Empty<BufferDescriptor>(), descriptors, Array.Empty<TextureDescriptor>(), Array.Empty<TextureDescriptor>(),
                ShaderStage.Compute, 0, 0, 0, false, false, false, false, 0, 0),
                Ryujinx.Graphics.Shader.Translation.TargetLanguage.Spirv, Array.Empty<byte>());
            var descriptors = new[] {
                new BufferDescriptor(1, 1, 2, 0, 0x310 / 4, BufferUsageFlags.None),
                new BufferDescriptor(1, 0, 9, 0, 0x320 / 4, BufferUsageFlags.None) };
            var translatedMap = new List<(DirectStage stage, ShaderProgram shader, DirectGpuAccessor accessor)> {
                (mapProgram.StageOf("cs"), MakeStorageInfo(descriptors), null) };
            var resolve = typeof(DirectShaderCompiler).GetMethod("ResolveComputeStorageSlots",
                System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic);
            resolve.Invoke(null, new object[] { translatedMap, mapAllocator });
            Check(mapAllocator.Bindings.First(b => b.Kind == "storage" && b.Binding == 0).NvnSlot == 1 &&
                mapAllocator.Bindings.First(b => b.Kind == "storage" && b.Binding == 1).NvnSlot == 0,
                "SBuffers joined by binding, not descriptor or allocator order");
            foreach (BufferDescriptor[] badDescriptors in new[] { Array.Empty<BufferDescriptor>(),
                new[] { descriptors[0], descriptors[0], descriptors[1] } })
            {
                translatedMap[0] = (mapProgram.StageOf("cs"), MakeStorageInfo(badDescriptors), null);
                bool rejected = false;
                try { resolve.Invoke(null, new object[] { translatedMap, mapAllocator }); }
                catch (System.Reflection.TargetInvocationException error) {
                    rejected = error.InnerException is DirectCompileException direct && direct.Code == "SPIRV_INVALID";
                }
                Check(rejected, "missing/duplicate storage reflection rejected");
            }
        }

        // 常量缓冲掩码必须是完整 32 位：旧实现截在 0x1F，>=5 号 cbuf 的信息丢失，
        // 生成的着色器与运行时 layout 对不上（真机 fp_c1 / vkCreateGraphicsPipelines failed）。
        {
            using JsonDocument cbProfileDoc = JsonDocument.Parse(profile);
            DirectProfile cbProfile = DirectProfile.Parse(cbProfileDoc.RootElement, "profile");
            string cbRaw = Encoding.UTF8.GetString(RequestJson(profile, "compute", 1, 1, "cbmask", cs: cs, csCbUse: 33));
            using JsonDocument cbParsed = JsonDocument.Parse(cbRaw);
            DirectProgram cbProgram = DirectProgram.Parse(cbParsed.RootElement.GetProperty("program"), "program", cbProfile);
            Check(cbProgram.StageOf("cs").ConstantBufferUse == 33u,
                "constantBufferUse 完整 32 位（>=5 号 cbuf 不丢信息），实得 " + cbProgram.StageOf("cs").ConstantBufferUse);
        }

        // 描述符种类负对照：SPIR-V 存储类与 allocator kind 不一致必须抛 SPIRV_INVALID，
        // 一致或“未知”（无法判定）必须放行。真机 fp_c1 那类错误应当在这里被拦住。
        // enabled=false 只来自请求 JSON 的 kindCheck=false（native 调试门 + debug.s2a.kind_check=0）。
        {
            bool KindRejected(int storageClass, string kind, bool enabled = true) {
                try {
                    SpirvReflection.CheckDescriptorKind("fragment",
                        new SharedDescriptor(0, 1, storageClass, "fp_c1"), kind, enabled);
                    return false;
                } catch (DirectCompileException e) { return e.Code == "SPIRV_INVALID"; }
            }
            Check(KindRejected(0, "uniform"), "UBO 位置声明成纹理 → 拒绝");
            Check(KindRejected(2, "texture"), "纹理位置声明成 UBO → 拒绝");
            Check(!KindRejected(2, "uniform"), "UBO 位置声明成 UBO → 放行");
            Check(!KindRejected(0, "texture"), "纹理位置声明成纹理 → 放行");
            Check(!KindRejected(-1, "uniform"), "未知存储类 → 不误报");
            Check(!KindRejected(0, "storage"), "无法判定的 allocator kind → 不误报");
            // 调试开关：门开 + debug.s2a.kind_check=0 时跳过校验；默认（缺省/门关）仍拦。
            Check(!KindRejected(0, "uniform", false), "kindCheck=false → 种类不符不抛（单变量对照）");
            Check(!KindRejected(2, "texture", false), "kindCheck=false → 反向种类不符不抛");
            Check(KindRejected(0, "uniform", true), "kindCheck=true → 种类不符仍拦（负对照）");
        }

        // 请求 JSON 的 kindCheck：合法布尔才收（缺省=true），非布尔必须 INVALID_JSON；不读进程环境变量。
        {
            string raw = Encoding.UTF8.GetString(RequestJson(profile, "compute", 1, 1, "kindcheck", cs: cs));
            string withFlag = raw.Replace(",\"profile\"", ",\"kindCheck\":false,\"profile\"");
            Check(withFlag != raw, "kindCheck 插入锚点存在");
            using JsonDocument flagged = JsonDocument.Parse(withFlag);
            Check(!JsonStrict.OptionalBool(flagged.RootElement, "kindCheck", "request", true),
                "kindCheck=false 被解析为跳过");
            using JsonDocument absent = JsonDocument.Parse(raw);
            Check(JsonStrict.OptionalBool(absent.RootElement, "kindCheck", "request", true),
                "缺省 kindCheck → 校验开着");
            string badFlag = raw.Replace(",\"profile\"", ",\"kindCheck\":\"no\",\"profile\"");
            bool badRejected = false;
            try { DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(badFlag)); }
            catch (DirectCompileException e) { badRejected = e.Code == "INVALID_JSON"; }
            Check(badRejected, "kindCheck 非布尔 → INVALID_JSON");
            // 端到端：带 kindCheck=false 的合法请求仍能编译（新键不被 OnlyKeys 拒绝）。
            using JsonDocument compiled = ParseResult(DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(withFlag)));
            Check(compiled.RootElement.GetProperty("schema").GetString() == DirectShaderCompiler.ResultSchema,
                "带 kindCheck 的请求可编译");
        }

        // Compute alignment is an explicit required fact, not a graphics fallback.
        foreach (bool unaligned in new[] { false, true })
        {
            using JsonDocument computeProfileDoc = JsonDocument.Parse(profile);
            DirectProfile parsedProfile = DirectProfile.Parse(computeProfileDoc.RootElement, "profile");
            string raw = Encoding.UTF8.GetString(RequestJson(profile, "compute", 1, 1, "align", cs: cs));
            raw = raw.Replace("\"hasUnalignedStorageBuffer\":false", "\"hasUnalignedStorageBuffer\":" + (unaligned ? "true" : "false"));
            using JsonDocument doc = JsonDocument.Parse(raw);
            DirectProgram program = DirectProgram.Parse(doc.RootElement.GetProperty("program"), "program", parsedProfile);
            var accessor = new DirectGpuAccessor(parsedProfile, program, program.StageOf("cs"), 32,
                new DirectAllocator(parsedProfile), new List<DirectQuery>());
            Check(accessor.QueryHasUnalignedStorageBuffer() == unaligned, "compute alignment exact " + unaligned);
            using JsonDocument compiledAlignment = ParseResult(DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(raw)));
            Check(compiledAlignment.RootElement.GetProperty("content").GetProperty("hasUnalignedStorageBuffer").GetBoolean() == unaligned,
                "compute alignment reflection exact " + unaligned);
            string missing = raw.Replace(",\"hasUnalignedStorageBuffer\":" + (unaligned ? "true" : "false"), "");
            using JsonDocument missingDoc = JsonDocument.Parse(missing);
            bool missingRejected = false;
            try { DirectProgram.Parse(missingDoc.RootElement.GetProperty("program"), "program", parsedProfile); }
            catch (DirectCompileException error) { missingRejected = error.Code == "MISSING_FIELD"; }
            Check(missingRejected, "compute alignment missing rejected");
        }

        // 7b) 多纹理：两张 texture fact 必须各拿一个 set2 binding，slot 分别是 0/1，
        //     这样 .xgs 才能把两张池纹理同时绑定到正确槽位。
        {
            using JsonDocument doc = JsonDocument.Parse(DirectShaderCompiler.Compile(
                RequestJson(profile, "graphics", 1, 1, "two-textures", vs, FsTwoTextures(), textureFacts: TwoTextureFacts)));
            JsonElement content = doc.RootElement.GetProperty("content");
            var texBindings = content.GetProperty("bindings").EnumerateArray()
                .Where(b => b.GetProperty("kind").GetString() == "texture").ToList();
            Check(texBindings.Count == 2, "two texture bindings");
            Check(texBindings[0].GetProperty("set").GetInt32() == 2 && texBindings[1].GetProperty("set").GetInt32() == 2,
                "texture bindings live in set2");
            Check(texBindings[0].GetProperty("slot").GetInt32() == 2 && texBindings[1].GetProperty("slot").GetInt32() == 3,
                "texture slots follow the two facts");
            Check(texBindings[0].GetProperty("binding").GetInt32() != texBindings[1].GetProperty("binding").GetInt32(),
                "texture bindings are distinct");
            JsonElement fsInfo = content.GetProperty("stages")[1].GetProperty("info");
            Check(fsInfo.GetProperty("textures").GetArrayLength() == 2, "fs reflects two sampled textures");
            Check(fsInfo.GetProperty("textures")[0].GetProperty("handleIndex").GetInt32() == 2 &&
                  fsInfo.GetProperty("textures")[1].GetProperty("handleIndex").GetInt32() == 3,
                "reflected texture handles 2/3");
        }

        // 7b1c) 识别事实对翻译标志无关（laze #1774，owner B 合 main 后按真实接口重写）：
        //   B 的现编按阶段口径 = DirectShaderCompiler.GraphicsFlags(stage)：vs/fs 关 DebugMode、gs 保留，
        //   与出库链 dmsh（debug = gs/cs）同口径——没有外部开关，两组用例改为同一程序
        //   按 B 的阶段口径与全程 DebugMode（旧现编口径）各译一遍，识别字段逐字段相同：
        //   shader.Info / accessor.StateReadFlags / accessor.AttributeReadMask 是回放侧识别
        //   raster 事实与输入用量的来源，开关只许变 SPIR-V 形态，不许变识别结果。
        static Type RyuType(string name)
        {
            Type t = typeof(DirectShaderCompiler).Assembly.GetType(name)
                ?? typeof(DirectShaderCompiler).Assembly.GetReferencedAssemblies()
                    .Select(System.Reflection.Assembly.Load).Select(a => a.GetType(name))
                    .FirstOrDefault(t2 => t2 != null);
            Check(t != null, "Ryujinx type " + name + " resolvable");
            return t;
        }
        static Type ShaderCacheType() => RyuType("Ryujinx.Graphics.Gpu.Shader.ShaderCache");
        static Type TranslationFlagsType() => RyuType("Ryujinx.Graphics.Shader.Translation.TranslationFlags");
        static Type TargetApiType() => RyuType("Ryujinx.Graphics.Shader.Translation.TargetApi");
        static object DefaultFlags()
        {
            var m = ShaderCacheType().GetMember("DefaultFlags", System.Reflection.BindingFlags.Static |
                System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic)[0];
            return m is System.Reflection.PropertyInfo pi ? pi.GetValue(null) : ((System.Reflection.FieldInfo)m).GetValue(null);
        }
        static object BFlags(string stage)
        {
            var m = typeof(DirectShaderCompiler).GetMethod("GraphicsFlags",
                System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic);
            Check(m != null, "DirectShaderCompiler.GraphicsFlags per-stage flag interface exists");
            return m.Invoke(null, new object[] { stage });
        }
        static string DecodeFacts(byte[] profJson, byte[] request, string stageName, object flags)
        {
            using JsonDocument profDoc = JsonDocument.Parse(profJson);
            DirectProfile prof = DirectProfile.Parse(profDoc.RootElement, "profile");
            using JsonDocument reqDoc = JsonDocument.Parse(request);
            DirectProgram prog = DirectProgram.Parse(reqDoc.RootElement.GetProperty("program"), "program", prof);
            var queries = new List<DirectQuery>();
            var accessor = new DirectGpuAccessor(prof, prog, prog.StageOf(stageName),
                stageName == "vs" ? 0 : 1, new DirectAllocator(prof), queries);
            var decode = ShaderCacheType().GetMethod("DecodeGraphicsShader",
                System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public |
                System.Reflection.BindingFlags.NonPublic);
            object ctx = decode.Invoke(null,
                new object[] { accessor, Enum.Parse(TargetApiType(), "Vulkan"), flags, 0UL });
            var translate = ctx.GetType().GetMethods(
                System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public |
                System.Reflection.BindingFlags.NonPublic)
                .First(m => m.Name == "Translate" && m.GetParameters().Length == 1);
            object shader = translate.Invoke(ctx, new object[] { false });
            object info = shader.GetType().GetMember("Info") is { Length: > 0 } mem
                ? (mem[0] is System.Reflection.PropertyInfo pi ? pi.GetValue(shader) : ((System.Reflection.FieldInfo)mem[0]).GetValue(shader))
                : null;
            return JsonSerializer.Serialize(info, info.GetType()) + "|" + accessor.StateReadFlags + "|" + accessor.AttributeReadMask;
        }
        {
            byte[] req = RequestJson(profile, "graphics", 1, 1, "dbg-facts", vs, FsTwoTextures(), textureFacts: TwoTextureFacts);
            object noDebug = Enum.ToObject(TranslationFlagsType(),
                Convert.ToInt32(DefaultFlags()) & ~Convert.ToInt32(Enum.Parse(TranslationFlagsType(), "DebugMode")));
            Check(BFlags("vs").Equals(noDebug) && BFlags("fs").Equals(noDebug) && BFlags("gs").Equals(DefaultFlags()),
                "GraphicsFlags stage regime: vs/fs drop DebugMode, gs keeps it");
            foreach (var st in new[] { "vs", "fs" })
                Check(DecodeFacts(profile, req, st, BFlags(st)) == DecodeFacts(profile, req, st, DefaultFlags()),
                    "stage-wise flags keep " + st + " raster + stage facts identical");
        }
        {
            // 整数输入：属性全声明 Uint/Sint、片元输出 Uint——识别字段两种口径仍须逐字段相同。
            string[] intAttrs = Enumerable.Repeat("Uint", 16).Concat(Enumerable.Repeat("Sint", 16)).ToArray();
            byte[] req = RequestJson(profile, "graphics", 1, 1, "dbg-int", vs, FsTwoTextures(),
                fragmentType: "Uint", textureFacts: TwoTextureFacts, attributeTypes: intAttrs);
            foreach (var st in new[] { "vs", "fs" })
                Check(DecodeFacts(profile, req, st, BFlags(st)) == DecodeFacts(profile, req, st, DefaultFlags()),
                    "stage-wise flags keep " + st + " integer-input identification identical");
        }

        // 7b2) 纹理事实矩阵（W2.2）：每个字段在 accessor 查询处逐项对上；同一 handle 不同
        //      cbufSlot、不同阶段不能互相复用；未知枚举/未知分量在解析期就拒绝。
        {
            DirectProfile matrixProfile;
            using (JsonDocument profileDoc = JsonDocument.Parse(profile))
                matrixProfile = DirectProfile.Parse(profileDoc.RootElement, "profile");
            const string facts = "["
                + "{\"stage\":\"fs\",\"handle\":0,\"cbufSlot\":-1,\"samplerType\":\"2d\",\"format\":\"R8G8B8A8Unorm\",\"isBuffer\":false,\"normalized\":true,\"separate\":false,\"arrayLength\":1},"
                + "{\"stage\":\"fs\",\"handle\":1,\"cbufSlot\":0,\"samplerType\":\"2d-array\",\"format\":\"R16G16B16A16Float\",\"isBuffer\":false,\"normalized\":false,\"separate\":false,\"arrayLength\":8},"
                + "{\"stage\":\"fs\",\"handle\":1,\"cbufSlot\":4,\"samplerType\":\"cube-shadow\",\"format\":\"R32Float\",\"isBuffer\":false,\"normalized\":false,\"separate\":false,\"arrayLength\":6},"
                + "{\"stage\":\"fs\",\"handle\":2,\"cbufSlot\":-1,\"samplerType\":\"buffer\",\"format\":\"R32Uint\",\"isBuffer\":true,\"normalized\":false,\"separate\":false,\"arrayLength\":1},"
                + "{\"stage\":\"fs\",\"handle\":3,\"cbufSlot\":-1,\"samplerType\":\"3d\",\"format\":\"R11G11B10Float\",\"isBuffer\":false,\"normalized\":false,\"separate\":true,\"arrayLength\":1},"
                + "{\"stage\":\"fs\",\"handle\":72,\"cbufSlot\":-1,\"samplerType\":\"2d\",\"format\":\"R8G8B8A8Unorm\",\"isBuffer\":false,\"normalized\":false,\"separate\":false,\"arrayLength\":1}"
                + "]";
            byte[] matrixRequest = RequestJson(profile, "graphics", 1, 1, "tex-matrix", vs, fs, textureFacts: facts,
                textureBufferLengths: "{\"0\":8}", stageTextureBufferLengths: "{\"vs\":{\"4\":2},\"fs\":{\"4\":12}}");
            using JsonDocument doc = JsonDocument.Parse(matrixRequest);
            DirectProgram program = DirectProgram.Parse(doc.RootElement.GetProperty("program"), "program", matrixProfile);
            var matrixAccessor = new DirectGpuAccessor(matrixProfile, program, program.StageOf("fs"), 5,
                new DirectAllocator(matrixProfile), new List<DirectQuery>());

            Check(matrixAccessor.QuerySamplerType(0, -1) == SamplerType.Texture2D, "2d sampler type");
            Check(matrixAccessor.QueryTextureFormat(0, -1) == TextureFormat.R8G8B8A8Unorm, "2d format");
            Check(matrixAccessor.QueryS2ASampledTextureFormat(0, -1) == TextureFormat.R8G8B8A8Unorm, "sampled format uses exact fact");
            Check(matrixAccessor.QueryTextureCoordNormalized(0, -1) && !matrixAccessor.QueryTextureIsBuffer(0, -1),
                "2d normalized non-buffer");

            Check(matrixAccessor.QuerySamplerType(1, 0) == (SamplerType.Texture2D | SamplerType.Array), "2d-array sampler type");
            Check(matrixAccessor.QueryTextureFormat(1, 0) == TextureFormat.R16G16B16A16Float, "2d-array format");
            Check(!matrixAccessor.QueryTextureCoordNormalized(1, 0), "float array is not normalized");

            Check(matrixAccessor.QuerySamplerType(1, 4) == (SamplerType.TextureCube | SamplerType.Shadow),
                "same handle keeps its own cbufSlot facts");
            Check(matrixAccessor.QueryTextureFormat(1, 4) == TextureFormat.R32Float, "per-slot format");
            Check(matrixAccessor.QueryS2ASampledTextureFormat(1, 4) == TextureFormat.R32Float, "sampled format preserves cbuf slot");

            Check(matrixAccessor.QuerySamplerType(2, -1) == SamplerType.TextureBuffer && matrixAccessor.QueryTextureIsBuffer(2, -1),
                "buffer texture");
            Check(matrixAccessor.QueryTextureFormat(2, -1) == TextureFormat.R32Uint, "integer buffer format");
            Check(matrixAccessor.QuerySamplerType(3, -1) == SamplerType.Texture3D, "3d sampler type");

            // 经 c2 句柄表的查询没有精确事实时，只能回落到同句柄的直接事实（NVN c2 句柄→组合槽）；
            // 别的常量缓冲（游戏 UBO、c0）同一字偏移不借（#999）；没有同句柄直接事实、或未列出的 handle 仍是缺事实；事实不跨阶段。
            Check(matrixAccessor.QuerySamplerType(0, 2) == SamplerType.Texture2D &&
                  matrixAccessor.QueryTextureCoordNormalized(0, 2),
                "c2 query falls back to the same handle's direct fact");
            Throws("MISSING_FACT", () => matrixAccessor.QuerySamplerType(0, 4), "a user-UBO handle does not borrow the combined slot's fact");
            Throws("MISSING_FACT", () => matrixAccessor.QuerySamplerType(0, 3), "c3 (NVN UBO 0) does not borrow either");
            Check(matrixAccessor.HasDirectTextureFact(0, 2) && !matrixAccessor.HasDirectTextureFact(1, 2),
                "only directly bound handles have a fallback");
            Check(!matrixAccessor.HasDirectTextureFact(0, 4) && !matrixAccessor.HasDirectTextureFact(0, 0),
                "the fallback is only for the c2 handle table");
            Throws("MISSING_FACT", () => matrixAccessor.QuerySamplerType(9, 0), "cbuf handle without a direct fact is a missing fact");
            Throws("MISSING_FACT", () => matrixAccessor.QueryTextureFormat(9, -1), "unlisted handle is a missing fact");
            var vsMatrix = new DirectGpuAccessor(matrixProfile, program, program.StageOf("vs"), 1,
                new DirectAllocator(matrixProfile), new List<DirectQuery>());
            Throws("MISSING_FACT", () => vsMatrix.QuerySamplerType(0, -1), "facts do not leak across stages");

            // 纹理缓冲长度是"句柄个数"（契约 §4.1）：64 B 的 cbuf = 8 个句柄。
            Check(matrixAccessor.QueryTextureArrayLengthFromBuffer(0) == 8, "texture buffer length is a handle count");
            Throws("MISSING_FACT", () => matrixAccessor.QueryTextureArrayLengthFromBuffer(1),
                "an unlisted texture buffer slot is a missing fact");
            // 分阶段 UBO 绑定长度：VS / FS 同一 cbuf 槽可绑不同大小，按各自阶段取；没列的槽 / 别的阶段是缺事实
            Check(matrixAccessor.QueryTextureArrayLengthFromBuffer(4) == 12, "fs UBO length uses the fs entry");
            Check(vsMatrix.QueryTextureArrayLengthFromBuffer(4) == 2, "vs UBO length uses the vs entry for the same cbuf slot");
            Throws("MISSING_FACT", () => matrixAccessor.QueryTextureArrayLengthFromBuffer(5),
                "an unlisted stage UBO length is a missing fact");
            // 报缺原文带阶段和槽：宿主按 (阶段, 槽) 学（android nvk_shader.c ubo_need_learn 照这个格式解析）
            try { matrixAccessor.QueryTextureArrayLengthFromBuffer(5); }
            catch (DirectCompileException e)
            { Check(e.Message == "QueryTextureArrayLengthFromBuffer has no source (stage=fs,slot=5)", "missing buffer length names stage and slot: " + e.Message); }

            // 反射到的 cbuf 句柄只有在同句柄直接事实存在时才放行：native 按 handleIndex
            // 找回同一个 NVN 组合槽；没有直接事实的 cbuf 句柄仍是未实现路径。
            var resolvePoolSlots = typeof(DirectShaderCompiler).GetMethod("ResolvePoolSlots",
                System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic);
            Check(resolvePoolSlots != null, "production pool-slot resolver exists");
            var cbufAllocator = new DirectAllocator(matrixProfile);
            cbufAllocator.Bindings.Add(new DirectBinding("fs", "texture", "test", 2, 0, 1));
            ShaderProgram CbufProgram(int handleIndex, int cbufSlot = 2) => new(
                new ShaderProgramInfo(Array.Empty<BufferDescriptor>(), Array.Empty<BufferDescriptor>(),
                    new[] { new TextureDescriptor(2, 0, SamplerType.Texture2D, TextureFormat.R8G8B8A8Unorm,
                        cbufSlot: cbufSlot, handleIndex: handleIndex, arrayLength: 1, separate: false, TextureUsageFlags.None) },
                    Array.Empty<TextureDescriptor>(), ShaderStage.Fragment, 0, 0, 0,
                    usesFragCoord: false, usesInstanceId: false, usesDrawParameters: false, usesRtLayer: false,
                    clipDistancesWritten: 0, fragmentOutputMap: 0),
                Ryujinx.Graphics.Shader.Translation.TargetLanguage.Spirv, Array.Empty<byte>());
            var cbufTranslated = new List<(DirectStage stage, ShaderProgram shader, DirectGpuAccessor accessor)>
                { (program.StageOf("fs"), CbufProgram(0), matrixAccessor) };
            resolvePoolSlots.Invoke(null, new object[] { cbufTranslated, cbufAllocator });
            Check(cbufAllocator.Bindings.Last().Slot == 0, "cbuf handle with a direct fact keeps the reflected handle index");
            var missingCbufAllocator = new DirectAllocator(matrixProfile);
            missingCbufAllocator.Bindings.Add(new DirectBinding("fs", "texture", "test", 2, 0, 1));
            var missingCbuf = new List<(DirectStage stage, ShaderProgram shader, DirectGpuAccessor accessor)>
                { (program.StageOf("fs"), CbufProgram(9), matrixAccessor) };
            bool cbufRejected = false;
            try { resolvePoolSlots.Invoke(null, new object[] { missingCbuf, missingCbufAllocator }); }
            catch (System.Reflection.TargetInvocationException error)
            {
                cbufRejected = error.InnerException is DirectCompileException compile && compile.Code == "UNSUPPORTED_PROGRAM";
            }
            Check(cbufRejected, "cbuf handle without a direct fact is rejected");
            // 游戏 UBO（c4）里的同一字偏移：不是组合槽，有同句柄直接事实也拒（#999 错绑）
            var uboAllocator = new DirectAllocator(matrixProfile);
            uboAllocator.Bindings.Add(new DirectBinding("fs", "texture", "test", 2, 0, 1));
            bool uboRejected = false;
            try { resolvePoolSlots.Invoke(null, new object[] { new List<(DirectStage stage, ShaderProgram shader, DirectGpuAccessor accessor)>
                { (program.StageOf("fs"), CbufProgram(0, 4), matrixAccessor) }, uboAllocator }); }
            catch (System.Reflection.TargetInvocationException error)
            {
                uboRejected = error.InnerException is DirectCompileException compile && compile.Code == "UNSUPPORTED_PROGRAM" && compile.Message.Contains("cbuf slot 4");
            }
            Check(!uboRejected && uboAllocator.Bindings.Last().Slot == -1 && uboAllocator.Bindings.Last().UboSlot == 1 &&
                  uboAllocator.Bindings.Last().UboOffset == 0,
                "a c4 handle is not bound as the combined slot with the same handle index (it is uboSlot 1 / uboOffset 0)");
            // 游戏 UBO 句柄只接单个、非分离的采样贴图；其余形态如实报未接，不给 uboSlot
            string UboShape(string kind, string source, int count, int cbufSlot, int handleIndex, int arrayLength, bool separate, string requestKey = null)
            {
                var allocator = new DirectAllocator(matrixProfile) { RequestKey = requestKey };
                var b = new DirectBinding("fs", kind, source, kind == "image" ? 3 : 2, 0, count);
                allocator.Bindings.Add(b);
                var descriptor = new TextureDescriptor(kind == "image" ? 3 : 2, 0, source == "buffer-texture" ? SamplerType.TextureBuffer : SamplerType.Texture2D,
                    TextureFormat.R8G8B8A8Unorm, cbufSlot: cbufSlot, handleIndex: handleIndex, arrayLength: arrayLength, separate: separate, TextureUsageFlags.None);
                ShaderProgram shaderProgram = new(
                    new ShaderProgramInfo(Array.Empty<BufferDescriptor>(), Array.Empty<BufferDescriptor>(),
                        kind == "image" ? Array.Empty<TextureDescriptor>() : new[] { descriptor },
                        kind == "image" ? new[] { descriptor } : Array.Empty<TextureDescriptor>(), ShaderStage.Fragment, 0, 0, 0,
                        usesFragCoord: false, usesInstanceId: false, usesDrawParameters: false, usesRtLayer: false,
                        clipDistancesWritten: 0, fragmentOutputMap: 0),
                    Ryujinx.Graphics.Shader.Translation.TargetLanguage.Spirv, Array.Empty<byte>());
                try
                {
                    resolvePoolSlots.Invoke(null, new object[] { new List<(DirectStage stage, ShaderProgram shader, DirectGpuAccessor accessor)>
                        { (program.StageOf("fs"), shaderProgram, matrixAccessor) }, allocator });
                    return "bound " + b.UboSlot + "/" + b.UboOffset + "/" + b.Slot;
                }
                catch (System.Reflection.TargetInvocationException error) when (error.InnerException is DirectCompileException compile)
                {
                    return compile.Code + " " + compile.Message;
                }
            }
            Check(UboShape("texture", "texture", 1, 18, 0x3FFF, 1, false) == "bound 15/65532/-1", "c18 last word of a 64 KiB UBO is bound");
            // 被拒消息尾巴（#999）：「 [kind=<绑定种类> handle=<HandleIndex 原值> word=<字偏移> count=<绑定个数> array=<数组长度> key=<程序键，没有写 ->]」；
            //   用例不给程序键，所以是 key=-；期望值手算：普通句柄 word = handle；count / array 就是 UboShape 传进去的两个数
            Check(UboShape("texture", "buffer-texture", 1, 4, 256, 1, false) == "bound 1/1024/-1",
                "user-UBO buffer-texture handle binds to uboSlot/uboOffset without a combined slot");
            // 分离的贴图 / 采样器句柄在两个用户 UBO 里（如文明六 c15/c16：cbufSlot=0x11000F=1114127，handle=0x10030000 等）：
            //   类型 1（SeparateSamplerHandle）与类型 2（SeparateSamplerId）均解包出两个 UBO 槽与字节偏移。
            {
                int civSlots = TextureHandle.PackSlots(15, 16); // 1114127 (0x11000F)
                int civHandle = TextureHandle.PackOffsets(4, 6, TextureHandleType.SeparateSamplerHandle); // 0x10018004
                int sidHandle = TextureHandle.PackOffsets(0, 12, TextureHandleType.SeparateSamplerId);    // 0x20030000
                Check(UboShape("texture", "texture", 1, civSlots, civHandle, 1, false) == "bound 12/16/-1",
                    "separate user-UBO c15/c16 texture handle binds to uboSlot 12 / uboOffset 16");
                Check(UboShape("texture", "buffer-texture", 1, civSlots, sidHandle, 1, false) == "bound 12/0/-1",
                    "separate user-UBO c15/c16 buffer-texture handle binds to uboSlot 12 / uboOffset 0");
            }
            foreach (var (what, shape, tail, outcome) in new[] {
                ("image", "image", "[kind=image handle=256 word=256 count=1 array=1 key=-]", UboShape("image", "image", 1, 4, 256, 1, false)),
                ("separate", "separate", "[kind=texture handle=256 word=256 count=1 array=1 key=-]", UboShape("texture", "texture", 1, 4, 256, 1, true)),
                ("array count mismatch", "array", "[kind=texture handle=0 word=0 count=2 array=4 key=-]", UboShape("texture", "texture", 2, 4, 0, 4, false)),
                ("offset past 64 KiB", "offset outside 64 KiB", "[kind=texture handle=16384 word=16384 count=1 array=1 key=-]", UboShape("texture", "texture", 1, 4, 0x4000, 1, false)),
                ("array past 64 KiB", "offset outside 64 KiB", "[kind=texture handle=16382 word=16382 count=4 array=4 key=-]", UboShape("texture", "texture", 4, 4, 0x3FFE, 4, false)) })
                Check(outcome == "UNSUPPORTED_PROGRAM fs: texture handle from cbuf slot 4 is not implemented (" + shape + ") " + tail,
                    "user-UBO " + what + " handle stays unsupported: " + outcome);
            // BindlessToArray 的用户 UBO 句柄数组（火纹角色 / 战斗着色器）：count 与描述符数组长度一致时放行，回放按 uboOffset + 8k 逐项读
            Check(UboShape("texture", "texture", 4, 4, 0, 4, false) == "bound 1/0/-1",
                "a user-UBO handle array binds uboSlot 1 / uboOffset 0 / no slot: " + UboShape("texture", "texture", 4, 4, 0, 4, false));
            // 图像句柄从 c2 图像句柄表读（字 72 + 2k，空轨 2nd 9000 计算「cbuf slot 2」）：有同字直接事实（宿主按图像槽出）→ 绑同号图像槽；
            //   没有事实的槽、表外的字、数组照旧报未接
            string c2Img = UboShape("image", "image", 1, 2, 72, 1, false);
            Check(c2Img == "bound -1/-1/72", "c2 image-table word 72 with its direct fact binds image handle 72: " + c2Img);
            foreach (var (what, handle, count, len) in new[] { ("without a fact", 74, 1, 1), ("outside the image table", 88, 1, 1), ("as an array", 72, 4, 4) })
            {
                string r = UboShape("image", "image", count, 2, handle, len, false);
                // c2 / 打包槽那一处：#1488 的基础消息已带 handle= / arrayLength= / count= / request=<sha>（sha 是本进程里最后一次 Compile 的，这里不比），
                //   现场只补 kind / word（没给程序键，所以 key 是 -）
                Check(r.StartsWith("UNSUPPORTED_PROGRAM fs: texture handle from cbuf slot 2 is not implemented (handle=" + handle +
                                   ", arrayLength=" + len + ", count=" + count + ", request=") &&
                      r.EndsWith(") [kind=image word=" + handle + " key=-]"),
                    "c2 image word " + what + " stays unsupported: " + r);
            }
            string c19 = UboShape("texture", "texture", 1, 19, 256, 1, false);
            Check(c19.StartsWith("UNSUPPORTED_PROGRAM fs: texture handle from cbuf slot 19 is not implemented (handle=256, arrayLength=1, count=1, request=") &&
                  c19.EndsWith(") [kind=texture word=256 key=-]"),
                "cbuf 19 is outside the user UBO range: " + c19);
            // #999 被拒现场：字段按重要性排序（kind、handle、word…、cbuf、count、array、key），放不下从最后一项起整项丢；
            //   程序键原样带出（≤ 48 个字符，超出的截掉）；分离 / 带类型的句柄按 UnpackOffsets 拆字偏移与类型，槽号带高 16 位时拆两个常量缓冲号；
            //   宿主把整段错误 JSON 抄进 reason[320]（≤ 319 个字符）、截断了归成 unclassified；JSON 信封占 74 个字符，所以消息整条 ≤ 245。期望值手算：
            //   809517146 = 0x3040405A → 低 14 位 0x5A = 90（贴图字）、14..27 位 0x101 = 257（采样器字）、高 4 位 3（SeparateConstantSamplerHandle）；
            //   65538 = 0x10002 → 贴图在 c2、采样器在 c(高 16 位 1 − 1) = c0。
            const string Hex48 = "0123456789abcdef0123456789abcdef0123456789abcdef";
            //   用户 UBO 那一处（#1488 没有补过）：基础消息短，什么都放得下，键放最后
            string withKey = UboShape("texture", "texture", 1, 4, 0x4000, 1, false, Hex48);
            Check(withKey == "UNSUPPORTED_PROGRAM fs: texture handle from cbuf slot 4 is not implemented (offset outside 64 KiB) " +
                             "[kind=texture handle=16384 word=16384 count=1 array=1 key=" + Hex48 + "]",
                "user-UBO reject message carries the 48-char program key verbatim, last: " + withKey);
            string longKey = UboShape("texture", "texture", 1, 4, 0x4000, 1, false, Hex48 + "ZZZZZZZZ" + new string('Y', 71));
            Check(longKey == withKey && !longKey.Contains("Z"), "program key longer than 48 chars is cut to its first 48: " + longKey);
            Check(UboShape("texture", "texture", 1, 4, 0x4000, 1, false, "") == UboShape("texture", "texture", 1, 4, 0x4000, 1, false),
                "an empty program key is written as '-', same as no key");
            //   c2 / 打包槽那一处：基础消息（#1488，含 64 个字符的请求 sha）典型已有 ~176 个字符，现场尽量放，放不下的丢
            string packed = UboShape("texture", "texture", 1, 65538, 809517146, 1, false, Hex48);
            int shaAt = packed.IndexOf("request=", StringComparison.Ordinal);
            Check(shaAt > 0 && packed.IndexOf(')', shaAt) - (shaAt + "request=".Length) == 64,
                "the base message carries a 64-char request sha (the budget below assumes it): " + packed);
            Check(packed.StartsWith("UNSUPPORTED_PROGRAM fs: texture handle from cbuf slot 65538 is not implemented (handle=809517146, arrayLength=1, count=1, request=") &&
                  packed.EndsWith(") [kind=texture word=90 word2=257 type=3 cbuf=2/0]"),
                "packed separate-constant-sampler handle is decoded into words, type and both cbufs; the 48-char key no longer fits and is dropped whole: " + packed);
            string packedShortKey = UboShape("texture", "texture", 1, 65538, 809517146, 1, false, "abc");
            Check(packedShortKey.EndsWith(") [kind=texture word=90 word2=257 type=3 cbuf=2/0 key=abc]"),
                "a key that fits is kept, after the decoded fields: " + packedShortKey);
            //   边界：这条的基础消息 175 个字符 + 现场 " [kind=texture word=90 word2=257 type=3 cbuf=2/0" 48 个 + " key=" 5 个 + 键 + "]"，键 16 个字符时正好 245；17 个字符就是 246，整项丢
            string packedEdge = UboShape("texture", "texture", 1, 65538, 809517146, 1, false, new string('e', 16));
            Check(packedEdge.Length - "UNSUPPORTED_PROGRAM ".Length == 245 && packedEdge.EndsWith(" cbuf=2/0 key=" + new string('e', 16) + "]"),
                "a tail that ends exactly at 245 characters is kept: " + packedEdge.Length + " " + packedEdge);
            string packedOver = UboShape("texture", "texture", 1, 65538, 809517146, 1, false, new string('e', 17));
            Check(packedOver.EndsWith(" cbuf=2/0]") && !packedOver.Contains("key="),
                "one character more and the key is dropped whole, not cut: " + packedOver);
            // 最坏情形：槽号 / 句柄取 int 极值、个数 / 数组长度取合同上限 1048576、键 127 个字符（两处消息出口都有）。
            //   整条 ≤ 245、前缀不动；有 key 就是完整的 48 个字符收尾（不截半项），一项都放不下就没有尾巴
            string[] worst = {
                UboShape("texture", "texture", 1048576, int.MaxValue, int.MinValue, 1048576, false, new string('K', 127)),
                UboShape("texture", "texture", 1048576, 18, int.MinValue, 1048576, false, new string('K', 127)),
                UboShape("texture", "texture", 1, 18, int.MinValue, 1, false, new string('K', 127)),
                UboShape("texture", "texture", 1, 4, int.MinValue, 1, true, new string('K', 127)),
                UboShape("image", "image", 1048576, 4, int.MaxValue, 1048576, false, new string('K', 127)),
                UboShape("texture", "texture", 1048576, 0x7FFF0002, 0x3040405A, 1048576, false, new string('K', 127)) };
            foreach (string w in worst)
                Check(w.StartsWith("UNSUPPORTED_PROGRAM ") && w.Length - "UNSUPPORTED_PROGRAM ".Length <= 245 && w.Contains(" is not implemented (") &&
                      (w.Contains(" key=") ? w.EndsWith(" key=" + new string('K', 48) + "]") : (w.EndsWith(")") || w.EndsWith("]"))),
                    "worst-case reject message stays inside the host's 245-char limit (" + (w.Length - "UNSUPPORTED_PROGRAM ".Length) + "): " + w);
            // Facts alone do not implement separate binding; the production resolver must still refuse it.
            var separateAllocator = new DirectAllocator(matrixProfile);
            separateAllocator.Bindings.Add(new DirectBinding("fs", "texture", "test", 2, 0, 1));
            ShaderProgram separateProgram = new(
                new ShaderProgramInfo(Array.Empty<BufferDescriptor>(), Array.Empty<BufferDescriptor>(),
                    new[] { new TextureDescriptor(2, 0, SamplerType.Texture2D, TextureFormat.R8G8B8A8Unorm,
                        cbufSlot: 2, handleIndex: 0, arrayLength: 1, separate: true, TextureUsageFlags.None) },
                    Array.Empty<TextureDescriptor>(), ShaderStage.Fragment, 0, 0, 0,
                    usesFragCoord: false, usesInstanceId: false, usesDrawParameters: false, usesRtLayer: false,
                    clipDistancesWritten: 0, fragmentOutputMap: 0),
                Ryujinx.Graphics.Shader.Translation.TargetLanguage.Spirv, Array.Empty<byte>());
            var separateTranslated = new List<(DirectStage stage, ShaderProgram shader, DirectGpuAccessor accessor)>
                { (program.StageOf("fs"), separateProgram, matrixAccessor) };
            bool separateRejected = false;
            try { resolvePoolSlots.Invoke(null, new object[] { separateTranslated, separateAllocator }); }
            catch (System.Reflection.TargetInvocationException error)
            {
                separateRejected = error.InnerException is DirectCompileException compile && compile.Code == "UNSUPPORTED_PROGRAM" && compile.Message.Contains("separate sampler");
            }
            Check(separateRejected, "separate binding stays unsupported when its texture fact exists");

            // 解析期拒绝：未知格式、未知 sampler 分量、越界 arrayLength。
            Throws("MISSING_FACT", () => DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "x", vs, fs,
                textureFacts: "[{\"stage\":\"fs\",\"handle\":0,\"cbufSlot\":-1,\"samplerType\":\"2d\",\"format\":\"NotAFormat\",\"isBuffer\":false,\"normalized\":true,\"separate\":false,\"arrayLength\":1}]")),
                "unknown texture format rejected");
            Throws("INVALID_JSON", () => DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "x", vs, fs,
                textureFacts: "[{\"stage\":\"fs\",\"handle\":0,\"cbufSlot\":-1,\"samplerType\":\"2d-warp\",\"format\":\"R8G8B8A8Unorm\",\"isBuffer\":false,\"normalized\":true,\"separate\":false,\"arrayLength\":1}]")),
                "unknown sampler part rejected");
            Throws(null, () => DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "x", vs, fs,
                textureFacts: "[{\"stage\":\"fs\",\"handle\":0,\"cbufSlot\":-1,\"samplerType\":\"2d\",\"format\":\"R8G8B8A8Unorm\",\"isBuffer\":false,\"normalized\":true,\"separate\":false,\"arrayLength\":0}]")),
                "zero array length rejected");
        }

        // NVN c2 separate texture/sampler handle facts: the OR operands may arrive reversed.
        {
            using JsonDocument profileDoc = JsonDocument.Parse(profile);
            DirectProfile p = DirectProfile.Parse(profileDoc.RootElement, "profile");
            string facts = "[{\"stage\":\"vs\",\"handle\":90,\"cbufSlot\":2,\"samplerType\":\"cube\",\"format\":\"Unknown\",\"isBuffer\":false,\"normalized\":true,\"separate\":true,\"arrayLength\":1}," +
                "{\"stage\":\"fs\",\"handle\":90,\"cbufSlot\":2,\"samplerType\":\"2d\",\"format\":\"Unknown\",\"isBuffer\":false,\"normalized\":false,\"separate\":true,\"arrayLength\":1}]";
            using JsonDocument d = JsonDocument.Parse(RequestJson(profile, "graphics", 1, 1, "sep", vs, fs, textureFacts: facts));
            DirectProgram prog = DirectProgram.Parse(d.RootElement.GetProperty("program"), "program", p);
            var va = new DirectGpuAccessor(p, prog, prog.StageOf("vs"), 1, new DirectAllocator(p), new List<DirectQuery>());
            var fa = new DirectGpuAccessor(p, prog, prog.StageOf("fs"), 5, new DirectAllocator(p), new List<DirectQuery>());
            int slots = TextureHandle.PackSlots(2, 2);
            int forward = TextureHandle.PackOffsets(90, 346, TextureHandleType.SeparateSamplerHandle);
            int reversed = TextureHandle.PackOffsets(346, 90, TextureHandleType.SeparateSamplerHandle);
            try {
                Check(va.QuerySamplerType(forward, slots) == SamplerType.TextureCube && va.QueryTextureCoordNormalized(reversed, slots), "separate facts VS forward/reversed use its texture view");
                Check(fa.QuerySamplerType(reversed, slots) == SamplerType.Texture2D && !fa.QueryTextureCoordNormalized(forward, slots), "separate facts FS forward/reversed use its texture view");
            } catch (DirectCompileException e) { Check(false, "separate facts query should resolve: " + e.Code + " " + e.Message); }
            Throws("MISSING_FACT", () => fa.QuerySamplerType(forward, TextureHandle.PackSlots(3, 2)), "separate facts cannot use another cbuf");
            Throws("MISSING_FACT", () => fa.QuerySamplerType(TextureHandle.PackOffsets(90, 92, TextureHandleType.SeparateSamplerHandle), slots), "separate facts reject ambiguous texture operands");
            Throws("MISSING_FACT", () => fa.QuerySamplerType(TextureHandle.PackOffsets(92, 346, TextureHandleType.SeparateSamplerHandle), slots), "separate facts do not borrow another texture slot");
            Throws("MISSING_FACT", () => fa.QuerySamplerType(TextureHandle.PackOffsets(90, 602, TextureHandleType.SeparateSamplerHandle), slots), "separate facts reject sampler outside c2 table");
            Throws("MISSING_FACT", () => fa.QuerySamplerType(TextureHandle.PackOffsets(91, 346, TextureHandleType.SeparateSamplerHandle), slots), "separate facts reject unaligned texture word");
            Throws("MISSING_FACT", () => fa.QuerySamplerType(TextureHandle.PackOffsets(90, 346, TextureHandleType.SeparateSamplerId), slots), "separate facts reject unsupported handle kind");
            using JsonDocument combinedDoc = JsonDocument.Parse(RequestJson(profile, "graphics", 1, 1, "wrong-kind", vs, fs,
                textureFacts: facts.Replace("\"separate\":true", "\"separate\":false")));
            DirectProgram combinedProgram = DirectProgram.Parse(combinedDoc.RootElement.GetProperty("program"), "program", p);
            var combined = new DirectGpuAccessor(p, combinedProgram, combinedProgram.StageOf("fs"), 5, new DirectAllocator(p), new List<DirectQuery>());
            Throws("MISSING_FACT", () => combined.QuerySamplerType(forward, slots), "separate query cannot borrow a combined texture fact");
        }

        // Separate NVN c2 texture/sampler words, translated by the real Maxwell compiler.
        // Both operand orders produce the same pair of reflected sources.
        {
            const string separateFact = "[{\"stage\":\"fs\",\"handle\":90,\"cbufSlot\":2,\"samplerType\":\"2d\",\"format\":\"Unknown\",\"isBuffer\":false,\"normalized\":true,\"separate\":true,\"arrayLength\":1}]";
            foreach (bool reverse in new[] { false, true })
            {
                byte[] shader = Guest(true, new[] { Fadd32i(2, 0.5f), Fadd32i(3, 0.5f),
                    Ldc(6, 0x168, 2), Ldc(7, 0x568, 2), LopOr(4, reverse ? 7 : 6, reverse ? 6 : 7), TexBindless2D(0, 2, 4) });
                try {
                    using JsonDocument separateResult = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "separate-c2", vs, shader, textureFacts: separateFact, fsCbUse: 4)));
                    var root = separateResult.RootElement;
                    var binding = root.GetProperty("content").GetProperty("bindings").EnumerateArray()
                        .Single(b => b.GetProperty("kind").GetString() == "texture");
                    Check(root.GetProperty("schema").GetString() == "s2a-direct-program-v2" &&
                          binding.GetProperty("slot").GetInt32() == 90 && binding.GetProperty("samp_slot").GetInt32() == 0,
                          "real separate c2 shader emits v2 texture word 90 and sampler slot 0");
                } catch (DirectCompileException error) {
                    Check(false, "real separate c2 shader " + (reverse ? "reversed" : "forward") + " must compile: " + error.Code + " " + error.Message);
                }
            }
        }

        // 立即句柄直接读 c2 分离贴图表（空轨 2nd 9000：fs「QuerySamplerType has no source (handle=90,cbufSlot=-1)」）：
        //   TEX 的立即句柄 90 = c2 字节 0x168 = 分离贴图槽 0。宿主照真机只按 (90, cbufSlot 2, separate) 给事实；
        //   期望编出贴图绑定 slot 90、无 samp_slot（采样器取同字）。负控：只有非分离事实、相邻字、采样器表的字都不借。
        {
            string Fact(int handle, int cbufSlot, bool separate) => "{\"stage\":\"fs\",\"handle\":" + handle + ",\"cbufSlot\":" + cbufSlot +
                ",\"samplerType\":\"2d\",\"format\":\"Unknown\",\"isBuffer\":false,\"normalized\":true,\"separate\":" + (separate ? "true" : "false") + ",\"arrayLength\":1}";
            string Direct(int tid, string facts)
            {
                byte[] shader = Guest(true, new[] { Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), Tex2D(0, 2, tid) });
                try
                {
                    using JsonDocument r = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "direct-sep-" + tid, vs, shader, textureFacts: "[" + facts + "]")));
                    string Field(JsonElement b, string name) => b.TryGetProperty(name, out JsonElement f) ? f.GetInt32().ToString() : "-";
                    return string.Join(";", r.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray()
                        .Where(b => b.GetProperty("kind").GetString() == "texture").Select(b => Field(b, "slot") + "/" + Field(b, "samp_slot")));
                }
                catch (DirectCompileException error) { return error.Code + " " + error.Message; }
            }
            string got = Direct(90, Fact(90, 2, true));
            Check(got == "90/-", "direct handle 90 (c2 separate texture slot 0) uses the (90, cbuf 2, separate) fact and binds slot 90: " + got);
            got = Direct(124, Fact(124, 2, true));
            Check(got == "124/-", "direct handle 124 (separate slot 17) binds slot 124: " + got);
            got = Direct(90, Fact(90, 2, false));
            Check(got.StartsWith("MISSING_FACT", StringComparison.Ordinal) && got.Contains("handle=90,cbufSlot=-1"), "a non-separate (90, cbuf 2) fact is not borrowed: " + got);
            got = Direct(92, Fact(90, 2, true));
            Check(got.StartsWith("MISSING_FACT", StringComparison.Ordinal) && got.Contains("handle=92,cbufSlot=-1"), "another separate slot's fact is not borrowed: " + got);
            got = Direct(346, Fact(346, 2, true));
            Check(got.StartsWith("MISSING_FACT", StringComparison.Ordinal) && got.Contains("handle=346,cbufSlot=-1"), "a sampler-table word is not a separate texture: " + got);
            got = Direct(8, Fact(8, -1, false));
            Check(got == "8/-", "combined direct handle 8 is unchanged: " + got);
        }

        // 7b2) 同一对 c2 分离字在两条路径上各 OR 一次、汇合（phi）后才进 TEX.B（空轨 2nd compute_atmosphere_scatter 的形状）。
        //      真实 decoder / translator：句柄要穿过 phi 按值比叶子才认得出（QueryBindlessPhiSeeThrough，同 iOS dmsh_xlate）。
        //      循环里套分支，TEX 处的句柄 = phi(循环前算的 OR, phi(分支 A 的 OR, 分支 B 的 OR))：上游只比 phi 的直接输入（一个是 phi、一个是 OR）认不出。
        //      R4 = R6|R7；L: TEX.B R0, R2, R4；@P0 BRA A；R4 = R6|R7；BRA J；A: R4 = R6|R7；J: @P0 BRA L。
        {
            const string separateFact = "[{\"stage\":\"fs\",\"handle\":90,\"cbufSlot\":2,\"samplerType\":\"2d\",\"format\":\"Unknown\",\"isBuffer\":false,\"normalized\":true,\"separate\":true,\"arrayLength\":1}]";
            // 槽位：Guest 每 3 条指令前插一个调度字，第 oi 条在第 (oi/3)*4 + oi%3 + 1 个 8 字节；BRA 目标 = 自身地址 + 8 + Imm24
            static int Slot(int oi) => oi / 3 * 4 + oi % 3 + 1;
            static ulong Bra(int from, int to, int pred) => 0xE240000000000000UL | ((ulong)((Slot(to) - Slot(from) - 1) * 8 & 0xFFFFFF) << 20) | ((ulong)pred << 16) | 0xFUL;
            const ulong IsetpNeP0R1 = 0x3660000000000000UL | (5UL << 49) | (7UL << 39) | (7UL << 16) | (1UL << 8) | 7UL;   // ISETP.NE.AND P0, PT, R1, 0, PT
            byte[] shader = Guest(true, new[] {
                Ald(1, 0, 1), IsetpNeP0R1, Ldc(6, 0x168, 2), Ldc(7, 0x568, 2), Fadd32i(2, 0.5f), Fadd32i(3, 0.5f),
                LopOr(4, 6, 7), TexBindless2D(0, 2, 4), Bra(8, 11, 0), LopOr(4, 6, 7), Bra(10, 12, 7), LopOr(4, 6, 7), Bra(12, 7, 0) }, new[] { 1 });
            try {
                using JsonDocument phiResult = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "separate-c2-phi", vs, shader, textureFacts: separateFact, fsCbUse: 4)));
                var binding = phiResult.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray()
                    .Single(b => b.GetProperty("kind").GetString() == "texture");
                Check(binding.GetProperty("slot").GetInt32() == 90 && binding.GetProperty("samp_slot").GetInt32() == 0,
                      "phi-merged c2 separate handle resolves to texture word 90 and sampler slot 0");
            } catch (DirectCompileException error) {
                Check(false, "phi-merged c2 separate handle must compile: " + error.Code + " " + error.Message);
            }
        }

        // 7b3) 类型 3 句柄（#1594）：TEX.B 的句柄 = c2 贴图字 | 采样器号 << 20，OR 的另一边是低 20 位为 0 的常量（Ryujinx TextureHandleType.SeparateConstantSamplerHandle）。
        //      翻译器查事实时给 PackOffsets(贴图字, 采样器号, 3) 与 PackSlots(贴图所在 cbuf, 0)：第二个偏移是立即数采样器池下标，不是常量缓冲字，
        //      所以不能按「两个字都在 c2 表里」配对（那是类型 1，TrySeparateC2）。期望值手算：PackOffsets(90, 257, 3) = 90 | 257 << 14 | 3 << 28 = 809517146；
        //      PackSlots(2, 0) = 2 | 1 << 16 = 65538（与真机读到的那批 `MISSING_FACT … cbufSlot=65538` 同一对数）。
        //      事实只取同一个贴图字的 c2 分离事实 (字, cbufSlot 2, separate=true)；同字事实是纹素缓冲（isBuffer）的不取（立即数采样器对纹素缓冲没意义，仍按缺事实拒）。
        //      片 2：取到事实后 ResolvePoolSlots 编成 slot = 贴图字、constSampler = 采样器池下标（结果多一个可选字段，按 v2 写；没有 samp_slot / uboSlot），
        //      宿主 / 回放按池下标直接取采样器（同 SAMPI）。数组、计算阶段仍具名报未接；下标 0 也是真下标（不能当「没有」省掉）。
        {
            DirectProfile p3;
            using (JsonDocument profileDoc3 = JsonDocument.Parse(profile))
                p3 = DirectProfile.Parse(profileDoc3.RootElement, "profile");
            string Fact3(string stage, int handle, string samplerType, bool isBuffer, bool normalized, bool separate) =>
                "{\"stage\":\"" + stage + "\",\"handle\":" + handle + ",\"cbufSlot\":2,\"samplerType\":\"" + samplerType + "\",\"format\":\"Unknown\",\"isBuffer\":" +
                (isBuffer ? "true" : "false") + ",\"normalized\":" + (normalized ? "true" : "false") + ",\"separate\":" + (separate ? "true" : "false") + ",\"arrayLength\":1}";
            string facts3 = "[" + string.Join(",", new[] {
                Fact3("vs", 90, "cube", false, true, true),     // 字 90 在 vs 的事实（立方体、归一化）：不借给 fs
                Fact3("fs", 90, "2d", false, false, true),      // 字 90 在 fs 的事实（2d、非归一化，用来和 vs 的区分）
                Fact3("fs", 91, "2d", false, true, true),       // 奇数字：有事实也不是分离贴图表的项
                Fact3("fs", 92, "buffer", true, false, true),   // 纹素缓冲：类型 3 不取
                Fact3("fs", 94, "2d", false, true, false),      // 非分离事实：不取
                Fact3("fs", 346, "2d", false, true, true),      // 字 346 是采样器表的起点，不是贴图字
                Fact3("vs", 98, "2d", false, true, true) }) + "]"; // 只有 vs 有的字：fs 不借
            using JsonDocument doc3 = JsonDocument.Parse(RequestJson(profile, "graphics", 1, 1, "const-sampler", vs, fs, textureFacts: facts3));
            DirectProgram prog3 = DirectProgram.Parse(doc3.RootElement.GetProperty("program"), "program", p3);
            var va3 = new DirectGpuAccessor(p3, prog3, prog3.StageOf("vs"), 1, new DirectAllocator(p3), new List<DirectQuery>());
            var fa3 = new DirectGpuAccessor(p3, prog3, prog3.StageOf("fs"), 5, new DirectAllocator(p3), new List<DirectQuery>());
            int slots3 = TextureHandle.PackSlots(2, 0);
            int Const3(int word, int sampler = 257) => TextureHandle.PackOffsets(word, sampler, TextureHandleType.SeparateConstantSamplerHandle);
            Check(Const3(90) == 809517146 && slots3 == 65538, "hand-computed type-3 handle and slots equal the numbers read on the device: " + Const3(90) + " / " + slots3);
            try
            {
                Check(fa3.QuerySamplerType(Const3(90), slots3) == SamplerType.Texture2D && !fa3.QueryTextureCoordNormalized(Const3(90), slots3) &&
                      !fa3.QueryTextureIsBuffer(Const3(90), slots3),
                    "a type-3 handle takes its own stage's same-word c2 separate fact as is (type / buffer flag / normalized)");
                Check(fa3.QuerySamplerType(Const3(90, 1), slots3) == SamplerType.Texture2D && fa3.QuerySamplerType(Const3(90, 4095), slots3) == SamplerType.Texture2D,
                    "the immediate sampler index does not take part in the fact lookup");
                Check(va3.QuerySamplerType(Const3(90), slots3) == SamplerType.TextureCube && va3.QueryTextureCoordNormalized(Const3(90), slots3),
                    "the same handle in vs takes vs's own fact");
            }
            catch (DirectCompileException e) { Check(false, "type-3 fact queries should resolve: " + e.Code + " " + e.Message); }
            // 负控：事实在却不能取的、和别的句柄类型串味的，一律仍是缺事实
            Throws("MISSING_FACT", () => fa3.QueryTextureIsBuffer(Const3(92), slots3), "a type-3 handle on a texel-buffer fact stays a missing fact");
            Throws("MISSING_FACT", () => fa3.QuerySamplerType(Const3(92), slots3), "a texel-buffer fact is not borrowed for the sampler type either");
            Throws("MISSING_FACT", () => fa3.QuerySamplerType(Const3(94), slots3), "a non-separate fact is not borrowed");
            Throws("MISSING_FACT", () => fa3.QuerySamplerType(Const3(96), slots3), "a word without any fact is a missing fact");
            Throws("MISSING_FACT", () => fa3.QuerySamplerType(Const3(98), slots3), "another stage's fact is not borrowed");
            Throws("MISSING_FACT", () => fa3.QuerySamplerType(Const3(91), slots3), "an odd word is not a separate texture slot");
            Throws("MISSING_FACT", () => fa3.QuerySamplerType(Const3(346), slots3), "a sampler-table word is not a separate texture slot");
            Throws("MISSING_FACT", () => fa3.QuerySamplerType(Const3(90), TextureHandle.PackSlots(3, 0)), "the texture word must be in c2, not another cbuf");
            Throws("MISSING_FACT", () => fa3.QuerySamplerType(TextureHandle.PackOffsets(90, 257, TextureHandleType.SeparateSamplerHandle), slots3),
                "the same numbers as a type-1 handle with a c0 sampler word do not take the type-3 rule");
            Throws("MISSING_FACT", () => fa3.QuerySamplerType(TextureHandle.PackOffsets(90, 257, TextureHandleType.SeparateSamplerId), slots3),
                "the same numbers as a type-2 handle do not take the type-3 rule");
            Throws("MISSING_FACT", () => fa3.QuerySamplerType(TextureHandle.PackOffsets(90, 257, TextureHandleType.CombinedSampler), slots3),
                "the same numbers as a combined handle do not take the type-3 rule");
            // 解析口（片 2）：取到事实后，类型 3 句柄在 ResolvePoolSlots 里编成 slot = 贴图字、constSampler = 采样器池下标；不填 samp_slot / uboSlot
            var resolver3 = typeof(DirectShaderCompiler).GetMethod("ResolvePoolSlots", System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic);
            // arrayLength 缺省（0）= 与绑定个数相同；单独给是为了让「绑定个数」与「描述符数组长度」两个条件各自单独成立一次
            string Resolve3(DirectGpuAccessor accessor, DirectStage stage3, string stageName, ShaderStage shaderStage, int handle, int cbufSlot, int count, out DirectBinding bound,
                            int arrayLength = 0)
            {
                var allocator3 = new DirectAllocator(p3) { RequestKey = "const-sampler" };
                bound = new DirectBinding(stageName, "texture", "texture", 2, 0, count);
                allocator3.Bindings.Add(bound);
                ShaderProgram shader3 = new(
                    new ShaderProgramInfo(Array.Empty<BufferDescriptor>(), Array.Empty<BufferDescriptor>(),
                        new[] { new TextureDescriptor(2, 0, SamplerType.Texture2D, TextureFormat.R8G8B8A8Unorm,
                            cbufSlot: cbufSlot, handleIndex: handle, arrayLength: arrayLength > 0 ? arrayLength : count, separate: false, TextureUsageFlags.None) },
                        Array.Empty<TextureDescriptor>(), shaderStage, 0, 0, 0,
                        usesFragCoord: false, usesInstanceId: false, usesDrawParameters: false, usesRtLayer: false,
                        clipDistancesWritten: 0, fragmentOutputMap: 0),
                    Ryujinx.Graphics.Shader.Translation.TargetLanguage.Spirv, Array.Empty<byte>());
                try
                {
                    resolver3.Invoke(null, new object[] { new List<(DirectStage stage, ShaderProgram shader, DirectGpuAccessor accessor)>
                        { (stage3, shader3, accessor) }, allocator3 });
                    return "bound";
                }
                catch (System.Reflection.TargetInvocationException error) when (error.InnerException is DirectCompileException compile)
                {
                    return compile.Code + " " + compile.Message;
                }
            }
            DirectStage fsStage3 = prog3.StageOf("fs");
            string Tail3(int word, int sampler, int count = 1, int array = 0) => " [kind=texture handle=" + Const3(word, sampler) + " word=" + word +
                " word2=" + sampler + " type=3 cbuf=2/0 count=" + count + " array=" + (array > 0 ? array : count) + " key=const-sampler]";
            string Bound3(int word, int sampler, out DirectBinding b) =>
                Resolve3(fa3, fsStage3, "fs", ShaderStage.Fragment, Const3(word, sampler), slots3, 1, out b);
            string resolved3 = Bound3(90, 257, out DirectBinding bound3);
            Check(resolved3 == "bound", "a type-3 handle with its same-word fact resolves: " + resolved3);
            Check(bound3.Slot == 90 && bound3.ConstSampler == 257 && bound3.SamplerSlot == -1 && bound3.UboSlot == -1,
                "a type-3 handle binds texture word 90 with constant sampler 257, no samp_slot / uboSlot: slot=" + bound3.Slot + " const=" + bound3.ConstSampler +
                " samp=" + bound3.SamplerSlot + " ubo=" + bound3.UboSlot);
            foreach (var (what, word, sampler) in new[] { ("sampler index 0 is a real index, not 'none'", 90, 0), ("sampler index above 255", 90, 261), ("the largest sampler index", 90, 4095) })
            {
                string r3 = Bound3(word, sampler, out DirectBinding b3);
                Check(r3 == "bound" && b3.Slot == word && b3.ConstSampler == sampler && b3.SamplerSlot == -1, "type-3 " + what + ": " + r3 + " slot=" + b3.Slot + " const=" + b3.ConstSampler);
            }
            // 负控：表达不了的、没有同字事实的、计算阶段 / 数组，都不填槽，具名报未接（前缀不变，宿主按前缀归类）
            string over3 = Bound3(90, 4096, out DirectBinding boundOver3);
            Check(over3 == "UNSUPPORTED_PROGRAM fs: texture handle from cbuf slot 65538 is not implemented (constant sampler index above 4095)" + Tail3(90, 4096) &&
                  boundOver3.Slot == -1 && boundOver3.ConstSampler == -1,
                "a sampler index the 12-bit handle field cannot hold is rejected by name and binds nothing: " + over3);
            string array3 = Resolve3(fa3, fsStage3, "fs", ShaderStage.Fragment, Const3(90), slots3, 2, out DirectBinding boundArray3);
            Check(array3 == "UNSUPPORTED_PROGRAM fs: texture handle from cbuf slot 65538 is not implemented (constant sampler array)" + Tail3(90, 257, 2) &&
                  boundArray3.Slot == -1 && boundArray3.ConstSampler == -1,
                "a constant-sampler handle array is rejected by name and binds nothing: " + array3);
            // 数组的两个判据各自单独成立也要拒：只有绑定个数 > 1，或只有描述符数组长度 > 1
            foreach (var (what, count, length) in new[] { ("binding count above 1 alone", 2, 1), ("descriptor array length above 1 alone", 1, 2) })
            {
                string a3 = Resolve3(fa3, fsStage3, "fs", ShaderStage.Fragment, Const3(90), slots3, count, out DirectBinding bArr3, length);
                Check(a3 == "UNSUPPORTED_PROGRAM fs: texture handle from cbuf slot 65538 is not implemented (constant sampler array)" + Tail3(90, 257, count, length) &&
                      bArr3.Slot == -1 && bArr3.ConstSampler == -1,
                    "a constant-sampler handle with " + what + " is rejected by name and binds nothing: " + a3);
            }
            using JsonDocument docCs3 = JsonDocument.Parse(RequestJson(profile, "compute", 2, 1, "const-sampler-cs", cs: ComputeGuest(),
                textureFacts: "[" + Fact3("cs", 90, "2d", false, true, true) + "]"));
            DirectProgram progCs3 = DirectProgram.Parse(docCs3.RootElement.GetProperty("program"), "program", p3);
            DirectStage csStage3 = progCs3.StageOf("cs");
            var fcs3 = new DirectGpuAccessor(p3, progCs3, csStage3, 0, new DirectAllocator(p3), new List<DirectQuery>());
            // 片 7：计算阶段同一份合同——取到同字事实后绑 slot = 贴图字、constSampler = 池下标，不填 samp_slot / uboSlot；
            //   数组 / 越界下标仍具名报未接、什么都不填；游戏 UBO 里的类型 3 句柄（片 3 的形态）计算侧仍不接（下面 compute4）
            string compute3 = Resolve3(fcs3, csStage3, "cs", ShaderStage.Compute, Const3(90), slots3, 1, out DirectBinding boundCs3);
            Check(compute3 == "bound" && boundCs3.Slot == 90 && boundCs3.ConstSampler == 257 && boundCs3.SamplerSlot == -1 && boundCs3.UboSlot == -1,
                "a compute-stage type-3 handle binds texture word 90 with constant sampler 257, no samp_slot / uboSlot: " + compute3 +
                " slot=" + boundCs3.Slot + " const=" + boundCs3.ConstSampler + " samp=" + boundCs3.SamplerSlot + " ubo=" + boundCs3.UboSlot);
            foreach (var (what, sampler) in new[] { ("sampler index 0 is a real index, not 'none'", 0), ("sampler index above 255", 261), ("the largest sampler index", 4095) })
            {
                string rc3 = Resolve3(fcs3, csStage3, "cs", ShaderStage.Compute, Const3(90, sampler), slots3, 1, out DirectBinding bc3);
                Check(rc3 == "bound" && bc3.Slot == 90 && bc3.ConstSampler == sampler && bc3.SamplerSlot == -1, "compute type-3 " + what + ": " + rc3 + " const=" + bc3.ConstSampler);
            }
            string computeOver3 = Resolve3(fcs3, csStage3, "cs", ShaderStage.Compute, Const3(90, 4096), slots3, 1, out DirectBinding boundCsOver3);
            Check(computeOver3 == "UNSUPPORTED_PROGRAM cs: texture handle from cbuf slot 65538 is not implemented (constant sampler index above 4095)" + Tail3(90, 4096) &&
                  boundCsOver3.Slot == -1 && boundCsOver3.ConstSampler == -1,
                "a compute-stage sampler index the 12-bit handle field cannot hold is rejected by name and binds nothing: " + computeOver3);
            foreach (var (what, count, length) in new[] { ("binding count above 1", 2, 0), ("descriptor array length above 1 alone", 1, 2) })
            {
                string ca3 = Resolve3(fcs3, csStage3, "cs", ShaderStage.Compute, Const3(90), slots3, count, out DirectBinding bCa3, length);
                Check(ca3 == "UNSUPPORTED_PROGRAM cs: texture handle from cbuf slot 65538 is not implemented (constant sampler array)" + Tail3(90, 257, count, length) &&
                      bCa3.Slot == -1 && bCa3.ConstSampler == -1,
                    "a compute-stage constant-sampler handle with " + what + " is rejected by name and binds nothing: " + ca3);
            }
            // 真实翻译器（计算阶段）：LDC c2[0x168] 取贴图字、LOP32I.OR 拼上立即数采样器号、TEX.B 取样、STS 把结果留在共享内存（不留就被当死代码删了）；
            //   结果：cs 贴图绑定 slot = 贴图字、constSampler = 采样器号、没有 samp_slot，schema 按 v2；立即数 0 同图形阶段被折成普通 c2 字（v1）
            string RealCs3(string facts, uint sampler = 257)
            {
                byte[] shader = ComputeOps(Ldc(6, 0x168, 2), Lop32iOr(4, 6, sampler << 20), Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), TexBindless2D(0, 2, 4), Sts(0, 0x10));
                try
                {
                    using JsonDocument r = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "compute", 2, 1, "const-sampler-cs-real", cs: shader, textureFacts: facts, csCbUse: 4, sharedBytes: 4096)));
                    string Field(JsonElement b, string name) => b.TryGetProperty(name, out JsonElement f) ? f.GetInt32().ToString() : "-";
                    return r.RootElement.GetProperty("schema").GetString() + " " + string.Join(";", r.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray()
                        .Where(b => b.GetProperty("kind").GetString() == "texture").Select(b => Field(b, "slot") + "/" + Field(b, "constSampler") + "/" + Field(b, "samp_slot")));
                }
                catch (DirectCompileException error) { return error.Code + " " + error.Message; }
            }
            string csFacts3 = "[" + Fact3("cs", 90, "2d", false, true, true) + "]";
            string realCs3 = RealCs3(csFacts3);
            Check(realCs3 == "s2a-direct-program-v2 90/257/-", "real translator (compute): a constant-sampler handle compiles to texture word 90 + constSampler 257 (v2, no samp_slot): " + realCs3);
            string realCs3b = RealCs3(csFacts3, 4095);
            Check(realCs3b == "s2a-direct-program-v2 90/4095/-", "real translator (compute): another immediate sampler index only changes constSampler: " + realCs3b);
            string realCs3z = RealCs3(csFacts3, 0);
            Check(realCs3z == "s2a-direct-program-v1 90/-/-", "real translator (compute): an immediate sampler index 0 is folded into a plain c2 word and never becomes a constSampler: " + realCs3z);
            string realCs3n = RealCs3("[" + Fact3("cs", 96, "2d", false, true, true) + "]");
            Check(realCs3n.StartsWith("MISSING_FACT", StringComparison.Ordinal), "real translator (compute): a type-3 handle whose word has no cs fact stays MISSING_FACT: " + realCs3n);
            string noFact3 = Bound3(96, 257, out DirectBinding boundNo3);
            //   没有同字事实：走 c2 通用拒绝（#1488 的基础消息：handle= / arrayLength= / count= / request=<sha>，#1601 的尾巴补 kind / word / word2 / type / cbuf / key）；
            //   sha 随请求内容变，所以前后两段分开比，不写死 sha
            Check(noFact3.StartsWith("UNSUPPORTED_PROGRAM fs: texture handle from cbuf slot 65538 is not implemented (handle=" + Const3(96, 257) +
                                     ", arrayLength=1, count=1, request=", StringComparison.Ordinal) &&
                  noFact3.EndsWith(") [kind=texture word=96 word2=257 type=3 cbuf=2/0 key=const-sampler]", StringComparison.Ordinal) &&
                  !noFact3.Contains("constant sampler", StringComparison.Ordinal) &&
                  boundNo3.Slot == -1 && boundNo3.ConstSampler == -1,
                "a type-3 handle without a same-word fact keeps the generic rejection: " + noFact3);
            // 真实翻译器：LDC c2[0x168] 取贴图字、LOP32I.OR 拼上立即数采样器号、TEX.B 取样；翻译器自己拼出 (809517146, 65538)
            //   结果：贴图绑定 slot = 贴图字、constSampler = 采样器号、没有 samp_slot，schema 按 v2
            string Real3(string facts, uint sampler = 257)
            {
                byte[] shader = Guest(true, new[] { Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), Ldc(6, 0x168, 2), Lop32iOr(4, 6, sampler << 20), TexBindless2D(0, 2, 4) });
                try
                {
                    using JsonDocument r = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "const-sampler", vs, shader, textureFacts: facts, fsCbUse: 4)));
                    string Field(JsonElement b, string name) => b.TryGetProperty(name, out JsonElement f) ? f.GetInt32().ToString() : "-";
                    return r.RootElement.GetProperty("schema").GetString() + " " + string.Join(";", r.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray()
                        .Where(b => b.GetProperty("kind").GetString() == "texture").Select(b => Field(b, "slot") + "/" + Field(b, "constSampler") + "/" + Field(b, "samp_slot")));
                }
                catch (DirectCompileException error) { return error.Code + " " + error.Message; }
            }
            string real3 = Real3(facts3);
            Check(real3 == "s2a-direct-program-v2 90/257/-", "real translator: a constant-sampler handle compiles to texture word 90 + constSampler 257 (v2, no samp_slot): " + real3);
            string real3b = Real3(facts3, 4095);
            Check(real3b == "s2a-direct-program-v2 90/4095/-", "real translator: another immediate sampler index only changes constSampler: " + real3b);
            string real3c = Real3(facts3, 1);
            Check(real3c == "s2a-direct-program-v2 90/1/-", "real translator: a small immediate sampler index is kept as is: " + real3c);
            // 立即数 0：翻译器把 `c2 字 | 0` 折成 c2 字本身（组合句柄，不是类型 3），所以下标 0 走不到 constSampler 的写出；
            //   上面逐项的 allocator 用例钉的是「0 是真下标」，这条钉的是这个折叠：不能被当成常量采样器收下。
            //   折叠之后是一个普通的 c2 单值句柄：#1488 之前走「cbuf slot 2」未接拒绝，之后按 c2 单值句柄放行（v1，slot = 字号，没有 constSampler / samp_slot）
            string real3z = Real3(facts3, 0);
            Check(real3z == "s2a-direct-program-v1 90/-/-",
                "real translator: an immediate sampler index 0 is folded away into a plain c2 word and never becomes a constSampler: " + real3z);
            // 同一个着色器里两个类型 3 句柄（两个贴图字、两个采样器号）：两个贴图绑定各带各的 constSampler
            {
                string facts3Two = "[" + Fact3("fs", 90, "2d", false, true, true) + "," + Fact3("fs", 100, "2d", false, true, true) + "]";
                byte[] shader = Guest(true, new[] {
                    Ldc(6, 0x168, 2), Lop32iOr(8, 6, 257u << 20), Ldc(7, 0x190, 2), Lop32iOr(9, 7, 259u << 20),
                    Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), TexBindless2D(0, 2, 8),
                    Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), TexBindless2D(4, 2, 9),
                    FaddR(0, 0, 4), FaddR(1, 1, 5), Fadd32i(2, 0.0f), Fadd32i(3, 1.0f) });
                try
                {
                    using JsonDocument two = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "const-sampler-two", vs, shader, textureFacts: facts3Two, fsCbUse: 4)));
                    string Field(JsonElement b, string name) => b.TryGetProperty(name, out JsonElement f) ? f.GetInt32().ToString() : "-";
                    string pairs = string.Join(";", two.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray()
                        .Where(b => b.GetProperty("kind").GetString() == "texture").Select(b => Field(b, "slot") + "/" + Field(b, "constSampler") + "/" + Field(b, "samp_slot"))
                        .OrderBy(s => s, StringComparer.Ordinal));
                    Check(pairs == "100/259/-;90/257/-", "real translator: two constant-sampler handles keep their own word and sampler: " + pairs);
                }
                catch (DirectCompileException error) { Check(false, "real translator: two constant-sampler handles must compile: " + error.Code + " " + error.Message); }
            }
            foreach (var (what, only) in new[] {
                ("only another stage has the fact", "[" + Fact3("vs", 90, "cube", false, true, true) + "]"),
                ("the same-word fact is a texel buffer", "[" + Fact3("fs", 90, "buffer", true, false, true) + "]"),
                ("the same-word fact is not separate", "[" + Fact3("fs", 90, "2d", false, true, false) + "]") })
            {
                string r = Real3(only);
                Check(r.StartsWith("MISSING_FACT", StringComparison.Ordinal), "real translator: type-3 handle stays MISSING_FACT when " + what + ": " + r);
            }
            // 别的绑定不受影响：类型 1（两个字都在 c2 表里）照旧 samp_slot、没有 constSampler
            {
                const string separateFact = "[{\"stage\":\"fs\",\"handle\":90,\"cbufSlot\":2,\"samplerType\":\"2d\",\"format\":\"Unknown\",\"isBuffer\":false,\"normalized\":true,\"separate\":true,\"arrayLength\":1}]";
                byte[] shader = Guest(true, new[] { Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), Ldc(6, 0x168, 2), Ldc(7, 0x568, 2), LopOr(4, 6, 7), TexBindless2D(0, 2, 4) });
                try
                {
                    using JsonDocument one = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "const-sampler-type1", vs, shader, textureFacts: separateFact, fsCbUse: 4)));
                    JsonElement binding = one.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray().Single(b => b.GetProperty("kind").GetString() == "texture");
                    Check(binding.GetProperty("slot").GetInt32() == 90 && binding.GetProperty("samp_slot").GetInt32() == 0 && !binding.TryGetProperty("constSampler", out _),
                        "a type-1 handle keeps samp_slot and gets no constSampler: " + binding.GetRawText());
                }
                catch (DirectCompileException error) { Check(false, "type-1 handle must still compile: " + error.Code + " " + error.Message); }
            }

            // ---- 片 3：类型 3 句柄的贴图字在游戏自己的 UBO（c3..c18）里，采样器仍是立即数采样器池下标 ----
            //   真机读到的一对数（fs 的 MISSING_FACT）：handle = PackOffsets(40, 260, 3) = 809566248，cbufSlot = PackSlots(5, 0) = 65541（c5 字节偏移 160）。
            //   取事实用拆开的 (字, 贴图所在 cbuf)，就是普通 UBO 句柄那一份精确事实；缺事实时 MISSING_FACT 也写拆开的坐标：
            //   宿主（nvk_shader.c ubo_need_learn）只学「cbuf 3..18、字 < 0x4000」的坐标，打包坐标它一个也不认，写了就永远学不到。
            //   取到事实后 ResolvePoolSlots 编成 uboSlot（cbuf − 3）/ uboOffset（字 × 4）+ constSampler，没有 slot / samp_slot（按 v2 写）。
            {
                string Fact4(string stage, int word, int cbuf, string samplerType, bool isBuffer, bool normalized, bool separate) =>
                    "{\"stage\":\"" + stage + "\",\"handle\":" + word + ",\"cbufSlot\":" + cbuf + ",\"samplerType\":\"" + samplerType + "\",\"format\":\"Unknown\",\"isBuffer\":" +
                    (isBuffer ? "true" : "false") + ",\"normalized\":" + (normalized ? "true" : "false") + ",\"separate\":" + (separate ? "true" : "false") + ",\"arrayLength\":1}";
                string facts4 = "[" + string.Join(",", new[] {
                    Fact4("fs", 40, 5, "2d", false, false, false),      // fs 的 c5 字 40（真机那一对）：2d、非归一化
                    Fact4("fs", 40, 6, "cube", false, true, false),     // 同一个字在 c6：另一个缓冲的另一份事实，不互借
                    Fact4("vs", 40, 5, "cube", false, true, false),     // vs 的 c5 字 40：和 fs 的区分
                    Fact4("vs", 52, 5, "2d", false, true, false),       // 只有 vs 有的字：fs 不借
                    Fact4("fs", 44, 5, "buffer", true, false, false),   // 纹素缓冲：类型 3 不取
                    Fact4("fs", 48, 5, "2d", false, true, true),        // 分离事实：不取（宿主对 UBO 坐标从不给）
                    Fact4("fs", 0, 3, "2d", false, true, false),        // c3 字 0（UBO 号 0）
                    Fact4("fs", 16383, 18, "2d", false, true, false),   // c18 最后一个字（UBO 号 15、字节偏移 65532；类型 3 句柄的字只有 14 位）
                    Fact4("fs", 8191, 18, "2d", false, true, false),    // c18 里 LDC 立即数能到的最后一个字（字节偏移 32764 = 0x7FFC，立即数是有符号 16 位）
                    Fact3("fs", 90, "2d", false, true, true) }) + "]";  // c2 的分离事实（片 1 / 片 2 的来源）：不借给 UBO 句柄
                using JsonDocument doc4 = JsonDocument.Parse(RequestJson(profile, "graphics", 1, 1, "const-sampler-ubo", vs, fs, textureFacts: facts4));
                DirectProgram prog4 = DirectProgram.Parse(doc4.RootElement.GetProperty("program"), "program", p3);
                var va4 = new DirectGpuAccessor(p3, prog4, prog4.StageOf("vs"), 1, new DirectAllocator(p3), new List<DirectQuery>());
                var fa4 = new DirectGpuAccessor(p3, prog4, prog4.StageOf("fs"), 5, new DirectAllocator(p3), new List<DirectQuery>());
                int Slots4(int cbuf) => TextureHandle.PackSlots(cbuf, 0);
                Check(Const3(40, 260) == 809566248 && Slots4(5) == 65541, "hand-computed type-3 UBO handle and slots equal the numbers read on the device: " + Const3(40, 260) + " / " + Slots4(5));
                try
                {
                    Check(fa4.QuerySamplerType(Const3(40, 260), Slots4(5)) == SamplerType.Texture2D && !fa4.QueryTextureCoordNormalized(Const3(40, 260), Slots4(5)) &&
                          !fa4.QueryTextureIsBuffer(Const3(40, 260), Slots4(5)),
                        "a type-3 handle whose texture word is in c5 takes its own stage's exact (word, cbuf) fact as is (type / buffer flag / normalized)");
                    Check(fa4.QuerySamplerType(Const3(40, 0), Slots4(5)) == SamplerType.Texture2D && fa4.QuerySamplerType(Const3(40, 4095), Slots4(5)) == SamplerType.Texture2D,
                        "the immediate sampler index does not take part in the fact lookup (UBO)");
                    Check(va4.QuerySamplerType(Const3(40, 260), Slots4(5)) == SamplerType.TextureCube && va4.QueryTextureCoordNormalized(Const3(40, 260), Slots4(5)),
                        "the same handle in vs takes vs's own fact (UBO)");
                    Check(fa4.QuerySamplerType(Const3(40, 260), Slots4(6)) == SamplerType.TextureCube,
                        "the same word in another cbuf takes that cbuf's own fact");
                    Check(fa4.QuerySamplerType(40, 5) == fa4.QuerySamplerType(Const3(40, 260), Slots4(5)) &&
                          fa4.QueryTextureCoordNormalized(40, 5) == fa4.QueryTextureCoordNormalized(Const3(40, 260), Slots4(5)),
                        "a plain user-UBO handle and a type-3 handle at the same (word, cbuf) take the same fact");
                    Check(fa4.QuerySamplerType(Const3(0, 7), Slots4(3)) == SamplerType.Texture2D && fa4.QuerySamplerType(Const3(16383, 7), Slots4(18)) == SamplerType.Texture2D,
                        "both ends of the user cbuf range (c3 word 0, c18 word 16383) resolve");
                }
                catch (DirectCompileException e) { Check(false, "type-3 UBO fact queries should resolve: " + e.Code + " " + e.Message); }
                string Miss4(Action query)
                {
                    try { query(); return "no exception"; }
                    catch (DirectCompileException e) { return e.Code + " " + e.Message; }
                }
                // 缺精确事实：坐标是拆开后的 (字, 贴图所在 cbuf)，宿主按它读 UBO 补事实
                foreach (var (what, query, want) in new (string, Action, string)[] {
                    ("no fact for that cbuf", () => fa4.QuerySamplerType(Const3(40, 260), Slots4(7)), "stage=fs,handle=40,cbufSlot=7"),
                    ("only another stage has the fact", () => fa4.QuerySamplerType(Const3(52, 260), Slots4(5)), "stage=fs,handle=52,cbufSlot=5"),
                    ("a c2 separate fact with the same word number is not borrowed", () => fa4.QuerySamplerType(Const3(90, 260), Slots4(5)), "stage=fs,handle=90,cbufSlot=5"),
                    ("a word without any fact", () => fa4.QueryTextureCoordNormalized(Const3(41, 260), Slots4(5)), "stage=fs,handle=41,cbufSlot=5") })
                {
                    string r = Miss4(query);
                    Check(r.StartsWith("MISSING_FACT ", StringComparison.Ordinal) && r.EndsWith(" has no source (" + want + ")", StringComparison.Ordinal),
                        "type-3 UBO handle, " + what + ": MISSING_FACT with the unpacked coordinates the host can learn: " + r);
                }
                // 事实在却不能取的、形态不是这一种的：坐标仍写打包的原样（宿主学不了，如实报缺，不会反复重编）
                int Raw(int word, TextureHandleType type) => TextureHandle.PackOffsets(word, 260, type);
                foreach (var (what, query, want) in new (string, Action, string)[] {
                    ("a texel-buffer fact is not taken", () => fa4.QueryTextureIsBuffer(Const3(44, 260), Slots4(5)), "stage=fs,handle=" + Const3(44, 260) + ",cbufSlot=" + Slots4(5)),
                    ("a separate fact is not taken", () => fa4.QuerySamplerType(Const3(48, 260), Slots4(5)), "stage=fs,handle=" + Const3(48, 260) + ",cbufSlot=" + Slots4(5)),
                    ("cbuf 19 is not a user cbuf", () => fa4.QuerySamplerType(Const3(40, 260), Slots4(19)), "stage=fs,handle=" + Const3(40, 260) + ",cbufSlot=" + Slots4(19)),
                    ("cbuf 1 is not a user cbuf", () => fa4.QuerySamplerType(Const3(40, 260), Slots4(1)), "stage=fs,handle=" + Const3(40, 260) + ",cbufSlot=" + Slots4(1)),
                    ("cbuf 0 is not a user cbuf", () => fa4.QuerySamplerType(Const3(40, 260), Slots4(0)), "stage=fs,handle=" + Const3(40, 260) + ",cbufSlot=" + Slots4(0)),
                    ("no cbuf at all", () => fa4.QuerySamplerType(Const3(40, 260), -1), "stage=fs,handle=" + Const3(40, 260) + ",cbufSlot=-1"),
                    ("the same numbers as a type-1 handle", () => fa4.QuerySamplerType(Raw(40, TextureHandleType.SeparateSamplerHandle), Slots4(5)),
                        "stage=fs,handle=" + Raw(40, TextureHandleType.SeparateSamplerHandle) + ",cbufSlot=" + Slots4(5)),
                    ("the same numbers as a type-2 handle", () => fa4.QuerySamplerType(Raw(40, TextureHandleType.SeparateSamplerId), Slots4(5)),
                        "stage=fs,handle=" + Raw(40, TextureHandleType.SeparateSamplerId) + ",cbufSlot=" + Slots4(5)),
                    ("the same numbers as a combined handle", () => fa4.QuerySamplerType(Raw(40, TextureHandleType.CombinedSampler), Slots4(5)),
                        "stage=fs,handle=" + Raw(40, TextureHandleType.CombinedSampler) + ",cbufSlot=" + Slots4(5)) })
                {
                    string r = Miss4(query);
                    Check(r.StartsWith("MISSING_FACT ", StringComparison.Ordinal) && r.EndsWith(" has no source (" + want + ")", StringComparison.Ordinal),
                        "type-3 UBO handle, " + what + ": MISSING_FACT with the packed coordinates as they came: " + r);
                }
                // 解析口：取到事实后编成 uboSlot / uboOffset + constSampler；不填 slot / samp_slot
                DirectStage fsStage4 = prog4.StageOf("fs");
                string Tail4(int word, int sampler, int cbuf, int count = 1, int array = 0) => " [kind=texture handle=" + Const3(word, sampler) + " word=" + word + " word2=" + sampler +
                    " type=3 cbuf=" + cbuf + "/0 count=" + count + " array=" + (array > 0 ? array : count) + " key=const-sampler]";
                string Bound4(int word, int sampler, int cbuf, out DirectBinding b) =>
                    Resolve3(fa4, fsStage4, "fs", ShaderStage.Fragment, Const3(word, sampler), Slots4(cbuf), 1, out b);
                foreach (var (what, word, sampler, cbuf, ubo, off) in new[] {
                    ("the handle read on the device", 40, 260, 5, 2, 160),
                    ("sampler index 0 is a real index, not 'none'", 0, 0, 3, 0, 0),
                    ("the largest sampler index and the last word of c18", 16383, 4095, 18, 15, 65532) })
                {
                    string r4 = Bound4(word, sampler, cbuf, out DirectBinding b4);
                    Check(r4 == "bound" && b4.Slot == -1 && b4.UboSlot == ubo && b4.UboOffset == off && b4.ConstSampler == sampler && b4.SamplerSlot == -1,
                        "type-3 UBO " + what + ": " + r4 + " slot=" + b4.Slot + " ubo=" + b4.UboSlot + "/" + b4.UboOffset + " const=" + b4.ConstSampler + " samp=" + b4.SamplerSlot);
                }
                // 负控：表达不了的、没有同字事实的、计算阶段 / 数组，都不填任何来源，具名报未接（前缀不变，宿主按前缀归类）
                string over4 = Bound4(40, 4096, 5, out DirectBinding boundOver4);
                Check(over4 == "UNSUPPORTED_PROGRAM fs: texture handle from cbuf slot 65541 is not implemented (constant sampler index above 4095)" + Tail4(40, 4096, 5) &&
                      boundOver4.Slot == -1 && boundOver4.UboSlot == -1 && boundOver4.ConstSampler == -1,
                    "a sampler index the 12-bit handle field cannot hold is rejected by name and binds nothing (UBO): " + over4);
                foreach (var (what, count, length) in new[] { ("binding count above 1", 2, 2), ("binding count above 1 alone", 2, 1), ("descriptor array length above 1 alone", 1, 2) })
                {
                    string a4 = Resolve3(fa4, fsStage4, "fs", ShaderStage.Fragment, Const3(40, 260), Slots4(5), count, out DirectBinding bArr4, length);
                    Check(a4 == "UNSUPPORTED_PROGRAM fs: texture handle from cbuf slot 65541 is not implemented (constant sampler array)" + Tail4(40, 260, 5, count, length) &&
                          bArr4.Slot == -1 && bArr4.UboSlot == -1 && bArr4.ConstSampler == -1,
                        "a type-3 UBO handle with " + what + " is rejected by name and binds nothing: " + a4);
                }
                using JsonDocument docCs4 = JsonDocument.Parse(RequestJson(profile, "compute", 2, 1, "const-sampler-ubo-cs", cs: ComputeGuest(),
                    textureFacts: "[" + Fact4("cs", 40, 5, "2d", false, true, false) + "]"));
                DirectProgram progCs4 = DirectProgram.Parse(docCs4.RootElement.GetProperty("program"), "program", p3);
                DirectStage csStage4 = progCs4.StageOf("cs");
                var fcs4 = new DirectGpuAccessor(p3, progCs4, csStage4, 0, new DirectAllocator(p3), new List<DirectQuery>());
                // 片 10：计算阶段与图形阶段同一份合同——取到同字事实后编成 uboSlot / uboOffset + constSampler，不填 slot / samp_slot
                foreach (var (what, word, sampler, cbuf, ubo, off) in new[] {
                    ("the handle read on the device", 40, 260, 5, 2, 160) })
                {
                    string c4 = Resolve3(fcs4, csStage4, "cs", ShaderStage.Compute, Const3(word, sampler), Slots4(cbuf), 1, out DirectBinding bCs4);
                    Check(c4 == "bound" && bCs4.Slot == -1 && bCs4.UboSlot == ubo && bCs4.UboOffset == off && bCs4.ConstSampler == sampler && bCs4.SamplerSlot == -1,
                        "compute-stage type-3 UBO " + what + " binds like the graphics stage: " + c4 + " slot=" + bCs4.Slot + " ubo=" + bCs4.UboSlot + "/" + bCs4.UboOffset + " const=" + bCs4.ConstSampler + " samp=" + bCs4.SamplerSlot);
                }
                // 计算阶段的负控：与图形阶段同一批拒绝，前缀不变（宿主按前缀归类），什么都不填
                string csOver4 = Resolve3(fcs4, csStage4, "cs", ShaderStage.Compute, Const3(40, 4096), Slots4(5), 1, out DirectBinding bCsOver4);
                Check(csOver4 == "UNSUPPORTED_PROGRAM cs: texture handle from cbuf slot 65541 is not implemented (constant sampler index above 4095)" + Tail4(40, 4096, 5) &&
                      bCsOver4.Slot == -1 && bCsOver4.UboSlot == -1 && bCsOver4.ConstSampler == -1,
                    "a compute-stage sampler index the 12-bit handle field cannot hold is rejected by name and binds nothing: " + csOver4);
                foreach (var (what, count, length) in new[] { ("binding count above 1", 2, 2), ("descriptor array length above 1 alone", 1, 2) })
                {
                    string ca4 = Resolve3(fcs4, csStage4, "cs", ShaderStage.Compute, Const3(40, 260), Slots4(5), count, out DirectBinding bCsArr4, length);
                    Check(ca4 == "UNSUPPORTED_PROGRAM cs: texture handle from cbuf slot 65541 is not implemented (constant sampler array)" + Tail4(40, 260, 5, count, length) &&
                          bCsArr4.Slot == -1 && bCsArr4.UboSlot == -1 && bCsArr4.ConstSampler == -1,
                        "a compute-stage type-3 UBO handle with " + what + " is rejected by name and binds nothing: " + ca4);
                }
                string csNoFact4 = Resolve3(fcs4, csStage4, "cs", ShaderStage.Compute, Const3(41, 260), Slots4(5), 1, out DirectBinding bCsNo4);
                Check(csNoFact4.StartsWith("UNSUPPORTED_PROGRAM cs: texture handle from cbuf slot 65541 is not implemented (handle=" + Const3(41, 260) +
                                           ", arrayLength=1, count=1, request=", StringComparison.Ordinal) &&
                      csNoFact4.EndsWith(") [kind=texture word=41 word2=260 type=3 cbuf=5/0 key=const-sampler]", StringComparison.Ordinal) &&
                      !csNoFact4.Contains("constant sampler", StringComparison.Ordinal) && bCsNo4.Slot == -1 && bCsNo4.UboSlot == -1 && bCsNo4.ConstSampler == -1,
                    "a compute-stage type-3 UBO handle without a same-word fact keeps the generic rejection: " + csNoFact4);
                foreach (var (what, word) in new[] { ("no same-word fact", 41), ("the same-word fact is a texel buffer", 44), ("the same-word fact is separate", 48) })
                {
                    string n4 = Bound4(word, 260, 5, out DirectBinding bNo4);
                    Check(n4.StartsWith("UNSUPPORTED_PROGRAM fs: texture handle from cbuf slot 65541 is not implemented (handle=" + Const3(word, 260) +
                                        ", arrayLength=1, count=1, request=", StringComparison.Ordinal) &&
                          n4.EndsWith(") [kind=texture word=" + word + " word2=260 type=3 cbuf=5/0 key=const-sampler]", StringComparison.Ordinal) &&
                          !n4.Contains("constant sampler", StringComparison.Ordinal) && bNo4.Slot == -1 && bNo4.UboSlot == -1 && bNo4.ConstSampler == -1,
                        "a type-3 UBO handle with " + what + " keeps the generic rejection: " + n4);
                }
                // 真实翻译器：LDC c5[0xA0] 取贴图字、LOP32I.OR 拼上立即数采样器号、TEX.B 取样；翻译器自己拼出 (809566248, 65541)
                string Real4(string facts, uint sampler = 260, int cbuf = 5, int byteOffset = 0xA0)
                {
                    byte[] shader = Guest(true, new[] { Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), Ldc(6, byteOffset, cbuf), Lop32iOr(4, 6, sampler << 20), TexBindless2D(0, 2, 4) });
                    try
                    {
                        using JsonDocument r = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "const-sampler-ubo", vs, shader, textureFacts: facts, fsCbUse: 1u << cbuf)));
                        string Field(JsonElement b, string name) => b.TryGetProperty(name, out JsonElement f) ? f.GetInt32().ToString() : "-";
                        return r.RootElement.GetProperty("schema").GetString() + " " + string.Join(";", r.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray()
                            .Where(b => b.GetProperty("kind").GetString() == "texture")
                            .Select(b => Field(b, "slot") + "/" + Field(b, "uboSlot") + "/" + Field(b, "uboOffset") + "/" + Field(b, "constSampler") + "/" + Field(b, "samp_slot")));
                    }
                    catch (DirectCompileException error) { return error.Code + " " + error.Message; }
                }
                string real4 = Real4(facts4);
                Check(real4 == "s2a-direct-program-v2 -/2/160/260/-", "real translator: a type-3 handle in c5 compiles to uboSlot 2 / uboOffset 160 + constSampler 260 (v2, no slot / samp_slot): " + real4);
                string real4b = Real4(facts4, 4095, 3, 0);
                Check(real4b == "s2a-direct-program-v2 -/0/0/4095/-", "real translator: c3 word 0 with the largest sampler index: " + real4b);
                string real4c = Real4(facts4, 260, 18, 0x7FFC);
                Check(real4c == "s2a-direct-program-v2 -/15/32764/260/-", "real translator: c18 at the last offset an LDC immediate reaches (byte 0x7FFC): " + real4c);
                // 立即数 0：翻译器把 `UBO 字 | 0` 折成 UBO 字本身（组合句柄，不是类型 3），所以下标 0 走不到 constSampler 的写出；
                //   折叠之后是一个普通的游戏 UBO 句柄（v1，没有 constSampler / samp_slot）：采样器取同字高位，是现行口径
                string real4z = Real4(facts4, 0);
                Check(real4z == "s2a-direct-program-v1 -/2/160/-/-",
                    "real translator: an immediate sampler index 0 is folded away into a plain user-UBO handle and never becomes a constSampler: " + real4z);
                string real4Miss = Real4("[" + Fact3("fs", 90, "2d", false, true, true) + "]");
                Check(real4Miss.StartsWith("MISSING_FACT ", StringComparison.Ordinal) && real4Miss.EndsWith(" has no source (stage=fs,handle=40,cbufSlot=5)", StringComparison.Ordinal),
                    "real translator: no (word, cbuf) fact reports the unpacked coordinates the host learns from: " + real4Miss);
                foreach (var (what, only) in new[] {
                    ("only another stage has the fact", "[" + Fact4("vs", 40, 5, "cube", false, true, false) + "]"),
                    ("the same-word fact is a texel buffer", "[" + Fact4("fs", 40, 5, "buffer", true, false, false) + "]"),
                    ("the same-word fact is separate", "[" + Fact4("fs", 40, 5, "2d", false, true, true) + "]") })
                {
                    string r = Real4(only);
                    Check(r.StartsWith("MISSING_FACT", StringComparison.Ordinal), "real translator: type-3 UBO handle stays MISSING_FACT when " + what + ": " + r);
                }
                // 同一个着色器里两个 UBO 里的类型 3 句柄：各带各的来源，不串
                {
                    string facts4Two = "[" + Fact4("fs", 40, 5, "2d", false, true, false) + "," + Fact4("fs", 40, 6, "2d", false, true, false) + "]";
                    byte[] shader = Guest(true, new[] {
                        Ldc(6, 0xA0, 5), Lop32iOr(8, 6, 260u << 20), Ldc(7, 0xA0, 6), Lop32iOr(9, 7, 262u << 20),
                        Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), TexBindless2D(0, 2, 8),
                        Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), TexBindless2D(4, 2, 9),
                        FaddR(0, 0, 4), FaddR(1, 1, 5), Fadd32i(2, 0.0f), Fadd32i(3, 1.0f) });
                    try
                    {
                        using JsonDocument two = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "const-sampler-ubo-two", vs, shader, textureFacts: facts4Two, fsCbUse: (1u << 5) | (1u << 6))));
                        string Field(JsonElement b, string name) => b.TryGetProperty(name, out JsonElement f) ? f.GetInt32().ToString() : "-";
                        string pairs = string.Join(";", two.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray()
                            .Where(b => b.GetProperty("kind").GetString() == "texture").Select(b => Field(b, "uboSlot") + "/" + Field(b, "uboOffset") + "/" + Field(b, "constSampler"))
                            .OrderBy(s => s, StringComparer.Ordinal));
                        Check(pairs == "2/160/260;3/160/262", "real translator: two type-3 UBO handles keep their own cbuf and sampler: " + pairs);
                    }
                    catch (DirectCompileException error) { Check(false, "real translator: two type-3 UBO handles must compile: " + error.Code + " " + error.Message); }
                }
                // 同一个着色器里 c2 的类型 3（片 2）与 UBO 的类型 3（片 3）各走各的口：c2 给 slot + constSampler，UBO 给 uboSlot / uboOffset + constSampler
                {
                    string factsMixed = "[" + Fact3("fs", 90, "2d", false, true, true) + "," + Fact4("fs", 40, 5, "2d", false, true, false) + "]";
                    byte[] shader = Guest(true, new[] {
                        Ldc(6, 0x168, 2), Lop32iOr(8, 6, 257u << 20), Ldc(7, 0xA0, 5), Lop32iOr(9, 7, 260u << 20),
                        Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), TexBindless2D(0, 2, 8),
                        Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), TexBindless2D(4, 2, 9),
                        FaddR(0, 0, 4), FaddR(1, 1, 5), Fadd32i(2, 0.0f), Fadd32i(3, 1.0f) });
                    try
                    {
                        using JsonDocument mixed = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "const-sampler-mixed", vs, shader, textureFacts: factsMixed, fsCbUse: (1u << 2) | (1u << 5))));
                        string Field(JsonElement b, string name) => b.TryGetProperty(name, out JsonElement f) ? f.GetInt32().ToString() : "-";
                        string pairs = string.Join(";", mixed.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray()
                            .Where(b => b.GetProperty("kind").GetString() == "texture")
                            .Select(b => Field(b, "slot") + "/" + Field(b, "uboSlot") + "/" + Field(b, "uboOffset") + "/" + Field(b, "constSampler"))
                            .OrderBy(s => s, StringComparer.Ordinal));
                        Check(pairs == "-/2/160/260;90/-/-/257", "real translator: a c2 type-3 handle and a UBO type-3 handle in one shader keep their own sources: " + pairs);
                    }
                    catch (DirectCompileException error) { Check(false, "real translator: mixed type-3 handles must compile: " + error.Code + " " + error.Message); }
                }
            }
            // ---- D-H78E（#2931）：类型 1 句柄（SeparateSamplerHandle）两半都在游戏 UBO（贴图 c15 / 采样器 c16）----
            //   真机（Adreno 750，文明6）读到的数：cbufSlot = PackSlots(15, 16) = 15 | 17 << 16 = 1114127 = 0x11000F；
            //   handle = PackOffsets(贴图字, 采样器字, 1)：0x10000000 = (0, 0)、0x10000004 = (4, 0)、0x10018004 = (4, 6)（6 << 14 = 0x18000）、0x10030000 = (0, 12)。
            //   期望（手算，不跑被测实现）：事实取贴图那一半 (字, c15) 的精确事实；缺事实写拆开的 (字, 15)；
            //   取到后绑 uboSlot 12 / uboOffset 字×4 + 采样器 uboSlot 13 / 字×4，写成 uboHandle + pair 与 sampler{source:ubo}。
            {
                string FactU(string stage, int word, int cbuf, string samplerType, bool isBuffer, bool separate) =>
                    "{\"stage\":\"" + stage + "\",\"handle\":" + word + ",\"cbufSlot\":" + cbuf + ",\"samplerType\":\"" + samplerType + "\",\"format\":\"Unknown\",\"isBuffer\":" +
                    (isBuffer ? "true" : "false") + ",\"normalized\":true,\"separate\":" + (separate ? "true" : "false") + ",\"arrayLength\":1}";
                string factsU = "[" + string.Join(",", new[] {
                    FactU("fs", 0, 15, "2d", false, false),      // fs 的 c15 字 0
                    FactU("fs", 4, 15, "cube", false, false),    // fs 的 c15 字 4：和字 0 区分
                    FactU("vs", 0, 15, "3d", false, false),      // vs 的 c15 字 0：和 fs 区分
                    FactU("fs", 0, 16, "cube", false, false),    // 采样器所在 c16 的字 0：不当贴图事实借
                    FactU("fs", 8, 15, "buffer", true, false),   // 纹素缓冲：不取
                    FactU("fs", 12, 15, "2d", false, true) }) + "]";   // 分离事实：不取
                using JsonDocument docU = JsonDocument.Parse(RequestJson(profile, "graphics", 1, 1, "sep-ubo", vs, fs, textureFacts: factsU));
                DirectProgram progU = DirectProgram.Parse(docU.RootElement.GetProperty("program"), "program", p3);
                var vaU = new DirectGpuAccessor(p3, progU, progU.StageOf("vs"), 1, new DirectAllocator(p3), new List<DirectQuery>());
                var faU = new DirectGpuAccessor(p3, progU, progU.StageOf("fs"), 5, new DirectAllocator(p3), new List<DirectQuery>());
                int SlotsU(int tex, int samp) => TextureHandle.PackSlots(tex, samp);
                int Sep(int tex, int samp) => TextureHandle.PackOffsets(tex, samp, TextureHandleType.SeparateSamplerHandle);
                Check(SlotsU(15, 16) == 1114127 && Sep(0, 0) == 0x10000000 && Sep(4, 0) == 0x10000004 && Sep(4, 6) == 0x10018004 && Sep(0, 12) == 0x10030000,
                    "hand-computed type-1 UBO handles and slots equal the numbers read on the device");
                try
                {
                    Check(faU.QuerySamplerType(Sep(0, 0), SlotsU(15, 16)) == SamplerType.Texture2D && faU.QuerySamplerType(Sep(4, 6), SlotsU(15, 16)) == SamplerType.TextureCube &&
                          !faU.QueryTextureIsBuffer(Sep(4, 0), SlotsU(15, 16)),
                        "a type-1 handle with both halves in user UBOs takes the texture half's exact (word, cbuf) fact");
                    Check(faU.QuerySamplerType(Sep(0, 12), SlotsU(15, 16)) == SamplerType.Texture2D && faU.QuerySamplerType(Sep(0, 0), SlotsU(15, 3)) == SamplerType.Texture2D,
                        "the sampler word and the sampler cbuf do not take part in the fact lookup");
                    Check(vaU.QuerySamplerType(Sep(0, 0), SlotsU(15, 16)) == SamplerType.Texture3D, "the same handle in vs takes vs's own fact (type-1 UBO)");
                }
                catch (DirectCompileException e) { Check(false, "type-1 UBO fact queries should resolve: " + e.Code + " " + e.Message); }
                string MissU(Action query)
                {
                    try { query(); return "no exception"; }
                    catch (DirectCompileException e) { return e.Code + " " + e.Message; }
                }
                // 缺精确事实：写拆开的 (贴图字, 贴图 cbuf)，宿主 ubo_need_learn 学得到（真机那批写的是打包坐标，永远学不到）
                foreach (var (what, query, want) in new (string, Action, string)[] {
                    ("a word without any fact", () => faU.QuerySamplerType(Sep(20, 6), SlotsU(15, 16)), "stage=fs,handle=20,cbufSlot=15"),
                    ("no fact in cbuf 17 (the c16 fact of the same word is not borrowed)", () => faU.QuerySamplerType(Sep(0, 0), SlotsU(17, 16)), "stage=fs,handle=0,cbufSlot=17"),
                    ("no fact in another user cbuf", () => faU.QueryS2ASampledTextureFormat(Sep(0, 0), SlotsU(14, 16)), "stage=fs,handle=0,cbufSlot=14") })
                {
                    string r = MissU(query);
                    Check(r.StartsWith("MISSING_FACT ", StringComparison.Ordinal) && r.EndsWith(" has no source (" + want + ")", StringComparison.Ordinal),
                        "type-1 UBO handle, " + what + ": MISSING_FACT with the unpacked coordinates the host can learn: " + r);
                }
                // 事实在却不能取的、形态不是这一种的：坐标仍写打包的原样
                foreach (var (what, handle, slots) in new (string, int, int)[] {
                    ("a texel-buffer fact is not taken", Sep(8, 0), SlotsU(15, 16)),
                    ("a separate fact is not taken", Sep(12, 0), SlotsU(15, 16)),
                    ("a sampler half in c2 is not this form", Sep(0, 346), SlotsU(15, 2)),
                    ("a texture half in c2 is not this form", Sep(90, 0), SlotsU(2, 16)),
                    ("cbuf 19 is not a user cbuf", Sep(0, 0), SlotsU(19, 16)),
                    ("both halves in c0 are not user cbufs", Sep(0, 0), TextureHandle.PackSlots(0, -1)),
                    ("the same numbers as a type-2 handle", TextureHandle.PackOffsets(0, 0, TextureHandleType.SeparateSamplerId), SlotsU(15, 16)) })
                {
                    string r = MissU(() => faU.QuerySamplerType(handle, slots));
                    Check(r.StartsWith("MISSING_FACT ", StringComparison.Ordinal) && r.EndsWith(" has no source (stage=fs,handle=" + handle + ",cbufSlot=" + slots + ")", StringComparison.Ordinal),
                        "type-1 UBO handle, " + what + ": MISSING_FACT with the packed coordinates as they came: " + r);
                }
                // 解析口：取到事实后编成 uboSlot / uboOffset（贴图）+ UboSamplerSlot / UboSamplerOffset（采样器），不填 slot / samp_slot / constSampler
                DirectStage fsStageU = progU.StageOf("fs");
                foreach (var (what, tex, samp, uboT, offT, uboS, offS) in new[] {
                    ("device handle 0x10018004", 4, 6, 12, 16, 13, 24),
                    ("device handle 0x10030000", 0, 12, 12, 0, 13, 48) })
                {
                    string r = Resolve3(faU, fsStageU, "fs", ShaderStage.Fragment, Sep(tex, samp), SlotsU(15, 16), 1, out DirectBinding b);
                    Check(r == "bound" && b.Slot == -1 && b.UboSlot == uboT && b.UboOffset == offT && b.UboSamplerSlot == uboS && b.UboSamplerOffset == offS &&
                          b.SamplerSlot == -1 && b.ConstSampler == -1,
                        "type-1 UBO " + what + ": " + r + " ubo=" + b.UboSlot + "/" + b.UboOffset + " samp=" + b.UboSamplerSlot + "/" + b.UboSamplerOffset);
                }
                string arrU = Resolve3(faU, fsStageU, "fs", ShaderStage.Fragment, Sep(0, 0), SlotsU(15, 16), 2, out DirectBinding bArrU);
                Check(arrU.StartsWith("UNSUPPORTED_PROGRAM fs: texture handle from cbuf slot 1114127 is not implemented (separate sampler array)", StringComparison.Ordinal) &&
                      bArrU.UboSlot == -1 && bArrU.UboSamplerSlot == -1,
                    "a type-1 UBO handle array is rejected by name and binds nothing: " + arrU);
                // 真实翻译器：LDC c15[0x10] 取贴图字、LDC c16[0x18] 取采样器字、LOP.OR 拼成句柄、TEX.B 取样；结果里贴图绑定写 uboHandle + pair 与 sampler{source:ubo}
                {
                    byte[] shaderU = Guest(true, new[] { Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), Ldc(6, 0x10, 15), Ldc(7, 0x18, 16), LopOr(4, 6, 7), TexBindless2D(0, 2, 4) });
                    try
                    {
                        using JsonDocument r = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "sep-ubo-real", vs, shaderU,
                            textureFacts: factsU, fsCbUse: (1u << 15) | (1u << 16))));
                        JsonElement b = r.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray().Single(x => x.GetProperty("kind").GetString() == "texture");
                        string Word(JsonElement w) => w.GetProperty("slot").GetInt32() + "/" + w.GetProperty("offset").GetInt32() + "+" +
                            w.GetProperty("pair").GetProperty("slot").GetInt32() + "/" + w.GetProperty("pair").GetProperty("offset").GetInt32() + "/" +
                            w.GetProperty("pair").GetProperty("sid").GetBoolean();
                        string got = Word(b.GetProperty("uboHandle")) + " " + b.GetProperty("sampler").GetProperty("source").GetString() + " " + Word(b.GetProperty("sampler").GetProperty("handle")) +
                            " " + string.Join(",", new[] { "slot", "samp_slot", "constSampler", "uboSlot", "uboOffset" }.Where(f => b.TryGetProperty(f, out _)));
                        Check(got == "12/16+13/24/False ubo 12/16+13/24/False ", "real translator: a type-1 handle from c15 / c16 emits uboHandle + pair and a ubo sampler on the same pair: " + got);
                    }
                    catch (DirectCompileException error) { Check(false, "real translator: a type-1 UBO handle must compile: " + error.Code + " " + error.Message); }
                }
            }
            // ---- #3457：类型 1 / 2 句柄，贴图半在 c2 分离贴图表、采样器半在游戏 UBO ----
            //   真机（Mali-G720，一款大型 3D 游戏）MISSING_FACT 里的数：cbufSlot = 720898，handle = 536871002 / 536887386 / 536887388 / 537034872 / 537034876。
            //   手算：720898 = 0xB0002 = 2 | 11 << 16 = PackSlots(2, 10)（贴图 c2、采样器 c10 = NVN UBO 7）；
            //   0x2000005A = (90, 0, 类型 2)、0x2000405A = (90, 1)、0x2000405C = (92, 1)、0x20028078 = (120, 10)、0x2002807C = (124, 10)（字 1 << 14 = 0x4000，10 << 14 = 0x28000）。
            //   期望：事实取 c2 那个分离贴图字 (字, 2, separate) 的事实；绑定 slot = 贴图字、采样器 UBO 槽 7 / 字节偏移 = 字 × 4、sid = 类型 2。
            {
                string FactM(string stage, int word, string samplerType, bool separate) =>
                    "{\"stage\":\"" + stage + "\",\"handle\":" + word + ",\"cbufSlot\":2,\"samplerType\":\"" + samplerType + "\",\"format\":\"Unknown\",\"isBuffer\":false," +
                    "\"normalized\":true,\"separate\":" + (separate ? "true" : "false") + ",\"arrayLength\":1}";
                string factsM = "[" + string.Join(",", new[] {
                    FactM("fs", 90, "2d", true), FactM("fs", 92, "cube", true), FactM("vs", 90, "3d", true),
                    FactM("fs", 120, "2d", false) }) + "]";   // 字 120 只有非分离事实：不取；字 124 没有事实
                using JsonDocument docM = JsonDocument.Parse(RequestJson(profile, "graphics", 1, 1, "c2-ubo-sampler", vs, fs, textureFacts: factsM));
                DirectProgram progM = DirectProgram.Parse(docM.RootElement.GetProperty("program"), "program", p3);
                var vaM = new DirectGpuAccessor(p3, progM, progM.StageOf("vs"), 1, new DirectAllocator(p3), new List<DirectQuery>());
                var faM = new DirectGpuAccessor(p3, progM, progM.StageOf("fs"), 5, new DirectAllocator(p3), new List<DirectQuery>());
                int slotsM = TextureHandle.PackSlots(2, 10);
                int Mix(int tex, int samp) => TextureHandle.PackOffsets(tex, samp, TextureHandleType.SeparateSamplerId);
                int Mix1(int tex, int samp) => TextureHandle.PackOffsets(tex, samp, TextureHandleType.SeparateSamplerHandle);
                Check(slotsM == 720898 && Mix(90, 0) == 536871002 && Mix(90, 1) == 536887386 && Mix(92, 1) == 536887388 && Mix(120, 10) == 537034872 && Mix(124, 10) == 537034876,
                    "hand-computed c2 + UBO sampler handles and slots equal the numbers in the device log");
                try
                {
                    Check(faM.QuerySamplerType(Mix(90, 0), slotsM) == SamplerType.Texture2D && faM.QuerySamplerType(Mix(90, 1), slotsM) == SamplerType.Texture2D &&
                          faM.QuerySamplerType(Mix(92, 1), slotsM) == SamplerType.TextureCube && faM.QuerySamplerType(Mix1(92, 1), slotsM) == SamplerType.TextureCube,
                        "a type-2 / type-1 handle with the texture half in c2 and the sampler half in a user UBO takes the c2 separate fact of the texture word");
                    Check(vaM.QuerySamplerType(Mix(90, 0), slotsM) == SamplerType.Texture3D, "the same handle in vs takes vs's own c2 fact");
                    Check(faM.QuerySamplerType(Mix(90, 0), TextureHandle.PackSlots(2, 3)) == SamplerType.Texture2D && faM.QuerySamplerType(Mix(90, 0), TextureHandle.PackSlots(2, 18)) == SamplerType.Texture2D,
                        "the sampler cbuf (c3 / c18, both user cbufs) does not take part in the fact lookup");
                }
                catch (DirectCompileException e) { Check(false, "c2 + UBO sampler fact queries should resolve: " + e.Code + " " + e.Message); }
                foreach (var (what, handle, slots) in new (string, int, int)[] {
                    ("a non-separate c2 fact is not taken", Mix(120, 10), slotsM),
                    ("a word without any fact", Mix(124, 10), slotsM),
                    ("an odd texture word is not a separate texture slot", Mix(91, 1), slotsM),
                    ("a sampler-table word is not a separate texture slot", Mix(346, 1), slotsM),
                    ("a sampler cbuf 19 is not a user cbuf", Mix(90, 1), TextureHandle.PackSlots(2, 19)),
                    ("a sampler cbuf 1 is not a user cbuf", Mix(90, 1), TextureHandle.PackSlots(2, 1)),
                    ("a texture half in c4 is not this form", Mix(90, 1), TextureHandle.PackSlots(4, 10)),
                    ("the same numbers as a combined handle", TextureHandle.PackOffsets(90, 1, TextureHandleType.CombinedSampler), slotsM) })
                {
                    string r;
                    try { faM.QuerySamplerType(handle, slots); r = "no exception"; }
                    catch (DirectCompileException e) { r = e.Code + " " + e.Message; }
                    Check(r.StartsWith("MISSING_FACT ", StringComparison.Ordinal) && r.EndsWith(" has no source (stage=fs,handle=" + handle + ",cbufSlot=" + slots + ")", StringComparison.Ordinal),
                        "c2 + UBO sampler, " + what + ": MISSING_FACT with the coordinates as they came: " + r);
                }
                DirectStage fsStageM = progM.StageOf("fs");
                foreach (var (what, handle, slot, off, sid) in new[] {
                    ("device handle 536887386", Mix(90, 1), 90, 4, true),
                    ("device handle 536871002", Mix(90, 0), 90, 0, true),
                    ("type 1, word 92 / sampler word 1", Mix1(92, 1), 92, 4, false) })
                {
                    string r = Resolve3(faM, fsStageM, "fs", ShaderStage.Fragment, handle, slotsM, 1, out DirectBinding b);
                    Check(r == "bound" && b.Slot == slot && b.UboSamplerSlot == 7 && b.UboSamplerOffset == off && b.UboSamplerSid == sid &&
                          b.UboSlot == -1 && b.SamplerSlot == -1 && b.ConstSampler == -1,
                        "c2 + UBO sampler " + what + ": " + r + " slot=" + b.Slot + " samp=" + b.UboSamplerSlot + "/" + b.UboSamplerOffset + "/" + b.UboSamplerSid + " ubo=" + b.UboSlot);
                }
                string arrM = Resolve3(faM, fsStageM, "fs", ShaderStage.Fragment, Mix(90, 1), slotsM, 2, out DirectBinding bArrM);
                Check(arrM.StartsWith("UNSUPPORTED_PROGRAM fs: texture handle from cbuf slot 720898 is not implemented (separate sampler array)", StringComparison.Ordinal) &&
                      bArrM.UboSamplerSlot == -1,
                    "a c2 + UBO sampler handle array is rejected by name and binds nothing: " + arrM);
                // 真实翻译器：LDC c2[0x168] 取贴图字（字 90）、LDC c10[0x4] 取采样器字（字 1）、LOP.OR 拼成句柄（类型 1）、TEX.B 取样。
                //   期望：贴图绑定 slot 90 + sampler{source:ubo, handle{slot 7, offset 4, sid false}}，没有 uboHandle / samp_slot / constSampler / uboSlot
                {
                    byte[] shaderM = Guest(true, new[] { Fadd32i(2, 0.5f), Fadd32i(3, 0.5f), Ldc(6, 0x168, 2), Ldc(7, 0x4, 10), LopOr(4, 6, 7), TexBindless2D(0, 2, 4) });
                    try
                    {
                        using JsonDocument r = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "c2-ubo-sampler-real", vs, shaderM,
                            textureFacts: factsM, fsCbUse: (1u << 2) | (1u << 10))));
                        JsonElement b = r.RootElement.GetProperty("content").GetProperty("bindings").EnumerateArray().Single(x => x.GetProperty("kind").GetString() == "texture");
                        JsonElement h = b.GetProperty("sampler").GetProperty("handle");
                        string got = b.GetProperty("slot").GetInt32() + " " + b.GetProperty("sampler").GetProperty("source").GetString() + " " +
                            h.GetProperty("slot").GetInt32() + "/" + h.GetProperty("offset").GetInt32() + "/" + h.GetProperty("sid").GetBoolean() + " " +
                            string.Join(",", new[] { "uboHandle", "samp_slot", "constSampler", "uboSlot", "uboOffset" }.Where(f => b.TryGetProperty(f, out _)));
                        Check(got == "90 ubo 7/4/False ", "real translator: a handle from c2 / c10 emits slot 90 and a ubo sampler on c10 word 1: " + got);
                    }
                    catch (DirectCompileException error) { Check(false, "real translator: a c2 + UBO sampler handle must compile: " + error.Code + " " + error.Message); }
                }
            }
        }

        // 7c) guest UBO：c[0] 的 LDC 必须变成 set0 binding1 的 uniform binding、槽位 0，
        //     并且 constantBufferUse 记录了用到的槽位（前端据此绑定 guest 常量缓冲）。
        {
            using JsonDocument doc = JsonDocument.Parse(DirectShaderCompiler.Compile(
                RequestJson(profile, "graphics", 1, 1, "guest-ubo", vs, FsUniform(), fsCbUse: 1)));
            JsonElement content = doc.RootElement.GetProperty("content");
            var uniforms = content.GetProperty("bindings").EnumerateArray()
                .Where(b => b.GetProperty("kind").GetString() == "uniform").ToList();
            Check(uniforms.Count == 1, "one uniform binding");
            Check(uniforms[0].GetProperty("set").GetInt32() == 0 && uniforms[0].GetProperty("binding").GetInt32() == 1,
                "uniform binding sits after the support buffer");
            Check(uniforms[0].GetProperty("slot").GetInt32() == 0 &&
                  uniforms[0].GetProperty("source").GetString() == "guestUBO[0]", "uniform slot/source");
            JsonElement fsStage = content.GetProperty("stages")[1];
            Check(fsStage.GetProperty("constantBufferUse").GetInt32() == 1, "fs constantBufferUse records c[0]");
            JsonElement cbuffers = fsStage.GetProperty("info").GetProperty("cbuffers");
            Check(cbuffers.GetArrayLength() == 1 && cbuffers[0].GetProperty("slot").GetInt32() == 0,
                "fs reflects one constant buffer at slot 0");
        }

        // 8) 资源上限：上限 1 的 profile 第二个纹理必须拒绝。
        using (JsonDocument limitedDoc = JsonDocument.Parse(ProfileJson(maxTextures: 1)))
        {
            DirectProfile limited = DirectProfile.Parse(limitedDoc.RootElement, "profile");
            var allocator = new DirectAllocator(limited);
            Check(allocator.Texture("fs", 1, false) == new SetBindingPair(2, 0), "first texture fits");
            Throws("RESOURCE_LIMIT", () => allocator.Texture("fs", 1, false), "second texture exceeds limit");
        }

        // 9) NativeAOT C ABI shim：同一请求经 unmanaged 入口 + emit 回调得到完全相同的字节。
        {
            byte[] direct = DirectShaderCompiler.Compile(graphicsRequest);
            _emitted = null;
            var entry = (delegate* unmanaged<ulong, ulong, DirectBytes, nint, nint, int>)&DirectCompileNative.Compile;
            int rc;
            fixed (byte* requestData = graphicsRequest)
                rc = entry(1, 1, new DirectBytes { Data = (nint)requestData, Bytes = (ulong)graphicsRequest.Length },
                    (nint)(delegate* unmanaged<nint, DirectBytes, int>)&Emit, 0);
            Check(rc == 0 && _emitted != null && _emitted.SequenceEqual(direct), "unmanaged provider returns the same program bytes");
            Check(entry(0, 1, default, 0, 0) == DirectAbi.Argument, "unmanaged provider rejects empty input");
        }

        CheckNativeParallel(graphicsRequest, computeRequest);

        // NVN 高级混合公式（S2AAdvancedBlend，照 NV_blend_equation_advanced Rev 10）：用浮点求值同一份公式代码，期望按规范手算 / 由独立参照
        //   graphics/nvn/tests/nv_blend_advanced_ref.py（逐行照规范原文转写，不依赖本实现）算。前 12 条照 S2Harmony #65 搬来。
        //   src = (0.8, 0.2, 0.6, 0.5)（非预乘），dst = (0.3, 0.6, 0.15, 0.75)（预乘，Cd' = (0.4, 0.8, 0.2)）。
        //   UNCORRELATED：p0 = As·Ad = 0.375，p1 = As·(1−Ad) = 0.125，p2 = Ad·(1−As) = 0.375。
        {
            var o = new S2ABlendFloat();
            float[] src = { 0.8f, 0.2f, 0.6f, 0.5f }, dst = { 0.3f, 0.6f, 0.15f, 0.75f }, srcPre = { 0.4f, 0.1f, 0.3f, 0.5f };
            void Expect(string name, int mode, int overlap, bool pre, float[] s, float[] d, float[] want)
            {
                float[] got = S2AAdvancedBlend.Blend(o, mode, overlap, pre, s, d);
                bool ok = true; for (int i = 0; i < 4; i++) ok &= Math.Abs(got[i] - want[i]) < 1e-5f;
                Check(ok, $"advanced blend {name}: got ({string.Join(", ", got)}) want ({string.Join(", ", want)})");
            }
            Expect("OVERLAY", S2AAdvancedBlend.Overlay, 0, false, src, dst, new[] { 0.49f, 0.58f, 0.24f, 0.875f });
            Expect("SCREEN", S2AAdvancedBlend.Screen, 0, false, src, dst, new[] { 0.58f, 0.64f, 0.405f, 0.875f });
            Expect("OVERLAY premultiplied src", S2AAdvancedBlend.Overlay, 0, true, srcPre, dst, new[] { 0.49f, 0.58f, 0.24f, 0.875f });
            Expect("OVERLAY transparent black src keeps dst", S2AAdvancedBlend.Overlay, 0, false, new[] { 0f, 0f, 0f, 0f }, dst, dst);
            Expect("SCREEN transparent black src keeps dst", S2AAdvancedBlend.Screen, 0, false, new[] { 0f, 0f, 0f, 0f }, dst, dst);
            Expect("MULTIPLY disjoint", S2AAdvancedBlend.Multiply, 1, false, src, dst, new[] { 0.48f, 0.49f, 0.28f, 1.0f });
            Expect("MULTIPLY conjoint", S2AAdvancedBlend.Multiply, 2, false, src, dst, new[] { 0.26f, 0.28f, 0.11f, 0.75f });
            Expect("SRC_IN", S2AAdvancedBlend.SrcIn, 0, false, src, dst, new[] { 0.3f, 0.075f, 0.225f, 0.375f });
            Expect("XOR", S2AAdvancedBlend.Xor, 0, false, src, dst, new[] { 0.25f, 0.325f, 0.15f, 0.5f });
            float softR = 0.4f + 0.6f * (MathF.Sqrt(0.4f) - 0.4f);
            Expect("SOFTLIGHT", S2AAdvancedBlend.SoftLight, 0, false, src, dst, new[] { softR * 0.375f + 0.25f, 0.704f * 0.375f + 0.325f, 0.2496f * 0.375f + 0.15f, 0.875f });
            Expect("COLORDODGE", S2AAdvancedBlend.ColorDodge, 0, false, src, dst, new[] { 0.625f, 0.7f, 0.3375f, 0.875f });
            Expect("PLUS_CLAMPED", S2AAdvancedBlend.PlusClamped, 0, false, src, dst, new[] { 0.7f, 0.7f, 0.45f, 1.0f });
            Expect("MINUS_CLAMPED", S2AAdvancedBlend.MinusClamped, 0, false, src, dst, new[] { 0f, 0.5f, 0f, 0.25f });
            // S2Arm 补：PINLIGHT（R Cs 0.8 ≥ 0.5、2Cs−1 = 0.6 > Cd 0.4 → 0.6；G Cs 0.2 < 0.5、2Cs−1 ≤ Cd、Cs < 0.5·Cd = 0.4 → 2Cs = 0.4；
            //   B 2Cs−1 = 0.2 ≤ Cd 0.2、Cs 0.6 ≥ 0.1 → Cd = 0.2），结果 = f·0.375 + Cs·0.125 + Cd'·0.375
            Expect("PINLIGHT", S2AAdvancedBlend.PinLight, 0, false, src, dst, new[] { 0.475f, 0.475f, 0.225f, 0.875f });
            // HSL（Table X.3）：同一组输入下 HUE 与 COLOR 恰好相等（Cs、Cd 的饱和度都是 0.6），另一组 s2 / d2 区分四种并走到 ClipColor 的两支
            Expect("HSL_HUE", S2AAdvancedBlend.HslHue, 0, false, src, dst, new[] { 0.62125f, 0.47125f, 0.44625f, 0.875f });
            Expect("HSL_SATURATION", S2AAdvancedBlend.HslSaturation, 0, false, src, dst, new[] { 0.4f, 0.625f, 0.225f, 0.875f });
            Expect("HSL_COLOR", S2AAdvancedBlend.HslColor, 0, false, src, dst, new[] { 0.62125f, 0.47125f, 0.44625f, 0.875f });
            Expect("HSL_LUMINOSITY", S2AAdvancedBlend.HslLuminosity, 0, false, src, dst, new[] { 0.32875f, 0.55375f, 0.15375f, 0.875f });
            float[] s2 = { 0.9f, 0.1f, 0.5f, 1f }, d2 = { 0.2f, 0.4f, 0.3f, 1f };
            Expect("HSL_HUE 2", S2AAdvancedBlend.HslHue, 0, false, s2, d2, new[] { 0.458f, 0.258f, 0.358f, 1f });
            Expect("HSL_SATURATION 2 (ClipColor below 0)", S2AAdvancedBlend.HslSaturation, 0, false, s2, d2, new[] { 0f, 0.5100775f, 0.2550388f, 1f });
            Expect("HSL_COLOR 2", S2AAdvancedBlend.HslColor, 0, false, s2, d2, new[] { 0.845f, 0.045f, 0.445f, 1f });
            Expect("HSL_LUMINOSITY 2", S2AAdvancedBlend.HslLuminosity, 0, false, s2, d2, new[] { 0.255f, 0.455f, 0.355f, 1f });
            // ClipColor 高于 1 那一支：SetLum((0, 0.2, 1), lum 0.9) 未裁前 (0.672, 0.872, 1.672) → 0.9 + (c − 0.9)·0.1 / 0.772
            Expect("HSL_LUMINOSITY clip above 1", S2AAdvancedBlend.HslLuminosity, 0, false, new[] { 0.9f, 0.9f, 0.9f, 1f }, new[] { 0f, 0.2f, 1f, 1f }, new[] { 0.8704663f, 0.8963731f, 1f, 1f });
            Check(S2AAdvancedBlend.Supported(S2AAdvancedBlend.PinLight) && S2AAdvancedBlend.Supported(S2AAdvancedBlend.HslLuminosity) && !S2AAdvancedBlend.Supported(0) && !S2AAdvancedBlend.Supported(0x33),
                  "advanced blend: every NVN advanced mode supported (ZERO … HSL_LUMINOSITY), NONE / out of range not");
            // 苹果端 nvn_advblend_gen.inc：由同一份公式生成，入库那份必须与现在生成的一致（S2A_WRITE_ADVBLEND=1 时重写）
            string incPath = Path.Combine(FindRepoRoot(), "graphics/nvn/gfx/nvn/nvn_advblend_gen.inc"), gen = AdvBlendMsl();
            if (Environment.GetEnvironmentVariable("S2A_WRITE_ADVBLEND") == "1") File.WriteAllText(incPath, gen);
            Check(File.Exists(incPath) && File.ReadAllText(incPath) == gen, $"advanced blend: {incPath} matches what S2AAdvancedBlend generates (S2A_WRITE_ADVBLEND=1 to regenerate)");
        }

        // 安卓片元高级混合（DirectAdvancedBlend：对 Ryujinx 出的片元 SPIR-V 做后处理，不进翻译器）。
        //   ① 真编译器：graphicsState.advancedBlend 开时片元恰好取一次目标快照（OpImageFetch）、结果绑定表多一条片元 framebuffer、过 spirv-val；
        //      不带这个键时片元 SPIR-V 与绑定表都和不经后处理的一样（两次编译逐字节相同）。
        //   ② 解释执行：同一份片元按 46 种模式 × 4 种重叠 / 预乘 / 输入改写，从「读回输出 0」到「写回输出 0」逐条解释改写插进去的指令，
        //      结果与独立参照 graphics/nvn/tests/nv_blend_advanced_ref.py（逐行照规范，不依赖本实现）出的期望比，|差| < 2e-5。
        //      期望表由 ref.blend(name, overlap, premultiplied_src, src, dst) 生成（gen 命令见提交说明），不由被测代码算。
        //   ③ 反证：目标快照换成源色时 OVERLAY 结果必须不等于期望（连错了 src / dst 也能被抓到）。
        {
            byte[] FsSpv(int adv, out int fb, out byte[] whole)
            {
                var req = System.Text.Json.Nodes.JsonNode.Parse(Encoding.UTF8.GetString(RequestJson(profile, "graphics", 1, 1, "adv-" + adv,
                    Guest(false, new[] { Ald4(0), Ast4Pos(0) }),
                    Guest(true, new[] { Fadd32i(0, 1f), Fadd32i(1, 0.5f), Fadd32i(2, 0f), Fadd32i(3, 0.5f) }))));
                if (adv != 0) req["program"]["graphicsState"]["advancedBlend"] = adv;
                whole = DirectShaderCompiler.Compile(Encoding.UTF8.GetBytes(req.ToJsonString()));
                using JsonDocument doc = ParseResult(whole);
                JsonElement content = doc.RootElement.GetProperty("content");
                fb = content.GetProperty("bindings").EnumerateArray().Count(b => b.GetProperty("kind").GetString() == "framebuffer" && b.GetProperty("stage").GetString() == "fs");
                return content.GetProperty("stages")[1].GetProperty("spirv").GetBytesFromBase64();
            }
            int CountOp(byte[] spv, uint op)
            {
                int n = 0;
                for (int i = 5; i < spv.Length / 4;)
                {
                    uint head = BinaryPrimitives.ReadUInt32LittleEndian(spv.AsSpan(i * 4)); int wc = (int)(head >> 16); if (wc == 0) break;
                    if ((head & 0xffff) == op) n++;
                    i += wc;
                }
                return n;
            }
            byte[] plain = FsSpv(0, out int fbOff, out byte[] wholeOff), plain2 = FsSpv(0, out _, out byte[] wholeOff2);
            Check(fbOff == 0 && CountOp(plain, 95) == 0 && wholeOff.SequenceEqual(wholeOff2), "no advanced blend: no snapshot fetch, no framebuffer binding, deterministic program bytes");
            foreach (int adv in new[] { 0x17, 0x2A, 0x31, 0x12, 0x116, 0x417, 0x21B })
            {
                byte[] spv = FsSpv(adv, out int fb, out _);
                Check(fb == 1 && CountOp(spv, 95) == 1, $"advanced blend 0x{adv:x}: fragment fetches the color snapshot once and declares one framebuffer binding (fetch {CountOp(spv, 95)}, fb {fb})");
                string spvPath = Path.Combine(Path.GetTempPath(), "s2a-adv-blend-" + Environment.ProcessId + "-" + adv + ".spv");
                File.WriteAllBytes(spvPath, spv);
                try
                {
                    using var proc = System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(Environment.GetEnvironmentVariable("SPIRV_VAL") ?? "spirv-val",
                        "--target-env vulkan1.1 \"" + spvPath + "\"") { RedirectStandardError = true, RedirectStandardOutput = true });
                    string msg = proc.StandardError.ReadToEnd() + proc.StandardOutput.ReadToEnd(); proc.WaitForExit();
                    Check(proc.ExitCode == 0, $"advanced blend 0x{adv:x} fragment SPIR-V passes spirv-val (vulkan1.1): " + msg.Trim());
                }
                catch (System.ComponentModel.Win32Exception) { Check(false, "spirv-val not found: set SPIRV_VAL (advanced blend SPIR-V must be validated)"); }
                finally { File.Delete(spvPath); }
            }
            var cases = new (int mode, int overlap, bool pre, float[] src, float[] dst, float[] want)[]
            {
        (0x05, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0f, 0f, 0f, 0f }),   // ZERO
        (0x05, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0f, 0f, 0f, 0f }),   // ZERO
        (0x05, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0f, 0f, 0f, 0f }),   // ZERO
        (0x05, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0f, 0f, 0f, 0f }),   // ZERO
        (0x06, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.4f, 0.1f, 0.3f, 0.5f }),   // SRC
        (0x06, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.4f, 0.1f, 0.3f, 0.5f }),   // SRC
        (0x06, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.4f, 0.1f, 0.3f, 0.5f }),   // SRC
        (0x06, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.9f, 0.1f, 0.5f, 1f }),   // SRC
        (0x07, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }),   // DST
        (0x07, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }),   // DST
        (0x07, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }),   // DST
        (0x07, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }),   // DST
        (0x08, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.55f, 0.4f, 0.375f, 0.875f }),   // SRC_OVER
        (0x08, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.6f, 0.5f, 0.4f, 1f }),   // SRC_OVER
        (0x08, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.5f, 0.3f, 0.35f, 0.75f }),   // SRC_OVER
        (0x08, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.9f, 0.1f, 0.5f, 1f }),   // SRC_OVER
        (0x09, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.4f, 0.625f, 0.225f, 0.875f }),   // DST_OVER
        (0x09, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.5f, 0.65f, 0.3f, 1f }),   // DST_OVER
        (0x09, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }),   // DST_OVER
        (0x09, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }),   // DST_OVER
        (0x0a, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.3f, 0.075f, 0.225f, 0.375f }),   // SRC_IN
        (0x0a, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.2f, 0.05f, 0.15f, 0.25f }),   // SRC_IN
        (0x0a, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.4f, 0.1f, 0.3f, 0.5f }),   // SRC_IN
        (0x0a, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.9f, 0.1f, 0.5f, 1f }),   // SRC_IN
        (0x0b, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.15f, 0.3f, 0.075f, 0.375f }),   // DST_IN
        (0x0b, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.1f, 0.2f, 0.05f, 0.25f }),   // DST_IN
        (0x0b, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.2f, 0.4f, 0.1f, 0.5f }),   // DST_IN
        (0x0b, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }),   // DST_IN
        (0x0c, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.1f, 0.025f, 0.075f, 0.125f }),   // SRC_OUT
        (0x0c, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.2f, 0.05f, 0.15f, 0.25f }),   // SRC_OUT
        (0x0c, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0f, 0f, 0f, 0f }),   // SRC_OUT
        (0x0c, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0f, 0f, 0f, 0f }),   // SRC_OUT
        (0x0d, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.15f, 0.3f, 0.075f, 0.375f }),   // DST_OUT
        (0x0d, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.2f, 0.4f, 0.1f, 0.5f }),   // DST_OUT
        (0x0d, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.1f, 0.2f, 0.05f, 0.25f }),   // DST_OUT
        (0x0d, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0f, 0f, 0f, 0f }),   // DST_OUT
        (0x0e, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.45f, 0.375f, 0.3f, 0.75f }),   // SRC_ATOP
        (0x0e, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.4f, 0.45f, 0.25f, 0.75f }),   // SRC_ATOP
        (0x0e, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.5f, 0.3f, 0.35f, 0.75f }),   // SRC_ATOP
        (0x0e, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.9f, 0.1f, 0.5f, 1f }),   // SRC_ATOP
        (0x0f, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.25f, 0.325f, 0.15f, 0.5f }),   // DST_ATOP
        (0x0f, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.3f, 0.25f, 0.2f, 0.5f }),   // DST_ATOP
        (0x0f, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.2f, 0.4f, 0.1f, 0.5f }),   // DST_ATOP
        (0x0f, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }),   // DST_ATOP
        (0x10, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.25f, 0.325f, 0.15f, 0.5f }),   // XOR
        (0x10, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.4f, 0.45f, 0.25f, 0.75f }),   // XOR
        (0x10, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.1f, 0.2f, 0.05f, 0.25f }),   // XOR
        (0x10, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0f, 0f, 0f, 0f }),   // XOR
        (0x11, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.7f, 0.7f, 0.45f, 1.25f }),   // PLUS
        (0x11, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.7f, 0.7f, 0.45f, 1.25f }),   // PLUS
        (0x11, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.7f, 0.7f, 0.45f, 1.25f }),   // PLUS
        (0x11, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 1.1f, 0.5f, 0.8f, 2f }),   // PLUS
        (0x12, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.7f, 0.7f, 0.45f, 1f }),   // PLUS_CLAMPED
        (0x12, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.7f, 0.7f, 0.45f, 1f }),   // PLUS_CLAMPED
        (0x12, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.7f, 0.7f, 0.45f, 1f }),   // PLUS_CLAMPED
        (0x12, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 1f, 0.5f, 0.8f, 1f }),   // PLUS_CLAMPED
        (0x13, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.7f, 0.7f, 0.45f, 1f }),   // PLUS_CLAMPED_ALPHA
        (0x13, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.7f, 0.7f, 0.45f, 1f }),   // PLUS_CLAMPED_ALPHA
        (0x13, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.7f, 0.7f, 0.45f, 1f }),   // PLUS_CLAMPED_ALPHA
        (0x13, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 1f, 0.5f, 0.8f, 1f }),   // PLUS_CLAMPED_ALPHA
        (0x14, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.45f, 0.45f, 0.2f, 1f }),   // PLUS_DARKER
        (0x14, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.45f, 0.45f, 0.2f, 1f }),   // PLUS_DARKER
        (0x14, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.45f, 0.45f, 0.2f, 1f }),   // PLUS_DARKER
        (0x14, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.1f, 0f, 0f, 1f }),   // PLUS_DARKER
        (0x15, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.37f, 0.385f, 0.195f, 0.875f }),   // MULTIPLY
        (0x15, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.48f, 0.49f, 0.28f, 1f }),   // MULTIPLY
        (0x15, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.26f, 0.28f, 0.11f, 0.75f }),   // MULTIPLY
        (0x15, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.18f, 0.04f, 0.15f, 1f }),   // MULTIPLY
        (0x16, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.58f, 0.64f, 0.405f, 0.875f }),   // SCREEN
        (0x16, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.62f, 0.66f, 0.42f, 1f }),   // SCREEN
        (0x16, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.54f, 0.62f, 0.39f, 0.75f }),   // SCREEN
        (0x16, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.92f, 0.46f, 0.65f, 1f }),   // SCREEN
        (0x17, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.49f, 0.58f, 0.24f, 0.875f }),   // OVERLAY
        (0x17, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.56f, 0.62f, 0.31f, 1f }),   // OVERLAY
        (0x17, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.42f, 0.54f, 0.17f, 0.75f }),   // OVERLAY
        (0x17, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.36f, 0.08f, 0.3f, 1f }),   // OVERLAY
        (0x18, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.4f, 0.4f, 0.225f, 0.875f }),   // DARKEN
        (0x18, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.5f, 0.5f, 0.3f, 1f }),   // DARKEN
        (0x18, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.3f, 0.3f, 0.15f, 0.75f }),   // DARKEN
        (0x18, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.2f, 0.1f, 0.3f, 1f }),   // DARKEN
        (0x19, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.55f, 0.625f, 0.375f, 0.875f }),   // LIGHTEN
        (0x19, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.6f, 0.65f, 0.4f, 1f }),   // LIGHTEN
        (0x19, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.5f, 0.6f, 0.35f, 0.75f }),   // LIGHTEN
        (0x19, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.9f, 0.4f, 0.5f, 1f }),   // LIGHTEN
        (0x1a, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.625f, 0.7f, 0.3375f, 0.875f }),   // COLORDODGE
        (0x1a, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.65f, 0.7f, 0.375f, 1f }),   // COLORDODGE
        (0x1a, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.6f, 0.7f, 0.3f, 0.75f }),   // COLORDODGE
        (0x1a, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 1f, 0.444444444f, 0.6f, 1f }),   // COLORDODGE
        (0x1b, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.34375f, 0.325f, 0.15f, 0.875f }),   // COLORBURN
        (0x1b, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.4625f, 0.45f, 0.25f, 1f }),   // COLORBURN
        (0x1b, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.225f, 0.2f, 0.05f, 0.75f }),   // COLORBURN
        (0x1b, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.111111111f, 0f, 0f, 1f }),   // COLORBURN
        (0x1c, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.535f, 0.445f, 0.285f, 0.875f }),   // HARDLIGHT
        (0x1c, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.59f, 0.53f, 0.34f, 1f }),   // HARDLIGHT
        (0x1c, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.48f, 0.36f, 0.23f, 0.75f }),   // HARDLIGHT
        (0x1c, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.84f, 0.08f, 0.3f, 1f }),   // HARDLIGHT
        (0x1d, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.452302495f, 0.589f, 0.2436f, 0.875f }),   // SOFTLIGHT
        (0x1d, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.53486833f, 0.626f, 0.3124f, 1f }),   // SOFTLIGHT
        (0x1d, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.36973666f, 0.552f, 0.1748f, 0.75f }),   // SOFTLIGHT
        (0x1d, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.3984f, 0.208f, 0.3f, 1f }),   // SOFTLIGHT
        (0x1e, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.4f, 0.55f, 0.3f, 0.875f }),   // DIFFERENCE
        (0x1e, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.5f, 0.6f, 0.35f, 1f }),   // DIFFERENCE
        (0x1e, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.3f, 0.5f, 0.25f, 0.75f }),   // DIFFERENCE
        (0x1e, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.7f, 0.3f, 0.2f, 1f }),   // DIFFERENCE
        (0x1f, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { -0.1f, 0.5f, -0.15f, 0.25f }),   // MINUS
        (0x1f, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { -0.1f, 0.5f, -0.15f, 0.25f }),   // MINUS
        (0x1f, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { -0.1f, 0.5f, -0.15f, 0.25f }),   // MINUS
        (0x1f, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { -0.7f, 0.3f, -0.2f, 0f }),   // MINUS
        (0x20, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0f, 0.5f, 0f, 0.25f }),   // MINUS_CLAMPED
        (0x20, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0f, 0.5f, 0f, 0.25f }),   // MINUS_CLAMPED
        (0x20, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0f, 0.5f, 0f, 0.25f }),   // MINUS_CLAMPED
        (0x20, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0f, 0.3f, 0f, 0f }),   // MINUS_CLAMPED
        (0x21, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.46f, 0.58f, 0.36f, 0.875f }),   // EXCLUSION
        (0x21, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.54f, 0.62f, 0.39f, 1f }),   // EXCLUSION
        (0x21, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.38f, 0.54f, 0.33f, 0.75f }),   // EXCLUSION
        (0x21, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.74f, 0.42f, 0.5f, 1f }),   // EXCLUSION
        (0x22, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.3525f, 0.3075f, 0.3525f, 0.75f }),   // CONTRAST
        (0x22, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.3525f, 0.3075f, 0.3525f, 0.75f }),   // CONTRAST
        (0x22, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.3525f, 0.3075f, 0.3525f, 0.75f }),   // CONTRAST
        (0x22, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.26f, 0.58f, 0.5f, 1f }),   // CONTRAST
        (0x23, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.375f, 0.375f, 0.375f, 0.75f }),   // INVERT
        (0x23, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.35f, 0.45f, 0.3f, 0.75f }),   // INVERT
        (0x23, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.4f, 0.3f, 0.45f, 0.75f }),   // INVERT
        (0x23, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.8f, 0.6f, 0.7f, 1f }),   // INVERT
        (0x24, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.33f, 0.315f, 0.255f, 0.75f }),   // INVERT_RGB
        (0x24, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.32f, 0.41f, 0.22f, 0.75f }),   // INVERT_RGB
        (0x24, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.34f, 0.22f, 0.29f, 0.75f }),   // INVERT_RGB
        (0x24, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.72f, 0.06f, 0.35f, 1f }),   // INVERT_RGB
        (0x25, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.5f, 0.5f, 0.5f, 0.875f }),   // INVERT_OVG
        (0x25, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.5f, 0.5f, 0.5f, 0.875f }),   // INVERT_OVG
        (0x25, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.5f, 0.5f, 0.5f, 0.875f }),   // INVERT_OVG
        (0x25, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.8f, 0.6f, 0.7f, 1f }),   // INVERT_OVG
        (0x26, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.625f, 0.7f, 0.45f, 0.875f }),   // LINEARDODGE
        (0x26, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.65f, 0.7f, 0.45f, 1f }),   // LINEARDODGE
        (0x26, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.6f, 0.7f, 0.45f, 0.75f }),   // LINEARDODGE
        (0x26, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 1f, 0.5f, 0.8f, 1f }),   // LINEARDODGE
        (0x27, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.325f, 0.325f, 0.15f, 0.875f }),   // LINEARBURN
        (0x27, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.45f, 0.45f, 0.25f, 1f }),   // LINEARBURN
        (0x27, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.2f, 0.2f, 0.05f, 0.75f }),   // LINEARBURN
        (0x27, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.1f, 0f, 0f, 1f }),   // LINEARBURN
        (0x28, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.625f, 0.5125f, 0.24375f, 0.875f }),   // VIVIDLIGHT
        (0x28, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.65f, 0.575f, 0.3125f, 1f }),   // VIVIDLIGHT
        (0x28, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.6f, 0.45f, 0.175f, 0.75f }),   // VIVIDLIGHT
        (0x28, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 1f, 0f, 0.3f, 1f }),   // VIVIDLIGHT
        (0x29, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.625f, 0.4f, 0.3f, 0.875f }),   // LINEARLIGHT
        (0x29, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.65f, 0.5f, 0.35f, 1f }),   // LINEARLIGHT
        (0x29, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.6f, 0.3f, 0.25f, 0.75f }),   // LINEARLIGHT
        (0x29, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 1f, 0f, 0.3f, 1f }),   // LINEARLIGHT
        (0x2a, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.475f, 0.475f, 0.225f, 0.875f }),   // PINLIGHT
        (0x2a, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.55f, 0.55f, 0.3f, 1f }),   // PINLIGHT
        (0x2a, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.4f, 0.4f, 0.15f, 0.75f }),   // PINLIGHT
        (0x2a, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.8f, 0.2f, 0.3f, 1f }),   // PINLIGHT
        (0x2b, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.625f, 0.7f, 0.15f, 0.875f }),   // HARDMIX
        (0x2b, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.65f, 0.7f, 0.25f, 1f }),   // HARDMIX
        (0x2b, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.6f, 0.7f, 0.05f, 0.75f }),   // HARDMIX
        (0x2b, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 1f, 0f, 0f, 1f }),   // HARDMIX
        (0x2c, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.4f, 0.6f, 0.15f, 0.75f }),   // RED
        (0x2c, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.4f, 0.6f, 0.15f, 0.75f }),   // RED
        (0x2c, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.4f, 0.6f, 0.15f, 0.75f }),   // RED
        (0x2c, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.9f, 0.4f, 0.3f, 1f }),   // RED
        (0x2d, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.3f, 0.1f, 0.15f, 0.75f }),   // GREEN
        (0x2d, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.3f, 0.1f, 0.15f, 0.75f }),   // GREEN
        (0x2d, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.3f, 0.1f, 0.15f, 0.75f }),   // GREEN
        (0x2d, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.2f, 0.1f, 0.3f, 1f }),   // GREEN
        (0x2e, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.3f, 0.6f, 0.3f, 0.75f }),   // BLUE
        (0x2e, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.3f, 0.6f, 0.3f, 0.75f }),   // BLUE
        (0x2e, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.3f, 0.6f, 0.3f, 0.75f }),   // BLUE
        (0x2e, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.2f, 0.4f, 0.5f, 1f }),   // BLUE
        (0x2f, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.62125f, 0.47125f, 0.44625f, 0.875f }),   // HSL_HUE
        (0x2f, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.6475f, 0.5475f, 0.4475f, 1f }),   // HSL_HUE
        (0x2f, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.595f, 0.395f, 0.445f, 0.75f }),   // HSL_HUE
        (0x2f, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.458f, 0.258f, 0.358f, 1f }),   // HSL_HUE
        (0x30, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.4f, 0.625f, 0.225f, 0.875f }),   // HSL_SATURATION
        (0x30, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.5f, 0.65f, 0.3f, 1f }),   // HSL_SATURATION
        (0x30, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }),   // HSL_SATURATION
        (0x30, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0f, 0.510077519f, 0.25503876f, 1f }),   // HSL_SATURATION
        (0x31, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.62125f, 0.47125f, 0.44625f, 0.875f }),   // HSL_COLOR
        (0x31, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.6475f, 0.5475f, 0.4475f, 1f }),   // HSL_COLOR
        (0x31, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.595f, 0.395f, 0.445f, 0.75f }),   // HSL_COLOR
        (0x31, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.845f, 0.045f, 0.445f, 1f }),   // HSL_COLOR
        (0x32, 0, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.32875f, 0.55375f, 0.15375f, 0.875f }),   // HSL_LUMINOSITY
        (0x32, 1, false, new[] { 0.8f, 0.2f, 0.6f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.4525f, 0.6025f, 0.2525f, 1f }),   // HSL_LUMINOSITY
        (0x32, 2, true, new[] { 0.4f, 0.1f, 0.3f, 0.5f }, new[] { 0.3f, 0.6f, 0.15f, 0.75f }, new[] { 0.205f, 0.505f, 0.055f, 0.75f }),   // HSL_LUMINOSITY
        (0x32, 0, false, new[] { 0.9f, 0.1f, 0.5f, 1f }, new[] { 0.2f, 0.4f, 0.3f, 1f }, new[] { 0.255f, 0.455f, 0.355f, 1f }),   // HSL_LUMINOSITY
            };
            int bad = 0;
            foreach (var c in cases)
            {
                int fact = c.mode | c.overlap << 8 | (c.pre ? 1 << 10 : 0);
                byte[] rw = DirectAdvancedBlend.Rewrite(plain, fact, 2, 99);
                float[] got = rw == null ? null : AdvInterpret(rw, c.src, c.dst);
                bool ok = got != null; for (int i = 0; ok && i < 4; i++) ok = Math.Abs(got[i] - c.want[i]) < 2e-5f;
                if (!ok) { bad++; Check(false, $"advanced blend SPIR-V 0x{c.mode:x} overlap {c.overlap} pre {c.pre}: got ({(got == null ? "null" : string.Join(", ", got))}) want ({string.Join(", ", c.want)})"); }
            }
            Check(bad == 0, $"advanced blend SPIR-V interpreted for {cases.Length} mode / overlap / premultiplied cases matches nv_blend_advanced_ref.py");
            float[] swapped = AdvInterpret(DirectAdvancedBlend.Rewrite(plain, 0x17, 2, 99), cases[0].src, cases[0].src);
            var ov = cases.First(c => c.mode == 0x17 && c.overlap == 0 && !c.pre && c.src[0] == 0.8f);
            Check(swapped != null && Math.Abs(swapped[0] - ov.want[0]) > 1e-3f, "advanced blend SPIR-V reverse check: feeding the source as the target changes the OVERLAY result");
        }

        // 11) 顶点存储拆分（宿主没有 vertexPipelineStoresAndAtomics，第 2 项的翻译器一半）：同一份顶点代码出去写版顶点 + 计算版。
        //   期望按构造写死：原产物顶点段有可写存储缓冲（没有 NonWritable、有一条 OpStore 写进 StorageBuffer 指针）；
        //   去写版顶点：0 条写存储、所有 StorageBuffer 变量（或其块类型）NonWritable、仍是 Vertex 入口、过 spirv-val；
        //   计算版：GLCompute 入口、有写存储（夹具的那一条）、过 spirv-val；读回自己写的绑定 → UNSUPPORTED_PROGRAM（不拆）
        {
            // 存储缓冲：StorageBuffer 类变量，或 Uniform 类、块类型带 BufferBlock 的变量（直连产物是 SPIR-V 1.3，用后者）
            static int SpvAtomics(byte[] spv)
            {
                var w = new uint[spv.Length / 4]; Buffer.BlockCopy(spv, 0, w, 0, w.Length * 4); int n = 0;
                for (int i = 5; i < w.Length && (w[i] >> 16) != 0; i += (int)(w[i] >> 16)) if ((w[i] & 0xffff) is >= 227 and <= 242) n++;
                return n;
            }
            static (bool vertex, bool compute, int storageStores, bool allSsboNonWritable) SpvFacts(byte[] spv)
            {
                var w = new uint[spv.Length / 4]; Buffer.BlockCopy(spv, 0, w, 0, w.Length * 4);
                bool vertex = false, compute = false; int stores = 0;
                var ptrClass = new Dictionary<uint, (uint cls, uint target)>(); var bufferBlock = new HashSet<uint>();
                var nonWritable = new HashSet<uint>(); var memberNw = new HashSet<uint>();
                var vars = new List<(uint var, uint ptr)>(); var chains = new Dictionary<uint, uint>(); var storeTargets = new List<uint>();
                for (int i = 5; i < w.Length && (w[i] >> 16) != 0; i += (int)(w[i] >> 16))
                {
                    uint op = w[i] & 0xffff;
                    if (op == 15) { vertex |= w[i + 1] == 0; compute |= w[i + 1] == 5; }
                    if (op == 71 && w[i + 2] == 3) bufferBlock.Add(w[i + 1]);             // OpDecorate BufferBlock
                    if (op == 71 && w[i + 2] == 24) nonWritable.Add(w[i + 1]);            // OpDecorate NonWritable
                    if (op == 72 && w[i + 3] == 24) memberNw.Add(w[i + 1]);               // OpMemberDecorate NonWritable
                    if (op == 32) ptrClass[w[i + 1]] = (w[i + 2], w[i + 3]);              // OpTypePointer
                    if (op == 59) vars.Add((w[i + 2], w[i + 1]));                          // OpVariable
                    if (op == 65 || op == 66) chains[w[i + 2]] = w[i + 3];                 // OpAccessChain：结果 → 基变量
                    if (op == 62) storeTargets.Add(w[i + 1]);                              // OpStore
                }
                bool IsSsbo(uint ptr) => ptrClass.TryGetValue(ptr, out var pc) && (pc.cls == 12 || (pc.cls == 2 && bufferBlock.Contains(pc.target)));
                var ssbo = vars.Where(v => IsSsbo(v.ptr)).ToList();
                var ssboVars = ssbo.Select(v => v.var).ToHashSet();
                foreach (uint t in storeTargets) if (chains.TryGetValue(t, out uint b) && ssboVars.Contains(b)) stores++;
                bool allNw = ssbo.All(v => nonWritable.Contains(v.var) || nonWritable.Contains(ptrClass[v.ptr].target) || memberNw.Contains(ptrClass[v.ptr].target));
                return (vertex, compute, stores, allNw);
            }
            static bool SpirvVal(byte[] spv, string name)
            {
                string path = Path.Combine(Path.GetTempPath(), "s2a-split-" + name + "-" + Environment.ProcessId + ".spv");
                File.WriteAllBytes(path, spv);
                try
                {
                    using var proc = System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(Environment.GetEnvironmentVariable("SPIRV_VAL") ?? "spirv-val",
                        "--target-env vulkan1.1 \"" + path + "\"") { RedirectStandardError = true, RedirectStandardOutput = true });
                    string msg = proc.StandardError.ReadToEnd() + proc.StandardOutput.ReadToEnd(); proc.WaitForExit();
                    if (proc.ExitCode != 0) Console.WriteLine("spirv-val " + name + ": " + msg.Trim());
                    return proc.ExitCode == 0;
                }
                finally { File.Delete(path); }
            }
            DirectProfile splitProfile;
            using (JsonDocument pd = JsonDocument.Parse(profile)) splitProfile = DirectProfile.Parse(pd.RootElement, "profile");
            byte[] splitReq = RequestJson(profile, "graphics", 1, 1, "vs-split", VertexStoreGuest(), FsUniform(), vsCbUse: 1);
            using (JsonDocument orig = ParseResult(DirectShaderCompiler.Compile(splitReq)))
            {
                var o = SpvFacts(orig.RootElement.GetProperty("content").GetProperty("stages")[0].GetProperty("spirv").GetBytesFromBase64());
                Check(o.vertex && o.storageStores == 1 && !o.allSsboNonWritable, $"vs-split: original vertex writes storage (stores {o.storageStores}, all NonWritable {o.allSsboNonWritable})");
            }
            DirectProgram splitProgram;
            using (JsonDocument rd = JsonDocument.Parse(splitReq)) splitProgram = DirectProgram.Parse(rd.RootElement.GetProperty("program"), "program", splitProfile);
            var (gv, vc) = DirectShaderCompiler.TranslateVertexStoreSplit(splitProfile, splitProgram);
            var g = SpvFacts(gv.BinaryCode); var c = SpvFacts(vc.BinaryCode);
            Check(g.vertex && g.storageStores == 0 && g.allSsboNonWritable, $"vs-split: store-free vertex has 0 storage stores and only NonWritable storage (stores {g.storageStores}, all NonWritable {g.allSsboNonWritable})");
            Check(SpirvVal(gv.BinaryCode, "vs"), "vs-split: store-free vertex passes spirv-val (vulkan1.1)");
            Check(c.compute && !c.vertex && c.storageStores >= 1, $"vs-split: vertex-as-compute is a GLCompute entry that keeps the storage store (stores {c.storageStores})");
            Check(SpirvVal(vc.BinaryCode, "cs"), "vs-split: vertex-as-compute passes spirv-val (vulkan1.1)");
            byte[] backReq = RequestJson(profile, "graphics", 1, 1, "vs-split-rb", VertexStoreGuest(readBack: true), FsUniform(), vsCbUse: 1);
            DirectProgram backProgram;
            using (JsonDocument rd = JsonDocument.Parse(backReq)) backProgram = DirectProgram.Parse(rd.RootElement.GetProperty("program"), "program", splitProfile);
            Throws("UNSUPPORTED_PROGRAM", () => DirectShaderCompiler.TranslateVertexStoreSplit(splitProfile, backProgram), "vs-split: reading back a written storage binding refuses the split");

            // 原子：结果没人用的放行（去写版 0 个原子、计算版恰好保留 1 个）；结果有用处的照旧具名拒
            DirectProgram atomProgram;
            using (JsonDocument rd = JsonDocument.Parse(RequestJson(profile, "graphics", 1, 1, "vs-split-at", VertexAtomicGuest(), FsUniform(), vsCbUse: 1))) atomProgram = DirectProgram.Parse(rd.RootElement.GetProperty("program"), "program", splitProfile);
            var (agv, avc) = DirectShaderCompiler.TranslateVertexStoreSplit(splitProfile, atomProgram);
            var ag = SpvFacts(agv.BinaryCode); var ac = SpvFacts(avc.BinaryCode);
            Check(ag.vertex && SpvAtomics(agv.BinaryCode) == 0 && ag.allSsboNonWritable && SpirvVal(agv.BinaryCode, "vs-at"), $"vs-split atomic: store-free vertex has 0 atomics and only NonWritable storage (atomics {SpvAtomics(agv.BinaryCode)}, all NonWritable {ag.allSsboNonWritable})");
            Check(ac.compute && SpvAtomics(avc.BinaryCode) == 1 && SpirvVal(avc.BinaryCode, "vc-at"), $"vs-split atomic: vertex-as-compute keeps exactly one atomic (atomics {SpvAtomics(avc.BinaryCode)})");
            DirectProgram atomUsed;
            using (JsonDocument rd = JsonDocument.Parse(RequestJson(profile, "graphics", 1, 1, "vs-split-atu", VertexAtomicGuest(resultUsed: true), FsUniform(), vsCbUse: 1))) atomUsed = DirectProgram.Parse(rd.RootElement.GetProperty("program"), "program", splitProfile);
            Throws("UNSUPPORTED_PROGRAM", () => DirectShaderCompiler.TranslateVertexStoreSplit(splitProfile, atomUsed), "vs-split atomic: an atomic whose result is used is refused by name");

            // 窄写（8 / 16 位）：写在辅助函数的比较交换循环里。去写版 0 写存储、0 原子、全部 NonWritable、过 spirv-val；计算版恰好留那 1 个比较交换
            foreach (int bits in new[] { 16, 8 })
            {
                DirectProgram narrow;
                using (JsonDocument rd = JsonDocument.Parse(RequestJson(profile, "graphics", 1, 1, "vs-split-n" + bits, VertexNarrowStoreGuest(bits), FsUniform(), vsCbUse: 1))) narrow = DirectProgram.Parse(rd.RootElement.GetProperty("program"), "program", splitProfile);
                var (ngv, nvc) = DirectShaderCompiler.TranslateVertexStoreSplit(splitProfile, narrow);
                var ng = SpvFacts(ngv.BinaryCode); var nc = SpvFacts(nvc.BinaryCode);
                Check(ng.vertex && ng.storageStores == 0 && SpvAtomics(ngv.BinaryCode) == 0 && ng.allSsboNonWritable && SpirvVal(ngv.BinaryCode, "vs-n" + bits),
                      $"vs-split store{bits}: store-free vertex has 0 storage stores, 0 atomics and only NonWritable storage (stores {ng.storageStores}, atomics {SpvAtomics(ngv.BinaryCode)}, all NonWritable {ng.allSsboNonWritable})");
                Check(nc.compute && SpvAtomics(nvc.BinaryCode) == 1 && SpirvVal(nvc.BinaryCode, "vc-n" + bits),
                      $"vs-split store{bits}: vertex-as-compute keeps the compare-and-swap loop (atomics {SpvAtomics(nvc.BinaryCode)})");
            }
            if (Environment.GetEnvironmentVariable("S2A_DUMP_VAC") is { Length: > 0 } dumpVac) { File.WriteAllBytes(dumpVac, avc.BinaryCode); }

            // 接进 Compile：档案没有 vertexPipelineStoresAndAtomics 时，产物的 vs 是去写版、另带 vertexCompute 节（计算版 + 绑定表 + 保留位）；
            //   档案有这项时产物不变（没有 vertexCompute、vs 照常写存储）
            byte[] noStores = ProfileJson(vertexStores: false);
            using (JsonDocument cut = ParseResult(DirectShaderCompiler.Compile(RequestJson(noStores, "graphics", 1, 1, "vs-split-c", VertexStoreGuest(), FsUniform(), vsCbUse: 1))))
            {
                JsonElement content = cut.RootElement.GetProperty("content");
                var v = SpvFacts(content.GetProperty("stages")[0].GetProperty("spirv").GetBytesFromBase64());
                Check(v.vertex && v.storageStores == 0 && v.allSsboNonWritable, $"vs-split compile: vs stage is the store-free variant (stores {v.storageStores}, all NonWritable {v.allSsboNonWritable})");
                bool hasVc = content.TryGetProperty("vertexCompute", out JsonElement vcs);
                Check(hasVc, "vs-split compile: content carries a vertexCompute section");
                if (hasVc)
                {
                    var c2 = SpvFacts(vcs.GetProperty("spirv").GetBytesFromBase64());
                    Check(c2.compute && c2.storageStores >= 1, $"vs-split compile: vertexCompute is a GLCompute module that keeps the store (stores {c2.storageStores})");
                    Check(SpirvVal(vcs.GetProperty("spirv").GetBytesFromBase64(), "vc"), "vs-split compile: vertexCompute passes spirv-val (vulkan1.1)");
                    int vi = vcs.GetProperty("vertexInfoBinding").GetInt32(), vo = vcs.GetProperty("vertexOutputBinding").GetInt32(), ib = vcs.GetProperty("indexBufferTextureBinding").GetInt32(), ob = vcs.GetProperty("outputBytesPerVertex").GetInt32();
                    var guest = vcs.GetProperty("bindings").EnumerateArray().ToList();
                    bool noClash = guest.All(g => !(g.GetProperty("kind").GetString() == "uniform" && g.GetProperty("binding").GetInt32() == vi) &&
                                                  !(g.GetProperty("kind").GetString() == "storage" && g.GetProperty("binding").GetInt32() == vo) &&
                                                  !(g.GetProperty("kind").GetString() == "texture" && g.GetProperty("binding").GetInt32() == ib));
                    bool hasGuestStore = guest.Any(g => g.GetProperty("kind").GetString() == "storage" && g.GetProperty("rw").GetBoolean());
                    Check(vi == 1 && vo == 0 && ib == 0 && ob > 0 && noClash && hasGuestStore,
                          $"vs-split compile: reserved bindings vertexInfo {vi} / vertexOutput {vo} / indexBuffer {ib}, {ob} output bytes per vertex, guest bindings after the reserved ones and the written storage buffer is rw");
                    // 属性缓冲纹理起始号：Ryujinx ResourceReservations 在索引缓冲纹理（ReservedTextures）、拓扑重映射（+1）之后，= 索引号 + 2
                    int vb = vcs.TryGetProperty("vertexBufferTextureBinding", out JsonElement vbe) ? vbe.GetInt32() : -1;
                    Check(vb == ib + 2, $"vs-split compile: vertexBufferTextureBinding {vb} = indexBuffer {ib} + 2 (after the topology remap texture)");
                }
            }
            using (JsonDocument keep = ParseResult(DirectShaderCompiler.Compile(RequestJson(profile, "graphics", 1, 1, "vs-split-k", VertexStoreGuest(), FsUniform(), vsCbUse: 1))))
            {
                JsonElement content = keep.RootElement.GetProperty("content");
                var v = SpvFacts(content.GetProperty("stages")[0].GetProperty("spirv").GetBytesFromBase64());
                Check(!content.TryGetProperty("vertexCompute", out _) && v.storageStores == 1, "vs-split compile: with vertex stores supported the program is unchanged (no vertexCompute, vs keeps its store)");
            }
            Throws("UNSUPPORTED_PROGRAM", () => DirectShaderCompiler.Compile(RequestJson(noStores, "graphics", 1, 1, "vs-split-crb", VertexStoreGuest(readBack: true), FsUniform(), vsCbUse: 1)),
                   "vs-split compile: a vertex shader that reads back what it writes is refused by name, not silently split");

            // 顶点转计算的工作组形状跟宿主线程上限走：上游 32×32 = 1024，宿主一组放不下（Vulkan 只保证 128，Maleoon 512）时建管线失败、整笔不画。
            //   期望值：x 恒 32；上限 < 1024 时 y = 上限 / 32（512 → 16、128 → 4），够用（档案不写）时 y = 32；三者线程数都不超上限
            static uint[] VcLocal(byte[] spv)
            {
                for (int i = 5; i < spv.Length / 4;)
                {
                    uint w0 = BitConverter.ToUInt32(spv, i * 4); int len = (int)(w0 >> 16), op = (int)(w0 & 0xFFFF);
                    if (len == 0) break;
                    if (op == 16 && BitConverter.ToUInt32(spv, (i + 2) * 4) == 17)   // OpExecutionMode … LocalSize
                        return new[] { BitConverter.ToUInt32(spv, (i + 3) * 4), BitConverter.ToUInt32(spv, (i + 4) * 4), BitConverter.ToUInt32(spv, (i + 5) * 4) };
                    i += len;
                }
                return null;
            }
            foreach (var (limit, wantY) in new[] { (0, 32u), (512, 16u), (128, 4u) })
            {
                byte[] p = ProfileJson(vertexStores: false, computeInvocations: limit);
                using JsonDocument r = ParseResult(DirectShaderCompiler.Compile(RequestJson(p, "graphics", 1, 1, "vs-split-ls" + limit, VertexStoreGuest(), FsUniform(), vsCbUse: 1)));
                uint[] ls = r.RootElement.GetProperty("content").TryGetProperty("vertexCompute", out JsonElement vce) ? VcLocal(vce.GetProperty("spirv").GetBytesFromBase64()) : null;
                Check(ls != null && ls[0] == 32 && ls[1] == wantY && ls[2] == 1 && (limit == 0 || ls[0] * ls[1] <= limit),
                      $"vs-split compile: host work-group limit {limit} gives vertexCompute LocalSize 32x{wantY}x1 (got {(ls == null ? "none" : string.Join("x", ls))})");
            }
        }

        // 10) 支持缓冲布局身份稳定。
        SupportLayout a1 = SupportLayout.Compile(), a2 = SupportLayout.Compile();
        Check(ReferenceEquals(a1, a2) && a1.Hash == a2.Hash && a1.RequiredSize > 0 && a1.Binding == 0 && a1.Fields.Length >= 8, "support layout stable singleton");

        // 11) DirectProfile 缓存正负控 + ReadOnlyMemory 切片零拷贝 + 8 线程并发编译（验证 SpirvGenerator 池=8 与单次反射无竞态）
        {
            byte[] profA = ProfileJson(vertexStores: true);
            byte[] profB = ProfileJson(vertexStores: false);
            using JsonDocument dA1 = JsonStrict.Parse(profA, 1 << 20);
            using JsonDocument dA2 = JsonStrict.Parse(profA, 1 << 20);
            using JsonDocument dB = JsonStrict.Parse(profB, 1 << 20);
            DirectProfile pA1 = DirectProfile.Parse(dA1.RootElement, "p");
            DirectProfile pA2 = DirectProfile.Parse(dA2.RootElement, "p");
            DirectProfile pB = DirectProfile.Parse(dB.RootElement, "p");
            Check(ReferenceEquals(pA1, pA2), "DirectProfile.Parse hits cache on byte-identical profile JSON");
            Check(!ReferenceEquals(pA1, pB) && pA1.Caps.SupportsVertexStoreAndAtomics && !pB.Caps.SupportsVertexStoreAndAtomics,
                  "DirectProfile.Parse misses cache when profile JSON differs");
            byte[] badProf = Encoding.UTF8.GetBytes(Encoding.UTF8.GetString(profA).Replace("\"1.1\"", "\"1.3\""));
            using JsonDocument dBad = JsonStrict.Parse(badProf, 1 << 20);
            Throws("UNSUPPORTED_PROFILE", () => DirectProfile.Parse(dBad.RootElement, "p"),
                   "DirectProfile.Parse still rejects mutated invalid profile JSON");

            byte[] req = RequestJson(profA, "graphics", 1, 1, "mt-pool8", VertexStoreGuest(), FsUniform(), vsCbUse: 1);
            byte[] expectedOut = DirectShaderCompiler.Compile(req);
            // 模拟 ArrayPool.Rent 尾部带脏字节的 ReadOnlyMemory 切片
            byte[] padded = new byte[req.Length + 64];
            Array.Fill(padded, (byte)'X');
            Buffer.BlockCopy(req, 0, padded, 0, req.Length);
            byte[] sliceOut = DirectShaderCompiler.Compile(new ReadOnlyMemory<byte>(padded, 0, req.Length));
            Check(expectedOut.AsSpan().SequenceEqual(sliceOut), "Compile(ReadOnlyMemory<byte>) with trailing padding matches Compile(byte[]) byte-for-byte");

            // 8 线程并行编译压力验证（覆盖 GeneratorPoolCount=8、单次反射及 volatile 档案缓存）
            var barrier = new System.Threading.Barrier(8);
            var results = new byte[32][];
            var tasks = new System.Threading.Tasks.Task[8];
            for (int t = 0; t < 8; t++)
            {
                int tid = t;
                tasks[t] = System.Threading.Tasks.Task.Run(() =>
                {
                    barrier.SignalAndWait();
                    for (int k = 0; k < 4; k++)
                        results[tid * 4 + k] = DirectShaderCompiler.Compile(new ReadOnlyMemory<byte>(padded, 0, req.Length));
                });
            }
            System.Threading.Tasks.Task.WaitAll(tasks);
            bool allSame = results.All(r => r != null && r.AsSpan().SequenceEqual(expectedOut));
            Check(allSame, "8-thread concurrent Compile produces 32/32 byte-identical results");
        }

        Console.WriteLine(_failures == 0
            ? $"direct-compiler: ok ({_checks} checks)"
            : $"direct-compiler: {_failures} FAILURES / {_checks} checks");
        Environment.ExitCode = _failures == 0 ? 0 : 1;
    }
}
