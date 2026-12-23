// #783 出包 Vulkan 产物单测（t_dsh_vk.sh 调）：原创合成控制段 + 手写 Maxwell 指令（VS / PS / CS 各一：存储缓冲、组合纹理、常量缓冲），
//   走 DshVk.CompileWithSpv 同键出 _b.json 与 _b.spv。期望按卡面写死，不跑被测实现推：
//   ① 每个键 _b.json 与 _b.spv 都在（两边键集合相等）；
//   ② _b.spv 里每个资源变量 DescriptorSet = 0、Binding = json 里同名成员的 arg_id × 6 + 阶段号（vs 0 / ps 4 / cs 5，#1254 直连缺陷线定；
//      本文件自己解析 SPIR-V，不用 BindToArgIds），//      组合纹理变量对的是 texture 成员，不是 …Smplr；
//   ③ 每个 _b.spv 过 spirv-val --target-env vulkan1.1。
//   反证：④ 翻译器原样的 .spv（未改写）在本夹具上至少一个资源对不上 arg_id，判据不会绿着失效；
//   ⑤ json 里删掉一个 .spv 有的成员 → BindToArgIds 报红，不静默（⑪ 字面量撞上变量 id 不算引用）；⑥ json 里改一个 arg_id → 改写结果跟着变，对原 json 判不一致；
//   ⑦ 把 json 里没有的 support_buffer 经 OpCopyObject 在函数体里取用一次 → 判为「用到了却没有成员」报红，不挪到空号。
//   ⑧ vs 与 ps 合在一个管线布局里不撞号：vs arg_id 0 / 1 的绑定号手算为 0 / 6，ps 取有变量的头两个 arg_id a / b 手算为 6a+4 / 6b+4，两阶段全部绑定号互不相同（安卓 backend_vulkan.c 按 (set, binding) 合并）；
//   ⑨ 出包模式（DshCompiler.PackOut）：输出目录不建、json 取自 PackFiles、_b.spv 进 DshVk.PackSpv，且与落盘那份逐字节相同；
//   ⑩ gs / hs / ds 调 CompileWithSpv 报 DshError（不出 .spv）；
//   ⑫ 几何着色器走 DshVk.CompileGeometry（原生几何阶段，安卓离线库收几何）：手写 GS（读 c3、采样纹理槽 0、读输入位置、写位置与通用输出 0、发射一个顶点），
//      出点 / 线 / 三角三份 _vg<t>.json + _vg<t>.spv 恰好 6 个文件；每份 json stage = gs、dm_ctl = 键、gs_input_topology = t，
//      反射里有 cbuf reg 0 与 tex reg 0（手算：LDC c3 → 用户常量槽 0；TEXS 句柄字 8 → 纹理槽 0）；.spv 入口是 Geometry、输入图元执行模式随 t
//      （InputPoints 19 / InputLines 20 / Triangles 22），每个资源变量 (set, binding) = (0, arg_id × 6 + 3)、spirv-val 过；
//      反证：同一份按阶段号 4 判必不一致（判据不会绿着失效）；直通型几何头（字 0 位 24）GeometrySkip 给原因、CompileGeometry 报 DshError。
// 夹具：控制段 0x880 字节全零（c1 / VertexA/B / 变换反馈都空），+0x10 放阶段号只为键不同；代码区 = 0x30 前缀 + SPH（计算着色器 = 0x12345679 头 + 0x100 起指令），
//   编码按 compat/tree/src/Ryujinx.Graphics.Shader/Decoders/InstTable.cs / InstDecoders.cs；答案表 / 配对表为空表（全部按缺省答）。没有游戏内容。
// libdsx（--dsx，必给）：Finish 对片元调 NxgalSpvCross.ColorRound，Compile 对所有阶段交 SPIRV-Cross 前先调 NxgalSpvCross.Harden（main de14970a6，#1204 T1），
//   两者都 DllImport("dsx")。t_dsh_vk.sh 在 Mac 给 build/dsx/libdsx.dylib，在 Linux 给 build/dsx/linux/libdsx.so（#783），
//   三个键都走 CompileWithSpv。SPIRV-Cross 两边都用命令行版（CliSpvCross），--dsx 只改上面两个 DllImport 的去处。
//   ⑮ 安卓原生绑定约定：不出 .metal、json 不带 Metal 字段、bindings 与 .spv 用到的资源变量一一对应（组合纹理多一个 …Smplr 半边）；反证删一个成员判不一致。
//   ⑭ 存储缓冲窗口读回夹具料（可选 --emit <目录>）：同一份 VS（读 [基址+0x20]、写 [基址+0x40] 与 [基址+0]，基址取自 c0+0x110，写入值取自 c3[0]）
//      走 CompileWithSpv 出 _b.json / _b.spv 放进给定目录，android/tests/vk/standalone/libpack-ssbo-window.sh 在 lavapipe 上用它读回字节。
// 用法：dsh_vk_test <spirv-cross> <spirv-val> <工作目录> --dsx <libdsx> [--emit <目录>]
using Ryujinx.Graphics.Shader.Translation;
using S2A.Dsh;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json.Nodes;

static class Program
{
    const ulong EXIT = 0xe30000000007000fUL;
    static ulong Mov32i(int rd, uint v) => 0x0100000000000000UL | ((ulong)v << 20) | (7UL << 16) | (15UL << 12) | (ulong)rd;
    static ulong Ldc(int rd, int slot, int off, int size) => 0xef90000000000000UL | ((ulong)size << 48) | ((ulong)slot << 36) | ((ulong)off << 20) | (7UL << 16) | (255UL << 8) | (ulong)rd;   // size 4 = B32、5 = B64
    static ulong Ldg32(int rd, int ra, int off) => 0xeed4200000000000UL | ((ulong)off << 20) | (7UL << 16) | ((ulong)ra << 8) | (ulong)rd;
    static ulong Ldg128(int rd, int ra, int off) => 0xeed6200000000000UL | ((ulong)off << 20) | (7UL << 16) | ((ulong)ra << 8) | (ulong)rd;   // LDG.E.128：Rd..Rd+3
    static ulong Stg128(int rs, int ra, int off) => 0xeede200000000000UL | ((ulong)off << 20) | (7UL << 16) | ((ulong)ra << 8) | (ulong)rs;   // STG.E.128：Rs..Rs+3
    static ulong Stg32(int rs, int ra, int off) => 0xeedc200000000000UL | ((ulong)off << 20) | (7UL << 16) | ((ulong)ra << 8) | (ulong)rs;
    static ulong AtomAdd32(int rd, int ra, int rb, int off) =>
        0xed01000000000000UL | ((ulong)off << 28) | ((ulong)rb << 20) | (7UL << 16) | ((ulong)ra << 8) | (ulong)rd;
    // TEXS.2D Rd(仅 R 分量), Ra = x, Rb = y；TidB = 驱动常量段 c2 里的句柄字偏移（8 → 0x20 = 纹理槽 0）
    static ulong Texs2D(int rd, int ra, int rb, int tid) => 0xd800000000000000UL | (1UL << 53) | ((ulong)tid << 36) | (255UL << 28) | ((ulong)rb << 20) | (7UL << 16) | ((ulong)ra << 8) | (ulong)rd;

    // SULD.D Rd, [Ra…]：非 bindless 的表面读——TidB = c2 图像表槽位号；格式按读的大小定（Size 4 = B32 → R32Uint、5 = B64 → R32G32Uint），
    //   空轨 2nd 的 post_tonemap_update（读上一帧曝光的 1x1）与 set_texture_alpha 同型；Dim 3 = _2d。
    static ulong SuldD(int rd, int ra, int tid, int dim, int size) =>
        0xeb18000000000000UL | ((ulong)tid << 36) | ((ulong)dim << 33) | (7UL << 30) | ((ulong)size << 20) | (7UL << 16) | ((ulong)ra << 8) | (ulong)rd;
    // SUST.D [Ra…], Rd 写出值——同槽位有写就并入 ImageStore 用途，声明照旧必须具体格式（无格式写能力还没进 profile）
    static ulong SustD(int rd, int ra, int tid, int dim, int size) =>
        0xeb38000000000000UL | ((ulong)tid << 36) | ((ulong)dim << 33) | (7UL << 30) | ((ulong)size << 20) | (7UL << 16) | ((ulong)ra << 8) | (ulong)rd;

    static byte[] Bundles(byte[] head, ulong[] ops)
    {
        int n = (ops.Length + 2) / 3 * 3;
        var b = new byte[head.Length + n / 3 * 32];
        head.CopyTo(b, 0);
        for (int i = 0; i < n; i++) BitConverter.TryWriteBytes(b.AsSpan(head.Length + (i / 3 * 4 + i % 3 + 1) * 8), i < ops.Length ? ops[i] : EXIT);
        return b;
    }

    static byte[] Sph(uint word0, int omapByte)
    {
        var h = new byte[0x30 + 0x50];   // 0x30 前缀（JobFor 切掉）+ SPH
        BitConverter.TryWriteBytes(h.AsSpan(0x30), word0);
        if (omapByte >= 0) h[0x30 + 72] = (byte)omapByte;
        return h;
    }

    // ⑫ 几何：ALD / AST / OUT 编码按 InstTable.cs（ALD 1110111111011…、AST 1110111111110…、OUT(R) 1111101111100…）与 InstDecoders.cs 字段
    //   （ALD/AST：Rd/数据 0–7、Ra 8–15、谓词 16–18、Imm11 属性字节地址 20–30、顶点 Rb/Rc 39–46、AlSize 47–48；OUT：OutType 39–40，1 = EMIT、2 = CUT）
    static ulong Ald(int rd, int attr, int alSize) => (0b1110111111011UL << 51) | ((ulong)alSize << 47) | (255UL << 39) | ((ulong)attr << 20) | (7UL << 16) | (255UL << 8) | (ulong)rd;
    static ulong Ast(int rs, int attr, int alSize) => (0b1110111111110UL << 51) | ((ulong)alSize << 47) | (255UL << 39) | ((ulong)attr << 20) | (7UL << 16) | (255UL << 8) | (ulong)rs;
    static ulong Out(int type) => (0b1111101111100UL << 51) | ((ulong)type << 39) | (255UL << 20) | (7UL << 16) | (255UL << 8) | 255UL;
    static (byte[] Code, byte[] Ctl) GeometryFixture(bool passthrough)
    {
        var h = Sph(1u | (3u << 5) | (4u << 10) | (1u << 16) | (1u << 26) | (passthrough ? 1u << 24 : 0u), -1);
        BitConverter.TryWriteBytes(h.AsSpan(0x30 + 8), 1u << 24);   // 字 2：每输入图元 1 个调用
        BitConverter.TryWriteBytes(h.AsSpan(0x30 + 12), 7u << 24);  // 字 3：输出拓扑 7 = 三角带
        BitConverter.TryWriteBytes(h.AsSpan(0x30 + 16), 3u);        // 字 4：最多输出 3 个顶点
        var code = Bundles(h, new[] {
            Ald(0, 0x70, 3),                                                // R0–R3 = 输入顶点 0 的位置
            Mov32i(6, 0x3f000000), Mov32i(7, 0x3f000000), Texs2D(5, 6, 7, 8), // R5 = 纹理槽 0 采样
            Ldc(4, 3, 0, 4),                                                // R4 = c3[0]
            Ast(0, 0x70, 3), Ast(4, 0x80, 0), Ast(5, 0x84, 0),              // 位置 + 通用输出 0 的 x / y
            Ldc(8, 0, 0x410, 5), Stg32(4, 8, 0x40),                            // c0 的 GS 存储槽 0
            Out(1), Out(2), EXIT });
        var ctl = new byte[0x880]; ctl[0x10] = 4;
        return (code, ctl);
    }

    // ⑭ 窗口读回夹具的 VS：R0:R1 = c0+0x110 的存储缓冲 0 基址（游戏原始地址），R2 = c3[0]；R4 = [基址+0x20]；[基址+0x40] = R4；[基址+0] = R2
    static (byte[] Code, byte[] Ctl) WindowFixture()
    {
        const uint store = (1u << 16) | (1u << 26);   // SPH DoesGlobalStore / DoesLoadOrStore
        var code = Bundles(Sph(1 | (3 << 5) | (1 << 10) | store, -1), new[] {
            Ldc(0, 0, 0x110, 5), Ldc(2, 3, 0, 4), Ldg32(4, 0, 0x20), Stg32(4, 0, 0x40), Stg32(2, 0, 0), EXIT });
        var ctl = new byte[0x880]; ctl[0x10] = 21;
        return (code, ctl);
    }

    // ⑭ 片元阶段：存储缓冲 0 = c0+0x510、1 = c0+0x520，用户常量缓冲 0 首字 = c3[0]
    //   [B0+0x40] = [B0+0x20]（32 位）；[B0+0x80..0x8f] = [B0+0x30..0x3f]（128 位）；[B0+0] = c3[0]；[B1+0x20] = [B1+0x10]（第二个存储缓冲）；最后写出常量颜色
    static (byte[] Code, byte[] Ctl) WindowFixturePs()
    {
        const uint store = (1u << 16) | (1u << 26);
        var code = Bundles(Sph(2 | (3 << 5) | (5 << 10) | store, 15), new[] {
            Ldc(0, 0, 0x510, 5), Ldc(14, 0, 0x520, 5), Ldc(2, 3, 0, 4),
            Ldg32(4, 0, 0x20), Stg32(4, 0, 0x40),
            Ldg128(8, 0, 0x30), Stg128(8, 0, 0x80),
            Stg32(2, 0, 0),
            Ldg32(5, 14, 0x10), Stg32(5, 14, 0x20),
            Mov32i(0, 0x3f800000), Mov32i(1, 0x3f000000), Mov32i(2, 0), Mov32i(3, 0x3f800000), EXIT });
        var ctl = new byte[0x880]; ctl[0x10] = 22;
        return (code, ctl);
    }

    // ⑭ 计算阶段：存储缓冲 0 = c0+0x310。[B+0x40] = [B+0x20]；[B+0x80..0x8f] = [B+0x30..0x3f]（128 位）；[B+0x90] 原子加 7，旧值存 [B+0xa0]；[B+0] = c3[0]
    static (byte[] Code, byte[] Ctl) WindowFixtureCs()
    {
        var head = new byte[0x100]; BitConverter.TryWriteBytes(head.AsSpan(0), 0x12345679u);
        var code = Bundles(head, new[] {
            Ldc(0, 0, 0x310, 5), Ldc(3, 3, 0, 4),
            Ldg32(2, 0, 0x20), Stg32(2, 0, 0x40),
            Ldg128(8, 0, 0x30), Stg128(8, 0, 0x80),
            Mov32i(5, 7), AtomAdd32(6, 0, 5, 0x90), Stg32(6, 0, 0xa0),
            Stg32(3, 0, 0), EXIT });
        var ctl = new byte[0x880]; ctl[0x10] = 31;
        return (code, ctl);
    }

    // 一个几何调用只写存储缓冲，故意不发顶点，读回不依赖光栅覆盖。
    static (byte[] Code, byte[] Ctl) WindowFixtureGs()
    {
        const uint store = (1u << 16) | (1u << 26);
        var h = Sph(1u | (3u << 5) | (4u << 10) | store, -1);
        BitConverter.TryWriteBytes(h.AsSpan(0x38), 1u << 24);
        BitConverter.TryWriteBytes(h.AsSpan(0x3c), 7u << 24);
        BitConverter.TryWriteBytes(h.AsSpan(0x40), 3u);
        var code = Bundles(h, new[] {
            Ldc(0, 0, 0x410, 5), Ldc(2, 3, 0, 4), Ldg32(4, 0, 0x20),
            Stg32(4, 0, 0x40), Ldg128(8, 0, 0x30), Stg128(8, 0, 0x80), Stg32(2, 0, 0), EXIT });
        var ctl = new byte[0x880]; ctl[0x10] = 23;
        return (code, ctl);
    }

    static (string Stage, byte[] Code, byte[] Ctl)[] Fixtures()
    {
        const uint store = (1u << 16) | (1u << 26);   // SPH DoesGlobalStore / DoesLoadOrStore
        var vs = Bundles(Sph(1 | (3 << 5) | (1 << 10) | store, -1), new[] {
            Ldc(0, 0, 0x110, 5), Ldc(2, 3, 0, 4), Stg32(2, 0, 0), EXIT });                       // c0+0x110 = 顶点阶段存储缓冲 0；c3 = 常量缓冲 0
        var ps = Bundles(Sph(2 | (3 << 5) | (5 << 10), 15), new[] {
            Mov32i(0, 0x3f000000), Mov32i(1, 0x3f000000), Texs2D(0, 0, 1, 8), Ldc(1, 3, 0, 4), Mov32i(2, 0), Mov32i(3, 0x3f800000), EXIT });
        var csHead = new byte[0x100]; BitConverter.TryWriteBytes(csHead.AsSpan(0), 0x12345679u);
        var cs = Bundles(csHead, new[] {
            Ldc(0, 0, 0x310, 5), Ldg32(2, 0, 0), Ldc(3, 3, 0, 4), Stg32(3, 0, 4), Stg32(2, 0, 8), EXIT });   // c0+0x310 = 计算阶段存储缓冲 0
        (string, byte[], byte[]) F(string st, byte[] code, byte mark) { var ctl = new byte[0x880]; ctl[0x10] = mark; return (st, code, ctl); }
        return new[] { F("vs", vs, 1), F("ps", ps, 2), F("cs", cs, 3) };
    }

    // ---- 独立的 SPIR-V 读取：资源变量名 → (DescriptorSet, Binding, 入口是否取用) ----
    static Dictionary<string, (uint Set, uint Binding, bool Used)> Resources(byte[] spv)
    {
        var w = new uint[spv.Length / 4]; Buffer.BlockCopy(spv, 0, w, 0, w.Length * 4);
        var names = new Dictionary<uint, string>(); var set = new Dictionary<uint, uint>(); var bind = new Dictionary<uint, uint>(); var vars = new Dictionary<uint, uint>();
        var touched = new HashSet<uint>();
        for (int i = 5; i < w.Length;)
        {
            int n = (int)(w[i] >> 16), op = (int)(w[i] & 0xffff);
            if (n == 0) throw new InvalidDataException("bad SPIR-V word count");
            if (op == 5) { var bytes = new List<byte>(); for (int k = i + 2; k < i + n; k++) bytes.AddRange(BitConverter.GetBytes(w[k])); int z = bytes.IndexOf(0); names[w[i + 1]] = System.Text.Encoding.UTF8.GetString(bytes.Take(z < 0 ? bytes.Count : z).ToArray()); }
            if (op == 71 && n >= 4 && w[i + 2] == 34) set[w[i + 1]] = w[i + 3];
            if (op == 71 && n >= 4 && w[i + 2] == 33) bind[w[i + 1]] = w[i + 3];
            if (op == 59 && n >= 4) vars[w[i + 2]] = w[i + 3];
            // 取用：OpLoad 指针、OpStore 指针、Op*AccessChain / OpArrayLength / OpImageTexelPointer 的基址
            if (op == 61 && n >= 4) touched.Add(w[i + 3]);
            if (op == 62 && n >= 3) touched.Add(w[i + 1]);
            if (op is 60 or 65 or 66 or 67 or 68 && n >= 4) touched.Add(w[i + 3]);
            i += n;
        }
        return vars.Where(v => v.Value is 0 or 2 or 12 && bind.ContainsKey(v.Key))
                   .ToDictionary(v => names.GetValueOrDefault(v.Key, "%" + v.Key), v => (set.GetValueOrDefault(v.Key, uint.MaxValue), bind[v.Key], touched.Contains(v.Key)));
    }

    // ---- 整池贴图读的指令形状：每个以整池贴图 / 采样器数组（名字含 _cb0_40000000）为基址的 OpAccessChain，前两条必须是
    //   OpExtInst GLSL.std.450 UMin（38）→ OpBitcast（124）且 Bitcast 读的就是这个 UMin、AccessChain 的下标就是这个 Bitcast。
    //   安卓出包预编库的整池特化（android/native/direct/libpack_texture_pool.h lp_pool_specialize）只认这一种形状，别的整段拒收退回现编。
    //   返回（整池访问个数, 不合形状的个数）
    static (int Pool, int Bad, string Seen) PoolAccessShape(byte[] spv)
    {
        var w = MemoryMarshal.Cast<byte, uint>(spv.AsSpan()).ToArray();
        var names = new Dictionary<uint, string>(); var at = new List<int>();
        for (int i = 5; i < w.Length;)
        {
            int n = (int)(w[i] >> 16), op = (int)(w[i] & 0xffff);
            if (n == 0) throw new InvalidDataException("bad SPIR-V word count");
            if (op == 5) { var bytes = new List<byte>(); for (int k = i + 2; k < i + n; k++) bytes.AddRange(BitConverter.GetBytes(w[k])); int z = bytes.IndexOf(0); names[w[i + 1]] = System.Text.Encoding.UTF8.GetString(bytes.Take(z < 0 ? bytes.Count : z).ToArray()); }
            at.Add(i); i += n;
        }
        int pool = 0, bad = 0; var seen = new List<string>();
        for (int j = 2; j < at.Count; j++)
        {
            int i = at[j];
            if ((w[i] & 0xffff) != 65 || (w[i] >> 16) < 5 || !names.GetValueOrDefault(w[i + 3], "").Contains("_cb0_40000000", StringComparison.Ordinal)) continue;
            pool++;
            int m = at[j - 2], c = at[j - 1];
            bool ok = (w[m] & 0xffff) == 12 && (w[m] >> 16) == 7 && w[m + 4] == 38 &&
                      (w[c] & 0xffff) == 124 && (w[c] >> 16) == 4 && w[c + 3] == w[m + 2] && w[i + 4] == w[c + 2];
            if (!ok) { bad++; seen.Add($"{names[w[i + 3]]}: op{w[m] & 0xffff}/{w[m] >> 16}w → op{w[c] & 0xffff}/{w[c] >> 16}w → AccessChain"); }
        }
        return (pool, bad, string.Join("；", seen));
    }

    static bool UsesStorageWindowMask(byte[] spv, uint id)
    {
        var words = MemoryMarshal.Cast<byte, uint>(spv.AsSpan());
        bool defaultMask = false;
        bool maskedAddress = false;
        var maskIds = new HashSet<uint> { id };
        for (int i = 5; i < words.Length;)
        {
            int count = (int)(words[i] >> 16);
            if (count == 0 || i + count > words.Length) throw new InvalidDataException("bad SPIR-V word count");
            int op = (int)(words[i] & 0xffff);
            if (op == 50 && count == 4 && words[i + 2] == id) // OpSpecConstant
                defaultMask = words[i + 3] == uint.MaxValue;
            if (op == 124 && count == 4 && maskIds.Contains(words[i + 3])) // OpBitcast
                maskIds.Add(words[i + 2]);
            if (op == 199 && count == 5 && (maskIds.Contains(words[i + 3]) || maskIds.Contains(words[i + 4]))) // OpBitwiseAnd
                maskedAddress = true;
            i += count;
        }
        return defaultMask && maskedAddress;
    }

    // 全部 OpTypeImage 的（dim, Sampled, Image Format 操作数）：OpTypeImage %id %采样类型 %dim %depth %arrayed %ms %sampled %format
    static List<(uint Dim, uint Sampled, uint Fmt)> ImageFormats(byte[] spv)
    {
        var w = new uint[spv.Length / 4]; Buffer.BlockCopy(spv, 0, w, 0, w.Length * 4);
        var list = new List<(uint, uint, uint)>();
        for (int i = 5; i < w.Length;)
        {
            int n = (int)(w[i] >> 16), op = (int)(w[i] & 0xffff);
            if (n == 0) throw new InvalidDataException("bad SPIR-V word count");
            if (op == 25 && n >= 9) list.Add((w[i + 3], w[i + 7], w[i + 8]));
            i += n;
        }
        return list;
    }

    // 阶段号（期望表，照卡面口径手写）：绑定号 = arg_id × 6 + 阶段号
    static readonly Dictionary<string, long> StageNoOf = new() { ["vs"] = 0, ["ps"] = 4, ["cs"] = 5 };

    // 有同名成员的：(set, binding) = (0, arg_id × 6 + 阶段号)；没有的：必须入口没取用、在 set 0、落在本阶段的模 6 槽且 binding / 6 大于全部 arg_id；全部绑定号互不相同
    static List<string> Mismatch(Dictionary<string, (uint Set, uint Binding, bool Used)> res, JsonArray bindings, long stageNo)
    {
        var aid = bindings.OfType<JsonObject>().ToDictionary(o => (string)o["msl_name"], o => (long)o["arg_id"]);
        long top = aid.Count == 0 ? -1 : aid.Values.Max();
        var bad = new List<string>();
        foreach (var (name, (s, b, used)) in res)
            if (aid.TryGetValue(name, out long id)) { if (s != 0 || b != id * 6 + stageNo) bad.Add($"{name}: (set {s}, binding {b}) ≠ (0, {id} × 6 + {stageNo})"); }
            else if (used) bad.Add($"{name}: 入口取用了，但 json 里没有同名成员");
            else if (s != 0 || b % 6 != stageNo || b / 6 <= top) bad.Add($"{name}: 没取用的变量应在 set 0、binding % 6 = {stageNo}、binding / 6 > {top}，实际 (set {s}, binding {b})");
        if (res.Values.Select(r => r.Binding).Distinct().Count() != res.Count) bad.Add("绑定号有重复");
        return bad;
    }

    // 第一个函数体的第一个 OpLabel 之后插一条 OpCopyObject %指针类型 %新 id %变量（新 id 取头里的 bound）
    static byte[] InjectCopy(byte[] spv, string varName)
    {
        var w = new uint[spv.Length / 4]; Buffer.BlockCopy(spv, 0, w, 0, w.Length * 4);
        var names = new Dictionary<uint, string>(); var vars = new Dictionary<uint, uint>(); int label = -1; bool inFn = false;
        for (int i = 5; i < w.Length;)
        {
            int n = (int)(w[i] >> 16), op = (int)(w[i] & 0xffff);
            if (op == 5) { var bytes = new List<byte>(); for (int k = i + 2; k < i + n; k++) bytes.AddRange(BitConverter.GetBytes(w[k])); int z = bytes.IndexOf(0); names[w[i + 1]] = System.Text.Encoding.UTF8.GetString(bytes.Take(z < 0 ? bytes.Count : z).ToArray()); }
            if (op == 59 && n >= 4) vars[w[i + 2]] = w[i + 1];
            if (op == 54) inFn = true;
            if (op == 248 && inFn && label < 0) label = i + n;
            i += n;
        }
        uint vid = names.First(kv => kv.Value == varName && vars.ContainsKey(kv.Key)).Key, id = w[3];
        var list = w.ToList(); list[3] = id + 1;
        list.InsertRange(label, new[] { (4u << 16) | 83, vars[vid], id, vid });
        var b = new byte[list.Count * 4]; Buffer.BlockCopy(list.ToArray(), 0, b, 0, b.Length);
        return b;
    }

    // ⑪ 用：往第一个函数体插一条 OpExtInst，它的指令号（字面量）恰好等于 varName 变量的 id——变量并没被引用，只是数值撞上
    static byte[] InjectExtInstLiteral(byte[] spv, string varName)
    {
        var w = new uint[spv.Length / 4]; Buffer.BlockCopy(spv, 0, w, 0, w.Length * 4);
        var names = new Dictionary<uint, string>(); var vars = new HashSet<uint>(); int label = -1; bool inFn = false; uint ext = 0;
        for (int i = 5; i < w.Length;)
        {
            int n = (int)(w[i] >> 16), op = (int)(w[i] & 0xffff);
            if (op == 5) { var bytes = new List<byte>(); for (int k = i + 2; k < i + n; k++) bytes.AddRange(BitConverter.GetBytes(w[k])); int z = bytes.IndexOf(0); names[w[i + 1]] = System.Text.Encoding.UTF8.GetString(bytes.Take(z < 0 ? bytes.Count : z).ToArray()); }
            if (op == 11 && ext == 0) ext = w[i + 1];   // OpExtInstImport
            if (op == 59 && n >= 4) vars.Add(w[i + 2]);
            if (op == 54) inFn = true;
            if (op == 248 && inFn && label < 0) label = i + n;
            i += n;
        }
        uint vid = names.First(kv => kv.Value == varName && vars.Contains(kv.Key)).Key, id = w[3];
        var list = w.ToList(); list[3] = id + 1;
        list.InsertRange(label, new[] { (6u << 16) | 12, 1u, id, ext == 0 ? 1u : ext, vid, 1u });   // 类型 / 操作数随便给：这里只看 BindToArgIds 怎么解析
        var b = new byte[list.Count * 4]; Buffer.BlockCopy(list.ToArray(), 0, b, 0, b.Length);
        return b;
    }

    static int bad;
    static void Check(string what, bool ok, string detail = "")
    {
        Console.WriteLine((ok ? "✓ " : "✗ ") + what + (ok || detail.Length == 0 ? "" : "：" + detail));
        if (!ok) bad = 1;
    }

    static void CheckHmmaVectorLoads(string val, string root)
    {
        // Synthetic Ampere program: load eight fragment words from c0, run
        // HMMA.16816.F16, then store both packed destination registers.
        byte[] code = new byte[0x100];
        for (int i = 0; i < 8; i++)
        {
            BitConverter.TryWriteBytes(code.AsSpan(i * 16), 0x00c00000ff047a02UL | (ulong)i << 16 | (ulong)i << 40);
            BitConverter.TryWriteBytes(code.AsSpan(i * 16 + 8), 0x000fc20000000f00UL);
        }
        ulong[] tail =
        [
            0x000000080400723cUL, 0x000fc2000000080aUL,
            0x00000400ff0c7b82UL, 0x000fc20000000a00UL,
            0x000000000c007386UL, 0x000fc20000000900UL,
            0x000004010c007386UL, 0x000fc20000000900UL,
            0x000000000000794dUL, 0x000fc20003800000UL,
        ];
        for (int i = 0; i < tail.Length; i++)
            BitConverter.TryWriteBytes(code.AsSpan(0x80 + i * 8), tail[i]);

        byte[] ctl = new byte[0x880];
        BitConverter.TryWriteBytes(ctl.AsSpan(0x00), 0x98761234u);
        BitConverter.TryWriteBytes(ctl.AsSpan(0x04), 0xc9);
        foreach (int offset in new[] { 0x38, 0x40, 0x44 })
            BitConverter.TryWriteBytes(ctl.AsSpan(offset), code.Length);
        ctl[0x56] = 5;
        ctl[0xb2] = 1;
        ctl[0xba] = 0x20;
        ctl[0x748] = 128;
        ctl[0x74c] = 1;
        ctl[0x750] = 1;

        var (_, spirv, _, _) = DshCompiler.TranslateForVulkan("cs", code, ctl);
        var (_, baseline, _, _) = DshCompiler.TranslateForVulkan("cs", code, ctl, orderedHmma: false);

        static (int RowLoads, int Barriers, int Fmas) Inspect(byte[] bytes)
        {
            uint[] words = new uint[bytes.Length / 4];
            Buffer.BlockCopy(bytes, 0, words, 0, bytes.Length);
            HashSet<uint> unsignedTypes = [], rowTypes = [];
            int rowLoads = 0, barriers = 0, fmas = 0;
            for (int i = 5; i < words.Length; i += (int)(words[i] >> 16))
            {
                uint op = words[i] & 0xffff;
                if (op == 21 && words[i + 2] == 32 && words[i + 3] == 0) unsignedTypes.Add(words[i + 1]);
                if (op == 23 && words[i + 3] == 4 && unsignedTypes.Contains(words[i + 2])) rowTypes.Add(words[i + 1]);
                if (op == 61 && rowTypes.Contains(words[i + 1])) rowLoads++; // OpLoad uvec4
                if (op == 224) barriers++;                                    // OpControlBarrier
                if (op == 12 && words[i + 4] == 50) fmas++;                   // GLSL.std.450 Fma
            }
            return (rowLoads, barriers, fmas);
        }

        var before = Inspect(baseline);
        var after = Inspect(spirv);
        Check("HMMA: original lowering loads scalar fragments",
              before == (0, 2, 64), $"vector loads/barriers/FMA={before}");
        Check("HMMA: eight four-word loads, two barriers and 64 ordered FP32 FMAs",
              after == (8, 2, 64), $"vector loads/barriers/FMA={after}");

        string path = Path.Combine(root, "hmma-vector.spv");
        File.WriteAllBytes(path, spirv);
        File.WriteAllBytes(Path.Combine(root, "hmma-original.spv"), baseline);
        var start = new ProcessStartInfo(val) { RedirectStandardError = true };
        foreach (string arg in new[] { "--target-env", "vulkan1.1", path }) start.ArgumentList.Add(arg);
        using var process = Process.Start(start);
        string error = process.StandardError.ReadToEnd();
        process.WaitForExit();
        Check("HMMA: Vulkan 1.1 SPIR-V validation", process.ExitCode == 0, error.Trim());
    }

    static (int Native, int Barriers) WarpFacts(byte[] spv, int size = 0, int threads = 0, int output = 0, List<uint> groups = null)
    {
        var w = MemoryMarshal.Cast<byte, uint>(spv.AsSpan());
        var constants = new Dictionary<uint, uint>();
        int native = 0, barriers = 0;
        var arrays = new HashSet<uint>(); var pointers = new HashSet<uint>(); var stages = new HashSet<uint>();
        var targets = new HashSet<uint>();
        bool compute = false, local = false, stored = false;
        for (int i = 5; i < w.Length; i += (int)(w[i] >> 16))
        {
            uint op = w[i] & 0xffff;
            if (w[i] >> 16 == 0) throw new InvalidDataException("bad SPIR-V word count");
            if (op == 15) compute = w[i + 1] == 5;
            if (op == 16 && w[i + 2] == 17) local = w[i + 3] == threads && w[i + 4] == 1 && w[i + 5] == 1;
            if (op == 43) constants[w[i + 2]] = w[i + 3];
            if (op == 28 && constants.GetValueOrDefault(w[i + 3]) * 4 == size) arrays.Add(w[i + 1]);
            if (op == 32 && w[i + 2] == 4 && arrays.Contains(w[i + 3])) pointers.Add(w[i + 1]);
            if (op == 59 && pointers.Contains(w[i + 1])) stages.Add(w[i + 2]);
            if (op == 65 && stages.Contains(w[i + 3]) && constants.GetValueOrDefault(w[i + 4]) * 4 == output + 16) targets.Add(w[i + 2]);
            if (op == 62 && targets.Contains(w[i + 1])) stored = true;
            if (op is >= 333 and <= 366)
            {
                native++;
                if (constants.GetValueOrDefault(w[i + 3]) != 3) throw new InvalidDataException("non-subgroup scope");
                groups?.Add(op);
            }
            if (op == 71 && w[i + 2] == 11 && w[i + 3] is >= 36 and <= 41 or >= 4416 and <= 4420) native++;
            if (op == 224)
            {
                if (constants[w[i + 1]] == 2) barriers++;
                else native++;
            }
        }
        if (size > 0) Check($"mesh GLCompute {threads}×1×1，阶段数组 {size} 字节，写入输出区 +16", compute && local && stored);
        return (native, barriers);
    }

    // 基于过了 spirv-val 的 MATCH 模块，每次只改重译结果，验证两遍的开关、反射和拒绝边界。
    static void CheckMeshRetry(byte[] spv)
    {
        var w = MemoryMarshal.Cast<byte, uint>(spv).ToArray();
        int shuffle = 0, ballot = 0, builtin = 0, shuffleCap = 0;
        var constants = new Dictionary<uint, int>();
        uint workgroup = 0, lane = 0;
        for (int i = 5; i < w.Length; i += (int)(w[i] >> 16))
        {
            uint op = w[i] & 0xffff;
            if (op == 17 && w[i + 1] == 65) shuffleCap = i;
            if (op == 43)
            {
                constants[w[i + 2]] = i;
                if (w[i + 3] == 2) workgroup = w[i + 2];
            }
            if (op == 71 && w[i + 2] == 11 && w[i + 3] == 41) builtin = i;
            if (op == 61 && builtin != 0 && w[i + 3] == w[builtin + 1]) lane = w[i + 2];
            if (op == 339) ballot = i;
            if (op == 345) shuffle = i;
        }
        if (shuffle == 0 || ballot == 0 || lane == 0 || workgroup == 0 || shuffleCap == 0)
            throw new InvalidDataException("missing MATCH operands");
        uint subgroup = w[shuffle + 3];
        bool Accept(int at, params uint[] patch)
        {
            byte[] candidate = spv.ToArray();
            patch.AsSpan().CopyTo(MemoryMarshal.Cast<byte, uint>(candidate.AsSpan())[at..]);
            var modes = new List<bool>();
            var res = new JsonObject();
            bool initial = TranslatorContext.S2AWarp32Emulate;
            try
            {
                var result = DshVk.MeshTranslation("ms", () =>
                {
                    modes.Add(TranslatorContext.S2AWarp32Emulate);
                    return modes.Count == 1 ? (spv, null) : (candidate, res);
                });
                if (result.Spv != candidate || result.Res != res) throw new InvalidDataException("stale translation");
                return true;
            }
            catch (DshError e) when (e.Status == "mesh stage failed" && e.Detail.Contains("subgroup")) { return false; }
            finally
            {
                if (!modes.SequenceEqual(new[] { true, false }) || TranslatorContext.S2AWarp32Emulate != initial)
                    throw new InvalidOperationException("wrong warp retry or restore");
            }
        }
        Check("原生残留只重译一次，SPIR-V 和反射均来自第二遍", Accept(shuffle, w[shuffle]));
        var denied = Enumerable.Range(333, 34).Except(new[] { 334, 335, 336, 339, 345 });
        Check("拒绝其余 29 个子组操作（含 Broadcast、BroadcastFirst、IAdd）",
            denied.All(op => !Accept(shuffle, (6u << 16) | (uint)op)) && !Accept(ballot, (5u << 16) | 338));
        Check("拒绝扩展子组操作和缺少 Shuffle 能力的模块",
            new uint[] { 4431, 5110, 5111, 5296 }.All(op => !Accept(shuffle, (6u << 16) | op)) && !Accept(shuffleCap + 1, 61));
        Check("拒绝非 Subgroup、动态执行范围和默认值 3 的特化常量",
            !Accept(shuffle + 3, workgroup) && !Accept(ballot + 3, lane) && !Accept(constants[subgroup], (4u << 16) | 50));
        Check("子组 BuiltIn 只允许 Size、LocalInvocationId 和五种掩码",
            new uint[] { 36, 41, 4416, 4417, 4418, 4419, 4420 }.All(id => Accept(builtin + 3, id)) &&
            new uint[] { 37, 38, 39, 40 }.All(id => !Accept(builtin + 3, id)));
        // 用一条 4 字的 OpControlBarrier 和两条 OpNop 补齐原 Shuffle 的 6 字。
        bool Barrier(uint exec, uint memory) => Accept(shuffle, (4u << 16) | 224, exec, memory, workgroup, 1u << 16, 1u << 16);
        Check("只允许工作组执行屏障，内存范围也不能是 Subgroup",
            Barrier(workgroup, workgroup) && !Barrier(subgroup, workgroup) && !Barrier(workgroup, subgroup));
        bool before = TranslatorContext.S2AWarp32Emulate;
        int calls = 0;
        try
        {
            DshVk.MeshTranslation("ms", () => { calls++; throw new NotSupportedException("unrelated"); });
            Check("无关异常原样传播", false);
        }
        catch (NotSupportedException e)
        {
            Check("无关异常不重试并恢复开关", calls == 1 && e.Message == "unrelated" && TranslatorContext.S2AWarp32Emulate == before);
        }
    }

    static void CheckMesh(string root, string tables, string val)
    {
        string dir = Path.Combine(root, "mesh");
        bool original = TranslatorContext.S2AWarp32Emulate;
        try
        {
            TranslatorContext.S2AWarp32Emulate = false;
            foreach (var (stage, task, prim, own, layout, size) in new[]
            {
                ("ts", false, false, false, "[0,16,64,97]", 100),
                ("ms", true, true, false, "[0,16,64,2112]", 2144),
                ("ms", true, false, false, "[0,16,64,1600]", 1632),
                ("ms", false, false, false, "[0,16,16,1552]", 1584),
                ("ms", false, true, true, "[0,16,16,2064]", 2096),
            })
            {
                bool textures = task && prim;
                int threads = task ? 64 : 32, output = stage == "ts" || task ? 64 : 16;
                var (code, ctl) = MeshFixture.Make(stage, task, prim, own, textures: textures);
                string key = MeshFixture.Key(code, ctl);
                if (!own)
                {
                    var full = new byte[0x880]; ctl.CopyTo(full, 0);
                    var raw = DshCompiler.TranslateForVulkan(stage, code, full, root);
                    Check($"{stage} 负对照：原始译文确有子组指令", WarpFacts(raw.Spv).Native > 0);
                }
                try { DshVk.CompileWithSpv(key, stage, code, ctl, dir, null, tables, false, root); }
                catch (DshError ex) { Check($"{stage} 出库", false, ex.Message); continue; }
                var json = JsonNode.Parse(File.ReadAllText(Path.Combine(dir, key + "_b.json")));
                var mesh = json["mesh"];
                var bindings = json["bindings"].AsArray();
                string path = Path.Combine(dir, key + "_b.spv");
                byte[] spv = File.ReadAllBytes(path);
                var (native, barriers) = WarpFacts(spv, size, threads, output);
                Check($"{stage} task={task} prim={prim} own_shared={own} 的全部阶段元数据",
                    (string)json["stage"] == stage && (string)json["dm_ctl"] == key && (string)mesh?["kind"] == stage &&
                    (int?)mesh["threads"] == threads && (int?)mesh["payload"] == (stage == "ts" || task ? 33 : 0) &&
                    (bool?)mesh["has_task"] == task && (bool?)mesh["own_shared"] == own &&
                    (int?)mesh["max_v"] == (stage == "ms" ? 33 : 0) && (int?)mesh["max_p"] == (stage == "ms" ? 9 : 0) &&
                    mesh["stage_memory"]?.ToJsonString() == layout && (int?)mesh["stage_memory_size"] == size &&
                    mesh["vertex"]?.ToJsonString() == (stage == "ms" ? "[[null,0],[null,1],[null,2],[null,3],[0,0],[1,2]]" : "[]") &&
                    mesh["primitive"]?.ToJsonString() == (prim ? "[[2,1],[3,3]]" : "[]"), mesh?.ToJsonString() ?? "缺 mesh");
                bool Has(string kind, int slot) => bindings.Any(b => (string)b["kind"] == kind && (int?)b["reg"] == slot);
                Check($"{stage} c0+{(stage == "ts" ? "0x670" : "0x770")} → sbuf 0，set=0，binding=arg_id×6+5",
                    Has("sbuf", 0) && Mismatch(Resources(spv), bindings, 5).Count == 0 && UsesStorageWindowMask(spv, (uint?)json["ssbo_window_mask"] ?? 0), bindings.ToJsonString());
                if (textures) Check("ms c2 组合、分离、采样器、图像槽", Has("tex", 1) && Has("tex", 130) && Has("samp", 1) && Has("img", 2), bindings.ToJsonString());
                Check($"{stage} 原生子组 {native}、工作组屏障 {barriers}、全局开关复原", native == 0 && barriers > 0 && !TranslatorContext.S2AWarp32Emulate);
                Validate(path);
                // XGS1 容器本身不能交给 spirv-val；按 8 字头、每描述符 8 字、c1 字节数取出计算模块。
                byte[] xgs = DshVk.CompileMeshXgs(key, stage, code, ctl, root);
                File.WriteAllBytes(Path.Combine(dir, key + ".xgs"), xgs);
                int Field(int word) => BitConverter.ToInt32(xgs, word * 4);
                bool Source(int source, int slot, int sampler = -1) => Enumerable.Range(1, Field(3)).Any(i =>
                    Field(i * 8 + 4) == source && Field(i * 8 + 5) == slot && Field(i * 8 + 6) == sampler && Field(i * 8) % 6 == 5);
                Check($"{stage} XGS1 计算头与 c0/c2 描述符", Field(0) == 0x31534758 && Field(1) == 1 && Field(2) == 5 &&
                    Field(4) == 0 && Field(7) == 0 && Source(3, 0) && (!textures || Source(7, 1) && Source(7, 130, 1) && Source(8, 2)));
                int start = 32 + 32 * Field(3) + Field(5);
                byte[] kernel = xgs[start..];
                Check($"{stage} XGS1 长度与独立子组模拟", kernel.Length == Field(6) && WarpFacts(kernel, size, threads, output) is (0, > 0));
                string kernelPath = Path.Combine(dir, key + ".xgs.spv");
                File.WriteAllBytes(kernelPath, kernel);
                Validate(kernelPath);
                if (!own)
                {
                    var full = new byte[0x880]; ctl.CopyTo(full, 0);
                    Check($"{stage} 短控制段和 TranslateForVulkan 入口的 XGS1 逐字节一致",
                        DshVk.CompileMeshXgs(key, stage, code, full, root).AsSpan().SequenceEqual(xgs));
                }
            }
            void Validate(string path)
            {
                using var p = Process.Start(new ProcessStartInfo(val) { ArgumentList = { "--target-env", "vulkan1.1", path }, RedirectStandardError = true });
                string err = p.StandardError.ReadToEnd(); p.WaitForExit();
                Check(Path.GetFileName(path) + " spirv-val vulkan1.1", p.ExitCode == 0, err);
            }
            // 把 TS 的 c0 表换成 MS 的首项：两个入口都应报告槽解不出。
            {
                var (code, ctl) = MeshFixture.Make("ts");
                BitConverter.TryWriteBytes(code.AsSpan(0xb0), 0xff087b82UL | (0x770UL << 38));
                string key = MeshFixture.Key(code, ctl);
                bool Reject(Action run)
                {
                    try { run(); return false; }
                    catch (DshError e) { return e.Status == "export failed"; }
                }
                Check("TS 不接受 MS 的 c0 存储表", Reject(() => DshVk.CompileWithSpv(key, "ts", code, ctl, dir, null, tables, false, root))
                    && Reject(() => DshVk.CompileMeshXgs(key, "ts", code, ctl, root)));
            }
            // 只写阶段输出，不引入存储窗口。独立调用翻译器，按相同绑定约定比较整个模块。
            foreach (string stage in new[] { "ts", "ms" })
            foreach (var warp in new[] { MeshFixture.Warp.None, MeshFixture.Warp.Vote })
            {
                var (code, ctl) = MeshFixture.Make(stage, warp: warp, outputOnly: true);
                string key = MeshFixture.Key(code, ctl);
                var full = new byte[0x880]; ctl.CopyTo(full, 0);
                TranslatorContext.S2AWarp32Emulate = true;
                byte[] raw = DshCompiler.TranslateForVulkan(stage, code, full, root).Spv;
                TranslatorContext.S2AWarp32Emulate = false;
                DshVk.CompileWithSpv(key, stage, code, ctl, dir, null, tables, false, root);
                string path = Path.Combine(dir, key + "_b.spv");
                var spv = File.ReadAllBytes(path);
                Check($"{stage} {warp} 和开启模拟的首译逐字节一致，无原生子组操作",
                    WarpFacts(spv).Native == 0 && spv.AsSpan().SequenceEqual(DshVk.BindToArgIds(raw, new JsonArray(), stage)));
                Validate(path);
            }
            foreach (var (stage, warp) in new[] { ("ts", MeshFixture.Warp.DivergentVote), ("ms", MeshFixture.Warp.DivergentMatch) })
            {
                var (code, ctl) = MeshFixture.Make(stage, warp: warp);
                string key = MeshFixture.Key(code, ctl);
                var full = new byte[0x880]; ctl.CopyTo(full, 0);
                TranslatorContext.S2AWarp32Emulate = true;
                bool match = warp == MeshFixture.Warp.DivergentMatch;
                try
                {
                    var raw = DshCompiler.TranslateForVulkan(stage, code, full, root);
                    Check($"{warp} 首译留下原生子组操作", !match && WarpFacts(raw.Spv).Native > 0);
                }
                catch (DshError e)
                {
                    Check($"{warp} 首译触发 16 道发散异常", match && e.Status == "translation failed" &&
                        e.Detail.Contains("host subgroup of 16 lanes") && e.Detail.Contains("divergent control flow"), e.Message);
                }
                foreach (bool initial in new[] { false, true })
                {
                    TranslatorContext.S2AWarp32Emulate = initial;
                    try
                    {
                        DshVk.CompileWithSpv(key, stage, code, ctl, dir, null, tables, false, root);
                        string path = Path.Combine(dir, key + "_b.spv");
                        var groups = new List<uint>();
                        var spv = File.ReadAllBytes(path);
                        var facts = WarpFacts(spv, groups: groups);
                        uint[] expected = match ? [339, .. Enumerable.Repeat(345u, 32)] : [334, 335, 336, 339];
                        Check($"{warp} 原生重译只含 {(match ? "Ballot + 32×Shuffle" : "All / Any / AllEqual / Ballot")}，恢复开关 {initial}",
                            facts.Barriers == 0 && groups.SequenceEqual(expected) && TranslatorContext.S2AWarp32Emulate == initial, string.Join(",", groups));
                        Validate(path);
                        if (match && initial) CheckMeshRetry(spv);
                        var xgs = DshVk.CompileMeshXgs(key, stage, code, ctl, root);
                        Check($"{warp} 短控制段和完整控制段的 XGS1 一致，恢复开关 {initial}",
                            xgs.AsSpan().SequenceEqual(DshVk.CompileMeshXgs(key, stage, code, full, root)) && TranslatorContext.S2AWarp32Emulate == initial);
                        if (initial)
                        {
                            string kernelPath = Path.Combine(dir, key + ".xgs.spv");
                            File.WriteAllBytes(kernelPath, xgs[^BitConverter.ToInt32(xgs, 6 * 4)..]);
                            Validate(kernelPath);
                        }
                    }
                    catch (DshError e) { Check($"{stage} {warp} 原生重译，初值 {initial}", false, e.Message); }
                }
            }
        }
        finally { TranslatorContext.S2AWarp32Emulate = original; }
    }

    static int Main(string[] args)
    {
        if (!((args.Length == 5 || (args.Length == 7 && args[5] == "--emit")) && args[3] == "--dsx")) { Console.Error.WriteLine("用法：dsh_vk_test <spirv-cross> <spirv-val> <工作目录> --dsx <libdsx> [--emit <目录>]"); return 2; }
        string val = args[1], root = args[2], tables = Path.Combine(root, "tables"), outDir = Path.Combine(root, "out"), dsx = args[4];
        NativeLibrary.SetDllImportResolver(typeof(NxgalSpvCross).Assembly, (name, asm, path) => name == "dsx" ? NativeLibrary.Load(dsx) : IntPtr.Zero);
        Directory.CreateDirectory(tables); Directory.CreateDirectory(outDir);
        File.WriteAllText(Path.Combine(tables, "shader_facts.tsv"), ""); File.WriteAllText(Path.Combine(tables, "shader_pairs.tsv"), "");
        CheckHmmaVectorLoads(val, root);
        var xc = new CliSpvCross(args[0], root);
        var keys = new List<(string Key, string Stage, byte[] Code, byte[] Ctl)>();
        foreach (var (stage, code, ctl) in Fixtures())
        {
            string key = Convert.ToHexStringLower(SHA256.HashData(ctl.AsSpan(0, 0x880)))[..16];
            Console.WriteLine($"{stage} {key}: {string.Join(" ", DshVk.CompileWithSpv(key, stage, code, ctl, outDir, xc, tables, true, root))}");
            keys.Add((key, stage, code, ctl));
        }

        // ① 键集合
        var jsonKeys = Directory.GetFiles(outDir, "*_b.json").Select(p => Path.GetFileName(p)[..^7]).OrderBy(k => k).ToList();
        var spvKeys = Directory.GetFiles(outDir, "*_b.spv").Select(p => Path.GetFileName(p)[..^6]).OrderBy(k => k).ToList();
        Check($"① _b.spv 键集合 = _b.json 键集合（{spvKeys.Count} 个）", jsonKeys.SequenceEqual(spvKeys) && spvKeys.Count == keys.Count, string.Join(",", jsonKeys) + " / " + string.Join(",", spvKeys));

        int rawDiff = 0;
        var perStage = new Dictionary<string, (Dictionary<string, (uint Set, uint Binding, bool Used)> Res, JsonArray Bindings)>();
        foreach (var (key, stage, code, ctl) in keys)
        {
            var metadata = JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, key + "_b.json")));
            var bindings = metadata["bindings"].AsArray();
            string spvPath = Path.Combine(outDir, key + "_b.spv");
            byte[] spv = File.ReadAllBytes(spvPath);
            var res = Resources(spv);
            var mm = Mismatch(res, bindings, StageNoOf[stage]);
            perStage[stage] = (res, bindings);
            Check($"② {stage} 每个资源变量 (set, binding) = (0, arg_id × 6 + {StageNoOf[stage]})：{string.Join(" ", res.Select(r => r.Key + "=" + r.Value.Binding))}", res.Count > 0 && mm.Count == 0, string.Join("；", mm));
            if (stage == "ps")
            {
                var tex = bindings.OfType<JsonObject>().FirstOrDefault(o => (string)o["kind"] == "tex");
                var smp = tex == null ? null : bindings.OfType<JsonObject>().FirstOrDefault(o => (string)o["msl_name"] == (string)tex["msl_name"] + "Smplr");
                Check("② ps 组合纹理变量的 binding = texture 成员的 arg_id × 6 + 4（≠ …Smplr 的）",
                    tex != null && smp != null && (long)tex["arg_id"] != (long)smp["arg_id"] && res.TryGetValue((string)tex["msl_name"], out var t) && t.Binding == (long)tex["arg_id"] * 6 + 4,
                    tex == null ? "json 里没有 tex 成员" : smp == null ? "json 里没有 …Smplr 成员" : "");
            }
            var p = Process.Start(new ProcessStartInfo(val) { ArgumentList = { "--target-env", "vulkan1.1", spvPath }, RedirectStandardError = true, RedirectStandardOutput = true });
            string err = p.StandardError.ReadToEnd() + p.StandardOutput.ReadToEnd(); p.WaitForExit();
            Check($"③ {stage} spirv-val --target-env vulkan1.1", p.ExitCode == 0, err.Trim());

            var raw = DshCompiler.TranslateForVulkan(stage, code, ctl, root).Spv;   // 空表，现编路径，未改写绑定
            rawDiff += Mismatch(Resources(raw), bindings, StageNoOf[stage]).Count;

            if (stage == "vs")
            {
                uint mask = (uint?)metadata["ssbo_window_mask"] ?? 0;
                Check("顶点出包将驱动地址与可替换 SSBO 窗口掩码相与",
                    (int?)metadata["ssbo_window_abi"] == 1 && mask != 0 && UsesStorageWindowMask(spv, mask));
                Check("顶点的驱动常量段 c0 在绑定表中且入口取用",
                    bindings.OfType<JsonObject>().Any(o => (string)o["kind"] == "drvcb" && (int?)o["bank"] == 0 &&
                        res.TryGetValue((string)o["msl_name"], out var driver) && driver.Used));
            }
            if (stage == "ps")
                Check("不访问 SSBO 的片元仍声明窗口协议，无掩码", (int?)metadata["ssbo_window_abi"] == 1 &&
                    metadata["ssbo_window_mask"] == null);
            if (stage == "cs")
                Check("计算出包携带窗口合同：协议 1、掩码参与按位与、c0 绑定在表里且入口取用",
                    (int?)metadata["ssbo_window_abi"] == 1 && (uint?)metadata["ssbo_window_mask"] is uint cmask && cmask != 0 &&
                    UsesStorageWindowMask(spv, cmask) &&
                    bindings.OfType<JsonObject>().Any(o => (string)o["kind"] == "drvcb" && (int?)o["bank"] == 0 &&
                        res.TryGetValue((string)o["msl_name"], out var driver) && driver.Used));

            if (stage == "ps")
            {
                var name = res.Keys.First(n => bindings.OfType<JsonObject>().Any(o => (string)o["msl_name"] == n && (string)o["kind"] == "tex"));
                var drop = new JsonArray(bindings.OfType<JsonObject>().Where(o => (string)o["msl_name"] != name).Select(o => o.DeepClone()).ToArray());
                string why = null;
                try { DshVk.BindToArgIds(raw, drop, "ps"); } catch (DshError e) { why = e.Detail; }
                Check("⑤ json 删掉纹理成员 → BindToArgIds 报红", why != null && why.Contains(name), why ?? "没有报错");
                var moved = bindings.DeepClone().AsArray();
                var o0 = moved.OfType<JsonObject>().First(o => (string)o["msl_name"] == name);
                o0["arg_id"] = (long)o0["arg_id"] + 40;
                var shifted = Resources(DshVk.BindToArgIds(raw, moved, "ps"));
                Check("⑥ json 改纹理成员的 arg_id → 改写结果跟着变、对原 json 判不一致",
                    shifted[name].Binding == (long)o0["arg_id"] * 6 + 4 && Mismatch(shifted, bindings, 4).Count == 1);
                string why7 = null;
                try { DshVk.BindToArgIds(InjectCopy(raw, "support_buffer"), bindings, "ps"); } catch (DshError e) { why7 = e.Detail; }
                Check("⑦ json 里没有的 support_buffer 经 OpCopyObject 取用 → 报「用到了却没有成员」", why7 != null && why7.Contains("support_buffer") && why7.Contains("用到"), why7 ?? "没有报错（被挪到空号）");
                string why11 = null;
                try { DshVk.BindToArgIds(InjectExtInstLiteral(raw, "support_buffer"), bindings, "ps"); } catch (DshError e) { why11 = e.Detail; }
                Check("⑪ 函数体里 OpExtInst 的指令号字面量恰好等于 support_buffer 的 id（没被引用）→ 不报红、照旧挪到空号", why11 == null, why11 ?? "");
            }
        }
        Check($"④ 翻译器原样的 .spv 对不上 arg_id 的资源数 > 0（{rawDiff} 个）", rawDiff > 0);

        // ⑮ 安卓原生绑定约定（12-02）：出 Vulkan 产物不经 Metal——输出目录里没有 .metal；_b.json 不带 Metal 专属字段；
        //    bindings 的成员名 = .spv 入口用到的资源变量名，外加每个组合纹理变量的「名 + Smplr」采样器半边，一一对应（多一个少一个都不行）。
        //    反证：从 json 删掉一个变量的成员，同一判据判不一致（判据不会绿着失效）
        static List<string> NativeGap(Dictionary<string, (uint Set, uint Binding, bool Used)> res, JsonArray bindings)
        {
            var names = bindings.OfType<JsonObject>().Select(o => (string)o["msl_name"]).ToList();
            var want = res.Where(r => r.Value.Used).Select(r => r.Key).ToHashSet();
            var gap = new List<string>();
            foreach (var n in want) if (!names.Contains(n)) gap.Add("少 " + n);
            foreach (var n in names) if (!want.Contains(n) && !(n.EndsWith("Smplr", StringComparison.Ordinal) && want.Contains(n[..^5]))) gap.Add("多 " + n);
            if (names.Distinct().Count() != names.Count) gap.Add("成员重名");
            return gap;
        }
        Check($"⑮ 原生约定：输出目录里没有 .metal（{Directory.GetFiles(outDir, "*.metal").Length} 个）", Directory.GetFiles(outDir, "*.metal").Length == 0);
        foreach (var (key, stage, _, _) in keys)
        {
            var meta = JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, key + "_b.json"))).AsObject();
            string[] metalOnly = { "entry", "msl_entry_kind", "c1", "drv_reads", "raster", "vs_pad", "user_out", "user_in" };
            var leaked = metalOnly.Where(meta.ContainsKey).ToList();
            var (res, bindings) = perStage[stage];
            var gap = NativeGap(res, bindings);
            Check($"⑮ {stage} 原生约定：bindings 与 .spv 用到的资源变量一一对应、不带 Metal 字段（{bindings.Count} 个成员）", gap.Count == 0 && leaked.Count == 0, string.Join("；", gap.Concat(leaked.Select(f => "带了 " + f))));
            var cut = bindings.DeepClone().AsArray();
            var victim = cut.OfType<JsonObject>().FirstOrDefault(o => res.ContainsKey((string)o["msl_name"]));
            if (victim != null) cut.Remove(victim);
            Check($"⑮ {stage} 反证：json 删掉成员 {(string)victim?["msl_name"]} → 判不一致", victim != null && NativeGap(res, cut).Count > 0);
        }

        // ⑧ vs + ps 合进一个管线布局（安卓按 (set, binding) 合并）：期望值手算，arg_id 0 / 1 → vs 0 / 6、ps 4 / 10
        long BindOf(string st, long arg)
        {
            var (res, bindings) = perStage[st];
            var name = bindings.OfType<JsonObject>().Where(o => (long)o["arg_id"] == arg).Select(o => (string)o["msl_name"]).FirstOrDefault(res.ContainsKey);
            return name == null ? -1 : res[name].Binding;
        }
        // 片元取「有 .spv 变量」的头两个 arg_id（原生绑定约定按变量先后编号：组合纹理拆出的 …Smplr 半边也占一个 arg_id、却没有变量），期望照公式手算 arg_id × 6 + 4
        long[] psArgs = perStage["ps"].Bindings.OfType<JsonObject>().Where(o => perStage["ps"].Res.ContainsKey((string)o["msl_name"])).Select(o => (long)o["arg_id"]).OrderBy(v => v).Take(2).ToArray();
        long pa0 = psArgs.Length > 0 ? psArgs[0] : -1, pa1 = psArgs.Length > 1 ? psArgs[1] : -1;
        var merged = perStage["vs"].Res.Values.Concat(perStage["ps"].Res.Values).ToList();
        Check($"⑧ vs + ps 合并布局不撞号：vs arg_id 0 / 1 → {BindOf("vs", 0)} / {BindOf("vs", 1)}（期望 0 / 6），ps arg_id {pa0} / {pa1} → {BindOf("ps", pa0)} / {BindOf("ps", pa1)}（期望 {pa0 * 6 + 4} / {pa1 * 6 + 4}），{merged.Count} 个绑定号互不相同",
            BindOf("vs", 0) == 0 && BindOf("vs", 1) == 6 && psArgs.Length == 2 && BindOf("ps", pa0) == pa0 * 6 + 4 && BindOf("ps", pa1) == pa1 * 6 + 4
            && merged.All(r => r.Set == 0) && merged.Select(r => r.Binding).Distinct().Count() == merged.Count
            && perStage["vs"].Res.Values.All(r => r.Binding % 6 == 0) && perStage["ps"].Res.Values.All(r => r.Binding % 6 == 4));

        // ⑨ 出包模式：Compile 的产物在 PackFiles、不落盘；CompileWithSpv 从那里取 json，_b.spv 进 PackSpv
        var (pk, pst, pcode, pctl) = keys.First(k => k.Stage == "ps");
        string packDir = Path.Combine(root, "packout"), why9 = "";
        List<string> packed = null;
        DshCompiler.PackOut = true;
        try { packed = DshVk.CompileWithSpv(pk, pst, pcode, pctl, packDir, xc, tables, true, root); }
        catch (Exception e) { why9 = e.GetType().Name + ": " + e.Message; }
        finally { DshCompiler.PackOut = false; }
        byte[] inMem = DshVk.PackSpv?.GetValueOrDefault(pk + "_b.spv");
        Check("⑨ 出包模式（PackOut）：输出目录不建、json 取自 PackFiles、_b.spv 进 PackSpv 且与落盘那份逐字节相同",
            packed != null && packed.Contains(pk + "_b.spv") && !Directory.Exists(packDir) && DshCompiler.PackFiles?.ContainsKey(pk + "_b.json") == true
            && inMem != null && inMem.AsSpan().SequenceEqual(File.ReadAllBytes(Path.Combine(outDir, pk + "_b.spv"))), why9);

        // ⑬ 非缓冲存储图像的只读按位读：OpTypeImage 的 Image Format 按出库目标档案答（#1774 ② / #490275）。
        //   SULD.D.2D.B32 / B64 只读不写——目标档案有 shaderStorageImageReadWithoutFormat（imgload_raw=true）时声明 Unknown，
        //   与现编（DirectGpuAccessor 按设备真能力答）同口径；最低档案（缺省 false）声明具体格式，任何设备都合法。
        //   修前声明 R32Uint / R32G32Uint，安卓回放 image_view_format 按声明字节数与绑定视图比对 → 尺寸不合整笔 dispatch 被 skip
        //   （8E post_tonemap_update b56206eabdd3e4df / set_texture_alpha 6ee1fa73e2b1b220 同型实机证：compute_image_decl_format_size_mismatch 每帧一条，tonemap 不落 → 世界黑）。
        var imgHead = new byte[0x100]; BitConverter.TryWriteBytes(imgHead.AsSpan(0), 0x12345679u);
        foreach (var (shape, size, mark) in new[] { ("SULD.D.2D.B32（post_tonemap_update 形）", 4, (byte)9), ("SULD.D.2D.B64（set_texture_alpha 形）", 5, (byte)10) })
        {
            var ictl = new byte[0x880]; ictl[0x10] = mark;
            var icode = Bundles(imgHead, new[] { SuldD(4, 0, 1, 3, size), EXIT });
            var ifmts = ImageFormats(DshCompiler.TranslateForVulkan("cs", icode, ictl, root, imgLoadRaw: true).Spv);
            Check($"⑬ cs {shape}（目标档案 imgload_raw=true）：存储图像 OpTypeImage Format = Unknown（{ifmts.Count} 个声明）",
                ifmts.Count > 0 && ifmts.All(f => f.Fmt == 0),
                string.Join(",", ifmts.Select(f => $"dim{f.Dim} sampled{f.Sampled} fmt{f.Fmt}")));
            var ifmtsFloor = ImageFormats(DshCompiler.TranslateForVulkan("cs", icode, ictl, root).Spv);
            Check($"⑬ cs {shape}（最低档案缺省 imgload_raw=false）：OpTypeImage Format = 具体格式（{ifmtsFloor.Count} 个声明）",
                ifmtsFloor.Count > 0 && ifmtsFloor.All(f => f.Fmt != 0),
                string.Join(",", ifmtsFloor.Select(f => $"dim{f.Dim} sampled{f.Sampled} fmt{f.Fmt}")));
        }
        {
            // ⑬ 守卫：同槽位有写（ImageStore 用途并集）时照旧必须具体格式——Raw 放行只放松只读绑定，不能顺手把写绑定也放成 Unknown
            var ictl = new byte[0x880]; ictl[0x10] = 11;
            var icode = Bundles(imgHead, new[] { SuldD(4, 0, 1, 3, 4), SustD(4, 0, 1, 3, 4), EXIT });
            var ifmts = ImageFormats(DshCompiler.TranslateForVulkan("cs", icode, ictl, root, imgLoadRaw: true).Spv);
            Check($"⑬ cs 读写同槽（SULD.D + SUST.D.2D.B32，imgload_raw=true）：OpTypeImage Format 仍 = 具体格式（{ifmts.Count} 个声明）",
                ifmts.Count > 0 && ifmts.All(f => f.Fmt != 0),
                string.Join(",", ifmts.Select(f => $"dim{f.Dim} sampled{f.Sampled} fmt{f.Fmt}")));
        }

        // ⑩ 几何 / 曲面外壳 / 曲面域：不出 .spv，明确报红（在 Compile 之前）
        var (_, _, vcode, vctl) = keys.First(k => k.Stage == "vs");
        var refused = new List<string>();
        foreach (var st in new[] { "gs", "hs", "ds" })
        {
            try { DshVk.CompileWithSpv("refuse_" + st, st, vcode, vctl, Path.Combine(root, "refuse"), xc, tables, true, root); }
            catch (DshError) { refused.Add(st); }
        }
        Check($"⑩ gs / hs / ds 调 CompileWithSpv 报 DshError（{string.Join(" ", refused)}）", refused.Count == 3);

        // ⑫ 原生几何阶段：CompileGeometry 出点 / 线 / 三角三份
        var (gcode, gctl) = GeometryFixture(false);
        string gkey = Convert.ToHexStringLower(SHA256.HashData(gctl.AsSpan(0, 0x880)))[..16];
        Dictionary<string, byte[]> gfiles = null; string gwhy = "";
        try { gfiles = DshVk.CompileGeometry(gkey, gcode, gctl, xc, tables, true, root); }
        catch (Exception e) { gwhy = e is DshError de ? de.Status + ": " + de.Detail : e.GetType().Name + ": " + e.Message; }
        var gwant = new[] { 0, 1, 3 }.SelectMany(t => new[] { $"{gkey}_vg{t}.json", $"{gkey}_vg{t}.spv" }).OrderBy(n => n, StringComparer.Ordinal).ToList();
        Check($"⑫ CompileGeometry 出 6 个文件（_vg0 / _vg1 / _vg3 各 json + spv）", gfiles != null && gfiles.Keys.OrderBy(n => n, StringComparer.Ordinal).SequenceEqual(gwant),
            gfiles == null ? gwhy : string.Join(",", gfiles.Keys));
        var modeOf = new Dictionary<int, uint> { [0] = 19, [1] = 20, [3] = 22 };   // InputPoints / InputLines / Triangles
        foreach (int t in new[] { 0, 1, 3 })
        {
            if (gfiles == null || !gfiles.ContainsKey($"{gkey}_vg{t}.json")) break;
            var gj = JsonNode.Parse(gfiles[$"{gkey}_vg{t}.json"]).AsObject();
            var gb = gj["bindings"].AsArray();
            byte[] gspv = gfiles[$"{gkey}_vg{t}.spv"];
            uint gmask = (uint?)gj["ssbo_window_mask"] ?? 0;
            Check($"⑫ _vg{t} 的几何阶段有窗口合同且使用掩码",
                (int?)gj["ssbo_window_abi"] == 1 && gmask != 0 && UsesStorageWindowMask(gspv, gmask));
            var w = new uint[gspv.Length / 4]; Buffer.BlockCopy(gspv, 0, w, 0, w.Length * 4);
            uint model = uint.MaxValue; var modes = new List<uint>();
            for (int i = 5; i < w.Length;)
            {
                int n = (int)(w[i] >> 16), op = (int)(w[i] & 0xffff);
                if (n == 0) break;
                if (op == 15 && n >= 2) model = w[i + 1];             // OpEntryPoint：执行模型
                if (op == 16 && n >= 3) modes.Add(w[i + 2]);          // OpExecutionMode：模式
                i += n;
            }
            bool cb = gb.OfType<JsonObject>().Any(o => (string)o["kind"] == "cbuf" && (long?)o["reg"] == 0);
            bool tx = gb.OfType<JsonObject>().Any(o => (string)o["kind"] == "tex" && (long?)o["reg"] == 0);
            Check($"⑫ _vg{t}.json：stage gs、dm_ctl = 键、gs_input_topology = {t}、反射有 cbuf reg 0 与 tex reg 0",
                (string)gj["stage"] == "gs" && (string)gj["dm_ctl"] == gkey && (long?)gj["gs_input_topology"] == t && cb && tx, gj.ToJsonString());
            Check($"⑫ _vg{t}.spv：入口执行模型 Geometry（3）、输入图元模式 {modeOf[t]}", model == 3 && modes.Contains(modeOf[t]) && modes.Count(m => m is 19 or 20 or 21 or 22 or 23) == 1,
                $"model {model} modes {string.Join(",", modes)}");
            var gres = Resources(gspv);
            var gmm = Mismatch(gres, gb, 3);
            Check($"⑫ _vg{t}.spv 每个资源变量 (set, binding) = (0, arg_id × 6 + 3)：{string.Join(" ", gres.Select(r => r.Key + "=" + r.Value.Binding))}", gres.Count >= 2 && gmm.Count == 0, string.Join("；", gmm));
            Check($"⑫ 反证：_vg{t}.spv 按阶段号 4 判必不一致", Mismatch(gres, gb, 4).Count > 0);
            string gp = Path.Combine(root, $"gs_vg{t}.spv"); File.WriteAllBytes(gp, gspv);
            var vp = Process.Start(new ProcessStartInfo(val) { ArgumentList = { "--target-env", "vulkan1.1", gp }, RedirectStandardError = true, RedirectStandardOutput = true });
            string verr = vp.StandardError.ReadToEnd() + vp.StandardOutput.ReadToEnd(); vp.WaitForExit();
            Check($"⑫ _vg{t}.spv spirv-val --target-env vulkan1.1", vp.ExitCode == 0, verr.Trim());
        }
        var (pcode2, pctl2) = GeometryFixture(true);
        string pwhy = null;
        try { DshVk.CompileGeometry("pt" + gkey[2..], pcode2, pctl2, xc, tables, true, root); } catch (DshError e) { pwhy = e.Detail; }
        Check("⑫ 直通型几何头：GeometrySkip 给原因、CompileGeometry 报 DshError（离线不出，设备现编）",
            DshVk.GeometrySkip(pcode2, pctl2) is string sk && sk.Contains("passthrough") && pwhy != null && pwhy.Contains("passthrough") && DshVk.GeometrySkip(gcode, gctl) == null, pwhy ?? "没有报错");
        // ⑭ 窗口读回夹具料：给了 --emit 才出（android/tests/vk/standalone/libpack-ssbo-window.sh 在 lavapipe 上读回字节）
        if (args.Length == 7)
        {
            var (wcode, wctl) = WindowFixture();
            string wkey = Convert.ToHexStringLower(SHA256.HashData(wctl.AsSpan(0, 0x880)))[..16], emit = args[6];
            Directory.CreateDirectory(emit);
            DshVk.CompileWithSpv(wkey, "vs", wcode, wctl, emit, xc, tables, true, root);
            var wj = JsonNode.Parse(File.ReadAllText(Path.Combine(emit, wkey + "_b.json")));
            byte[] wspv = File.ReadAllBytes(Path.Combine(emit, wkey + "_b.spv"));
            uint wmask = (uint?)wj["ssbo_window_mask"] ?? 0;
            Check("⑭ 读回夹具 VS：窗口协议 1、有掩码且参与按位与",
                (int?)wj["ssbo_window_abi"] == 1 && wmask != 0 && UsesStorageWindowMask(wspv, wmask));
            File.WriteAllText(Path.Combine(emit, "window_vs.key"), wkey);
            var (wpcode, wpctl) = WindowFixturePs();
            string wpkey = Convert.ToHexStringLower(SHA256.HashData(wpctl.AsSpan(0, 0x880)))[..16];
            DshVk.CompileWithSpv(wpkey, "ps", wpcode, wpctl, emit, xc, tables, true, root);
            var wpj = JsonNode.Parse(File.ReadAllText(Path.Combine(emit, wpkey + "_b.json")));
            uint wpmask = (uint?)wpj["ssbo_window_mask"] ?? 0;
            Check("⑭ 读回夹具 PS：窗口协议 1、有掩码且参与按位与、两个存储缓冲槽",
                (int?)wpj["ssbo_window_abi"] == 1 && wpmask != 0 && UsesStorageWindowMask(File.ReadAllBytes(Path.Combine(emit, wpkey + "_b.spv")), wpmask) &&
                wpj["bindings"].AsArray().OfType<JsonObject>().Count(o => (string)o["kind"] == "sbuf") == 2);
            File.WriteAllText(Path.Combine(emit, "window_ps.key"), wpkey);
            var (ccode, cctl) = WindowFixtureCs();
            string ckey = Convert.ToHexStringLower(SHA256.HashData(cctl.AsSpan(0, 0x880)))[..16];
            DshVk.CompileWithSpv(ckey, "cs", ccode, cctl, emit, xc, tables, true, root);
            File.WriteAllText(Path.Combine(emit, "window_cs.key"), ckey);
            var (wgcode, wgctl) = WindowFixtureGs();
            string wgkey = Convert.ToHexStringLower(SHA256.HashData(wgctl.AsSpan(0, 0x880)))[..16];
            foreach (var (name, bytes) in DshVk.CompileGeometry(wgkey, wgcode, wgctl, xc, tables, true, root))
                File.WriteAllBytes(Path.Combine(emit, name), bytes);
            File.WriteAllText(Path.Combine(emit, "window_gs.key"), wgkey);
            // 同一出库翻译器产生 VS 的内建输出块，与 GS 的内建输入块逐成员匹配。
            var gvs = Bundles(Sph(1 | (3 << 5) | (1 << 10), -1), new[] {
                Mov32i(0, 0), Mov32i(1, 0), Mov32i(2, 0), Mov32i(3, 0x3f800000),
                Ast(0, 0x70, 3), EXIT });
            var gvctl = new byte[0x880]; gvctl[0x10] = 24;
            string gvkey = Convert.ToHexStringLower(SHA256.HashData(gvctl))[..16];
            DshVk.CompileWithSpv(gvkey, "vs", gvs, gvctl, emit, xc, tables, true, root);
            File.WriteAllText(Path.Combine(emit, "window_gs_vs.key"), gvkey);
        }
        // ⑯ 整池贴图已读标记（S2APoolReadMark，回放「读到才建」/ 按读回收靠它）：句柄来自属性（ALD 位置 1 → R4，追不到槽）的片元 TEX.B 按编号读整池。
        //   出库（CompileWithSpv，安卓离线库那条）要发标记：_b.json 恰一条 kind pmark 成员，.spv 里同名变量 (set, binding) = (0, arg_id × 6 + 4) 且入口取用，spirv-val 过。
        //   负对照：同一支走不开 pool_mark 的翻译（TranslateForVulkan，与 iOS / Metal 作业同口径）→ .spv 里没有 _s2a_pmark 变量（iOS 产物不变的那一半）。
        //   修前（12-16 trL2 读码定因）出库访问器不实现标记绑定，_b.json 没有 pmark，回放见到不带标记的整池读就整局退回全建
        {
            var pmh = Sph(2 | (3 << 5) | (5 << 10), 15); pmh[0x30 + 24 + 1] = 0xAA;   // 片元、写 RGBA 颜色 0；输入属性 1 的 x 分量在读
            ulong texB(int rd, int coord, int handle) => 0xDE80000000000000UL | (7UL << 16) | (2UL << 28) | (0xFUL << 31) | ((ulong)handle << 20) | ((ulong)coord << 8) | (ulong)rd;
            var pmcode = Bundles(pmh, new[] { Ald(4, 0x90, 0), Mov32i(2, 0x3f000000), Mov32i(3, 0x3f000000), texB(0, 2, 4), EXIT });
            var pmctl = new byte[0x880]; pmctl[0x10] = 41;
            string pmkey = Convert.ToHexStringLower(SHA256.HashData(pmctl.AsSpan(0, 0x880)))[..16];
            string pmdir = Path.Combine(root, "pmark"); Directory.CreateDirectory(pmdir);
            string why16 = null;
            try { DshVk.CompileWithSpv(pmkey, "ps", pmcode, pmctl, pmdir, xc, tables, true, root); } catch (DshError e) { why16 = e.Status + ": " + e.Detail; }
            string pmj = Path.Combine(pmdir, pmkey + "_b.json"), pms = Path.Combine(pmdir, pmkey + "_b.spv");
            var pmbinds = why16 == null && File.Exists(pmj) ? JsonNode.Parse(File.ReadAllText(pmj))!["bindings"]!.AsArray().OfType<JsonObject>().ToList() : new List<JsonObject>();
            var pmk = pmbinds.Where(o => (string)o["kind"] == "pmark").ToList();
            var pmres = File.Exists(pms) ? Resources(File.ReadAllBytes(pms)) : new();
            bool pmpool = pmbinds.Any(o => (string)o["kind"] is "tex" or "tex_pool" && ((string)o["msl_name"]).Contains("40000000"));
            Check($"⑯ 出库片元读整池：_b.json 恰一条 pmark 成员（{pmk.Count} 条），并有整池贴图成员",
                pmk.Count == 1 && pmpool, why16 ?? string.Join(" ", pmbinds.Select(o => (string)o["msl_name"] + ":" + (string)o["kind"])));
            Check("⑯ 出库 .spv：pmark 同名变量 (set, binding) = (0, arg_id × 6 + 4)、入口取用",
                pmk.Count == 1 && pmres.TryGetValue((string)pmk[0]["msl_name"], out var pmv) && pmv.Set == 0 && pmv.Binding == (long)pmk[0]["arg_id"] * 6 + 4 && pmv.Used,
                string.Join(" ", pmres.Select(r => r.Key + "=" + r.Value.Set + "/" + r.Value.Binding + (r.Value.Used ? "" : "(未用)"))));
            if (File.Exists(pms))
            {
                var pmvp = Process.Start(new ProcessStartInfo(val) { ArgumentList = { "--target-env", "vulkan1.1", pms }, RedirectStandardError = true, RedirectStandardOutput = true });
                string pmverr = pmvp.StandardError.ReadToEnd() + pmvp.StandardOutput.ReadToEnd(); pmvp.WaitForExit();
                Check("⑯ 出库 .spv（带已读标记写）spirv-val --target-env vulkan1.1", pmvp.ExitCode == 0, pmverr.Trim());
            }
            // 出库整池读的形状要与不出标记时一样（UMin → Bitcast → AccessChain）：12-16 trL3 标记写与取样共用一个下标，结构化成局部变量后
            //   变成 Load → Bitcast → AccessChain，库侧整池特化认不出、4396 段带标记的片元库件一个没命中、全退回现编
            if (File.Exists(pms))
            {
                var (pmpn, pmbad, pmseen) = PoolAccessShape(File.ReadAllBytes(pms));
                Check($"⑯ 出库 .spv 整池读形状：{pmpn} 处整池访问全是 UMin → Bitcast → AccessChain（不合 {pmbad} 处）", pmpn > 0 && pmbad == 0, pmseen);
            }
            var pmnres = Resources(DshCompiler.TranslateForVulkan("ps", pmcode, pmctl, root).Spv);
            Check($"⑯ 负对照：不开 pool_mark 的翻译（同 iOS 作业）.spv 里没有 _s2a_pmark 变量、整池照读（{pmnres.Count} 个资源变量）",
                pmnres.Count > 0 && !pmnres.Keys.Any(k => k.EndsWith("_s2a_pmark", StringComparison.Ordinal)) && pmnres.Keys.Any(k => k.Contains("40000000")),
                string.Join(" ", pmnres.Keys));
        }
        CheckMesh(root, tables, val);
        Console.WriteLine(bad == 0 ? "dsh_vk: 全过" : "dsh_vk: 有不通");
        return bad;
    }
}
