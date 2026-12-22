// NVN2（Switch 2）任务 / 网格着色器控制段与代码区事实（graphics/tools/direct/dsh/MeshStage.cs 的编译器侧同口径读法）。
//   阶段字节 +0x56：6 任务（ts）/ 7 网格（ms）；控制段 +0x58 每组线程数、+0x5a 载荷字节数；
//   网格 +0x5e 有任务、+0x60 / +0x62 最多顶点 / 图元、+0x64 / +0x68 逐图元 SPH 偏移与标志。
//   阶段内存（共享内存，字节）：字 0 本组工作组号；+0x10 输入载荷；输出（任务的载荷 / 网格的属性）；图元字节（网格）。
//   网格属性区先全部顶点块（每 32 顶点一块，每分量 32 字），再全部图元块（每 32 图元一块，每分量 32 字）。
using System;
using System.Collections.Generic;

namespace S2A.Direct
{
    public sealed class Nvn2MeshInfo
    {
        public string Kind = "";
        public int Threads, Payload;
        public bool Task;
        public int MaxV, MaxP;
        public readonly List<(int? N, int C)> Vertex = new();
        public readonly List<(int? N, int C)> Primitive = new();
        public int[] Layout = Array.Empty<int>();   // [工作组号, 输入, 输出, 图元字节]（字节偏移）
        public int Size;                            // 阶段内存字节数

        public bool HasPrimitiveAttrs => Primitive.Count > 0;
    }

    internal static class Nvn2Mesh
    {
        public const int WORKGROUP = 0, INPUT = 0x10, BLOCK = 32;

        public static string Kind(byte[] ctl) =>
            ctl != null && ctl.Length > 0x56 && ctl[0x56] is 6 or 7 ? (ctl[0x56] == 6 ? "ts" : "ms") : null;

        // SPH 的 OMAP 字节：0x35 高半字节是位置分量 0..3（位 4+c）；0x36 起每个通用属性半字节的 4 位是分量。
        private static List<(int?, int)> SphOutputs(ReadOnlySpan<byte> sph)
        {
            var o = new List<(int?, int)>();
            if (sph.Length < 0x35 + 1 + 16) throw new FormatException("mesh SPH is truncated");
            for (int c = 0; c < 4; c++) if ((sph[0x35] >> (4 + c) & 1) != 0) o.Add((null, c));
            for (int n = 0; n < 32; n++)
                for (int c = 0; c < 4; c++)
                    if ((sph[0x36 + n / 2] >> (4 * (n % 2) + c) & 1) != 0) o.Add((n, c));
            return o;
        }

        public static Nvn2MeshInfo Parse(byte[] ctl, byte[] area)
        {
            if (ctl == null || area == null) throw new FormatException("mesh control or code area is null");
            string kind = Kind(ctl) ?? throw new FormatException("control stage byte is not 6 / 7");
            if (ctl.Length < 0x6c) throw new FormatException($"task/mesh control segment is 0x{ctl.Length:x} bytes (needs +0x68)");
            var i = new Nvn2MeshInfo
            {
                Kind = kind,
                Threads = BitConverter.ToUInt16(ctl, 0x58),
                Payload = BitConverter.ToUInt16(ctl, 0x5a),
            };
            if (kind == "ms")
            {
                if (area.Length < 0x80) throw new FormatException("mesh code area is shorter than the 0x80-byte SPH");
                i.Task = ctl[0x5e] != 0;
                i.MaxV = BitConverter.ToUInt16(ctl, 0x60);
                i.MaxP = BitConverter.ToUInt16(ctl, 0x62);
                uint at = (ctl[0x68] & 0x80) != 0 ? BitConverter.ToUInt32(ctl, 0x64) : 0;
                if (at != 0 && at + 0x80L > area.Length)
                    throw new FormatException($"per-primitive SPH offset 0x{at:x} lies outside the code area");
                i.Vertex.AddRange(SphOutputs(area.AsSpan(0, 0x80)));
                if (at != 0)
                {
                    foreach (var c in SphOutputs(area.AsSpan((int)at, 0x80)))
                        if (c.Item1 != null) i.Primitive.Add(c);   // 逐图元 SPH 的位置分量不算
                }
            }
            var (lay, size) = Memory(i);
            i.Layout = lay;
            i.Size = size;
            return i;
        }

        private static int Align16(int v) => (v + 15) & ~15;

        public static (int[] Layout, int Size) Memory(Nvn2MeshInfo i)
        {
            int outp = INPUT + Align16(i.Payload);
            if (i.Kind == "ts")
            {
                int size = outp + ((i.Payload + 3) & ~3);
                return (new[] { WORKGROUP, INPUT, outp, outp + i.Payload }, size);
            }
            int blocks = (Math.Max(Math.Max(i.MaxV, i.MaxP), 1) + BLOCK - 1) / BLOCK;
            int prim = outp + blocks * Math.Max(i.Vertex.Count + i.Primitive.Count, 1) * BLOCK * 4;
            int primSize = prim + ((4 + 3 * Math.Max(i.MaxP, 1) + 3) & ~3);
            return (new[] { WORKGROUP, INPUT, outp, prim }, primSize);
        }

        // 网格 / 任务本体若自带共享内存访存（LDS / STS / ATOMS 操作码），会压在阶段内存上；控制段不给大小，明确拒收。
        public static bool OwnShared(ReadOnlySpan<byte> code)
        {
            for (int o = 0; o + 16 <= code.Length; o += 16)
                if ((BitConverter.ToUInt16(code[o..]) & 0xfff) is 0x984 or 0x388 or 0x988 or 0x38c or 0x98c or 0xf8c) return true;
            return false;
        }
    }
}
