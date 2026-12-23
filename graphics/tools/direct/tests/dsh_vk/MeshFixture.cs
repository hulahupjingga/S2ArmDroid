// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
using System;
using System.Collections.Generic;
using System.Security.Cryptography;

// 手排 sm_86 指令（字段同 tests/ampere_isa/cases.py）。VOTE 结果同时写阶段输出和 c0 表的存储缓冲，避免被消去。
static class MeshFixture
{
    public enum Warp { None, Vote, DivergentVote, DivergentMatch, DivergentHmma }

    public static (byte[] Code, byte[] Ctl) Make(string stage, bool task = false, bool primitive = false,
        bool ownShared = false, Warp warp = Warp.Vote, bool textures = false, bool outputOnly = false)
    {
        bool ms = stage == "ms", cs = stage == "cs";
        int offset = ms ? 0x770 : cs ? 0x10 : 0x670;
        var ops = new List<(ulong Lo, ulong Hi)>();
        void Op(ulong lo, ulong hi) => ops.Add((lo, 0x000fc20000000000UL | hi));
        if (warp == Warp.None) Op(0x2aff057802, 0xf00);      // MOV R5, 42
        else
        {
            Op(0x7919, 0);                                   // S2R R0, SR_LANEID
            Op(0xff00ff720c, 0x03f25200);                    // ISETP.NE P1, R0, RZ
            if (warp != Warp.Vote) Op(0x194d, 0x03800000);   // @P1 EXIT，后面的交换不能插工作组屏障
            if (warp == Warp.DivergentMatch)
                Op(0x573a1, 0x8000);                         // MATCH.ANY R5, R0（ballot + 32 次 shuffle）
            else if (warp == Warp.DivergentHmma)
                Op(0xffff05723c, 0x8ff);                     // HMMA.16816.F16 R5, RZ, RZ, RZ（原生版含子组屏障）
            else if (warp == Warp.DivergentVote)
            {
                // 串起三个谓词，避免只留下最后写 R5 的 ballot。
                Op(0xff7806, 0x00840000);                    // VOTE.ALL RZ, P2, P1
                Op(0xff7806, 0x01060100);                    // VOTE.ANY RZ, P3, P2
                Op(0xff7806, 0x01880200);                    // VOTE.EQ RZ, P4, P3
                Op(0x57806, 0x020e0100);                     // VOTE.ANY R5, PT, P4
            }
            else Op(0x57806, 0x008e0100);                    // VOTE.ANY R5, PT, P1
        }
        if (!outputOnly)
        {
            Op(0xff087b82 | ((ulong)offset << 38), 0xa00);    // LDC.64 R8, c0[offset]
            Op(0x0508007386, 0x900);                         // STG.E [R8], R5
        }
        if (!cs) Op(0x1005ff007927, ms ? 0xf800u : 0xb800u); // AST 输出 + 16
        if (ownShared) Op(0x05ff007388, 0x800);              // STS [RZ], R5
        if (textures)
        {
            // c2 组合槽 1 (0x28)，分离纹理 130 (0x178) + 采样器 1 (0x570)，图像 2 (0x130)。
            Op(0x20800aff04007b60, 0x008e0fff);               // TEX.LZ R0, R4, 2D
            Op(0x040008007386, 0x900);
            Op(0x0080000000047ab9 | (0x178UL << 38), 0x800);
            Op(0x0080000000057ab9 | (0x570UL << 38), 0x800);
            Op(0x0504067292, 0x038efc3f);                    // ULOP3.OR UR6, UR4, UR5
            Op(0x200006ff04007f60, 0x008e0fff);
            Op(0x080008007386, 0x900);
            Op(0x60804c0004007b97, 0xf00);                   // SULD R0, R4, 2D
            Op(0x0c0008007386, 0x900);
        }
        Op(0x794d, 0x03800000);                              // EXIT
        int start = cs ? 0 : 0x80, end = (start + ops.Count * 16 + 127) & ~127;
        byte[] code = new byte[end + (primitive ? 0x80 : 0)], ctl = new byte[0xe0];
        for (int i = 0; i < ops.Count; i++)
        {
            BitConverter.TryWriteBytes(code.AsSpan(start + 16 * i), ops[i].Lo);
            BitConverter.TryWriteBytes(code.AsSpan(start + 16 * i + 8), ops[i].Hi);
        }
        void Put(int at, int v) => BitConverter.TryWriteBytes(ctl.AsSpan(at), v);
        Put(0, unchecked((int)0x98761234)); Put(4, 0xc9); Put(0x38, end); Put(0x40, code.Length); Put(0x44, code.Length);
        ctl[0x56] = (byte)(cs ? 5 : ms ? 7 : 6); ctl[0x58] = (byte)(task ? 64 : 32);
        if (cs) { ctl[0x5c] = ctl[0x60] = ctl[0xb2] = 1; ctl[0xba] = 32; }
        else if (!ms || task) ctl[0x5a] = 33;
        if (!cs) BitConverter.TryWriteBytes(code.AsSpan(0x20), 0x984); // SPH 看起来像 LDS 也不能计入 own_shared
        if (ms)
        {
            ctl[0x5e] = (byte)(task ? 1 : 0); ctl[0x60] = 33; ctl[0x62] = 9;
            code[0x35] = 0xf0; code[0x36] = 0x41;             // 位置 xyzw，0.x，1.z
            if (primitive)
            {
                Put(0x64, end); ctl[0x68] = 0x80;
                code[end + 0x35] = 0xf0; code[end + 0x37] = 0x82; // 逐图元忽略位置，2.y，3.w
            }
        }
        return (code, ctl);
    }

    // ns2_shaders.key_ctl：本夹具需抹零的字段本来就是零。
    public static string Key(byte[] code, byte[] ctl)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        hash.AppendData(ctl, 0, 0x48); hash.AppendData(code);
        return Convert.ToHexStringLower(hash.GetHashAndReset())[..16];
    }
}
