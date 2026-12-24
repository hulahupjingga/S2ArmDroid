#!/usr/bin/env python3
# NDSR 条目流 + 裸 NVN2 程序（11-06 时之笛 Switch 2 版：开局 12 支计算着色器游戏文件里本来就有，抽取漏读 → 直连库没有 → 真机首遇现编、停帧 30 秒以上）：
#   translator/shader_split.py ndsr_shaders / scan_blob、ns2_shaders.py bare_programs。期望按格式手放的字节写，不跑被测实现推：
#   ① NDSR 条目不按 16 字节步长（中间夹着别的类型的条目）：两支都读出，控制段 / 代码区逐字节等于手放的（旧代码按 16 字节一条只读到第一支）
#   ② 同一控制段被两个条目引用、各配一份代码区：两支都出（agl_ndsr_vr_light.pck）
#   ③ 别的文件里 +0x28 处的 NDSR 包（NDVE 视频文件）：scan_blob 读出，来源串「标签@0x28#NDSR@包内偏移」
#   ④ 裸程序：控制段 +0x30 = 控制块长 0x200、代码区紧跟其后 → 读出；+0x30 = 0xe0（BNSH 的写法，代码在别处）与 0（NDSR / 内存的写法）不当裸程序
#   ⑤ 裸程序代码区越过文件尾：跳过、不报错
#   ⑥ 负对照：没有 NVN2 控制段的数据一支不出；裸程序不重复收别的读法已收的控制段
#   ⑦ #3277：NDSR 包后面的大数据里碰巧又有 NVN2 控制段魔数，位置超过包起点 4 GiB（16 GB 数据档）：包里两支照常读出、不抛错
#      （旧代码按魔数扫整段再回查条目表，struct.pack('<I', 偏移) 在 >4 GiB 处溢出，整份文件被跳过）。稀疏文件 + mmap，不占盘不占内存
#   ⑧ #3277 PDAT 数据档（phx 引擎）：zstd 帧里的 PMAP 记录读出一支、帧外原样存放的控制段再读出一支，来源串「/档#PMAP@档内偏移#var0」；
#      控制段 / 代码区逐字节等于手放的；不是 PMAP 的 zstd 帧不读
#   ⑨ 裸程序经 scan_blob、GLSLC2 混合文件经 scan_plain 逐字节核对，另加 --parity 跑 Python 与 .NET split_cli 比较包、映射和答案表
import contextlib
import io
from itertools import chain
import mmap
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[4] / 'translator'
SS = None


def ctl(stage=5, ncode=0x100, block=0, fill=0):
    """A 0xe0-byte NVN2 control section: magic, version 0xc9, +0x30 block length, +0x44 code length, +0x56 stage, compute thread group 8×8×1 at +0x58; fill marks it apart"""
    c = bytearray(0xe0); c[:4] = bytes.fromhex('34127698'); c[4:8] = b'\xc9\0\0\0'
    struct.pack_into('<I', c, 0x30, block); struct.pack_into('<I', c, 0x44, ncode); c[0x56] = stage
    struct.pack_into('<3I', c, 0x58, 8, 8, 1); c[0x70] = fill
    return bytes(c)


def ndsr(items, size=0x4000):
    """An NDSR pack: 'NDSR' + header words, then 8-byte items (offset, size << 4 | type) from +0x14; items = [(type, offset, bytes or size)]; data placed at the offsets"""
    d = bytearray(size); d[:4] = b'NDSR'; struct.pack_into('<3I', d, 4, 0x10100, 0x20302, len(items)); struct.pack_into('<I', d, 0x10, 0x06020c00)
    for i, (t, off, data) in enumerate(items):
        n = len(data) if isinstance(data, bytes) else data
        struct.pack_into('<2I', d, 0x14 + 8 * i, off, n << 4 | t)
        if isinstance(data, bytes): d[off:off + n] = data
    return bytes(d)


C1, K1 = ctl(fill=1), bytes([0x11]) * 0x100
C2, K2 = ctl(fill=2), bytes([0x22]) * 0x100
K3 = bytes([0x33]) * 0x100
PACK = ndsr([(0xb, 0x3000, 0xc), (6, 0x1000, C1), (7, 0x2000, K1), (9, 0x3010, 4), (6, 0x1100, C2), (7, 0x2100, K2)])


def program(tag, stage=5, sph=None, block=0x100, op=0x94d, n=0x100, end=0xe0, version=4):
    """Distinct control + code bytes. Instructions end before c1. Set predicate bits above the low 12 opcode bits."""
    c = bytearray(ctl(stage, n, block, tag)); c[8] = tag
    struct.pack_into('<I', c, 0x38, end); struct.pack_into('<I', c, 0x40, end)
    k = bytearray([tag]) * n
    if sph is not None:
        struct.pack_into('<I', k, 0, (sph << 10) | (version << 5) | (2 if sph == 5 else 1))
    if 48 <= end <= n:
        for i, opcode in enumerate((op, 0x918, 0x918)):
            struct.pack_into('<H', k, end - 48 + 16 * i, 0x7000 | opcode)
    return bytes(c[:block]).ljust(block, b'\0'), bytes(k)


def glslc2(c, k):
    """GLSLC2 GPU and reflection sections. The reflection tail plus the next header span exactly 0x200."""
    h = bytearray(0xa8 + 2 * 0x98)
    gpu = c + k
    reflection = bytes(0x28)
    struct.pack_into('<I4xI', h, 0, 0x19866891, 0x00220015)
    struct.pack_into('<3I', h, 0x5c, len(h) + len(gpu) + len(reflection), len(h), 2)
    struct.pack_into('<3I', h, 0xa8, len(gpu), len(h), 0)
    struct.pack_into('<4I', h, 0xa8 + 0x30, 0, len(c), len(k), len(c))
    struct.pack_into('<3I', h, 0xa8 + 0x98, len(reflection), len(h) + len(gpu), 3)
    return bytes(h) + gpu + reflection


def bare_cases():
    """(name, blob, expected (source suffix, stage, control, code) rows). Tags are unique across files, even after key dedup."""
    def row(off, st, c, k): return (f'#NVN2@{off:#x}', st, c[:0xe0], k)
    a, x = program(1); b, y = program(2, op=0x947)
    # Both inner candidates validate. Only the run endpoints distinguish the two directions.
    yield 'before', x + a + y + b, [row(0x100, 'cs', a, x), row(0x300, 'cs', b, y)]
    a, x = program(3); b, y = program(4, op=0x947)
    yield 'after', a + x + b + y, [row(0, 'cs', a, x), row(0x200, 'cs', b, y)]
    a, x = program(5); b, y = program(6, n=0x120)
    yield 'unequal', x + a + y + b, [row(0x100, 'cs', a, x), row(0x320, 'cs', b, y)]
    a, x = program(7); b, y = program(8)
    yield 'ambiguous', x + a + y + b + x, []
    yield 'ambiguous_one', x + a + y, []
    yield 'shared', a + x + b, []
    yield 'mixed', x + a + b + y, []
    yield 'opposite', a + x + y + b, []
    yield 'broken', x + a + bytes(0x100) + b, []
    c, k = program(13)
    yield 'recover', x + a + y + bytes(0x111) + c + k, [row(0x411, 'cs', c, k)]
    a, x = program(9); b, y = program(10)
    yield 'separate', x + a + bytes(33) + b + y, [row(0x100, 'cs', a, x), row(0x221, 'cs', b, y)]
    # A spurious after tail lands inside the next valid control block. A control cannot be part of a code area.
    a, x = program(11, n=0x200, end=0x1e0); b, y = program(12)
    b = b[:0x90] + bytes.fromhex('4779') + b[0x92:]
    yield 'cross', x + a + bytes(0x40) + y + b, [row(0x200, 'cs', a, x), row(0x440, 'cs', b, y)]
    for i, (stage, sph, st) in enumerate([(0, 1, 'vs'), (0, 0, 'vs'), (1, 5, 'ps'), (2, 4, 'gs'), (3, 2, 'hs'),
                                          (4, 3, 'ds'), (6, 1, 'ts'), (6, 3, 'ts'), (7, 1, 'ms'), (7, 3, 'ms')]):
        c, k = program(20 + i, stage, sph)
        yield f'{st}{sph}', k + c, [row(0x100, st, c, k)]
    for i, block in enumerate((0xd8, 0xe0)):
        c, k = program(30 + i, block=block)
        yield f'short{i}', k + c, [row(0x100, 'cs', c, k)]
        c, k = program(32 + i, block=block)
        yield f'wrong_side{i}', bytes(0x100) + c + k, []
        # Embedded NDSR owns c. A different valid code area immediately before it must not override the table.
        real = program(34 + i)[1]
        pack = ndsr([(6, 0x1000, c), (7, 0x2000, real)])
        yield f'claimed{i}', b'NDVE' + pack[:0xf00] + k + pack[0x1000:], [('@0x4#NDSR@0x1000', 'cs', c, real)]
        # BNSH uses an explicit pointer, BAHS a region-relative offset. Both have a plausible decoy before c.
        c, k = program(60 + i, block=block)
        d = bytearray(0x900); d[:4] = b'BNSH'; d[0x60:0x64] = b'grsc'
        struct.pack_into('<I', d, 0x1c, len(d))
        struct.pack_into('<IQ', d, 0x7c, 1, 0x100)
        struct.pack_into('<Q', d, 0x110, 0x200)
        struct.pack_into('<Q', d, 0x208 + 5 * 8, 0x300)
        struct.pack_into('<QQII', d, 0x308, 0x600, 0x800, len(real), block)
        d[0x500:0x600], d[0x600:0x600 + block], d[0x800:] = k, c, real
        yield f'bnsh{i}', bytes(d), [('#BNSH@0x0#var0', 'cs', c, real)]
        c, k = program(62 + i, block=block)
        d = bytearray(0x900); d[:4] = b'BAHS'
        struct.pack_into('<II', d, 0x18, len(real), 0x800)
        struct.pack_into('<II', d, 0x40, 0x20, 3)
        struct.pack_into('<4I', d, 0x50, 0, 0, block, 0x600 - 0x50)
        d[0x500:0x600], d[0x600:0x600 + block], d[0x800:] = k, c, real
        yield f'bahs{i}', bytes(d), [('#BAHS@0x50', 'cs', c, real)]
    for i, kw in enumerate([dict(stage=0, sph=5), dict(stage=7, sph=4), dict(stage=1, sph=5, version=3),
                            dict(stage=8), dict(op=0x123), dict(end=0xdf), dict(end=0x110), dict(end=0),
                            dict(stage=0, sph=1, end=0x80)]):
        c, k = program(40 + i, **kw)
        yield f'invalid{i}', c + k, []
    c, k = program(50)
    yield 'only_nops', c + (bytes.fromhex('1879') + bytes(14)) * 16, []
    yield 'truncated', k + c[:-1], []
    yield 'bad_c1', c[:0x40] + struct.pack('<I', len(k) + 1) + c[0x44:] + k, []
    yield 'in_c1', c[:0x40] + struct.pack('<I', 0x80) + c[0x44:] + k, []
    # A decoy EXIT in the constants cannot make up for a bad instruction tail.
    c, k = program(51, op=0x999)
    yield 'decoy', k[:-16] + bytes.fromhex('4d79') + bytes(14) + c, []
    c, k = program(52, op=0x947, end=0x100)
    yield 'no_constants', c + k, [row(0, 'cs', c, k)]
    # A left slice ending in a plausible instruction must not reach into the previous control.
    a, x = program(70, n=0x120); b, y = program(71, n=0x120)
    yield 'lo_cross', x + a + y[0x20:] + b, [row(0x120, 'cs', a, x)]
    # Both candidates on one side validate, but the gap fits only the opposite direction.
    c, k = program(72)
    yield 'before_gap', x + a + bytes(0x20) + k + c, []
    yield 'after_gap', c + k + bytes(0x20) + b + y, []
    c, k = program(73)
    c = c[:0x40] + bytes(4) + c[0x44:]
    yield 'c1_zero', k + c, [row(0x100, 'cs', c, k)]
    c, k = program(74, stage=0, sph=0)
    yield 'sph_type', struct.pack('<I', (4 << 5) | 2) + k[4:] + c, []   # type 2, not VTG
    c, k = program(75, block=0xd8)
    yield 'short_trailing', k + c + b'trailing', [row(0x100, 'cs', c, k)]
    # Embedded NDSR owns the middle control. Adjacent bare programs can have opposite directions.
    a, x = program(76); b, y = program(77); c, k = program(78, block=0xe0)
    pack = bytearray(ndsr([(6, 0x1000, c), (7, 0x2000, k)]))
    pack[0xe00:0x1000] = x + a
    pack[0x10e0:0x12e0] = b + y
    yield 'claimed_split', b'NDVE' + bytes(pack), [('@0x4#NDSR@0x1000', 'cs', c, k),
                                                   row(0xf04, 'cs', a, x), row(0x10e4, 'cs', b, y)]
    c, k = program(79, block=1 << 20)
    yield 'block_upper', k + c, []
    c, k = program(80, block=(1 << 20) - 1)
    yield 'block_max', k + c, [row(0x100, 'cs', c, k)]
    # Alignment to 0x200 shifts b's apparent left tail onto x's EXIT. Both short controls have real right code.
    a, x = program(81, block=0xe0, end=0x100); b, y = program(82, block=0xe0)
    yield 'short_aligned', a + x + bytes(0x20) + b + y, []
    c, k = program(83)
    yield 'short_in_after', c + k + b + y, [row(0, 'cs', c, k)]
    # Equal code lengths make every inner left candidate plausible. Keep the five long controls paired to the right.
    d, want = bytearray(), []
    for i in range(6):
        c, k = program(94 + i, block=0xd8 if i == 2 else 0x100)
        if i != 2: want.append(row(len(d), 'cs', c, k))
        d.extend(c + k)
    yield 'mixed_after', bytes(d), want
    c, k = program(91, block=0xd8)
    yield 'short_both', k + c + y, []   # two valid candidates are ambiguous even for the shortest control


def glslc_cases():
    # The last program's 0x200 constant bytes put its apparent left tail on the preceding program's EXIT.
    a, x = program(84, block=0xe0, n=0x400, end=0x400)
    b, y = program(85, block=0xe0, n=0x400, end=0x400)
    c, k = program(86, block=0xe0, n=0x300, end=0x100)
    yield 'glslc2', glslc2(a, x) + glslc2(b, y) + glslc2(c, k), [
        ('#GLSLC2@0x0', 'cs', a, x), ('#GLSLC2@0x6e0', 'cs', b, y), ('#GLSLC2@0xdc0', 'cs', c, k)]
    # A genuine bare hit must not suppress the GLSLC reader, even after the short-control fix.
    a, x = program(87); b, y = program(88, block=0xe0)
    yield 'bare_glslc2', x + a + glslc2(b, y), [('#GLSLC2@0x200', 'cs', b, y), ('#NVN2@0x100', 'cs', a[:0xe0], x)]
    c, k = program(90, block=0xe0)
    yield 'same_key', k + c + glslc2(c, k), [('#GLSLC2@0x1e0', 'cs', c, k)]
    # A SARC member adds its own name before #NVN2@. A second member holds the GLSLC2 output.
    a, x = program(92); b, y = program(93, block=0xe0)
    body = x + a + glslc2(b, y)
    h = bytearray(0x50)
    struct.pack_into('<4sHHII', h, 0, b'SARC', 0x14, 0xfeff, len(h) + len(body), len(h))
    struct.pack_into('<4sHHI', h, 0x14, b'SFAT', 12, 2, 0x65)
    struct.pack_into('<4I4I', h, 0x20, 0, 0, 0, 0x200, 1, 0, 0x200, len(body))
    struct.pack_into('<4sHH', h, 0x40, b'SFNT', 8, 0)
    yield 'member_glslc2', bytes(h) + body, [('#GLSLC2@0x250', 'cs', b, y), ('/#0#NVN2@0x100', 'cs', a[:0xe0], x)]


class NdsrBare(unittest.TestCase):
    def test_1_items_off_the_16_byte_stride(self):
        out = SS.ndsr_shaders(PACK, 'syn')
        self.assertEqual([(w, st) for w, st, _, _ in out], [('syn#NDSR@0x1000', 'cs'), ('syn#NDSR@0x1100', 'cs')])
        self.assertEqual([(c, k) for _, _, c, k in out], [(C1, K1), (C2, K2)])

    def test_2_one_control_two_code_areas(self):
        d = ndsr([(6, 0x1000, C1), (7, 0x2000, K1), (6, 0x1000, C1), (7, 0x2100, K3)])
        self.assertEqual(sorted(k[0] for _, _, _, k in SS.ndsr_shaders(d, 'syn')), [0x11, 0x33])

    def test_3_pack_inside_another_file(self):
        f = b'NDVE' + bytes(0x24) + PACK; out = []
        SS.scan_blob(f, '/m.dat', out)
        self.assertEqual(sorted((w, k[0]) for w, _, _, k in out), [('/m.dat@0x28#NDSR@0x1000', 0x11), ('/m.dat@0x28#NDSR@0x1100', 0x22)])

    def test_4_bare_program(self):
        d = bytearray(0x2000)
        good, code = program(0x44, block=0x200); d[0x100:0x300] = good; d[0x300:0x400] = code   # control block 0x100..0x300, code right after
        d[0x800:0x8e0] = ctl(block=0xe0, fill=5); d[0x8e0:0x9e0] = bytes([0x55]) * 0x100                  # BNSH's +0x30 = 0xe0: not bare
        d[0xc00:0xce0] = ctl(block=0, fill=6); d[0xce0:0xde0] = bytes([0x66]) * 0x100                     # NDSR / memory's 0: not bare
        out = []; SS.scan_blob(bytes(d), '/b.bin', out)
        self.assertEqual([(w, st, c, k) for w, st, c, k in out], [('/b.bin#NVN2@0x100', 'cs', good[:0xe0], code)])

    def test_5_bare_code_past_end(self):
        d = bytearray(0x400); d[0x100:0x1e0] = ctl(block=0x200, ncode=0x1000)
        out = []; SS.scan_blob(bytes(d), '/b.bin', out)
        self.assertEqual(out, [])

    def test_6_negative(self):
        out = []; SS.scan_blob(bytes(range(256)) * 64, '/n.bin', out); self.assertEqual(out, [])
        # a control section an NDSR pack inside the file already took (+0x30 written as a block length here) is not read again as bare
        c = ctl(block=0x200, fill=7); f = b'NDVE' + bytes(0x24) + ndsr([(6, 0x1000, c), (7, 0x1400, K1)])
        out = []; SS.scan_blob(f, '/m.dat', out)
        self.assertEqual([w for w, _, _, _ in out], ['/m.dat@0x28#NDSR@0x1000'])

    def test_7_stray_control_past_4_gib(self):
        with tempfile.TemporaryDirectory(prefix='ndsr-4g-') as tmp:
            f = Path(tmp) / 'big.dat'
            c, k = program(14, block=0xd8)
            pos = (1 << 32) + 0x1000
            with open(f, 'wb') as w:
                w.write(PACK); w.seek(pos); w.write(ctl(fill=9))
                w.seek(pos + 0x300); w.write(k + c); w.truncate((1 << 32) + 0x2000)
            with open(f, 'rb') as r, mmap.mmap(r.fileno(), 0, access=mmap.ACCESS_READ) as d:
                out = SS.ndsr_shaders(d, 'syn')
                # Use the one-pass offsets. No second scan of the 4 GiB mapping and no retained exported views.
                self.assertEqual(SS.ns2.bare_programs(d, 'syn', at=[pos, pos + 0x400]),
                                 [('syn#NVN2@0x100001400', 'cs', c, k)])
        self.assertEqual([(w, c, k) for w, _, c, k in out], [('syn#NDSR@0x1000', C1, K1), ('syn#NDSR@0x1100', C2, K2)])

    def test_8_pdat_archive(self):
        import zstandard
        z = zstandard.ZstdCompressor()
        CA, KA = ctl(block=0xe0, fill=0xa), bytes([0xaa]) * 0x100   # PMAP record: tag at +4, control section 8-aligned at +0x40, code right after
        CB, KB = ctl(block=0xe0, fill=0xb), bytes([0xbb]) * 0x100   # stored as it is (a record too small to shrink)
        rec = bytes(4) + b'PMAP' + bytes(0x38) + CA + KA
        d = bytearray(0x1000); d[:4] = b'PDAT'
        fa = z.compress(rec); d[0x100:0x100 + len(fa)] = fa
        fo = z.compress(bytes(4) + b'PSKL' + bytes(0x38) + ctl(block=0xe0, fill=0xc) + bytes(0x100)); d[0x400:0x400 + len(fo)] = fo   # not a PMAP frame: not read
        d[0x800:0x8e0] = CB; d[0x8e0:0x9e0] = KB
        with tempfile.TemporaryDirectory(prefix='pdat-') as tmp:
            f = Path(tmp) / 'a.dat'; f.write_bytes(bytes(d))
            jobs, paths = SS.pdat_jobs([(str(f), 'a.dat')])
            self.assertEqual((len(jobs), paths), (1, {str(f)}))
            out = []; SS.pdat_shaders(str(f), 'a.dat', 0, len(d), out)
        self.assertEqual(sorted(out), [('/a.dat#PMAP@0x100#var0', 'cs', CA, KA), ('/a.dat#PMAP@0x800#var0', 'cs', CB, KB)])

    def test_9_bare_directions(self):
        for name, blob, want in bare_cases():
            with self.subTest(name=name):
                out = []
                with contextlib.redirect_stdout(io.StringIO()) as log:
                    SS.scan_blob(blob, 'syn', out)
                self.assertEqual([(w[3:], st, c[8], k[0]) for w, st, c, k in out],
                                 [(w, st, c[8], k[0]) for w, st, c, k in want])
                self.assertEqual(out, [('syn' + w, st, c, k) for w, st, c, k in want])
                if name in ('ambiguous', 'ambiguous_one', 'recover', 'short_both'):
                    count = 2 if name == 'ambiguous' else 1
                    self.assertIn(f'skipped {count} bare NVN2 programs in 1 ambiguous', log.getvalue())
                if name in ('short_in_after', 'mixed_after'):
                    self.assertNotIn('ambiguous', log.getvalue())

    def test_glslc_fallback(self):
        for name, blob, want in glslc_cases():
            with self.subTest(name=name):
                _, shaders, _, _ = SS.scan_plain('/syn', 'syn', blob, [], {})
                self.assertEqual(list(shaders.values()), [('/syn' + w, st, c, k) for w, st, c, k in want])

    def test_mapped_error(self):
        c, k = program(89)
        for target in ('stage', '_bare_code'):
            with self.subTest(target=target), patch.object(SS.ns2, target, side_effect=MemoryError('probe')):
                # Even a traceback holding the candidate slice must not mask MemoryError on close.
                with self.assertRaisesRegex(MemoryError, 'probe'), mmap.mmap(-1, len(c + k)) as d:
                    d[:] = c + k
                    SS.ns2.bare_programs(d, 'syn', at=[0])

    def split_cli_parity(self):
        # Both production front ends, identical files and a shader-free NSO. Compare the full serialized records too.
        root = TOOLS.parent
        local = Path.home() / '.dotnet/dotnet'
        dotnet = os.environ.get('DOTNET') or (local if local.is_file() else 'dotnet')
        cli = root / 'pack/onphone/native_extract/split/split_cli/split_cli.csproj'
        with tempfile.TemporaryDirectory(prefix='bare-parity-') as tmp:
            t = Path(tmp); rom = t / 'romfs'; rom.mkdir()
            want = []
            for name, blob, rows in chain(bare_cases(), glslc_cases()):
                (rom / name).write_bytes(blob)
                want.extend('/' + name + w for w, _, _, _ in rows)
            # The CLI runs on the host. Restore only the vendored package, without the NativeAOT analyzer.
            subprocess.run([dotnet, 'build', cli, '-c', 'Release', '--artifacts-path', t / 'art',
                            '--configfile', cli.with_name('nuget.config'), '--source', root / 'compat/packages',
                            '-p:IsAotCompatible=false', '-p:NuGetAudit=false', '-v:q'], check=True)
            env = {k: v for k, v in os.environ.items() if not k.startswith('DM_') or k == 'DM_GAME'}
            env['J'] = '1'
            results = []
            for cmd, dest in (([sys.executable, TOOLS / 'shader_split.py'], t / 'py'),
                              ([dotnet, t / 'art/bin/split_cli/release/split_cli.dll'], t / 'cs')):
                dest.mkdir()
                r = subprocess.run([*cmd, rom, root / 'tests/fixtures/shader_split_reuse/fixture.nso',
                                    dest / 'pkg', dest / 'map', dest / 'facts', dest / 'pairs'],
                                   env=env, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                rows = (dest / 'map').read_text().splitlines()[3:]
                with self.subTest(reader=dest.name):
                    self.assertCountEqual([row.split('\t')[-1] for row in rows], want)
                    self.assertIn('/ambiguous: skipped 2 bare NVN2 programs in 1 ambiguous', r.stdout + r.stderr)
                results.append({p.relative_to(dest): p.read_bytes() for p in dest.rglob('*') if p.is_file()})
            self.assertEqual(results[0].keys(), results[1].keys())
            for p, data in results[0].items(): self.assertEqual(results[1][p], data, str(p))
            print(f'Python / C# 对拍：{len(list(rom.iterdir()))} 个文件，实际 {len(rows)} 支，期望 {len(want)} 支，包与表逐字节一致')


def main():
    global SS
    # The real shader_split import reads only this isolated synthetic profile (never a user's game, never its CLI main())
    with tempfile.TemporaryDirectory(prefix='ndsr-bare-') as tmp:
        (Path(tmp) / 'game.tsv').write_text('shader_groups\tsynthetic=synthetic\nshader_note\tsynthetic\n')
        previous = os.environ.get('DM_GAME'); os.environ['DM_GAME'] = tmp
        try:
            sys.path.insert(0, str(TOOLS))
            import shader_split
            SS = shader_split; SS.COMMON = {}
            if '--parity' in sys.argv:
                # The standalone gate needs no zstandard. PDAT stays in the default suite.
                tests = unittest.TestSuite(NdsrBare(name) for name in (
                    'test_9_bare_directions', 'test_glslc_fallback', 'test_mapped_error', 'split_cli_parity'))
            else:
                tests = unittest.defaultTestLoader.loadTestsFromTestCase(NdsrBare)
            result = unittest.TextTestRunner(verbosity=2).run(tests)
        finally:
            if previous is None: os.environ.pop('DM_GAME', None)
            else: os.environ['DM_GAME'] = previous
    print(f'NDSR 条目流 + 裸 NVN2 程序：{result.testsRun} 项，失败 {len(result.failures)}，错误 {len(result.errors)}')
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main())
