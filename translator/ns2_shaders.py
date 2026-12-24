#!/usr/bin/env python3
"""Switch 2 (NVN2) shaders in the game files: GLSLC compiler outputs of version 0x00220015 and their NVN2 control sections (version 0xc9).
shader_split.py calls in here; the archive formats around them (KTGL RDB / IDRK, LINKDATA) stay there, as they are not particular to the Switch 2.

GLSLC output, version 0x00220015 (Pokémon Pokopia's main, its RDB entries and LINKDATA): magic 0x19866891 at +0, the version at +8, total length +0x5c, the first
section's data offset +0x60, the section count +0x64, the section headers from +0xa8, 0x98 bytes each: {u32 size, u32 data offset (from the output), u32 type (0 = GPU code,
3 = reflection)}; a GPU code header adds +0x30 control offset, +0x34 code offset (both from the section's data), +0x38 code length, +0x3c control length, as in the
Switch 1's GLSLC (shader_split.py glslc_section, there from +0x90 in 0x90-byte headers). On Pokopia's 31,110 outputs of 300 G2S entries checked one by one: two sections,
the GPU code one first; its control is an NVN2 one whose +0x44 is the code length and whose stage byte equals the output's +0xd4. (pokopia-native's glslc2_extract.py reads
+0x60 as a region length, +0xa8 as the code length and +0xdc as a header length: the same bytes where the GPU code section's control sits at its data's start, but it misses
the outputs whose +0xdc is 0xd8, 203,120 of them in 0x38f972af.fdata.) The code area is what the game puts in GPU memory: a 0x80-byte SPH version 4 for the graphics stages,
the instructions, the c1 constant segment.
NVN2 control section: magic 0x98761234, version 0xc9 at +4, its own length at +0x30 (0xd8 / 0xe0; 0 in agl's BAHS and in memory), the instructions' length at +0x38
(SPH included), the c1 segment between +0x40 and +0x44, the code area's length at +0x44, the stage at +0x56 (as above), compute's thread group at +0x58.

Key: sha256(the first 0x48 bytes of the control section, +0x20..+0x27 and +0x30..+0x33 as zeros, + the code area)[:16]. The 0x48 bytes and the zeroed +0x30 are the reference port's
(d3995ca4, MIT: Donkey Kong Bananza's BNSH files hold the section's length at +0x30, memory holds 0); the zeroed +0x20..+0x27 are pokopia-native's (MIT, s2_ctl_scan.py:
Pokopia's driver rewrites them per program at run time, 6 of 71 requests differed only there). The host's keys_hash has to hash the same bytes.
Layouts: the reference port dm/gfx/tools/dmsh_ampere.py and shader_split.py (d3995ca4, MIT), pokopia-native tools/glslc2_extract.py (MIT)."""
import re, struct

CTL_MAGIC, CTL_VERSION = b'\x34\x12\x76\x98', b'\xc9\0\0\0'
GLSLC_MAGIC, GLSLC_VERSION = b'\x91\x68\x86\x19', 0x00220015
KEY_CTL = 0x48
NVN_STAGE = {0: 'vs', 1: 'ps', 2: 'gs', 3: 'hs', 4: 'ds', 5: 'cs', 6: 'ts', 7: 'ms'}   # 6 / 7: task / mesh (their SPH reads as vertex or domain; the control section decides)


def is_nvn2(ctl):
    """An NVN2 control section: magic and version 0xc9"""
    return len(ctl) >= KEY_CTL and ctl[:4] == CTL_MAGIC and ctl[4:8] == CTL_VERSION


def key_ctl(ctl):
    """The control bytes in the key (see the module's notes)"""
    c = bytearray(ctl[:KEY_CTL]); c[0x20:0x28] = bytes(8); c[0x30:0x34] = bytes(4)
    return bytes(c)


def code_len(ctl): return struct.unpack_from('<I', ctl, 0x44)[0]


def stage(ctl):
    """The stage byte at +0x56"""
    return NVN_STAGE.get(ctl[0x56]) if len(ctl) > 0x56 else None


def check(st, ctl, code):
    """control section and code area consistent; returns the reason if not"""
    if not is_nvn2(ctl) or len(ctl) < 0x60: return 'bad NVN2 control section'
    if code_len(ctl) != len(code): return 'control +0x44 does not match the code area length'
    if stage(ctl) != st: return f'control +0x56 stage {ctl[0x56]} is not {st}'
    if st != 'cs' and len(code) < 0x80: return 'graphics code area shorter than its 0x80-byte SPH'
    return None


def compute_facts(ctl):
    """(thread group (x, y, z), shared memory bytes) of a compute shader: +0x58 and +0x64 (the reference port's offsets). On Pokopia's 1,386 compute shaders +0x64 reads as byte counts
    (0 to 0xbc00, all multiples of 16) where pokopia-native's +0xb8 holds flag-like words (0x1080000, 0x1200000), so +0x64 is taken"""
    return struct.unpack_from('<3I', ctl, 0x58), struct.unpack_from('<I', ctl, 0x64)[0]


def glslc_shaders(d, label, at=None):
    """The version-0x00220015 GLSLC outputs in d → [(where, stage, control section, code area)]; outputs that do not hold together are skipped (the magic is only 4 bytes).
    at = the magic's offsets in d when the caller already has them (shader_split.at: a big mapped file's are noted in its one pass, so this does not scan the whole mapping again, #3323)"""
    out = []
    for h in (at if at is not None else [m.start() for m in re.finditer(re.escape(GLSLC_MAGIC), d)]):
        if h + 0xa8 > len(d) or struct.unpack_from('<I', d, h + 8)[0] != GLSLC_VERSION: continue
        size, nsec = struct.unpack_from('<I', d, h + 0x5c)[0], struct.unpack_from('<I', d, h + 0x64)[0]
        if not (0xa8 < size <= len(d) - h and 0 < nsec <= 16 and 0xa8 + 0x98 * nsec <= size): continue
        secs = []
        for i in range(nsec):
            s = h + 0xa8 + 0x98 * i
            ssz, soff, typ = struct.unpack_from('<3I', d, s)
            if typ: continue
            co, ko, kn, cn = struct.unpack_from('<4I', d, s + 0x30)
            if soff + ssz > size or co + cn > ssz or ko + kn > ssz: secs = None; break
            secs.append((bytes(d[h + soff + co:h + soff + co + cn]), bytes(d[h + soff + ko:h + soff + ko + kn])))
        if not secs or len(secs) != 1: continue
        ctl, code = secs[0]
        st = stage(ctl)
        if not st or check(st, ctl, code): continue
        out.append((f'{label}#GLSLC2@{h:#x}', st, ctl, code))
    return out


# ShaderHeader.cs word 0: version [5:10], stage [10:14]. MeshStage.cs: task / mesh use vertex or domain.
_SPH_STAGES = {'vs': (1,), 'hs': (2,), 'ds': (3,), 'gs': (4,), 'ps': (5,), 'ts': (1, 3), 'ms': (1, 3)}


def _bare_code(st, ctl, code):
    """Only bare programs need this evidence: container readers have explicit code pointers."""
    if not st or check(st, ctl, code): return False
    start = 0 if st == 'cs' else 0x80
    end = struct.unpack_from('<I', ctl, 0x38)[0]   # includes the SPH, excludes padding and c1
    c1 = struct.unpack_from('<I', ctl, 0x40)[0]
    if not start < end <= len(code) or end % 16: return False
    if c1 and not end <= c1 <= len(code): return False
    if start:
        w = struct.unpack_from('<I', code)[0]
        sph = (w >> 10) & 15
        if sph == 0 and (w & 31) == 1: sph = 1   # VTG vertex, as in shader_split.sph_stage
        if ((w >> 5) & 31) != 4 or sph not in _SPH_STAGES[st]: return False
    # DecoderAmpere.AmpereInstSize = 16, AmpereOp.Opcode = Lo & 0xfff (the predicate starts at bit 12).
    while end > start:
        end -= 16
        op = struct.unpack_from('<H', code, end)[0] & 0xfff
        if op != 0x918: return op in (0x94d, 0x947)   # skip NOPs, require EXIT or BRA
    return False


def bare_programs(d, label, claimed=(), at=None):
    """Bare NVN2: [control block][code] (e.g. NDVE) or [code][control block]. +0x30 includes reflection,
    +0x44 the whole code area. Short controls (0xd8 / 0xe0, also found in BNSH) give evidence in both directions
    but only qualify for emission with code before.
    claimed = key_ctl of controls already read by a container. at = sorted magic offsets from the one-pass scan.
    Keep in sync with pack/onphone/native_extract/split/Keys.cs."""
    blocks = []
    for c in (at if at is not None else (m.start() for m in re.finditer(re.escape(CTL_MAGIC + CTL_VERSION), d))):
        if c + 0xd8 > len(d): continue
        blk, n = struct.unpack_from('<I', d, c + 0x30)[0], struct.unpack_from('<I', d, c + 0x44)[0]
        if not 0xd8 <= blk < 1 << 20 or not 0 < n < 1 << 24 or c + blk > len(d): continue
        blocks.append((c, c + blk, n))

    out, run = [], []
    skipped = runs = 0
    before = after = True
    prev_right = False

    def emit():
        nonlocal skipped, runs, before, after
        if before == after:
            if before or len(run) > 1:
                runs += 1; skipped += len(run)
        else:
            for c, end, n, st, ctl in run:
                if after and end - c <= 0xe0: continue
                k = c - n if before else end
                out.append((f'{label}#NVN2@{c:#x}', st, ctl, d[k:k + n]))
        run.clear()
        before = after = True

    # A slice spanning another control can have a plausible tail, especially for compute. Bound both sides first.
    # Compare the candidates without copying both code areas. Only emit() takes a copy for the selected direction.
    with memoryview(d) as data:
        def candidate(st, ctl, k, n):
            # A traceback can keep the slice alive past mmap.close() even after the parent view is released.
            with data[k:k + n] as code:
                return _bare_code(st, ctl, code)

        for i, (c, end, n) in enumerate(blocks):
            ctl = d[c:min(end, c + 0xe0)]
            if key_ctl(ctl) in claimed:
                if run: emit()
                continue
            st = stage(ctl)
            lo = blocks[i - 1][1] if i else 0
            hi = blocks[i + 1][0] if i + 1 < len(blocks) else len(d)
            left = c - n >= lo and candidate(st, ctl, c - n, n)
            # Even a short control's right candidate can rule out a false left match in the previous program.
            right = end + n <= hi and candidate(st, ctl, end, n)
            if run:
                # The gap is the previous length for [ctl][code], the current one for [code][ctl].
                # Touching controls or competing slices meeting/overlapping in the gap cannot form a uniform run.
                gap, prev = c - lo, run[-1][2]
                if gap in (0, prev, n) or (prev_right and left and gap <= prev + n):
                    before &= gap == n
                    after &= gap == prev
                else: emit()
            before &= left
            after &= right
            prev_right = right
            run.append((c, end, n, st, ctl))
    if run: emit()
    if runs:
        print(f'[WARN] {label}: skipped {skipped} bare NVN2 programs in {runs} ambiguous or inconsistent runs', flush=True)
    return out
