#!/usr/bin/env python3
"""Read two real mapped shards in parallel, including invalid index records."""
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
out = root / 'build/libpack-shard-map-test'
out.mkdir(parents=True, exist_ok=True)
native = root / 'android/native'
exe = out / 'test'
subprocess.run([os.environ.get('CC', 'cc'), '-std=c11', '-D_GNU_SOURCE', '-O2', '-pthread',
                '-Wall', '-Wextra', '-Werror', '-I' + str(native), '-I' + str(root / 'runtime/include'),
                str(root / 'android/tests/libpack_shard_map_test.c'), str(native / 'direct/jv.c'), str(native / 'direct/json.c'),
                '-o', str(exe)], check=True)
header = (root / 'graphics/nvn/gfx/nvn/dmsh_chain.h').read_text()
chain = re.search(r'^#define DMSH_CHAIN "(\w+)"', header, re.MULTILINE)[1].encode()
with tempfile.TemporaryDirectory(dir=out) as tmp:
    d = Path(tmp)
    (d / 'lib.000.pak').write_bytes(b'.ABC')
    (d / 'lib.001.pak').write_bytes(b'xyz')
    (d / 'lib.002.pending').write_bytes(b'restored')
    (d / 'lib.003.pak').write_bytes(b'short')
    sizes = (4, 3, 8, 8)
    records = [(0, 1, 3), (1, 0, 3), (2, 0, 1), (3, 0, 1), (0, 3, 2),
               (4, 0, 0), (0, 4, 0), (0, 2**64-2, 4)]
    idx = struct.pack('<8sIIII12s12x', b'S2ALIB', 1, len(records), len(sizes), 0, chain)
    idx += b''.join(struct.pack('<QQ', size, 0) for size in sizes)
    for kind, (shard, offset, length) in enumerate(records, 1):
        idx += struct.pack('<QBBHIQ', 1, kind, shard, 0, length, offset)
    (d / 'lib.idx').write_bytes(idx)
    subprocess.run([str(exe), tmp], check=True)
