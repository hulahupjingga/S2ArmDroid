#!/usr/bin/env python3
"""Real rp_res.c with test-only observation of the thread-local state."""

import argparse
import os
from pathlib import Path
import subprocess

from rp_rec_mutation_test import CORE, FLAGS, REPO, WEAK
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import cc_cache  # noqa: E402  变异源文件固定目录（cc_cache.fixed_src_dir：编译缓存的键含源文件路径，临时目录次次不命中）

RES = "graphics/nvn/replay/rp_res.c"
TESTS = Path("graphics/nvn/tests")
CC = os.environ.get("CC", "cc")
PROBE = """
void test_res_tls_snapshot(int id, uint8_t dtt, int state[5]) {
    uint32_t vh = ((uint32_t)id * 2654435761u ^ (uint32_t)dtt << 3) % VM_N;
    state[0] = READ_SLOT;
    state[1] = READ_STAGE;
    state[2] = READ_LOCATION;
    state[3] = READ_PIN;
    state[4] = READ_VM[vh].ok ? READ_VM[vh].slot : -1;
}
size_t test_res_vm_size(void) { return sizeof(struct vm_ent); }
int test_res_slot_owns(int slot, nvn_gpu_view view) {
    return slot >= 0 && slot < VF_N && view && g_vf[slot].view == view;
}
"""

MUTANTS = (
    ("补存储用途前不恢复尾段替身", "if (x && x->pbase && !proxy_back_locked(x, unsupported)) {",
     "if (0) {", "storage-proxy-restored"),
    ("线程内 AFBC 代号", "static _Atomic uint64_t g_afbc_generation;",
     "static _Thread_local _Atomic uint64_t g_afbc_generation;", "shared-afbc-generation"),
    ("共享线程状态", "_Alignas(64) static _Thread_local struct rp_res_tls g_rtls;",
     "_Alignas(64) static struct rp_res_tls g_rtls;", "thread-initial"),
    ("视图槽未解码", "e->slot = tl->vm_slot_plus_one - 1;", "e->slot = tl->vm_slot_plus_one;", "registered-slot"),
    ("视图槽未编码", "tl->vm_slot_plus_one = slot + 1;", "tl->vm_slot_plus_one = slot;", "ring-slot"),
    ("声明位置未编码", "tl->decl_stage_not = ~stage;", "tl->decl_stage_not = stage;", "thread-location"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline")
    parser.add_argument("--sanitizer", choices=("address", "thread"))
    parser.add_argument("--emit-probe", type=Path, help="write the resolver with test observation functions")
    args = parser.parse_args()
    extra = ["-fsanitize=" + args.sanitizer, "-fno-omit-frame-pointer"] if args.sanitizer else []
    flags = [*FLAGS, *extra, "-Werror"]
    if not args.baseline:
        flags += ["-DS2A_REPLAY_LINKED=1"]
    code = subprocess.check_output(["git", "show", f"{args.baseline}:{RES}"], cwd=REPO, text=True) if args.baseline else (REPO / RES).read_text()
    old = ("g_vm_slot", "g_decl_at.stage", "g_decl_at.slot", "t_pin", "g_vm")
    new = ("g_rtls.vm_slot_plus_one - 1", "~g_rtls.decl_stage_not", "~g_rtls.decl_slot_not", "g_rtls.pin", "g_rtls.vm")
    probe = PROBE
    for name, field in zip(("SLOT", "STAGE", "LOCATION", "PIN", "VM"), old if args.baseline else new):
        probe = probe.replace("READ_" + name, field)
    if args.emit_probe:
        args.emit_probe.write_text(code + "\n" + probe)
        return

    with cc_cache.fixed_src_dir('res_tls') as temp:
        work = Path(temp)
        others = [TESTS / "t_res_tls.c", TESTS / "nvn_clear_view_unused.c", *(f for f in CORE if f != RES)]
        objs = []
        for path in map(Path, others):
            obj = work / (path.stem + ".o")
            subprocess.run([CC, *flags, "-c", str(path), "-o", str(obj)], check=True, cwd=REPO)
            objs.append(str(obj))

        def run(source, want=None):
            copy = work / "rp_res.c"
            copy.write_text(source + "\n" + probe)
            exe = work / "test"
            subprocess.run([CC, *flags, str(copy), *objs, *WEAK, "-pthread", "-lm", "-o", str(exe)], check=True, cwd=REPO)
            run = subprocess.run([str(exe)], text=True, capture_output=True, cwd=REPO, timeout=60)
            if want is None or run.returncode != 1 or f"RED {want}" not in run.stdout.splitlines():
                print(run.stdout + run.stderr, end="", flush=True)
            if want is None:
                if run.returncode or "✓ t_res_tls" not in run.stdout:
                    raise SystemExit("正例失败")
            elif run.returncode != 1 or f"RED {want}" not in run.stdout.splitlines():
                raise SystemExit(f"未命中负对照 {want}")
            else:
                if want == "shared-afbc-generation":
                    print(next(line for line in run.stdout.splitlines() if line.startswith("AFBC 跨线程代号")))
                print(f"命中 {want}", flush=True)

        if args.baseline:
            run(code, "shared-afbc-generation")
            return
        run(code)
        if not args.sanitizer:
            print("【负对照开始】", flush=True)
            for name, anchor, replacement, expected in MUTANTS:
                if code.count(anchor) != 1:
                    raise SystemExit(f"锚点缺失或重复：{name}")
                run(code.replace(anchor, replacement), expected)
            print("【负对照结束】", flush=True)
            print(f"✓ t_res_tls：正例与 {len(MUTANTS)} 个变异通过", flush=True)


if __name__ == "__main__":
    main()
