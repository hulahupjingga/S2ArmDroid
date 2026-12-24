#!/usr/bin/env python3
"""Create a manual, path-preserving delta for files represented in payload.pkg."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOTS = ("pack", "runtime", "android", "tools", "launchers", "graphics", "translator", "services")

def git(*args):
    return subprocess.check_output(["git", *args], text=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--payload", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    files_root = out / "files"
    files_root.mkdir(parents=True)

    raw = git("diff", "--name-status", "-z", "--find-renames", args.base, args.head, "--", *ROOTS)
    fields = raw.split("\0")
    changes, i = [], 0
    while i < len(fields) and fields[i]:
        status = fields[i]; i += 1
        if status.startswith(("R", "C")):
            old, new = fields[i], fields[i + 1]; i += 2
            changes += [("D", old), ("M", new)]
        else:
            rel = fields[i]; i += 1
            changes.append((status[0], rel))

    # Map generated outputs whose source/build inputs have known destinations.
    derived, unmapped = [], []
    for status, rel in changes:
        if rel.startswith("android/builder/execld/"):
            derived += ["rootfs/usr/lib/s2a"]
        if rel.startswith("android/builder/shmredirect/"):
            derived += ["tool/lib"]
        if rel.startswith("android/builder/prebuilt_vklib"):
            derived += ["tool/s2a/Binaries/Prepare/dsh_vklib", "tool/lib", "rootfs/usr/lib/s2a"]
        elif rel.startswith("graphics/tools/direct/vklib/"):
            derived += ["tool/s2a/Binaries/Prepare/dsh_vklib"]
        if rel.startswith("android/builder/prebuilt_host") or rel.startswith("android/builder/hostguest/"):
            derived += ["tool/s2a/Binaries/Prepare/host"]
        if rel.startswith("android/builder/prebuilt_tools"):
            derived += ["tool/s2a/Binaries/Prepare/Tzdata", "tool/s2a/Binaries/Prepare/romfs"]
        if rel.startswith("runtime/rewriter/"):
            derived += ["tool/s2a/Binaries/Prepare/rewriter"]
        if rel.startswith("pack/fonts/"):
            derived += ["s2a-fonts"]
        if rel == "android/builder/inputs.lock":
            derived += ["rootfs", "tool/toolchain/dotnet"]
        if rel.startswith("android/builder/build_payload_bin"):
            derived += ["tool/nx_unpack", "tool/bin"]
        if rel.startswith("android/builder/") and not any(rel.startswith(prefix) for prefix in (
            "android/builder/execld/", "android/builder/shmredirect/",
            "android/builder/prebuilt_vklib", "android/builder/prebuilt_host",
            "android/builder/prebuilt_tools", "android/builder/hostguest/",
            "android/builder/build_payload_bin",
        )) and rel != "android/builder/inputs.lock":
            unmapped.append(rel)

    derived = sorted(set(derived))
    members = ["tool/s2a"] + derived
    with tempfile.TemporaryDirectory(prefix="s2a-payload-delta-") as tmp:
        # Extract only the embedded source tree and generated subtrees relevant
        # to changed inputs, not the multi-gigabyte rootfs/tool payload wholesale.
        proc = subprocess.run(["tar", "-xzf", args.payload, "-C", tmp, *members],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        staged = Path(tmp)
        if not (staged / "tool/s2a").is_dir():
            raise SystemExit("payload.pkg did not contain tool/s2a")
        generated = ["Binaries/Android/engine/identity.json", "Binaries/Android/engine/engine.json"]
        copied = []
        for rel in generated:
            src = staged / "tool/s2a" / rel
            if not src.is_file():
                raise SystemExit(f"built payload is missing generated metadata: {rel}")
            dst = files_root / "tool/s2a" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(dst.relative_to(files_root).as_posix())

        deleted, skipped = [], []
        for status, rel in changes:
            if not any(rel == root or rel.startswith(root + "/") for root in ROOTS):
                continue
            installed = Path("tool/s2a") / rel
            if status == "D":
                deleted.append(installed.as_posix())
                continue
            src = staged / "tool/s2a" / rel
            dst = files_root / installed
            if not src.is_file() and not src.is_symlink():
                skipped.append(rel)
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_symlink():
                os.symlink(os.readlink(src), dst)
            else:
                shutil.copy2(src, dst)
            copied.append(installed.as_posix())

        replacements = []
        for rel in derived:
            src, dst = staged / rel, files_root / rel
            replacements.append(rel)
            if not src.exists():
                deleted.append(rel)
                continue
            if src.is_dir():
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst, symlinks=True)
                copied.extend(f.relative_to(files_root).as_posix()
                              for f in sorted(dst.rglob("*")) if f.is_file() or f.is_symlink())
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied.append(rel)

    def write_list(name, values):
        (out / name).write_text("\n".join(sorted(set(values))) + ("\n" if values else ""))
    write_list("CHANGED_FILES.txt", copied)
    write_list("DELETIONS.txt", deleted)
    write_list("SKIPPED.txt", skipped)
    write_list("REPLACE_DIRECTORIES.txt", replacements)
    write_list("UNMAPPED_BUILD_INPUTS.txt", unmapped)
    (out / "README.txt").write_text(
        "Optional manual delta. It is NOT downloaded or required by the APK.\n"
        "Merge files/ into the existing app-private pack-env directory, preserving relative paths.\n"
        "Before merging, remove directories listed in REPLACE_DIRECTORIES.txt.\n"
        "Apply DELETIONS.txt by removing those relative paths from pack-env.\n"
        "Generated outputs are included for the build inputs mapped in this script.\n"
        "Review UNMAPPED_BUILD_INPUTS.txt: listed builder changes have no safe automatic output mapping.\n"
        "A missing pack-env still needs a complete bootstrap payload; this delta is not a first-install environment.\n"
    )
    if proc.returncode not in (0, 2):
        raise SystemExit(proc.stderr.decode("utf-8", "replace"))
    print(f"delta files: {len(set(copied))}, deletions: {len(set(deleted))}, skipped: {len(set(skipped))}, unmapped build inputs: {len(unmapped)}")

if __name__ == "__main__":
    main()
