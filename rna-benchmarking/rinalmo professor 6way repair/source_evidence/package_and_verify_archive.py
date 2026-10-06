#!/usr/bin/env python3
"""
package_and_verify_archive.py — Packaging, SHA256 Calculation, and Archive Self-Check.

Generates:
1. CHECKPOINT_SHA_MANIFEST.tsv (paths, byte sizes, sha256 of all 18 epoch checkpoints + 6 best checkpoints)
2. rinalmo_real_6way_outputs.tar.gz (containing manifest, source scripts, configs, runtime gate, training logs,
   epoch results, dev per-RNA scores, six-real scores, deltas, final consistency gate)
3. RINALMO_REAL_6WAY_ARCHIVE_SHA256.txt
4. RINALMO_ARCHIVE_SELF_CHECK.tsv (verifies archive integrity by reopening and inspecting every member)
"""

import os
import sys
import tarfile
import hashlib

REPAIR_DIR = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking/rinalmo professor 6way repair"
CKPT_DIR = os.path.join(REPAIR_DIR, "checkpoints")
ARCHIVE_NAME = "rinalmo_real_6way_outputs.tar.gz"
ARCHIVE_PATH = os.path.join(REPAIR_DIR, ARCHIVE_NAME)
ARCHIVE_SHA_PATH = os.path.join(REPAIR_DIR, "RINALMO_REAL_6WAY_ARCHIVE_SHA256.txt")
SELF_CHECK_PATH = os.path.join(REPAIR_DIR, "RINALMO_ARCHIVE_SELF_CHECK.tsv")


def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def generate_checkpoint_manifest():
    manifest_path = os.path.join(REPAIR_DIR, "CHECKPOINT_SHA_MANIFEST.tsv")
    print(f"Generating checkpoint manifest at: {manifest_path}")
    rows = []
    for cid in ["C1", "C2", "C3", "C4", "C5", "C6"]:
        # epoch checkpoints
        for ep in [1, 2, 3]:
            rel_path = f"checkpoints/{cid}/epoch_{ep}.pt"
            abs_path = os.path.join(REPAIR_DIR, rel_path)
            if os.path.exists(abs_path):
                sz = os.path.getsize(abs_path)
                sha = sha256_file(abs_path)
                rows.append((rel_path, str(sz), sha, f"{cid} Epoch {ep} Checkpoint"))
        # best checkpoint
        rel_path = f"checkpoints/{cid}/best.pt"
        abs_path = os.path.join(REPAIR_DIR, rel_path)
        if os.path.exists(abs_path):
            sz = os.path.getsize(abs_path)
            sha = sha256_file(abs_path)
            rows.append((rel_path, str(sz), sha, f"{cid} Best Dev Checkpoint"))

    # Initial checkpoints
    for init_file in ["INIT_PHYSICS_ON.pt", "INIT_PHYSICS_OFF.pt", "INIT_EARLY_ADAPTER.pt", "INIT_LATE_ADAPTER.pt"]:
        abs_path = os.path.join(REPAIR_DIR, init_file)
        if os.path.exists(abs_path):
            sz = os.path.getsize(abs_path)
            sha = sha256_file(abs_path)
            rows.append((init_file, str(sz), sha, f"Matched Step-0 Initialization Checkpoint"))

    with open(manifest_path, "w") as f:
        f.write("relative_path\tbyte_size\tsha256\tdescription\n")
        for r in rows:
            f.write("\t".join(r) + "\n")
    print(f"Wrote {len(rows)} entries to CHECKPOINT_SHA_MANIFEST.tsv")
    return manifest_path


def create_archive():
    # Gather all members to include in archive
    members = []

    # Manifests and gates
    top_files = [
        "RINALMO_REAL_6WAY_RESULTS.tsv",
        "RINALMO_REAL_6WAY_DELTAS.tsv",
        "RINALMO_ALL_EPOCH_RESULTS.tsv",
        "RINALMO_SIX_REAL_SCORES.tsv",
        "RINALMO_RUNTIME_GATE.json",
        "RINALMO_FINAL_6WAY_GATE.json",
        "RINALMO_TRAINING_CONFIG.json",
        "CHECKPOINT_SHA_MANIFEST.tsv",
        "RINALMO_MATCHED_TRAIN_IDS.txt",
        "RINALMO_MATCHED_DEV_IDS.txt",
        "RINALMO_FULL_SHAPE_SOURCE_GATE.tsv",
        "RINALMO_FULL_BPP_MANIFEST.tsv",
        "RINALMO_EPOCH_ORDER_AUDIT.tsv",
        "RINALMO_SHARED_STEP0_IDENTITY.tsv",
        "RINALMO_CANONICAL_PHYSICS_BYPASS_TEST.tsv",
        "RINALMO_CONTEXT_BOUNDARY_TEST.tsv",
        "RINALMO_TOKEN_CONTEXT_COUNTS.tsv",
        "RINALMO_OVER_CONTEXT_IDS.tsv",
    ]
    for tf in top_files:
        p = os.path.join(REPAIR_DIR, tf)
        if os.path.exists(p):
            members.append((p, tf))

    # Per-condition epoch results and dev scores
    for cid in ["C1", "C2", "C3", "C4", "C5", "C6"]:
        f1 = f"RINALMO_{cid}_EPOCH_RESULTS.tsv"
        p1 = os.path.join(REPAIR_DIR, f1)
        if os.path.exists(p1): members.append((p1, f1))

        f2 = f"RINALMO_{cid}_DEV_SCORES.tsv"
        p2 = os.path.join(REPAIR_DIR, f2)
        if os.path.exists(p2): members.append((p2, f2))

        f3 = f"RINALMO_{cid}_SIX_REAL_SCORES.tsv"
        p3 = os.path.join(REPAIR_DIR, f3)
        if os.path.exists(p3): members.append((p3, f3))

    # Source scripts
    src_dir = os.path.join(REPAIR_DIR, "source_evidence")
    if os.path.exists(src_dir):
        for fn in os.listdir(src_dir):
            if fn.endswith(".py") or fn.endswith(".sh"):
                members.append((os.path.join(src_dir, fn), os.path.join("source_evidence", fn)))

    # Output manifest
    manifest_tsv = os.path.join(REPAIR_DIR, "OUTPUT_MANIFEST.tsv")
    with open(manifest_tsv, "w") as f:
        f.write("relative_path\tsize_bytes\tsha256\n")
        for abs_p, arc_p in members:
            sz = os.path.getsize(abs_p)
            sha = sha256_file(abs_p)
            f.write(f"{arc_p}\t{sz}\t{sha}\n")
    members.append((manifest_tsv, "OUTPUT_MANIFEST.tsv"))

    print(f"Creating archive {ARCHIVE_PATH} with {len(members)} files...")
    with tarfile.open(ARCHIVE_PATH, "w:gz") as tar:
        for abs_p, arc_p in members:
            tar.add(abs_p, arcname=arc_p)

    archive_sha = sha256_file(ARCHIVE_PATH)
    archive_sz = os.path.getsize(ARCHIVE_PATH)
    print(f"Archive created! Size: {archive_sz:,} bytes | SHA256: {archive_sha}")

    with open(ARCHIVE_SHA_PATH, "w") as f:
        f.write(f"{archive_sha}  {ARCHIVE_NAME}\n")
    print(f"Written archive SHA256 to: {ARCHIVE_SHA_PATH}")

    # Self-check by reopening the tar and verifying every member
    print("Performing archive self-check...")
    self_check_rows = []
    with tarfile.open(ARCHIVE_PATH, "r:gz") as tar:
        tar_members = tar.getmembers()
        tar_names = {m.name: m for m in tar_members}

        for abs_p, arc_p in members:
            if arc_p in tar_names:
                m = tar_names[arc_p]
                f_obj = tar.extractfile(m)
                content = f_obj.read()
                mem_sha = hashlib.sha256(content).hexdigest()
                orig_sha = sha256_file(abs_p)
                match = (mem_sha == orig_sha)
                self_check_rows.append((arc_p, str(m.size), orig_sha, mem_sha, "VERIFIED" if match else "MISMATCH"))
            else:
                self_check_rows.append((arc_p, "0", "missing", "missing", "MISSING_IN_TAR"))

    all_verified = all(r[4] == "VERIFIED" for r in self_check_rows)
    with open(SELF_CHECK_PATH, "w") as f:
        f.write("member_name\tbyte_size\texpected_sha256\tarchive_sha256\tverification_verdict\n")
        for r in self_check_rows:
            f.write("\t".join(r) + "\n")

    print(f"Archive self-check written to: {SELF_CHECK_PATH} (All {len(self_check_rows)} verified: {all_verified})")
    return all_verified


def main():
    generate_checkpoint_manifest()
    ok = create_archive()
    if not ok:
        print("ERROR: Archive self-check failed!")
        sys.exit(1)
    print("Archive packaging and verification complete!")


if __name__ == "__main__":
    main()
