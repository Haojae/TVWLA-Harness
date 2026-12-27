#!/usr/bin/env python3
"""Freeze TVWLA-Harness for EmbodiGrade Zero-Shot evaluation by recording SHA-256 digests."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TRACKED = [
    "pyproject.toml",
    "download_weights.py",
    "llm.py",
    "vision_server.py",
    "protocol_client.py",
    "kinematics_guard.py",
    "multiview_3d.py",
    "skills.py",
    "vlm_planner.py",
    "episode_runner.py",
    "ws_server.py",
    "launch_server.sh",
    "audit_compliance.py",
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def read_embodigrade_commit() -> str:
    candidates = [
        os.environ.get("EMBODIGRADE_COMMIT_FILE", ""),
        os.path.join(os.path.dirname(HERE), "embodigrade_commit.txt"),
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            return open(c, encoding="utf-8").read().strip()
    repo = os.path.join(os.path.dirname(HERE), "EmbodiGrade")
    if os.path.isdir(os.path.join(repo, ".git")):
        return subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    return ""


def main() -> int:
    files = {}
    comb = hashlib.sha256()
    for rel in TRACKED:
        p = os.path.join(HERE, rel)
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        digest = sha256_file(p)
        files[rel] = digest
        comb.update(f"{rel}:{digest}\n".encode("utf-8"))

    manifest = {
        "name": "TVWLA-Harness",
        "track": "zero-shot",
        "category": "Agent",
        "runtime_interface": "websocket",
        "protocol": "sim.tools/1",
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "embodigrade_commit": read_embodigrade_commit(),
        "auxiliary_vision_models": [
            "IDEA-Research/grounding-dino-base",
            "google/owlv2-base-patch16-ensemble",
            "facebook/sam2.1-hiera-small",
        ],
        "combined_sha256": comb.hexdigest(),
        "files": files,
    }
    out = os.path.join(HERE, "MANIFEST.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")
    print(
        f"[TVWLA-Harness] frozen -> {out} (sha256={manifest['combined_sha256'][:16]}, "
        f"embodigrade={manifest['embodigrade_commit'][:12]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
