#!/usr/bin/env python3
"""Automated compliance & hygiene auditor for TVWLA-Harness on EmbodiGrade Zero-Shot.

Checks:
1. Naming Iron Law: zero forbidden version strings (V16/V17/V18/_r2/etc.)
2. Zero leaked credentials, API keys, .env files, or private proxy/host URLs
3. Zero privileged / solver tool usage or imports
4. Zero depth channel usage (depth_frames, pixels back-projection, .depth.npz)
5. Zero task-ID / benchmark-task branching or legacy workspace paths
6. Optional validation of submissions/TVWLA-Harness/submission.yaml schema
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import List, Tuple

FORBIDDEN_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("version_suffix", re.compile(r"\bTVWLA[-_ ]Harness[-_ ]?(?:V\d+|v\d+|r\d+)\b|\bV1[678]\b|_r2\b")),
    ("api_key_literal", re.compile(r"sk-[A-Za-z0-9]{16,}")),
    ("private_server_ip", re.compile(r"124\.88\.174\.125|10\.24\.253\.10|seetacloud\.com")),
    ("legacy_paths", re.compile(r"/data1/TVWLA|/mnt/TVWLA_Harness_V18|/Users/haojieyang/单子/wanrenai/TVWLA_Agent")),
    ("privileged_api", re.compile(r"\bSOLVER_TOOLS\b|\bRobotToolsPrivileged\b|sim\.world\.privileged|solver_(?:pick|place|pour|move|grasp)|get_scene_state|get_score")),
    ("depth_usage", re.compile(r"\.depth\.npz|back_project\(|depth_m\b")),
    ("benchmark_routing", re.compile(r"basic_skills_60/\d+|real_tabletop_manipulation_50/\d+|60_unscrew_cup_lid")),
]

SELF_NAME = os.path.basename(__file__)


def scan_tree(root: Path) -> List[str]:
    issues: List[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in (".git", "__pycache__", ".venv", ".venv-zeroshot", ".venv-harness") for part in path.parts):
            continue
        if path.name == ".env":
            issues.append(f"SECRET_FILE: .env present inside release tree: {path}")
            continue
        if path.name == SELF_NAME:
            continue
        if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".mp4", ".usdz", ".usd", ".pt", ".safetensors", ".pyc"):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for label, pat in FORBIDDEN_PATTERNS:
            for m in pat.finditer(text):
                line_no = text.count("\n", 0, m.start()) + 1
                issues.append(f"{label}: {path.relative_to(root)}:{line_no} -> {m.group(0)!r}")
    return issues


def check_submission_yaml(path: Path) -> List[str]:
    issues: List[str] = []
    if not path.is_file():
        return [f"MISSING_SUBMISSION_YAML: {path}"]
    text = path.read_text(encoding="utf-8")
    required_fragments = [
        'schema_version: "1.0"',
        'protocol_version: "1.0"',
        'model_slug: "TVWLA-Harness"',
        'team_name: "WanrenAI"',
        'organization: "WanrenAI"',
        'contact_email: "Haojae@163.com"',
        'tracks: ["zero-shot"]',
        'model_categories: ["Agent"]',
        'runtime_interface: "websocket"',
        "single_fixed_system: true",
        "no_rollout_feedback_iteration: true",
        "three_day_artifact_release: true",
        "protocol_acknowledged: true",
        "fixed_harness_and_tools: true",
        "no_task_specific_routing: true",
    ]
    for frag in required_fragments:
        if frag not in text:
            issues.append(f"SUBMISSION_YAML_MISSING: {frag}")
    return issues


def main() -> int:
    ap = argparse.ArgumentParser(description="Compliance auditor for TVWLA-Harness")
    ap.add_argument("target", type=Path, help="Directory to audit (e.g. release_TVWLA-Harness)")
    ap.add_argument("--submission-yaml", type=Path, default=None)
    args = ap.parse_args()

    issues = scan_tree(args.target.resolve())
    if args.submission_yaml is not None:
        issues.extend(check_submission_yaml(args.submission_yaml.resolve()))

    report = {
        "target": str(args.target.resolve()),
        "passed": len(issues) == 0,
        "issue_count": len(issues),
        "issues": issues,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
