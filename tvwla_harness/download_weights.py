#!/usr/bin/env python3
"""Pre-stage frozen open-vocabulary vision weights locally for offline sandbox execution."""

from __future__ import annotations

import os
import sys

MODELS = (
    "IDEA-Research/grounding-dino-base",
    "google/owlv2-base-patch16-ensemble",
    "facebook/sam2.1-hiera-small",
)


def main() -> int:
    from huggingface_hub import snapshot_download

    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    for repo_id in MODELS:
        print(f"[TVWLA-Harness] ensuring cached weights for {repo_id} ...", flush=True)
        path = snapshot_download(repo_id=repo_id, max_workers=2)
        print(f"[TVWLA-Harness] cached {repo_id} -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
