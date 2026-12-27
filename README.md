# TVWLA-Harness (EmbodiGrade Zero-Shot · Agent Track)

**TVWLA-Harness** is a 100% self-developed, task-agnostic 3D embodied manipulation Agent framework by **WanrenAI** (`Haojie Yang (杨皓杰)`, `Haojae@163.com`), engineered for the **EmbodiGrade Zero-Shot (Sim) · Agent** track over the official `sim.tools/1` WebSocket interface.

## Highlights & Protocol v1.0 Compliance

- **Strictly Standard Tools Only**: Uses exclusively the 7 official `STANDARD_TOOLS` (`info`, `get_observation`, `forward_kinematics`, `solve_ik`, `plan`, `move`, `done`). Zero privileged or solver tool imports/calls.
- **Zero Depth Channel Usage (Rule 6)**: Operates purely on calibrated multi-view RGB images (`cam_high`, `cam_left_wrist`, `cam_right_wrist`), camera intrinsics/extrinsics, and robot proprioception (`depth=False`).
- **Single Fixed System & Strict Episode Isolation (Rules 3 & 4)**: One frozen unified system prompt (`tvwla_harness/vlm_planner.py`) and one general task-agnostic dual-arm manipulation skill library (`tvwla_harness/skills.py`). Every WebSocket connection instantiates a fresh `EpisodeRunner` with temporary per-episode storage and zero cross-episode memory.
- **Zero Benchmark Rollout Feedback**: Developed and validated exclusively on independent, self-authored non-benchmark synthetic suites (`suite_12`, `suite_rtx4`, `suite_hard6`; full lineage in `DEV_LOG.md`).
- **Offline Sandbox Compatible**: Local auxiliary vision models (`IDEA-Research/grounding-dino-base`, `google/owlv2-base-patch16-ensemble`, `facebook/sam2.1-hiera-small`) run 100% offline (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`); VLM API calls route strictly via environment variables (`TVWLA_LLM_BASE_URL` / `OPENAI_BASE_URL`, `TVWLA_LLM_API_KEY` / `OPENAI_API_KEY`).

## Architecture

| Module | Responsibility |
|---|---|
| `tvwla_harness/protocol_client.py` | EVA MessagePack codec, `sim.tools/1` WebSocket client, activity watchdog keepalive, and automatic `<= 0.12 rad/row` step-delta densification |
| `tvwla_harness/vision_server.py` | Offline local HTTP server hosting frozen GroundingDINO-base, OWLv2-base, and SAM 2.1 weights |
| `tvwla_harness/multiview_3d.py` | Depth-less calibrated multi-view 3D space-carving visual hull + epipolar stereo triangulation + texture-adaptive MAD LAB foreground segmentation + close-range refinement |
| `tvwla_harness/kinematics_guard.py` | Zero-budget `solve_ik`/`plan`/`forward_kinematics` pre-check, pitched-wrist reach fallback, 2D grid A\* obstacle bypass, held-payload collision inflation, obstacle-checked `park_arms`, Roll/Pitch-locked Cartesian compiler, and explicit settle-row execution |
| `tvwla_harness/skills.py` | Task-agnostic dual-arm primitives: `high_clearance_pick_place`, `upright_transport` (rim-wall pinch & `0.21°` tilt lock), `controlled_pour` (rear-rim pinch & staged upright return), `dual_parallel_pick_place`, `bimanual_handover_transfer`, `articulated_manipulate`, `reorient_pick_place`, `push_press_twist`, `cartesian_waypoints`, `active_stereo_scan` |
| `tvwla_harness/vlm_planner.py` | Single frozen unified VLM planner & closed-loop multi-view verifier supporting optional `reference_image` |
| `tvwla_harness/episode_runner.py` | Per-episode isolated execution controller with snapshot-based multi-step object tracking |
| `tvwla_harness/ws_server.py` | Async `sim.tools/1` WebSocket server (`ws://127.0.0.1:8000`) |
| `tvwla_harness/freeze.py` & `MANIFEST.json` | Deterministic SHA256 artifact freeze manifest |
| `tvwla_harness/audit_compliance.py` | Automated hygiene, anti-gaming, naming, and submission schema auditor |

## Quickstart (Official Isolated Evaluation)

### 1. Install Dependencies & Pre-Stage Frozen Vision Weights (Before Going Offline)

```bash
pip install -e ./tvwla_harness
python tvwla_harness/download_weights.py
```

### 2. Configure VLM Endpoint via Environment Variables

```bash
export OPENAI_BASE_URL="https://<your-official-proxy>/v1"
export OPENAI_API_KEY="<your-api-key>"
export TVWLA_LLM_MODEL="gpt-6.3-astra"
export TVWLA_LLM_EFFORT="high"
```

### 3. Launch Offline Vision Service & `sim.tools/1` WebSocket Server

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 bash tvwla_harness/launch_server.sh
```

Or start each service explicitly:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python tvwla_harness/vision_server.py --host 127.0.0.1 --port 18983 --device cuda &
TVWLA_VISION_URLS=http://127.0.0.1:18983 python tvwla_harness/ws_server.py --host 127.0.0.1 --port 8000
```

### 4. Evaluate with EmbodiGrade Official Harness

```bash
python -m tools.eval run \
  --policy ws://127.0.0.1:8000 \
  --task <suite_path> \
  --simulation-seed 0 \
  --output <output_dir>
```

## Development Log & Compliance Audit

- Full non-benchmark development history, quantitative unit tests, and ablation logs: [DEV_LOG.md](DEV_LOG.md)
- Frozen file hashes: [MANIFEST.json](MANIFEST.json)
- Run automated compliance check:

```bash
python tvwla_harness/audit_compliance.py .
```
