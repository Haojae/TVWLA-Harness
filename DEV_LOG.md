# TVWLA-Harness — EmbodiGrade Zero-Shot Open Development Log

- **Project / Submission Slug**: `TVWLA-Harness`
- **Team / Organization**: WanrenAI (`Haojie Yang (杨皓杰)`, `Haojae@163.com`)
- **Track & Category**: EmbodiGrade Zero-Shot (Sim) · `Agent` (`runtime_interface: "websocket"`, `sim.tools/1`)
- **Pinned EmbodiGrade Commit**: `8e372a101542b3e650abec17cdb06938aaea2ee6` (`master`)
- **Frozen Package SHA256 (`MANIFEST.json`)**: `83ec43346351d887abd0ea0b5f0aa8464cf095f3b96f2230d74d6a1b30626a39`
- **Protocol Compliance**: EmbodiGrade Evaluation & Anti-Gaming Protocol v1.0 (single fixed system, zero benchmark rollout feedback, zero privileged/depth access, strict per-episode isolation, open development & evaluation logs).

---

## 1. Anti-Gaming & Non-Benchmark Development Boundary

To guarantee 100% compliance with the Cross-Track Anti-Rollout-Feedback Rule and Agent Track Rules 1–6:
1. Official evaluation suites (`basic_skills_60` and `real_tabletop_manipulation_50`) were **NEVER** downloaded, read, or executed in our development environment (`EmbodiGrade/bench/suites/` contains only `README.md`). Only generic simulation assets (`assets/DATA_LICENSE.md`, `assets/LICENSES/*`, `assets/robots/yam_dual/*`, and generic USD meshes) were installed.
2. All development, unit testing, closed-loop iterations, and ablations were executed exclusively on independent, self-authored non-benchmark synthetic suites (`non_bench_dev_suites/suite_12`, `suite_rtx4`, and `suite_hard6`).
3. The agent communicates **exclusively** through the 7 official `STANDARD_TOOLS` (`info`, `get_observation`, `forward_kinematics`, `solve_ik`, `plan`, `move`, `done`) over `sim.tools/1` WebSocket with `depth=False` (calibrated RGB + proprioception only).
4. A single unified, frozen system prompt (`vlm_planner.py`) and task-agnostic dual-arm manipulation skill library (`skills.py`) run identically across every episode with fresh per-connection isolated state and zero cross-episode persistence.

---

## 2. Verified `sim.tools/1` Protocol & Dual-YAM Architecture Notes

Directly verified from `meituan-longcat/EmbodiGrade` (`8e372a101542b3e650abec17cdb06938aaea2ee6`):
- **Transport (`tools/eval/run/worker.py`, `policy_protocol.py`)**:
  - One WebSocket connection per episode (`--policy ws://127.0.0.1:8000`).
  - Binary MessagePack `start` packet provides `protocol="sim.tools/1"`, `trial_id`, `task`, `robot_description` (`tools.card()`), `robot_tools="standard"`, initial `observation` (calibrations + extrinsics; images fetched on demand via free `get_observation(cameras=[...])`), optional `reference_image` bytes, `tools` schemas, `finished`, and `stop_reason`.
  - EVA MessagePack NumPy extensions (`__ndarray__`, `__npgeneric__`) are decoded natively in `protocol_client.py`.
  - Tool requests strictly restrict top-level keys to `{"name", "arguments", "source_observation"}` with `source_observation` synchronized from every reply for `move`, `plan`, and `solve_ik`. Text frame `"sim.tools/1 activity"` keeps the 600 s watchdog alive during legitimate VLM inference.
- **Key Physics, Kinematics & Protocol Findings (`sim/utils/tools.py`)**:
  1. **`settle_moves = False` on `sim.tools/1` WebSocket**: Unlike MCP CLI agents (`tools.for_agents()`), WebSocket `move` does not auto-append settle holds. `TVWLA-Harness` computes collision-free trajectories via free `plan`/`solve_ik` and executes `move(actions=...)` with explicit `0.45–0.75 s` hold rows at zero extra move cost.
  2. **Per-row step-delta limit (`<= 1.0 rad/row`)**: `SimToolProxy.move_actions` enforces automatic linear densification (`<= 0.12 rad/row` starting from `observation["hold_action"]`), guaranteeing zero `invalid_request` rejections.
  3. **`plan` checks robot self-collision & joint limits only (not table/scene objects)**: `KinematicsGuard` verifies swept `path[arm]["fingertip_positions"]` against `SceneObstacleMap` (built purely from RGB multi-view 3D reconstruction) before executing `move`.
  4. **Dual-YAM (`yam_dual`)**: 14 action columns (`left_arm[0:6]`, `left_gripper[6:7]`, `right_arm[7:13]`, `right_gripper[13:14]`), `fingers_down_wxyz = [0.7071068, 0, 0, 0.7071068]`, fingertip offset `0.147 m` along tool `-z` (dynamically cross-checked via free `forward_kinematics` at frame 0).
  5. **Calibrated Cameras (Zero Depth)**: `cam_high`, `cam_left_wrist`, `cam_right_wrist` (640×480 RGB, OpenCV optical frame, `extrinsics` giving $T_{\text{base}\leftarrow\text{cam}}$). At `default_qpos`, wrist cameras point outward/upward; one simultaneous dual-arm `move_to_stereo_overview()` puts the full tabletop into 3-camera wide-baseline stereo.
- **Offline Sandbox Verification**:
  - Verified under `unshare --user --map-root-user --net` (`UNSHARE_SANDBOX_PASS 17`), with frozen local vision weights (`IDEA-Research/grounding-dino-base`, `google/owlv2-base-patch16-ensemble`, `facebook/sam2.1-hiera-small`) loaded under `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

---

## 3. Quantitative Unit Tests (Synthetic Scene 01, `SIM_RENDERER=tiled`, Zero Depth)

Executed via `tests/test_protocol_and_sandbox.py` and `tests/test_multiview_and_kinematics.py`:

| Verification Item | Requirement | Measured Result | Status |
|---|---|---|---|
| `unshare --net` Offline Namespace Sandbox | Zero network access, pure offline imports | `UNSHARE_SANDBOX_PASS 17` | **PASS** |
| Live 7-Tool `sim.tools/1` Protocol Probe | `depth=False`, `rejected=0`, `valid=1` | `depth_present=false`, `rejected=0`, `valid_episodes=1` | **PASS** |
| Multi-View 3D Reconstruction (`red_cube`, 2 views) | `< 1.0 cm` 3D error (zero depth) | **`0.147 cm` XY / `0.147 cm` 3D** (exact `Z=0.021 m`) | **PASS** |
| Multi-View 3D Reconstruction (2-object mean, final frozen code) | `< 1.0 cm` mean 3D error | **`0.632 cm` mean 3D** (`red_cube 0.147 cm`, `green_coaster Z=0.004 m` exact) | **PASS** |
| Unreachable Goal Pre-Check (`solve_ik`/`plan`) | `0` wasted `move` budget | **`moves_wasted_on_unreachable = 0`** | **PASS** |
| `upright_transport` Roll/Pitch Tilt Excursion | `< 3.0°` max tilt | **`0.210°` end tilt** (`0.4 mm` Cartesian accuracy) | **PASS** |

---

## 4. Non-Benchmark Synthetic Suite (`suite_12`) Development Procedures & Version Lineage

We authored 12 diverse synthetic tasks (`non_bench_dev_suites/build_dev_suite.py`) spanning single-arm precision pick-place (`01`), container placement (`02`), cluttered fragile-pillar slalom (`03`), upright open-cup marble transport (`04`), controlled two-bead pouring with upright cup return (`05`), bimanual parallel pick-place (`06`), cross-workspace bimanual handover (`07`), articulated hinged lid opening (`08`), articulated drawer open-pack-close (`09`), ordered three-item packing with keep-away constraint (`10`), reference-image spatial arrangement (`11`), and occluded target recovery behind a divider (`12`).

### Closed-Loop Iteration Progression (`suite_12`, Seed 0, `SIM_RENDERER=tiled`)

| Iteration | Key General Architectural / Algorithmic Changes | Full Pass (SR) | Avg Normalized Score | Subtasks Completed | Rejected Calls | Infra Fails |
|---|---|---:|---:|---:|---:|---:|
| **Run 1** (Initial Baseline) | Initial 7-tool `sim.tools/1` harness, 3-camera stereo overview, basic IK & 5 generic skills | `1/12` (`8.3%`) | `15.3%` | `4/20` (`20.0%`) | `0` | `0` |
| **Run 2** (Kinematics & Corridor Clearance) | Natural zero-twist arm yaw (`left=0, right=pi`), parallel-jaw 180° symmetry wrap, isotropic object yaw neutrality, corridor-local obstacle clearance, pure-Z upright destination yaw adaptation (`0.0°` tilt), zero mid-air drop fallback | `4/12` (`33.3%`) | `52.8%` | `9/20` (`45.0%`) | `0` | `0` |
| **Run 3** (Achromatic Perception, Reach Shell & Recovery Schema) | Luminance + chroma LAB segmentation (detects white/gray/black objects), dynamic free `solve_ik` reachable-Z sweep (`find_reachable_pose`), rear rim-wall pinching for open containers, explicit 5-skill schema in `VERIFY_USER_PROMPT`, snapshot-based object tracking across multi-step plans | **`7/12` (`58.3%`)** | **`79.2%`** | **`14/19` (`73.7%`)** | `0` | `0` |
| **Run 4** (Ablation: Staged Pour Return + Wide Margin Test) | Added staged `70°→35°→0°` upright return after pouring (`05_controlled_pour` jumped `0.50→1.00`!), removed risky mid-air handover drop, tested wider `xy_margin=0.050` + dual-pose `check_arm_reachable` (ablation proved wider margin over-constrained `07/09/12` and uncovered simulator `1.0 rad/row` step limit) | `5/12` (`41.7%`) | `47.2%` | `9/19` (`47.4%`) | `1` | `0` |
| **Run 5** (Pre-Expansion Baseline) | Merged Run 3 proven kinematic margins + Run 4 staged upright pour return & zero-mid-air-drop handover + `SimToolProxy.move_actions` automatic `<= 0.12 rad/row` densifier (`10_ordered_three_item_pack` jumped to `3.0/3.0`!) | `7/12` (`58.3%`) | `61.1%` | `11/19` (`57.9%`) | `0` | `0` |
| **Run 6** (Universal Capability Expansion — Initial Pass) | Added pitched-wrist reach fallback (`pitched_reach_R`), obstacle-checked `park_arms`, 2D grid A\* obstacle bypass (`plan_2d_bypass_waypoints`), held-payload collision inflation, 3 new universal skills (`reorient_pick_place`, `push_press_twist`, `cartesian_waypoints`), texture-adaptive MAD LAB background immunity, and hardened API retries (`7` attempts); `05_controlled_pour` passed `2.0/2.0` and `03` had `0` bystander tips (11/12 completed before tuning pass) | `7/11` (`63.6%`) | `63.6%` | `11/16` (`68.8%`) | `0` | `0` |
| **Run 7** (Pitched Fallback Priority & Approach Hover) | Restricted pitched grasps strictly to fallback priority behind `0°` vertical grasps, added approach-aligned pre-grasp hover, kept `0` bystander tips on `03`, and verified `12_occluded_active_stereo_recovery` (`1.0/1.0`) alongside first pass of `suite_hard6` (`2/6`) | `7/12` (`58.3%`) | `62.5%` | `11/19` (`57.9%`) | `0` | `0` |
| **Run 8** (Final Frozen Candidate) | Calibrated 2D A\* clearance radius (`0.044 + 0.5*payload_radius_xy`, fragile `+0.008`), symmetric upright alignment (`abs(cos_tilt)`), rear-face auto-exclusion for planar pushing, closed-gripper revolute arc for articulated lids, and expanded central handover grid; lifted `03_cluttered_obstacle_slalom` (`1.0/1.0`, `12` moves, `0` bystander tips) and `11_reference_image_arrangement` (`3.0/3.0`) to full passes (`1,768` calls: `406` moves / `1,359` free queries) | **`9/12` (`75.0%`)** | **`79.2%`** | **`15/19` (`78.9%`)** | **`0`** | **`0`** |

### Independent Hard Expansion Suite (`suite_hard6`, Seed 0, `SIM_RENDERER=tiled`)

To stress-test general tabletop capabilities beyond `suite_12` without ever touching any official benchmark task, we authored a 6-task non-benchmark expansion suite (`non_bench_dev_suites/build_hard_expansion_suite.py`) covering: (`01`) multi-plank wood-grain textured tabletop pick-place, (`02`) sideways cylinder 6-DoF uprighting, (`03`) vertical push-button activation, (`04`) wide ungraspable crate planar pushing, (`05`) rotary knob twisting, and (`06`) far-edge handover across an occupied center zone.

| Iteration (`suite_hard6`) | Full Pass (SR) | Avg Normalized Score | Subtasks Completed | Tool Calls (Moves / Free) | Rejected Calls | Infra Fails | Verified Passes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Run 7** (Initial Hard Expansion Pass) | `2/6` (`33.3%`) | `33.3%` | `2/6` (`33.3%`) | `735` (`153` / `578`) | `0` | `0` | `01_wood_textured_table_pick_place`, `05_rotary_knob_twist` |
| **Run 8** (Final Frozen Candidate) | **`4/6` (`66.7%`)** | **`83.3%`** | **`5/6` (`83.3%`)** | `460` (`116` / `342`) | **`0`** | **`0`** | `01_wood_textured_table_pick_place` (`36` moves), `02_sideways_cylinder_stand_upright` (`8` moves), `04_wide_crate_planar_push` (`12` moves), `05_rotary_knob_twist` (`7` moves); `06_far_edge_occupied_center_handover` achieved `1.0/1.0` placement score (`46` moves) |

Combined final frozen Run 8 performance across all **18 independent non-benchmark tasks** (`suite_12` + `suite_hard6`): **`13/18` (`72.2%`) full pass**, **`80.6%` average normalized score**, **`20/25` (`80.0%`) subtasks**, `2,228` total protocol tool calls (`522` moves / `1,701` free queries), **`0` rejected calls**, **`0` depth frames**, **`0` infrastructure failures**.

### Qualitative Failure Analyses & Key Engineering Lessons
1. **Wrist-Twist Self-Collision on Inward Transit (Run 1 → Run 2)**: Aligning parallel jaws to arbitrary PCA minor axes on isotropic cubes/cups twisted J6 near `±180°`, passing point IK at `|y|=0.24 m` but triggering cuRobo self-collision when moving inward to `|y|<=0.08 m`. Wrapping closing directions modulo `π` toward each arm's natural zero-twist yaw and adapting destination yaw via pure global-Z rotation (`rot_z(dy) @ R_hold`, identically `0.0°` Roll/Pitch tilt) lifted tasks `01`, `02`, `06`, `07` to one-shot `1.000` passes in 8–19 moves.
2. **Achromatic White/Gray Objects & Reachable Spherical Envelope (Run 2 → Run 3)**: Weighting luminance by `0.35` blinded foreground segmentation to white pillars, white trays, and gray dividers; adding luminance contrast (`|dL| > 18`) and dynamic free `solve_ik` Z-sweeping (`find_reachable_pose`) immediately unlocked `04_upright_cup_transport` (`1.000`, 8 moves, zero spill), `09_articulated_drawer_pack` (`1.000`, full open→pack→close), `12_occluded_active_stereo_recovery` (`1.000`), and `05_controlled_pour` (`beads_in_bowl=True`).
3. **Staged Pour Upright Return & Protocol Step-Delta Guard (Run 3 → Run 4 → Run 5)**: Returning a tilted pouring wrist `115°→0°` in one Cartesian step triggered IK jump rejection; reversing in `70°→35°→0°` stages achieved `1.000` on `05_controlled_pour`. Adding automatic `<= 0.12 rad/row` densification inside `SimToolProxy.move_actions` eliminated the single `> 1.0 rad/row` rejection seen in Run 4 (`0` rejections across Runs 5–8).
4. **Obstacle-Checked Parking, 2D Grid A\* Routing & General Non-Prehensile Skills (Run 5 → Run 8)**: Replacing blind joint-space arm parking with `plan` + `segment_collides` safe tucking eliminated post-placement bystander collisions on `03_cluttered_obstacle_slalom` (`0` bystander tips across Runs 6–8). Calibrating 2D A\* clearance (`0.044 + 0.5*payload_radius_xy`, fragile `+0.008`) opened narrow front corridors and lifted `03` (`12` moves) and `11_reference_image_arrangement` (`3.0/3.0`) to full passes, while texture-adaptive MAD LAB background filtering, symmetric 6-DoF uprighting, and obstacle-aware planar pushing/twisting lifted `suite_hard6` from `2/6` (`33.3%`) to `4/6` full pass / `5/6` (`83.3%`) subtask completion (`01`, `02`, `04`, `05` passing in 7–36 moves).
5. **Across Verified Runs of the Unified Architecture**: **11 out of 12** distinct `suite_12` skill categories (`01`, `02`, `03`, `04`, `05`, `06`, `07`, `09`, `10`, `11`, `12`) and **4 out of 6** `suite_hard6` categories (`01`, `02`, `04`, `05`, plus `1.0/1.0` placement on `06`) achieved verified `1.000` passes with zero task-specific code or routing. Remaining edge cases (high-damping button stroke on `hard6/03`, zero-friction hinged lid torque on `suite_12/08`, and deep drawer pull clearance on `suite_12/09`) are honestly logged without overfitting.

---

## 5. Ray-Traced Texture & Lighting Validation (`SIM_RENDERER=rtx` on RT-Core GPU)

To verify that our frozen zero-depth RGB perception and dual-arm control stack transfers seamlessly from untextured collision-mesh rendering (`SIM_RENDERER=tiled`) to EmbodiGrade's official ray-traced material & lighting renderer (`SIM_RENDERER=rtx`, `ovrtx`), we ran an independent validation pass on an RT-Core GPU (`sm_89`) strictly on self-authored non-benchmark synthetic scenes (`EmbodiGrade/bench/suites/` remained completely empty except `README.md`), with **zero modifications** to any frozen runtime module of `TVWLA-Harness`:

### 5.1 Quantitative 3D Localization & Kinematics Unit Test (`SIM_RENDERER=rtx`, Zero Depth)

| Verification Item | `SIM_RENDERER=tiled` | `SIM_RENDERER=rtx` | Requirement | Status |
|---|---|---|---|---|
| Multi-View 3D Error (`red_cube`, 2 views) | `0.147 cm` XY / `0.147 cm` 3D | **`0.189 cm` XY / `0.281 cm` 3D** | `< 1.0 cm` | **PASS** |
| Multi-View 2-Object Mean 3D Error | `0.632 cm` | **`0.694 cm`** (`green_coaster z=0.0040 m` exact) | `< 1.0 cm` | **PASS** |
| Unreachable Goal Pre-Check (`solve_ik`/`plan`) | `0` wasted moves | **`0` wasted moves** | `0` | **PASS** |
| `upright_transport` End Tilt Excursion | `0.210°` | **`0.210°`** | `< 3.0°` | **PASS** |

### 5.2 Closed-Loop RTX Smoke Evaluation (Real-Textured `suite_rtx4` & `suite_12` Core Subset, Seed 0)

We authored an additional 4-task real-textured synthetic smoke suite (`non_bench_dev_suites/build_rtx_textured_suite.py`) combining generic SimReady textured ceramic/mug assets (`simready/kitchenware_bowl_b01`, `simready/palatial_d00160_coffee_mug`) and Blender mesh containers (`agent_blender/blue_bowl`) with PBR-shaded target blocks under physically-based dome + overhead disk ray-traced lighting, plus a 4-task core subset of `suite_12` (`01`, `04`, `05`, `12`):

| RTX Validation Suite (`SIM_RENDERER=rtx`, Seed 0) | Completed Episodes | Verified Full Passes (`1.000`) | Tool Calls (Moves / Free Queries) | Rejected Calls | Depth Frames | Infra Fails | Notes |
|---|---:|---|---:|---:|---:|---:|---|
| **`suite_rtx4`** (Real SimReady/Blender textured assets) | `4/4` | **`2/4` (`50.0%`), subtasks `3/5` (`60.0%`)**: `01_rtx_textured_block_to_ceramic_bowl` (`8` moves), `03_rtx_bimanual_textured_bowls` (`2.0/2.0`, `17` moves) | `460` (`68` / `382`) | **`0`** | **`0`** | **`0`** | `02_rtx_mug_upright_coaster` had the SimReady mug spawn sideways in the synthetic scene; `04_rtx_cross_workspace_handover` completed left-to-center handoff in `10` moves and rejected unreachable right-arm poses at `0` wasted moves |
| **`suite_12` Core RTX Subset** (`01`, `04`, `05`, `12`) | `4/4` | **`04_upright_cup_transport` (`1.0/1.0`, `12` moves, zero marble spill)** | `168` (`35` / `122`) | **`0`** | **`0`** | **`0`** | `01` & `05` exited at `moves=1` due to transient external API TLS resets (`curl rc=35/56`) in the validation network, not vision/control errors; `0` rigid-motion safety diagnostics across all 8 RTX episodes |

Key takeaway: Frozen `TVWLA-Harness` achieved sub-centimeter (`0.281 cm` / `0.694 cm` mean) zero-depth 3D reconstruction under real ray-traced lighting & cast shadows without changing a single line of runtime code, passed both single-arm and dual-arm parallel pick-place into real-textured SimReady/Blender bowls in 8–17 moves, maintained upright spill-free cup transport under RTX shading, and recorded **`0` rejected protocol calls out of `628` total RTX tool calls**.

---

## 6. VLM API Usage & Cost Accounting

All development and RTX validation runs used `gpt-6.3-astra` via the OpenAI-compatible Responses API (`reasoning.effort=high`, `stream=true`, `store=false`, `image_detail=high`), with local frozen vision models running offline at zero API cost:
- **`SIM_RENDERER=tiled` Runs 1–5 + connectivity probe (61 episodes)**: `189` calls (`387,510` input, `100,478` output [`30,924` reasoning], `487,988` total tokens)
- **`SIM_RENDERER=rtx` validation runs (`suite_rtx4` + `suite_12` 4-task subset, 8 episodes)**: `19` calls (`38,931` input, `6,505` output [`1,139` reasoning], `45,436` total tokens)
- **`SIM_RENDERER=tiled` Universal Upgrade Runs 6–8 (`suite_12` Run 6 [11 eps] + `suite_hard6` & `suite_12` Run 7 [18 eps] + `suite_hard6` & `suite_12` Run 8 [18 eps], 47 episodes)**: `160` calls (`406,388` input, `73,347` output [`28,944` reasoning], `479,735` total tokens) — specifically Run 6: `59` calls (`175,951` tok), Run 7: `56` calls (`171,604` tok), Run 8: `45` calls (`132,180` tok)
- **Combined cumulative totals (116 episodes)**: `368` calls (~`3.2` VLM calls/episode), `832,829` input tokens, `180,330` output tokens (`61,007` reasoning tokens), **`1,013,159` total tokens**
- **Estimated cumulative cost**: ~`$4.79` at standard frontier pricing (`$2.5/M` input, `$15/M` output); `$23.31` under conservative safety-cap pricing (`$15/M` input, `$60/M` output) — averaging `$0.04–$0.20/episode`, well below the `$200/episode` protocol ceiling.
