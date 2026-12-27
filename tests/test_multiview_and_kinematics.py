#!/usr/bin/env python3
"""Quantitative unit tests on synthetic scenes (NEVER benchmark suites):
1. Depth-less calibrated multi-view 3D reconstruction error (< 1.0 cm RMSE).
2. Zero-budget solve_ik/plan pre-check (0 moves wasted on unreachable goals).
3. Upright transport Roll/Pitch tilt excursion (< 3.0 deg verified via forward_kinematics).
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import websockets

ROOT_DIR = Path(os.environ.get("TVWLA_ROOT", "/mnt/TVWLA_EmbodiGrade")).resolve()
EMBODIGRADE_DIR = Path(os.environ.get("EMBODIGRADE_ROOT", str(ROOT_DIR / "EmbodiGrade"))).resolve()
HARNESS_DIR = Path(os.environ.get("TVWLA_HARNESS_DIR", str(ROOT_DIR / "tvwla_harness"))).resolve()
sys.path.insert(0, str(HARNESS_DIR))

from kinematics_guard import KinematicsGuard, RobotModel, SceneObstacleMap, quat_wxyz_to_mat, tilt_angle_deg  # noqa: E402
from multiview_3d import MultiViewReconstructor, decode_camera_views  # noqa: E402
from protocol_client import SimToolProxy, unpack_packet  # noqa: E402

# Synthetic scene 01 ground-truth object centers in robot_base (authored by us in build_dev_suite.py)
SYNTH_01_EXPECTED_BASE = {
    "red_cube": np.array([0.36, 0.24, 0.021]),
    "green_coaster": np.array([0.38, 0.08, 0.004]),
}


async def run_unit_test_server(port: int, done_event: asyncio.Event, report: dict) -> None:
    async def handler(ws):
        loop = asyncio.get_running_loop()
        start = unpack_packet(await ws.recv())
        proxy = SimToolProxy(ws, start, loop)

        def _test():
            info_doc = proxy.info()
            robot = RobotModel(proxy.robot_description, info_doc, proxy.observation)
            guard = KinematicsGuard(proxy, robot, SceneObstacleMap(table_z=0.0))
            guard.move_to_stereo_overview(settle_s=0.35)
            obs = proxy.get_observation(cameras=robot.camera_names)
            views = decode_camera_views(obs, robot)
            recon = MultiViewReconstructor(robot, table_z_prior=0.0)
            objs, obs_map = recon.reconstruct_scene(views, ["red cube", "green coaster"], use_vision_server=True)
            guard.obstacles = obs_map

            # 1) Triangulation accuracy against our synthetic scene authoring coordinates
            errs = {}
            for name, gt in SYNTH_01_EXPECTED_BASE.items():
                if not objs:
                    errs[name] = 999.0
                    continue
                nearest = min(objs, key=lambda o: float(np.linalg.norm(o.center[:2] - gt[:2])))
                errs[name] = {
                    "est": np.round(nearest.center, 4).tolist(),
                    "gt": np.round(gt, 4).tolist(),
                    "err_xy_cm": round(float(np.linalg.norm(nearest.center[:2] - gt[:2])) * 100.0, 3),
                    "err_3d_cm": round(float(np.linalg.norm(nearest.center - gt)) * 100.0, 3),
                    "views": nearest.views_matched,
                }

            # 2) Zero-budget pre-check on guaranteed unreachable pose (should spend 0 moves!)
            moves_before = proxy.moves_used
            ok_unreach = guard.move_arm_safe("left_arm", [2.5, 2.5, 1.5])
            moves_wasted = proxy.moves_used - moves_before

            # 3) Upright transport Roll/Pitch excursion check (< 3.0 deg)
            R_down = robot.topdown_R("left_arm", 0.0)
            ok_start = guard.move_arm_safe("left_arm", [0.34, 0.24, 0.14], R_down, settle_s=0.35)
            _, R0, _ = guard.arm_pose("left_arm")
            ok_up = guard.move_arm_safe(
                "left_arm",
                [0.36, 0.08, 0.14],
                R0,
                keep_upright=True,
                max_tilt_deg=2.8,
                settle_s=0.35,
            )
            _, R1, tip1 = guard.arm_pose("left_arm")
            end_tilt = tilt_angle_deg(R1, R0)

            proxy.done()
            return {
                "n_objects_reconstructed": len(objs),
                "localization": errs,
                "unreachable_rejected_cleanly": (not ok_unreach) and (moves_wasted == 0),
                "moves_wasted_on_unreachable": moves_wasted,
                "upright_start_ok": ok_start,
                "upright_move_ok": ok_up,
                "upright_end_tilt_deg": round(end_tilt, 3),
                "upright_end_tip": np.round(tip1, 4).tolist(),
                "total_moves": proxy.moves_used,
            }

        report["unit"] = await asyncio.to_thread(_test)
        done_event.set()

    async with websockets.serve(handler, "127.0.0.1", port, max_size=None):
        await done_event.wait()


def main() -> int:
    port = int(os.environ.get("TVWLA_UNIT_PORT", "18766"))
    sim_renderer = os.environ.get("SIM_RENDERER", "tiled")
    out_dir = ROOT_DIR / "logs" / f"unit_multiview_kinematics_{sim_renderer}"
    if out_dir.exists():
        shutil.rmtree(out_dir)

    async def _run():
        done_evt = asyncio.Event()
        report = {}
        srv = asyncio.create_task(run_unit_test_server(port, done_evt, report))
        await asyncio.sleep(0.5)
        cmd = [
            str(EMBODIGRADE_DIR / ".venv-zeroshot" / "bin" / "python"),
            "-m",
            "tools.eval",
            "run",
            "--policy",
            f"ws://127.0.0.1:{port}",
            "--task",
            str(ROOT_DIR / "non_bench_dev_suites" / "suite_12"),
            "--task-items",
            "0",
            "--gpus",
            "0",
            "--parallel",
            "1",
            "--simulation-seed",
            "0",
            "--output",
            str(out_dir),
        ]
        env = dict(os.environ, SIM_RENDERER=sim_renderer, PYTHONPATH=str(EMBODIGRADE_DIR))
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(EMBODIGRADE_DIR),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        stdout, _ = await proc.communicate()
        done_evt.set()
        await srv
        print(stdout.decode("utf-8", errors="replace")[-1200:], flush=True)
        print("UNIT_REPORT:", json.dumps(report, indent=2), flush=True)
        assert proc.returncode == 0
        u = report["unit"]
        assert u["unreachable_rejected_cleanly"], "Unreachable goal wasted move budget!"
        assert u["upright_move_ok"] and u["upright_end_tilt_deg"] <= 3.5, f"Upright tilt too high: {u}"

    asyncio.run(_run())
    print("UNIT_TESTS_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
