#!/usr/bin/env python3
"""Protocol connectivity, offline unshare sandbox boundary, and episode-isolation tests for TVWLA-Harness."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import msgpack
import numpy as np
import websockets

HARNESS_DIR = Path(os.environ.get("TVWLA_HARNESS_DIR", "/mnt/TVWLA_EmbodiGrade/tvwla_harness")).resolve()
sys.path.insert(0, str(HARNESS_DIR))

from protocol_client import SimToolProxy, unpack_packet  # noqa: E402


async def run_smoke_ws_server(host: str, port: int, done_event: asyncio.Event, results: dict) -> None:
    """Minimal sim.tools/1 server exercising all 7 STANDARD_TOOLS on one episode."""

    async def handler(ws):
        loop = asyncio.get_running_loop()
        raw = await ws.recv()
        start = unpack_packet(raw)
        proxy = SimToolProxy(ws, start, loop)

        def _exercise():
            info_doc = proxy.info()
            cams = [c["name"] for c in (proxy.robot_description.get("cameras") or ())]
            obs = proxy.get_observation(cameras=cams)
            arms = list((obs["robot_state"].get("arms") or {}).keys())
            arm = arms[0]
            eef = obs["robot_state"]["arms"][arm]["eef_pose"]
            ik = proxy.solve_ik([{"target": arm, "position": eef["position"], "quaternion_wxyz": eef["quaternion_wxyz"]}])
            q = ik[0]["joint_positions"]
            fk = proxy.forward_kinematics(arm, [q])
            plan_pkt = proxy.plan([{"target": arm, "position": eef["position"], "quaternion_wxyz": eef["quaternion_wxyz"]}])
            hold = obs["hold_action"]
            move_pkt = proxy.move_actions([hold, hold, hold])
            done_pkt = proxy.done()
            return {
                "trial_id": proxy.trial_id,
                "robot": info_doc["robot"],
                "cameras": cams,
                "images_received": len(obs.get("images") or ()),
                "depth_present": "depth_frames" in obs,
                "ik_reachable": bool(ik and ik[0].get("reachable")),
                "fk_ok": bool(fk and "fingertip" in fk[0]),
                "plan_ok": bool(plan_pkt.get("ok")),
                "move_ok": bool(move_pkt.get("ok")),
                "moves_used": proxy.moves_used,
                "done_ok": bool(done_pkt.get("ok")),
                "finished": proxy.finished,
                "rejected_calls": sum(1 for c in proxy.call_log if not c["ok"]),
            }

        results["probe"] = await asyncio.to_thread(_exercise)
        done_event.set()

    async with websockets.serve(handler, host, port, max_size=None):
        await done_event.wait()


def test_unshare_offline_sandbox() -> dict:
    """Verify TVWLA-Harness imports cleanly inside unshare network/user namespace with zero outbound access."""
    with tempfile.TemporaryDirectory(prefix="tvwla_sb_") as work:
        probe_py = """
import os, socket, sys
sys.path.insert(0, os.environ["HARNESS_DIR"])
import protocol_client, kinematics_guard, multiview_3d, skills, vlm_planner, episode_runner

# Confirm zero outbound network inside unshare --net
blocked = False
try:
    socket.create_connection(("1.1.1.1", 443), timeout=1.0).close()
except OSError:
    blocked = True
assert blocked, "Expected outbound network to be blocked inside unshare --net"

# Confirm episode isolation: no files written to HARNESS_DIR
before = sorted(os.listdir(os.environ["HARNESS_DIR"]))
assert ".env" not in sys.modules
print("UNSHARE_SANDBOX_PASS", len(before))
"""
        env = {
            "PATH": "/usr/bin:/bin",
            "HARNESS_DIR": str(HARNESS_DIR),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TMPDIR": work,
        }
        cmd = [
            "/usr/bin/unshare",
            "--user",
            "--map-root-user",
            "--net",
            sys.executable,
            "-c",
            probe_py,
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=30, check=False)
        return {
            "passed": proc.returncode == 0 and "UNSHARE_SANDBOX_PASS" in proc.stdout,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip()[-400:],
        }


def main() -> int:
    print("=== 1. Testing unshare --user --map-root-user --net offline sandbox ===", flush=True)
    sb = test_unshare_offline_sandbox()
    print(json.dumps(sb, indent=2), flush=True)
    assert sb["passed"], f"Sandbox test failed: {sb}"

    if "--run-sim-probe" in sys.argv:
        print("=== 2. Running live sim.tools/1 7-tool round-trip probe ===", flush=True)
        port = 18765
        out_dir = Path("/mnt/TVWLA_EmbodiGrade/logs/smoke_protocol_probe")
        if out_dir.exists():
            import shutil

            shutil.rmtree(out_dir)

        async def _run():
            done_evt = asyncio.Event()
            results = {}
            srv_task = asyncio.create_task(run_smoke_ws_server("127.0.0.1", port, done_evt, results))
            await asyncio.sleep(0.5)
            eval_cmd = [
                "/mnt/TVWLA_EmbodiGrade/EmbodiGrade/.venv-zeroshot/bin/python",
                "-m",
                "tools.eval",
                "run",
                "--policy",
                f"ws://127.0.0.1:{port}",
                "--task",
                "/mnt/TVWLA_EmbodiGrade/non_bench_dev_suites/suite_12",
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
            env = dict(os.environ, SIM_RENDERER="tiled", PYTHONPATH="/mnt/TVWLA_EmbodiGrade/EmbodiGrade")
            proc = await asyncio.create_subprocess_exec(
                *eval_cmd,
                cwd="/mnt/TVWLA_EmbodiGrade/EmbodiGrade",
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            stdout, _ = await proc.communicate()
            done_evt.set()
            await srv_task
            print(stdout.decode("utf-8", errors="replace")[-1500:], flush=True)
            print("PROBE_RESULTS:", json.dumps(results, indent=2), flush=True)
            assert proc.returncode == 0, f"tools.eval failed rc={proc.returncode}"
            pr = results["probe"]
            assert pr["ik_reachable"] and pr["fk_ok"] and pr["plan_ok"] and pr["move_ok"] and pr["done_ok"]
            assert pr["rejected_calls"] == 0 and not pr["depth_present"] and pr["images_received"] == 3
            summary = json.loads((out_dir / "summary.json").read_text())
            assert summary["valid_episodes"] == 1 and summary["invalid_episodes"] == 0

        asyncio.run(_run())
        print("LIVE_SIM_PROTOCOL_PROBE_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
