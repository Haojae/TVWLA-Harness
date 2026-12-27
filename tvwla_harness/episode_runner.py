"""Per-episode isolated execution loop for TVWLA-Harness on EmbodiGrade ``sim.tools/1``."""

from __future__ import annotations

import os
import tempfile
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from kinematics_guard import KinematicsGuard, RobotModel, SceneObstacleMap
from llm import LLMError, VLMClient
from multiview_3d import MultiViewReconstructor, Obj3D, decode_camera_views
from protocol_client import EpisodeFinished, SimToolProxy
from skills import SkillLibrary
from vlm_planner import UnifiedVLMPlanner


def _extract_task_queries(task: str) -> List[str]:
    """Generic noun-token hint extractor (purely grammatical, zero task-specific rules)."""
    stop = {
        "the", "and", "for", "with", "into", "onto", "from", "that", "this", "then", "first",
        "next", "put", "place", "pick", "move", "open", "close", "pour", "without", "using",
        "your", "robot", "arm", "left", "right", "both", "table", "camera", "image", "match",
        "reference", "layout", "all", "everything", "except", "back", "down", "inside", "over",
    }
    words = [w.strip(".,;:!?\"'()[]{}").lower() for w in task.split()]
    out: List[str] = []
    for w in words:
        if len(w) >= 3 and w.isalpha() and w not in stop and w not in out:
            out.append(w)
    return out[:10]


class EpisodeRunner:
    """Strictly isolated per-episode controller: zero cross-episode persistent state."""

    def __init__(self, proxy: SimToolProxy, *, use_vision_server: bool = True) -> None:
        self.proxy = proxy
        self.use_vision_server = use_vision_server
        self.history: List[str] = []

    def run(self) -> Dict[str, Any]:
        if self.proxy.finished:
            return {"status": "already_finished", "stop_reason": self.proxy.stop_reason}

        with tempfile.TemporaryDirectory(prefix="tvwla_ep_") as _ep_tmp:
            try:
                self._execute_episode()
            except EpisodeFinished:
                pass
            except Exception as exc:  # noqa: BLE001
                self.history.append(f"error: {type(exc).__name__}: {exc}")
                traceback.print_exc()
            finally:
                if not self.proxy.finished:
                    try:
                        self.proxy.done()
                    except Exception:  # noqa: BLE001
                        pass
        return {
            "trial_id": self.proxy.trial_id,
            "moves_used": self.proxy.moves_used,
            "finished": self.proxy.finished,
            "stop_reason": self.proxy.stop_reason,
            "history": list(self.history),
        }

    def _execute_episode(self) -> None:
        info_doc = self.proxy.info()
        robot = RobotModel(self.proxy.robot_description, info_doc, self.proxy.observation)
        obstacles = SceneObstacleMap(table_z=0.0)
        guard = KinematicsGuard(self.proxy, robot, obstacles)
        recon = MultiViewReconstructor(robot, table_z_prior=0.0)
        skills = SkillLibrary(self.proxy, robot, guard, recon)
        vlm = VLMClient()
        planner = UnifiedVLMPlanner(vlm, reference_image_bytes=self.proxy.reference_image_bytes)

        queries = _extract_task_queries(self.proxy.task)

        def perceive():
            obs = self.proxy.get_observation(cameras=robot.camera_names)
            views = decode_camera_views(obs, robot)
            objs, obs_map = self.proxy.run_blocking_with_heartbeat(
                recon.reconstruct_scene, views, queries, use_vision_server=self.use_vision_server
            )
            guard.obstacles = obs_map
            return views, objs

        # Spend 1 simultaneous dual-arm move to position wrist cameras into a wide-baseline stereo rig
        # (unless task asks strictly for inspection without moving the robot).
        low_task = self.proxy.task.lower()
        is_no_move_probe = ("without moving the robot" in low_task) or ("do not move the robot" in low_task)
        if not is_no_move_probe and self.proxy.moves_remaining >= 10:
            guard.move_to_stereo_overview(settle_s=0.35)

        views, objs = perceive()

        def _safe_plan(cur_views, cur_objs):
            try:
                return self.proxy.run_blocking_with_heartbeat(
                    planner.plan,
                    self.proxy.task,
                    cur_views,
                    cur_objs,
                    arms=robot.arm_names,
                    table_z=guard.obstacles.table_z,
                    moves_remaining=self.proxy.moves_remaining,
                    moves_max=self.proxy.moves_max,
                )
            except LLMError as exc:
                self.history.append(f"transient_plan_retry: {exc}")
                self.proxy.run_blocking_with_heartbeat(time.sleep, 4.0)
                old_eff = vlm.effort
                vlm.effort = "medium"
                try:
                    return self.proxy.run_blocking_with_heartbeat(
                        planner.plan,
                        self.proxy.task,
                        cur_views,
                        cur_objs,
                        arms=robot.arm_names,
                        table_z=guard.obstacles.table_z,
                        moves_remaining=self.proxy.moves_remaining,
                        moves_max=self.proxy.moves_max,
                    )
                finally:
                    vlm.effort = old_eff

        def _safe_verify(cur_views, cur_objs):
            try:
                return self.proxy.run_blocking_with_heartbeat(
                    planner.verify_and_recover,
                    self.proxy.task,
                    cur_views,
                    cur_objs,
                    self.history,
                    moves_remaining=self.proxy.moves_remaining,
                    moves_max=self.proxy.moves_max,
                )
            except LLMError as exc:
                self.history.append(f"transient_verify_retry: {exc}")
                self.proxy.run_blocking_with_heartbeat(time.sleep, 4.0)
                old_eff = vlm.effort
                vlm.effort = "medium"
                try:
                    return self.proxy.run_blocking_with_heartbeat(
                        planner.verify_and_recover,
                        self.proxy.task,
                        cur_views,
                        cur_objs,
                        self.history,
                        moves_remaining=self.proxy.moves_remaining,
                        moves_max=self.proxy.moves_max,
                    )
                finally:
                    vlm.effort = old_eff

        # Initial unified task planning
        plan_doc = _safe_plan(views, objs)
        if plan_doc.get("is_inspection_only"):
            self.history.append("inspection_only -> done")
            self.proxy.done()
            return

        pending_steps: List[Dict[str, Any]] = list(plan_doc.get("steps") or [])
        max_verify_rounds = 5 if self.proxy.moves_max >= 150 else 4
        zero_move_rounds = 0

        for verify_round in range(max_verify_rounds):
            if self.proxy.finished or self.proxy.moves_remaining <= 1:
                break

            round_moves_before = self.proxy.moves_used
            # Snapshot every object ID referenced in this plan BEFORE step 0 moves anything
            # so mid-plan perceive() renumbering can NEVER scramble object bindings!
            step_snaps: List[Dict[str, Obj3D]] = []
            id_fields = (
                "mover_id",
                "dest_id",
                "source_id",
                "target_id",
                "left_mover_id",
                "right_mover_id",
                "left_dest_id",
                "right_dest_id",
            )
            for st in pending_steps:
                snap: Dict[str, Obj3D] = {}
                for f in id_fields:
                    if st.get(f) is not None:
                        found = self._find_obj(objs, st.get(f))
                        if found is not None:
                            snap[f] = found
                step_snaps.append(snap)

            # Execute planned/recovery steps sequentially, re-perceiving cleanly between steps
            for step_idx, step in enumerate(pending_steps):
                if self.proxy.finished or self.proxy.moves_remaining <= 1:
                    break
                if step_idx > 0:
                    views, objs = perceive()
                step_moves_before = self.proxy.moves_used
                ok = self._run_step(step, objs, skills, recon, snapshots=step_snaps[step_idx])
                desc = str(step.get("description") or step.get("skill") or "step")
                dm = self.proxy.moves_used - step_moves_before
                if ok:
                    self.history.append(f"{desc} -> ok (moves={self.proxy.moves_used})")
                elif dm == 0:
                    self.history.append(
                        f"{desc} -> failed_kinematics_0_moves (skill={step.get('skill')!r}; target unreachable or invalid skill; use only pick_place/reorient_pick_place/dual_parallel_pick_place/pour/articulated_manipulate/push_press_twist/cartesian_waypoints/active_stereo_scan; moves={self.proxy.moves_used})"
                    )
                else:
                    self.history.append(f"{desc} -> failed_partial (dm={dm}, moves={self.proxy.moves_used})")

            if self.proxy.finished or self.proxy.moves_remaining <= 2:
                break

            if self.proxy.moves_used == round_moves_before:
                zero_move_rounds += 1
                if zero_move_rounds >= 2:
                    self.history.append("stopping_after_2_zero_move_rounds")
                    break
            else:
                zero_move_rounds = 0

            # Return to stereo overview for high-precision multi-view verification (1 simultaneous move)
            guard.move_to_stereo_overview(settle_s=0.35)
            views, objs = perceive()
            ver = _safe_verify(views, objs)
            if ver.get("task_complete"):
                self.history.append(f"verified_complete(round={verify_round}): {ver.get('reason', '')}")
                self.proxy.done()
                return
            pending_steps = list(ver.get("recovery_steps") or [])
            if not pending_steps:
                # Re-plan from scratch once if verifier reported incomplete without concrete recovery steps
                plan_doc = _safe_plan(views, objs)
                pending_steps = list(plan_doc.get("steps") or [])
                if not pending_steps:
                    break

        if not self.proxy.finished:
            self.proxy.done()

    def _find_obj(self, objs: Sequence[Obj3D], obj_id: Any, xyz_hint: Any = None, *, table_z: float = 0.0) -> Optional[Obj3D]:
        if obj_id is not None:
            try:
                oid = int(obj_id)
                for o in objs:
                    if o.obj_id == oid:
                        return o
            except (TypeError, ValueError):
                pass
        if isinstance(xyz_hint, (list, tuple)) and len(xyz_hint) in (2, 3):
            z_h = float(xyz_hint[2]) if len(xyz_hint) == 3 else (float(table_z) + 0.02)
            p = np.array([float(xyz_hint[0]), float(xyz_hint[1]), z_h], dtype=np.float64)
            if objs:
                nearest = min(objs, key=lambda o: float(np.linalg.norm(o.center[:2] - p[:2])))
                if float(np.linalg.norm(nearest.center[:2] - p[:2])) <= 0.08:
                    return nearest
            return Obj3D(
                obj_id=999,
                center=p,
                lo=p - np.array([0.025, 0.025, 0.02]),
                hi=p + np.array([0.025, 0.025, 0.02]),
                top_z=float(p[2]) + 0.02,
                bottom_z=max(table_z, float(p[2]) - 0.02),
                length=0.05,
                width=0.05,
                height=0.04,
                major_axis_xy=np.array([1.0, 0.0]),
                label="target",
            )
        return None

    def _resolve_from_snap(
        self,
        objs: Sequence[Obj3D],
        field_name: str,
        obj_id: Any,
        xyz_hint: Any,
        snapshots: Optional[Dict[str, Obj3D]],
        *,
        table_z: float = 0.0,
    ) -> Optional[Obj3D]:
        """Match a planned object reliably across mid-plan re-perceptions using (center_xy, lab_mean)."""
        snap = snapshots.get(field_name) if snapshots else None
        if snap is not None:
            if objs:
                best: Optional[Tuple[float, Obj3D]] = None
                for o in objs:
                    d_xy = float(np.linalg.norm(o.center[:2] - snap.center[:2]))
                    if d_xy > 0.09:
                        continue
                    d_lab = float(np.linalg.norm(o.lab_mean[1:] - snap.lab_mean[1:]))
                    cost = d_xy + 0.0015 * d_lab
                    if best is None or cost < best[0]:
                        best = (cost, o)
                if best is not None:
                    return best[1]
            return snap
        return self._find_obj(objs, obj_id, xyz_hint, table_z=table_z)

    def _resolve_dest_xyz(
        self,
        objs: Sequence[Obj3D],
        field_name: str,
        dest_id: Any,
        dest_xyz: Any,
        relation: str,
        snapshots: Optional[Dict[str, Obj3D]] = None,
        *,
        table_z: float = 0.0,
    ) -> Tuple[Optional[np.ndarray], Optional[int]]:
        if dest_id is not None:
            d_obj = self._resolve_from_snap(objs, field_name, dest_id, None, snapshots, table_z=table_z)
            if d_obj is not None:
                z = d_obj.bottom_z + 0.015 if relation == "in" else d_obj.top_z
                return np.array([float(d_obj.center[0]), float(d_obj.center[1]), float(z)], dtype=np.float64), d_obj.obj_id
        if isinstance(dest_xyz, (list, tuple)) and len(dest_xyz) in (2, 3):
            z_d = float(dest_xyz[2]) if len(dest_xyz) == 3 else float(table_z)
            return np.array([float(dest_xyz[0]), float(dest_xyz[1]), z_d], dtype=np.float64), None
        return None, None

    def _run_step(
        self,
        step: Dict[str, Any],
        objs: Sequence[Obj3D],
        skills: SkillLibrary,
        recon: MultiViewReconstructor,
        snapshots: Optional[Dict[str, Obj3D]] = None,
    ) -> bool:
        kind = str(step.get("skill") or "").strip().lower()
        tz = recon.table_z

        if kind in ("pick_place", "upright_pick_place"):
            mid = step.get("mover_id") if step.get("mover_id") is not None else (step.get("object_id") if step.get("object_id") is not None else step.get("target_id"))
            mxyz = step.get("mover_xyz")
            mover = self._resolve_from_snap(objs, "mover_id", mid, mxyz, snapshots, table_z=tz)
            rel = str(step.get("relation") or "on").lower()
            dxyz = step.get("dest_xyz") or step.get("target_xyz") or step.get("goal_xyz") or step.get("place_xyz")
            dest, dest_oid = self._resolve_dest_xyz(objs, "dest_id", step.get("dest_id"), dxyz, rel, snapshots, table_z=tz)
            if mover is None or dest is None:
                return False
            keep_up = bool(step.get("keep_upright", False)) or (kind == "upright_pick_place")
            return skills.high_clearance_pick_place(
                mover, dest, dest_obj_id=dest_oid, relation=rel, keep_upright=keep_up
            )

        if kind == "reorient_pick_place":
            mid = step.get("mover_id") if step.get("mover_id") is not None else step.get("target_id")
            mover = self._resolve_from_snap(objs, "mover_id", mid, step.get("mover_xyz"), snapshots, table_z=tz)
            rel = str(step.get("relation") or "on").lower()
            dxyz = step.get("dest_xyz") or step.get("target_xyz") or step.get("goal_xyz")
            dest, dest_oid = self._resolve_dest_xyz(objs, "dest_id", step.get("dest_id"), dxyz, rel, snapshots, table_z=tz)
            if mover is None:
                return False
            if dest is None:
                dest = np.array([float(mover.center[0]), float(mover.center[1]), tz], dtype=np.float64)
            return skills.reorient_pick_place(
                mover,
                dest,
                dest_obj_id=dest_oid,
                relation=rel,
                reorient_mode=str(step.get("reorient_mode") or "stand_upright"),
                axis_dir_xy=step.get("axis_dir_xy"),
            )

        if kind == "dual_parallel_pick_place":
            lm = self._resolve_from_snap(objs, "left_mover_id", step.get("left_mover_id"), None, snapshots, table_z=tz)
            rm = self._resolve_from_snap(objs, "right_mover_id", step.get("right_mover_id"), None, snapshots, table_z=tz)
            ld, _ = self._resolve_dest_xyz(objs, "left_dest_id", step.get("left_dest_id"), step.get("left_dest_xyz"), "on", snapshots, table_z=tz)
            rd, _ = self._resolve_dest_xyz(objs, "right_dest_id", step.get("right_dest_id"), step.get("right_dest_xyz"), "on", snapshots, table_z=tz)
            if lm is None or rm is None or ld is None or rd is None:
                return False
            return skills.dual_parallel_pick_place(lm, ld, rm, rd)

        if kind == "pour":
            src = self._resolve_from_snap(objs, "source_id", step.get("source_id"), None, snapshots, table_z=tz)
            tgt = self._resolve_from_snap(objs, "target_id", step.get("target_id"), None, snapshots, table_z=tz)
            if src is None or tgt is None:
                return False
            return skills.controlled_pour(
                src,
                tgt,
                tilt_deg=float(step.get("tilt_deg") or 115.0),
                return_source=bool(step.get("return_source", True)),
            )

        if kind == "articulated_manipulate":
            t_obj = None
            if step.get("target_id") is not None:
                t_obj = self._resolve_from_snap(objs, "target_id", step.get("target_id"), None, snapshots, table_z=tz)
            handle_xyz = step.get("handle_xyz") or step.get("target_xyz")
            if handle_xyz is None and t_obj is not None:
                handle_xyz = t_obj.center.tolist()
            pull_dir = step.get("pull_dir_xyz") or step.get("direction_xyz") or [-1.0, 0.0, 0.0]
            if handle_xyz is None:
                return False
            return skills.articulated_manipulate(
                handle_xyz,
                pull_dir,
                displacement_m=float(step.get("displacement_m") or 0.16),
                grasp_mode=str(step.get("grasp_mode") or "topdown"),
                use_push=bool(step.get("use_push", False)),
                target_obj=t_obj,
                hinge_xyz=step.get("hinge_xyz"),
            )

        if kind == "push_press_twist":
            t_obj = None
            tid = step.get("target_id") if step.get("target_id") is not None else step.get("mover_id")
            if tid is not None:
                t_obj = self._resolve_from_snap(objs, "target_id", tid, None, snapshots, table_z=tz)
            txyz = step.get("target_xyz") or step.get("mover_xyz")
            if txyz is None and t_obj is not None:
                txyz = t_obj.center.tolist()
            if txyz is None:
                return False
            if isinstance(txyz, (list, tuple)) and len(txyz) == 2:
                txyz = [float(txyz[0]), float(txyz[1]), tz + 0.02]
            return skills.push_press_twist(
                str(step.get("mode") or "push"),
                txyz,
                direction_xyz=step.get("direction_xyz") or step.get("pull_dir_xyz"),
                distance_m=float(step.get("distance_m") or step.get("displacement_m") or 0.12),
                twist_deg=float(step.get("twist_deg") or 90.0),
                press_travel_m=float(step.get("press_travel_m") or 0.024),
                hold_s=float(step.get("hold_s") or 0.60),
                target_obj=t_obj,
            )

        if kind == "cartesian_waypoints":
            wps = step.get("waypoints")
            if not isinstance(wps, list) or not wps:
                return False
            return skills.cartesian_waypoints(wps, arm=step.get("arm"))

        if kind == "active_stereo_scan":
            tgt = step.get("target_xyz")
            if tgt is None and step.get("target_id") is not None:
                t_obj = self._resolve_from_snap(objs, "target_id", step.get("target_id"), None, snapshots, table_z=tz)
                if t_obj is not None:
                    tgt = t_obj.center.tolist()
            if tgt is None:
                tgt = [0.34, 0.0, tz + 0.05]
            res = skills.active_stereo_scan(tgt)
            return bool(res.get("ok"))

        return False
