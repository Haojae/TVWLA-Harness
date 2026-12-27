"""Task-agnostic, safety-first dual-arm manipulation skill primitives for TVWLA-Harness.

Every skill is parameterized strictly by runtime multi-view 3D perception and kinematic state:
- ``high_clearance_pick_place``
- ``upright_transport``
- ``controlled_pour``
- ``bimanual_sync_and_handover``
- ``articulated_manipulate``
- ``push_or_align``
- ``active_stereo_scan``
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from kinematics_guard import KinematicsGuard, RobotModel, rot_axis_angle, rot_z, tilt_angle_deg
from multiview_3d import MultiViewReconstructor, Obj3D, decode_camera_views
from protocol_client import SimToolProxy


class SkillLibrary:
    """Unified, task-agnostic manipulation primitives shared across all Zero-Shot tasks."""

    def __init__(
        self,
        proxy: SimToolProxy,
        robot: RobotModel,
        guard: KinematicsGuard,
        recon: MultiViewReconstructor,
    ) -> None:
        self.proxy = proxy
        self.robot = robot
        self.guard = guard
        self.recon = recon

    # ------------------------------------------------------------------ active stereo
    def active_stereo_scan(self, target_xyz: Sequence[float], *, arm: Optional[str] = None) -> Dict[str, Any]:
        """Move the nearest idle wrist camera to a reachable lateral vantage facing ``target_xyz``."""
        tgt = np.asarray(target_xyz, dtype=np.float64)
        arm_use = arm or self.robot.prefer_arm_order(tgt)[0]
        is_left = self.robot.arms[arm_use].mount_y_hint >= 0.0
        y_lo, y_hi = (0.10, 0.33) if is_left else (-0.33, -0.10)
        dy = 0.08 if is_left else -0.08
        vantage = np.array(
            [
                float(np.clip(tgt[0] - 0.08, 0.24, 0.36)),
                float(np.clip(tgt[1] + dy, y_lo, y_hi)),
                float(np.clip(float(tgt[2]) + 0.11, self.guard.obstacles.table_z + 0.14, self.guard.obstacles.table_z + 0.19)),
            ],
            dtype=np.float64,
        )
        nat_yaw = self.robot.natural_topdown_yaw(arm_use)
        roll_deg = -16.0 if is_left else 16.0
        R_look = (
            rot_axis_angle([1.0, 0.0, 0.0], math.radians(roll_deg))
            @ rot_axis_angle([0.0, 1.0, 0.0], math.radians(-14.0))
            @ self.robot.topdown_R(arm_use, nat_yaw)
        )
        ok = self.guard.move_arm_safe(arm_use, vantage, R_look, settle_s=0.35)
        if not ok:
            ok = self.guard.move_to_stereo_overview(settle_s=0.35)
        obs = self.proxy.get_observation(cameras=self.robot.camera_names)
        return {"ok": ok, "arm": arm_use, "views": decode_camera_views(obs, self.robot)}

    # ------------------------------------------------------------------ core pick & place
    def pick_object(
        self,
        obj: Obj3D,
        *,
        preferred_arm: Optional[str] = None,
        keep_upright: bool = False,
        grasp_mode: str = "auto",
        max_retries: int = 2,
        dest_hint_xyz: Optional[Sequence[float]] = None,
        rim_dir_xy: Optional[Sequence[float]] = None,
    ) -> Tuple[bool, Optional[str], Optional[np.ndarray], float]:
        """Pick ``obj`` with high-clearance hover, close-range stereo refinement, and grasp verification.

        Returns ``(success, arm_used, R_grasp, grasp_z_offset_from_bottom)``.
        """
        ex = [f"obj_{obj.obj_id}"]
        minor_dir = np.array([-obj.major_axis_xy[1], obj.major_axis_xy[0]], dtype=np.float64)
        # Decide top-down vs rim/side grasp purely from runtime 3D geometry
        use_side = grasp_mode == "side" or (grasp_mode == "auto" and obj.height >= 0.095 and min(obj.length, obj.width) <= 0.085 and keep_upright)
        is_wide_rim = (not use_side) and (
            min(obj.length, obj.width) > 0.080
            or (keep_upright and min(obj.length, obj.width) > 0.056 and obj.height < 0.11)
        )
        is_isotropic = (obj.length / max(0.012, obj.width)) < 1.35

        for attempt in range(max_retries + 1):
            offset_xy = np.array([0.0, 0.0])
            if attempt == 1:
                offset_xy = minor_dir * 0.012
            elif attempt == 2:
                offset_xy = -minor_dir * 0.012

            center = obj.center.copy()
            center[:2] += offset_xy
            close_xy: Optional[Sequence[float]]
            if is_wide_rim:
                # Pinch the vertical container wall (default nearest -X rim, or explicit rim_dir_xy e.g. rear rim for pouring)
                rdir = np.asarray(rim_dir_xy[:2] if rim_dir_xy is not None else [-1.0, 0.0], dtype=np.float64)
                rn = float(np.linalg.norm(rdir))
                rim_u = rdir / rn if rn > 1e-6 else np.array([-1.0, 0.0])
                rim_r = max(0.022, 0.45 * min(obj.length, obj.width))
                grasp_tip = np.array(
                    [
                        center[0] + rim_u[0] * rim_r,
                        center[1] + rim_u[1] * rim_r,
                        max(obj.bottom_z + 0.015, obj.top_z - 0.016),
                    ],
                    dtype=np.float64,
                )
                close_xy = rim_u
            elif use_side:
                grasp_tip = np.array([center[0], center[1], obj.bottom_z + 0.55 * obj.height])
                close_xy = minor_dir
            else:
                # Standard top-down body grasp: fingertips just below mid-height, at least 1.0 cm above table
                grasp_z = max(self.guard.obstacles.table_z + 0.010, obj.bottom_z + min(0.022, 0.45 * obj.height))
                grasp_tip = np.array([center[0], center[1], grasp_z])
                # Isotropic objects (cubes, cylinders, spheres, cups) need no arbitrary PCA wrist twist
                close_xy = None if is_isotropic else minor_dir

            arms_try = [preferred_arm] if preferred_arm else None
            sel = self.guard.select_reachable_grasp(
                grasp_tip,
                close_xy,
                arms=arms_try,
                mode="side" if use_side else "topdown",
                gripper_opening_closure=0.0,
                hover_dz=0.085,
                dest_tip_xyz=dest_hint_xyz,
                allow_pitched_reach=(not keep_upright),
            )
            if sel is None and use_side:
                # Fall back to top-down rim/body grasp if side IK unreachable
                use_side = False
                grasp_tip = np.array([center[0], center[1], max(self.guard.obstacles.table_z + 0.012, obj.top_z - 0.020)])
                sel = self.guard.select_reachable_grasp(
                    grasp_tip,
                    None if is_isotropic else minor_dir,
                    arms=arms_try,
                    mode="topdown",
                    gripper_opening_closure=0.0,
                    hover_dz=0.085,
                    dest_tip_xyz=dest_hint_xyz,
                    allow_pitched_reach=(not keep_upright),
                )
            if sel is None:
                continue

            arm, R_grasp, _ = sel
            # 1) Open gripper if currently closed
            if self.guard.gripper_closure(arm) > 0.15:
                self.guard.set_gripper(arm, 0.0, settle_s=0.35)

            # 2) Move to corridor-local high-clearance pre-grasp hover (dynamically adapted to arm reach shell!)
            _, _, cur_tip_now = self.guard.arm_pose(arm)
            corr_z = self.guard.obstacles.corridor_max_obstacle_z(cur_tip_now[:2], grasp_tip[:2], exclude_names=ex)
            z_hover_des = min(
                self.guard.obstacles.table_z + 0.165,
                max(float(grasp_tip[2]) + 0.085, obj.top_z + 0.065, corr_z + 0.055),
            )
            is_pitched = tilt_angle_deg(R_grasp, self.robot.topdown_R(arm, 0.0)) > 6.0
            if use_side or is_pitched:
                approach_vec = R_grasp @ self.robot.arms[arm].approach_axis_local
                hover_tip = grasp_tip - approach_vec * (0.10 if use_side else 0.085)
                hover_tip[2] = float(np.clip(hover_tip[2], self.guard.obstacles.table_z + 0.04, self.guard.obstacles.table_z + 0.185))
            else:
                z_hover_min = max(float(grasp_tip[2]) + 0.045, obj.top_z + 0.025)
                found_h = self.guard.find_reachable_pose(
                    arm, grasp_tip[:2], z_hover_des, z_hover_min, R_grasp, allow_z_yaw=False
                )
                hover_tip = found_h[0] if found_h is not None else np.array([grasp_tip[0], grasp_tip[1], z_hover_min])

            if not self.guard.move_arm_safe(arm, hover_tip, R_grasp, exclude_obstacles=ex, settle_s=0.35):
                continue

            # 3) FREE close-range wrist+head stereo refinement right before descending!
            if not is_wide_rim and attempt == 0:
                obs_hover = self.proxy.get_observation(cameras=self.robot.camera_names)
                hover_views = decode_camera_views(obs_hover, self.robot)
                refined = self.recon.refine_target_close_range(hover_views, obj.center, obj.lab_mean, search_radius_m=0.075)
                if refined is not None:
                    delta_xy = refined[:2] - obj.center[:2]
                    if 0.004 <= float(np.linalg.norm(delta_xy)) <= 0.055:
                        grasp_tip[:2] += delta_xy
                        hover_tip[:2] += delta_xy
                        self.guard.move_arm_safe(arm, hover_tip, R_grasp, exclude_obstacles=ex, settle_s=0.25)

            # 4) Linear orientation-locked descent to grasp pose
            if not self.guard.move_arm_safe(
                arm,
                grasp_tip,
                R_grasp,
                exclude_obstacles=ex,
                settle_s=0.40,
                linear_cartesian=True,
                keep_upright=keep_upright,
                speed_rad_per_step=0.045,
            ):
                continue

            # 5) Smooth settled gripper close
            self.guard.set_gripper(arm, 1.0, settle_s=0.75)

            # 6) Vertical lift with upright lock (dynamically adapted to arm reach shell!)
            lift_z_des = min(
                self.guard.obstacles.table_z + 0.22,
                max(float(grasp_tip[2]) + 0.095, obj.top_z + 0.075),
            )
            lift_z_min = max(float(grasp_tip[2]) + 0.045, self.guard.obstacles.table_z + 0.080)
            found_l = self.guard.find_reachable_pose(
                arm, grasp_tip[:2], lift_z_des, lift_z_min, R_grasp, allow_z_yaw=False, allow_pitched_reach=(not keep_upright)
            )
            lift_tip = found_l[0] if found_l is not None else np.array([grasp_tip[0], grasp_tip[1], lift_z_min])
            R_lift = found_l[1] if (found_l is not None and not keep_upright) else R_grasp
            self.guard.move_arm_safe(
                arm,
                lift_tip,
                R_lift,
                exclude_obstacles=ex,
                settle_s=0.45,
                keep_upright=keep_upright,
                linear_cartesian=True,
                speed_rad_per_step=0.040 if keep_upright else 0.055,
            )

            # 7) Proprioceptive grasp verification
            if self.guard.is_holding(arm):
                grasp_z_off = max(0.008, float(grasp_tip[2]) - obj.bottom_z)
                return True, arm, R_lift, grasp_z_off

            # Empty close -> open and retry with small lateral offset
            self.guard.set_gripper(arm, 0.0, settle_s=0.35)

        return False, None, None, 0.02

    def place_held_object(
        self,
        arm: str,
        R_hold: np.ndarray,
        dest_xyz: Sequence[float],
        grasp_z_offset: float,
        *,
        exclude_obstacles: Sequence[str] = (),
        keep_upright: bool = False,
        relation: str = "on",
        payload_radius_xy: float = 0.025,
    ) -> bool:
        """Transport held object safely over/around obstacles and release gently at ``dest_xyz``."""
        dest = np.asarray(dest_xyz, dtype=np.float64)
        _, _, cur_tip = self.guard.arm_pose(arm)
        extra_z = 0.028 if relation == "in" else 0.008
        place_tip = np.array([dest[0], dest[1], float(dest[2]) + grasp_z_offset + extra_z], dtype=np.float64)
        pay_hang = max(0.0, float(grasp_z_offset) + 0.008)
        pay_rad = max(0.020, float(payload_radius_xy))
        corr_z = self.guard.obstacles.corridor_max_obstacle_z(cur_tip[:2], dest[:2], exclude_names=exclude_obstacles)
        z_clear_des = min(
            self.guard.obstacles.table_z + 0.22,
            max(float(place_tip[2]) + 0.085, corr_z + 0.060 + pay_hang),
        )
        z_clear_min = max(float(place_tip[2]) + 0.045, self.guard.obstacles.table_z + 0.080)
        # Dynamically find highest reachable hover Z + orientation (with pitched reach & slight inward XY relaxation if needed)
        found_dest = self.guard.find_reachable_pose(
            arm,
            place_tip[:2],
            z_clear_des,
            z_clear_min,
            R_hold,
            extra_tip_xyz=place_tip,
            allow_z_yaw=True,
            allow_pitched_reach=(not keep_upright),
            xy_relax_radius=(0.025 if not keep_upright else 0.015),
        )
        if found_dest is not None:
            above_dest, R_place = found_dest
            # Sync place_tip XY if gentle inward relaxation was selected
            place_tip[0], place_tip[1] = float(above_dest[0]), float(above_dest[1])
        else:
            above_dest = np.array([place_tip[0], place_tip[1], z_clear_min], dtype=np.float64)
            R_place = self.guard.select_upright_yaw_at(arm, above_dest, R_hold) or R_hold
        z_clear = float(above_dest[2])

        # High-clearance / 2D-A* obstacle-avoiding transit with held payload collision inflation
        ok_transit = self.guard.move_arm_safe(
            arm,
            above_dest,
            R_place,
            exclude_obstacles=exclude_obstacles,
            settle_s=0.40,
            keep_upright=keep_upright,
            max_tilt_deg=2.8,
            speed_rad_per_step=0.038 if keep_upright else 0.055,
            payload_hang_z=pay_hang,
            payload_radius_xy=pay_rad,
        )
        if not ok_transit:
            above_low = np.array([place_tip[0], place_tip[1], min(z_clear, float(place_tip[2]) + 0.065)], dtype=np.float64)
            ok_transit = self.guard.move_arm_safe(
                arm,
                above_low,
                R_place,
                exclude_obstacles=exclude_obstacles,
                settle_s=0.40,
                keep_upright=keep_upright,
                max_tilt_deg=2.8,
                speed_rad_per_step=0.038 if keep_upright else 0.055,
                payload_hang_z=pay_hang,
                payload_radius_xy=pay_rad,
            )
            if not ok_transit:
                return False

        # Gentle vertical descent
        ok_desc = self.guard.move_arm_safe(
            arm,
            place_tip,
            R_place,
            exclude_obstacles=exclude_obstacles,
            settle_s=0.45,
            keep_upright=keep_upright,
            linear_cartesian=True,
            max_tilt_deg=2.8,
            speed_rad_per_step=0.035 if keep_upright else 0.045,
            payload_hang_z=pay_hang,
            payload_radius_xy=pay_rad,
        )
        if not ok_desc:
            place_tip[2] += 0.020
            self.guard.move_arm_safe(
                arm,
                place_tip,
                R_place,
                exclude_obstacles=exclude_obstacles,
                settle_s=0.40,
                keep_upright=keep_upright,
                payload_hang_z=pay_hang,
                payload_radius_xy=pay_rad,
            )

        # Settled release
        self.guard.set_gripper(arm, 0.0, settle_s=0.60)

        # Vertical retract BEFORE any lateral move so fingers never hook or tip the placed item
        retract_tip = np.array([place_tip[0], place_tip[1], min(self.guard.obstacles.table_z + 0.195, max(float(place_tip[2]) + 0.10, z_clear))], dtype=np.float64)
        self.guard.move_arm_safe(
            arm,
            retract_tip,
            R_place,
            exclude_obstacles=exclude_obstacles,
            settle_s=0.30,
            linear_cartesian=True,
        )
        return True

    def high_clearance_pick_place(
        self,
        mover: Obj3D,
        dest_xyz: Sequence[float],
        *,
        dest_obj_id: Optional[int] = None,
        relation: str = "on",
        keep_upright: bool = False,
    ) -> bool:
        """Full pick-and-place (auto-routes to bimanual handover if mover & dest span left/right reach)."""
        dest = np.asarray(dest_xyz, dtype=np.float64)
        ex = [f"obj_{mover.obj_id}"] + ([f"obj_{dest_obj_id}"] if dest_obj_id is not None else [])
        pay_rad = max(0.022, 0.5 * max(mover.length, mover.width))

        # Check which arms can reach BOTH mover and dest (zero move budget!)
        shared_arm: Optional[str] = None
        for arm in self.robot.prefer_arm_order(0.5 * (mover.center + dest)):
            if (
                self.guard.check_arm_reachable(arm, mover.center, allow_pitched=(not keep_upright))
                and self.guard.check_arm_reachable(arm, dest + np.array([0, 0, 0.04]), allow_pitched=(not keep_upright))
            ):
                shared_arm = arm
                break

        if shared_arm is None and len(self.robot.arm_names) >= 2:
            return self.bimanual_handover_transfer(mover, dest, dest_obj_id=dest_obj_id, relation=relation, keep_upright=keep_upright)

        ok_pick, arm_used, R_hold, z_off = self.pick_object(
            mover, preferred_arm=shared_arm, keep_upright=keep_upright, dest_hint_xyz=dest
        )
        if not ok_pick or arm_used is None or R_hold is None:
            return False

        # Double-check dest reachability (allowing Z-yaw & optional pitched reach); if unreachable, switch to handover!
        dest_check_pt = dest + np.array([0.0, 0.0, z_off + 0.02])
        dest_ok = (
            self.guard.find_reachable_pose(
                arm_used,
                dest_check_pt[:2],
                float(dest_check_pt[2]) + 0.06,
                float(dest_check_pt[2]),
                R_hold,
                extra_tip_xyz=dest_check_pt,
                allow_z_yaw=True,
                allow_pitched_reach=(not keep_upright),
                xy_relax_radius=(0.025 if not keep_upright else 0.015),
            )
            is not None
        )
        if not dest_ok and len(self.robot.arm_names) >= 2:
            return self._complete_handover_from_held(arm_used, R_hold, z_off, mover, dest, ex, relation=relation, keep_upright=keep_upright)

        ok_place = self.place_held_object(
            arm_used,
            R_hold,
            dest,
            z_off,
            exclude_obstacles=ex,
            keep_upright=keep_upright,
            relation=relation,
            payload_radius_xy=pay_rad,
        )
        # Zero mid-air drop guarantee: if placement failed while still holding, try handover or set gently back on table!
        if not ok_place and self.guard.is_holding(arm_used):
            if len(self.robot.arm_names) >= 2:
                ok_place = self._complete_handover_from_held(
                    arm_used, R_hold, z_off, mover, dest, ex, relation=relation, keep_upright=keep_upright
                )
            if not ok_place and self.guard.is_holding(arm_used):
                rest_spot = np.array([mover.center[0], mover.center[1], mover.bottom_z], dtype=np.float64)
                self.place_held_object(arm_used, R_hold, rest_spot, z_off, exclude_obstacles=ex, keep_upright=keep_upright, relation="on", payload_radius_xy=pay_rad)
        self.guard.park_arms([arm_used], keep_grippers=False)
        return ok_place

    # ------------------------------------------------------------------ bimanual sync & handover
    def dual_parallel_pick_place(
        self,
        left_mover: Obj3D,
        left_dest_xyz: Sequence[float],
        right_mover: Obj3D,
        right_dest_xyz: Sequence[float],
        *,
        left_relation: str = "on",
        right_relation: str = "on",
    ) -> bool:
        """Simultaneously pick & place two disjoint left/right items using 1-move dual-arm calls."""
        if len(self.robot.arm_names) < 2:
            ok1 = self.high_clearance_pick_place(left_mover, left_dest_xyz, relation=left_relation)
            ok2 = self.high_clearance_pick_place(right_mover, right_dest_xyz, relation=right_relation)
            return ok1 and ok2

        arms_sorted = sorted(self.robot.arm_names, key=lambda a: -self.robot.arms[a].mount_y_hint)
        l_arm, r_arm = arms_sorted[0], arms_sorted[1]
        ex = [f"obj_{left_mover.obj_id}", f"obj_{right_mover.obj_id}"]
        z_hi = self.guard.obstacles.max_obstacle_z(ex) + 0.11

        l_tip = np.array([left_mover.center[0], left_mover.center[1], max(self.guard.obstacles.table_z + 0.010, left_mover.bottom_z + 0.018)])
        r_tip = np.array([right_mover.center[0], right_mover.center[1], max(self.guard.obstacles.table_z + 0.010, right_mover.bottom_z + 0.018)])
        l_R = self.robot.topdown_R(l_arm, self.robot.yaw_for_closing_dir(l_arm, [-left_mover.major_axis_xy[1], left_mover.major_axis_xy[0]]))
        r_R = self.robot.topdown_R(r_arm, self.robot.yaw_for_closing_dir(r_arm, [-right_mover.major_axis_xy[1], right_mover.major_axis_xy[0]]))

        # 1) Simultaneous hover
        ok = self.guard.move_dual_arms_safe(
            {l_arm: ([l_tip[0], l_tip[1], z_hi], l_R, 0.0), r_arm: ([r_tip[0], r_tip[1], z_hi], r_R, 0.0)},
            exclude_obstacles=ex,
        )
        if not ok:
            # Safe sequential fallback if dual plan self-collides
            ok1 = self.high_clearance_pick_place(left_mover, left_dest_xyz, relation=left_relation)
            ok2 = self.high_clearance_pick_place(right_mover, right_dest_xyz, relation=right_relation)
            return ok1 and ok2

        # 2) Simultaneous descend -> close -> lift
        if not self.guard.move_dual_arms_safe({l_arm: (l_tip, l_R, None), r_arm: (r_tip, r_R, None)}, exclude_obstacles=ex):
            self.guard.park_arms([l_arm, r_arm], keep_grippers=False)
            ok1 = self.high_clearance_pick_place(left_mover, left_dest_xyz, relation=left_relation)
            ok2 = self.high_clearance_pick_place(right_mover, right_dest_xyz, relation=right_relation)
            return ok1 and ok2

        self.guard.set_grippers_dual({l_arm: 1.0, r_arm: 1.0}, settle_s=0.75)
        self.guard.move_dual_arms_safe(
            {l_arm: ([l_tip[0], l_tip[1], z_hi], l_R, None), r_arm: ([r_tip[0], r_tip[1], z_hi], r_R, None)},
            exclude_obstacles=ex,
        )

        # Check both grasps; if one slipped, place the held one and retry the other sequentially
        l_ok, r_ok = self.guard.is_holding(l_arm), self.guard.is_holding(r_arm)
        ld = np.asarray(left_dest_xyz, dtype=np.float64)
        rd = np.asarray(right_dest_xyz, dtype=np.float64)
        l_off = max(0.010, float(l_tip[2]) - left_mover.bottom_z)
        r_off = max(0.010, float(r_tip[2]) - right_mover.bottom_z)
        l_pz = float(ld[2]) + l_off + (0.025 if left_relation == "in" else 0.008)
        r_pz = float(rd[2]) + r_off + (0.025 if right_relation == "in" else 0.008)

        if l_ok and r_ok:
            if self.guard.move_dual_arms_safe(
                {l_arm: ([ld[0], ld[1], z_hi], l_R, None), r_arm: ([rd[0], rd[1], z_hi], r_R, None)},
                exclude_obstacles=ex,
            ):
                self.guard.move_dual_arms_safe(
                    {l_arm: ([ld[0], ld[1], l_pz], l_R, None), r_arm: ([rd[0], rd[1], r_pz], r_R, None)},
                    exclude_obstacles=ex,
                )
                self.guard.set_grippers_dual({l_arm: 0.0, r_arm: 0.0}, settle_s=0.55)
                self.guard.move_dual_arms_safe(
                    {l_arm: ([ld[0], ld[1], z_hi], l_R, None), r_arm: ([rd[0], rd[1], z_hi], r_R, None)},
                    exclude_obstacles=ex,
                )
                self.guard.park_arms([l_arm, r_arm], keep_grippers=False)
                return True

        # Fallback: place whichever is held cleanly, then retry missed one
        if l_ok:
            self.place_held_object(l_arm, l_R, ld, l_off, exclude_obstacles=ex, relation=left_relation)
        if r_ok:
            self.place_held_object(r_arm, r_R, rd, r_off, exclude_obstacles=ex, relation=right_relation)
        self.guard.park_arms([l_arm, r_arm], keep_grippers=False)
        if not l_ok:
            l_ok = self.high_clearance_pick_place(left_mover, ld, relation=left_relation)
        if not r_ok:
            r_ok = self.high_clearance_pick_place(right_mover, rd, relation=right_relation)
        return l_ok and r_ok

    def bimanual_handover_transfer(
        self,
        mover: Obj3D,
        dest_xyz: Sequence[float],
        *,
        dest_obj_id: Optional[int] = None,
        relation: str = "on",
        keep_upright: bool = False,
    ) -> bool:
        """Transfer an object across left/right workspace boundaries via safe central staging or mid-air handover."""
        ex = [f"obj_{mover.obj_id}"] + ([f"obj_{dest_obj_id}"] if dest_obj_id is not None else [])
        donor = self.robot.prefer_arm_order(mover.center)[0]
        ok_pick, arm_used, R_hold, z_off = self.pick_object(mover, preferred_arm=donor, keep_upright=keep_upright)
        if not ok_pick or arm_used is None or R_hold is None:
            return False
        return self._complete_handover_from_held(
            arm_used, R_hold, z_off, mover, np.asarray(dest_xyz, dtype=np.float64), ex, relation=relation, keep_upright=keep_upright
        )

    def _complete_handover_from_held(
        self,
        donor: str,
        R_hold: np.ndarray,
        z_off: float,
        mover: Obj3D,
        dest: np.ndarray,
        ex: Sequence[str],
        *,
        relation: str,
        keep_upright: bool,
    ) -> bool:
        receiver = next((a for a in self.robot.arm_names if a != donor), donor)
        # Find a clear central staging spot near y = 0 reachable by BOTH donor and receiver
        # Expanded grid handles occupied table centers (e.g. multi-block layouts or center pillars)
        stage_spot: Optional[np.ndarray] = None
        for sx in (0.34, 0.30, 0.38, 0.26, 0.42, 0.45):
            for sy in (0.0, 0.05, -0.05, 0.09, -0.09, 0.13, -0.13):
                cand = np.array([sx, sy, self.guard.obstacles.table_z], dtype=np.float64)
                blocked = any(
                    (b.name not in ex) and (b.lo[0] - 0.046 <= sx <= b.hi[0] + 0.046) and (b.lo[1] - 0.046 <= sy <= b.hi[1] + 0.046)
                    for b in self.guard.obstacles.boxes
                )
                if blocked:
                    continue
                check_p = cand + np.array([0.0, 0.0, z_off + 0.02])
                if (
                    self.guard.check_arm_reachable(donor, check_p, allow_pitched=(not keep_upright))
                    and self.guard.check_arm_reachable(receiver, check_p, allow_pitched=(not keep_upright))
                ):
                    stage_spot = cand
                    break
            if stage_spot is not None:
                break

        pay_rad = max(0.022, 0.5 * max(mover.length, mover.width))
        if stage_spot is not None:
            # Safe central upright staging handover (zero drop / zero spill risk!)
            ok_stage = self.place_held_object(donor, R_hold, stage_spot, z_off, exclude_obstacles=ex, keep_upright=keep_upright, relation="on", payload_radius_xy=pay_rad)
            if not ok_stage:
                return False
            self.guard.park_arms([donor], keep_grippers=False)
            staged_obj = Obj3D(
                obj_id=mover.obj_id,
                center=np.array([stage_spot[0], stage_spot[1], self.guard.obstacles.table_z + 0.5 * mover.height]),
                lo=np.array([stage_spot[0] - 0.5 * mover.length, stage_spot[1] - 0.5 * mover.width, self.guard.obstacles.table_z]),
                hi=np.array([stage_spot[0] + 0.5 * mover.length, stage_spot[1] + 0.5 * mover.width, self.guard.obstacles.table_z + mover.height]),
                top_z=self.guard.obstacles.table_z + mover.height,
                bottom_z=self.guard.obstacles.table_z,
                length=mover.length,
                width=mover.width,
                height=mover.height,
                major_axis_xy=mover.major_axis_xy,
                label=mover.label,
                lab_mean=mover.lab_mean,
            )
            ok_repick, recv_arm, R_recv, z_off_recv = self.pick_object(
                staged_obj, preferred_arm=receiver, keep_upright=keep_upright, dest_hint_xyz=dest
            )
            if not ok_repick or recv_arm is None or R_recv is None:
                return False
            ok_final = self.place_held_object(recv_arm, R_recv, dest, z_off_recv, exclude_obstacles=ex, keep_upright=keep_upright, relation=relation, payload_radius_xy=pay_rad)
            if not ok_final and self.guard.is_holding(recv_arm):
                self.place_held_object(recv_arm, R_recv, stage_spot, z_off_recv, exclude_obstacles=ex, keep_upright=keep_upright, relation="on", payload_radius_xy=pay_rad)
            self.guard.park_arms([recv_arm], keep_grippers=False)
            return ok_final

        # Never risk dropping a held object in mid-air if central staging is unavailable; caller sets it gently on table.
        return False

    # ------------------------------------------------------------------ controlled pour
    def controlled_pour(
        self,
        source_obj: Obj3D,
        target_obj: Obj3D,
        *,
        tilt_deg: float = 110.0,
        return_source: bool = True,
    ) -> bool:
        """Pick source container upright, pour via spout-pivoted stages into target, return upright & set down."""
        rest_spot = np.array([source_obj.center[0], source_obj.center[1], source_obj.bottom_z], dtype=np.float64)
        ex = [f"obj_{source_obj.obj_id}", f"obj_{target_obj.obj_id}"]
        pref_arm = self.robot.prefer_arm_order(0.5 * (source_obj.center + target_obj.center))[0]
        # Compute pour direction BEFORE picking so rim-grasp pinches the REAR rim (leaving front pouring lip 100% unobstructed!)
        pour_dir_xy = target_obj.center[:2] - source_obj.center[:2]
        n_pd = float(np.linalg.norm(pour_dir_xy))
        u_pour = pour_dir_xy / n_pd if n_pd > 1e-4 else np.array([0.0, -1.0 if self.robot.arms[pref_arm].mount_y_hint > 0 else 1.0])
        ok_pick, arm, R_hold, z_off = self.pick_object(
            source_obj,
            preferred_arm=pref_arm,
            keep_upright=True,
            grasp_mode="topdown",
            dest_hint_xyz=target_obj.center,
            rim_dir_xy=-u_pour,
        )
        if not ok_pick or arm is None or R_hold is None:
            ok_pick, arm, R_hold, z_off = self.pick_object(
                source_obj, preferred_arm=pref_arm, keep_upright=True, grasp_mode="side", dest_hint_xyz=target_obj.center
            )
        if not ok_pick or arm is None or R_hold is None:
            return False

        spout_r = max(0.030, 0.5 * min(source_obj.length, source_obj.width))
        pour_xy = np.array(
            [
                float(target_obj.center[0] - u_pour[0] * (spout_r + 0.015)),
                float(target_obj.center[1] - u_pour[1] * (spout_r + 0.015)),
            ],
            dtype=np.float64,
        )
        pour_z_des = min(self.guard.obstacles.table_z + 0.160, max(target_obj.top_z + 0.075, source_obj.height + 0.065))
        pour_z_min = max(target_obj.top_z + 0.045, self.guard.obstacles.table_z + 0.085)
        found_p = self.guard.find_reachable_pose(
            arm,
            pour_xy,
            pour_z_des,
            pour_z_min,
            R_hold,
            preferred_close_xy=u_pour,
            allow_z_yaw=True,
        )
        if found_p is not None:
            pour_hover, R_pour_base = found_p
        else:
            pour_hover = np.array([pour_xy[0], pour_xy[1], pour_z_min], dtype=np.float64)
            R_pour_base = R_hold

        # Upright transit to pour hover
        if not self.guard.move_arm_safe(arm, pour_hover, R_pour_base, exclude_obstacles=ex, keep_upright=True, max_tilt_deg=3.0, settle_s=0.45):
            self.place_held_object(arm, R_hold, rest_spot, z_off, exclude_obstacles=ex, keep_upright=True)
            self.guard.park_arms([arm], keep_grippers=False)
            return False

        # Pour rotation axis: horizontal axis perpendicular to u_pour so container tips toward target_obj
        # Axis = [0, 0, 1] x [u_x, u_y, 0] = [-u_y, u_x, 0]; rotating +theta tips +Z toward u_pour!
        pour_axis = np.array([-u_pour[1], u_pour[0], 0.0], dtype=np.float64)
        spout_offset_local = np.array([u_pour[0] * spout_r, u_pour[1] * spout_r, max(0.02, source_obj.height - z_off)])
        spout_pivot = pour_hover + spout_offset_local
        target_tilt = max(115.0, float(tilt_deg))

        for deg in (45.0, 85.0, target_tilt):
            R_tilt = rot_axis_angle(pour_axis, math.radians(deg)) @ R_pour_base
            # Keep spout pivot directly over target container opening!
            tip_t = spout_pivot - (rot_axis_angle(pour_axis, math.radians(deg)) @ spout_offset_local)
            tip_t[2] = float(np.clip(tip_t[2], target_obj.top_z + 0.045, self.guard.obstacles.table_z + 0.175))
            ok_step = self.guard.move_arm_safe(
                arm, tip_t, R_tilt, exclude_obstacles=ex, linear_cartesian=True, settle_s=0.80 if deg >= target_tilt - 1 else 0.40, speed_rad_per_step=0.038
            )
            if not ok_step:
                # Try pure in-place wrist tilt without translation if pivoted pose exceeded IK
                self.guard.move_arm_safe(arm, pour_hover, R_tilt, exclude_obstacles=ex, settle_s=0.80)

        # Return smoothly to upright in reverse stages BEFORE translating away (zero drip, zero IK jump abort!)
        for back_deg in (70.0, 35.0, 0.0):
            R_back = rot_axis_angle(pour_axis, math.radians(back_deg)) @ R_pour_base
            self.guard.move_arm_safe(
                arm, pour_hover, R_back, exclude_obstacles=ex, settle_s=0.35 if back_deg > 0 else 0.50, speed_rad_per_step=0.042
            )

        if return_source:
            # Exclude receiving bowl + any poured contents near target_obj so returning source_cup never aborts at bowl rim
            ex_ret = list(ex)
            for b in self.guard.obstacles.boxes:
                b_xy = 0.5 * (b.lo[:2] + b.hi[:2])
                if float(np.linalg.norm(b_xy - target_obj.center[:2])) <= 0.10 and b.name not in ex_ret:
                    ex_ret.append(b.name)
            self.place_held_object(arm, R_pour_base, rest_spot, z_off, exclude_obstacles=ex_ret, keep_upright=True, relation="on")
        self.guard.park_arms([arm], keep_grippers=False)
        return True

    # ------------------------------------------------------------------ articulated manipulation
    def articulated_manipulate(
        self,
        handle_xyz: Sequence[float],
        pull_dir_xyz: Sequence[float],
        *,
        displacement_m: float = 0.16,
        grasp_mode: str = "topdown",
        use_push: bool = False,
        target_obj: Optional[Obj3D] = None,
        hinge_xyz: Optional[Sequence[float]] = None,
    ) -> bool:
        """Tangential & revolute-arc manipulation for drawers, cabinet doors, and hinged lids."""
        h_pt = np.asarray(handle_xyz, dtype=np.float64)
        d = np.asarray(pull_dir_xyz, dtype=np.float64)
        dn = float(np.linalg.norm(d))
        if dn < 1e-6:
            return False
        u = d / dn
        is_upward_lid = bool(u[2] > 0.45)
        ex_target = [f"obj_{target_obj.obj_id}"] if target_obj is not None else []

        z_lo = self.guard.obstacles.table_z + 0.018
        z_hi = self.guard.obstacles.table_z + (0.28 if is_upward_lid else 0.185)
        arm = self.robot.prefer_arm_order(h_pt)[0]
        if use_push:
            # Closed-gripper push along u (robust for closing drawers and doors!)
            R = self.robot.topdown_R(arm, self.robot.natural_topdown_yaw(arm))
            self.guard.set_gripper(arm, 1.0, settle_s=0.35)
            pre = h_pt - u * 0.055
            pre[2] = float(np.clip(pre[2], z_lo, z_hi))
            found_pre_hi = self.guard.find_reachable_pose(arm, pre[:2], min(z_hi, pre[2] + 0.07), pre[2] + 0.02, R, allow_pitched_reach=True)
            pre_hi, R_use = found_pre_hi if found_pre_hi is not None else (np.array([pre[0], pre[1], min(z_hi, pre[2] + 0.05)]), R)
            self.guard.move_arm_safe(arm, pre_hi, R_use, exclude_obstacles=ex_target, settle_s=0.30)
            self.guard.move_arm_safe(arm, pre, R_use, exclude_obstacles=ex_target, linear_cartesian=True, settle_s=0.30)
            n_steps = max(2, int(math.ceil(displacement_m / 0.05)))
            cur = pre.copy()
            for i in range(1, n_steps + 1):
                nxt = h_pt + u * (displacement_m * (i / float(n_steps)))
                nxt[2] = float(np.clip(nxt[2], z_lo, z_hi))
                if not self.guard.move_arm_safe(arm, nxt, R_use, exclude_obstacles=ex_target, linear_cartesian=True, settle_s=0.35, speed_rad_per_step=0.04):
                    break
                cur = nxt
            ret_xy = np.array([cur[0] - u[0] * 0.05, cur[1] - u[1] * 0.05], dtype=np.float64)
            found_ret = self.guard.find_reachable_pose(arm, ret_xy, min(z_hi, cur[2] + 0.07), cur[2] + 0.02, R_use, allow_pitched_reach=True)
            ret_pt = found_ret[0] if found_ret is not None else np.array([ret_xy[0], ret_xy[1], cur[2] + 0.04])
            self.guard.move_arm_safe(arm, ret_pt, R_use, exclude_obstacles=ex_target, settle_s=0.30)
            self.guard.park_arms([arm], keep_grippers=False)
            return True

        # Dedicated revolute circular-arc servo for upward hinged lids (rotates BOTH tip & gripper wrist!)
        if is_upward_lid:
            if hinge_xyz is not None and len(hinge_xyz) == 3:
                hinge_pt = np.asarray(hinge_xyz, dtype=np.float64)
            elif target_obj is not None:
                # Hinge lies on the far AABB edge opposite the tab across target_obj.center
                to_center = target_obj.center[:2] - h_pt[:2]
                cn = float(np.linalg.norm(to_center))
                h_dir = to_center / cn if cn > 0.015 else np.array([1.0, 0.0], dtype=np.float64)
                lever = max(0.11, 0.5 * max(target_obj.length, target_obj.width) + cn)
                lever = float(np.clip(lever, 0.11, 0.18))
                hinge_pt = np.array([h_pt[0] + h_dir[0] * lever, h_pt[1] + h_dir[1] * lever, max(z_lo, h_pt[2] - 0.020)], dtype=np.float64)
            else:
                h_dir = u[:2]
                hn = float(np.linalg.norm(h_dir))
                h_dir = h_dir / hn if hn > 0.15 else np.array([1.0, 0.0], dtype=np.float64)
                hinge_pt = np.array([h_pt[0] + h_dir[0] * 0.14, h_pt[1] + h_dir[1] * 0.14, max(z_lo, h_pt[2] - 0.020)], dtype=np.float64)

            r_tab = h_pt - hinge_pt
            # Horizontal hinge axis so +theta rotates r_tab upward (+Z) toward hinge_pt
            rad_xy = np.array([r_tab[0], r_tab[1], 0.0], dtype=np.float64)
            rn = float(np.linalg.norm(rad_xy))
            rad_u = rad_xy / rn if rn > 1e-4 else np.array([-1.0, 0.0, 0.0], dtype=np.float64)
            hinge_axis = np.cross(rad_u, np.array([0.0, 0.0, 1.0], dtype=np.float64))
            hinge_axis /= max(1e-9, float(np.linalg.norm(hinge_axis)))
            # Verify positive rotation lifts Z upward
            test_r = rot_axis_angle(hinge_axis, math.radians(15.0)) @ r_tab
            if test_r[2] < r_tab[2]:
                hinge_axis = -hinge_axis

            # Approach from front (-rad_u) pitched down 22..42 deg so tool stays compact & has full upward stroke
            app_xy = (-rad_u)[:2]
            sel = None
            for cand_arm in self.robot.prefer_arm_order(h_pt):
                for pitch_deg in (32.0, 42.0, 22.0):
                    R_ob = self.robot.side_approach_R(cand_arm, app_xy, pitch_down_deg=pitch_deg)
                    app_v = R_ob @ self.robot.arms[cand_arm].approach_axis_local
                    pre_c = h_pt - app_v * 0.070
                    if self.guard.check_arm_reachable(cand_arm, h_pt, R_ob) and self.guard.check_arm_reachable(cand_arm, pre_c, R_ob):
                        sel = (cand_arm, R_ob, 0.0)
                        break
                if sel is not None:
                    break
            if sel is None:
                sel = self.guard.select_reachable_grasp(h_pt, app_xy, arms=None, mode="topdown", hover_dz=0.07, allow_pitched_reach=True)
            if sel is None:
                return False
            arm, R_grasp, _ = sel
            if self.guard.gripper_closure(arm) > 0.15:
                self.guard.set_gripper(arm, 0.0, settle_s=0.30)
            app_vec = R_grasp @ self.robot.arms[arm].approach_axis_local
            pre = h_pt - app_vec * 0.070
            pre[2] = float(np.clip(pre[2], self.guard.obstacles.table_z + 0.025, z_hi))
            if not self.guard.move_arm_safe(arm, pre, R_grasp, exclude_obstacles=ex_target, settle_s=0.35):
                return False
            if not self.guard.move_arm_safe(arm, h_pt, R_grasp, exclude_obstacles=ex_target, linear_cartesian=True, settle_s=0.40):
                return False
            self.guard.set_gripper(arm, 1.0, settle_s=0.70)
            grasp_pt = h_pt.copy()
            if not self.guard.is_holding(arm):
                for off in (np.array([0.0, 0.0, -0.012]), np.array([0.014, 0.0, -0.010]), np.array([-0.012, 0.0, -0.010])):
                    self.guard.set_gripper(arm, 0.0, settle_s=0.30)
                    cand_h = h_pt + off
                    cand_h[2] = float(np.clip(cand_h[2], z_lo, z_hi))
                    if self.guard.move_arm_safe(arm, cand_h, R_grasp, exclude_obstacles=ex_target, settle_s=0.35):
                        self.guard.set_gripper(arm, 1.0, settle_s=0.70)
                        grasp_pt = cand_h
                        if self.guard.is_holding(arm):
                            break

            r_vec = grasp_pt - hinge_pt
            cur_pt = grasp_pt.copy()
            cur_R = R_grasp.copy()
            for deg in (18.0, 36.0, 56.0, 76.0, 96.0, 108.0):
                rad = math.radians(deg)
                rot_m = rot_axis_angle(hinge_axis, rad)
                tip_arc = hinge_pt + (rot_m @ r_vec)
                tip_arc[2] = float(np.clip(tip_arc[2], z_lo, z_hi))
                R_arc = rot_m @ R_grasp
                ok = self.guard.move_arm_safe(arm, tip_arc, R_arc, exclude_obstacles=ex_target, linear_cartesian=True, settle_s=0.38, speed_rad_per_step=0.038)
                if not ok:
                    ok = self.guard.move_arm_safe(arm, tip_arc, cur_R, exclude_obstacles=ex_target, linear_cartesian=False, settle_s=0.38, speed_rad_per_step=0.042)
                if not ok:
                    break
                cur_pt, cur_R = tip_arc, R_arc

            # Keep gripper CLOSED all the way through over-center past hinge vertical (>98 deg) BEFORE releasing
            # so zero-friction hinged lids tip onto their open backstop instead of falling shut under gravity!
            over_center_pt = np.array(
                [
                    hinge_pt[0] - rad_u[0] * 0.035,
                    hinge_pt[1] - rad_u[1] * 0.035,
                    min(z_hi, hinge_pt[2] + 0.105),
                ],
                dtype=np.float64,
            )
            if self.guard.move_arm_safe(arm, over_center_pt, cur_R, exclude_obstacles=ex_target, linear_cartesian=True, settle_s=0.45):
                cur_pt = over_center_pt
            self.guard.set_gripper(arm, 0.0, settle_s=0.45)
            ret = cur_pt - (cur_R @ self.robot.arms[arm].approach_axis_local) * 0.075
            ret[2] = float(np.clip(ret[2] + 0.04, z_lo, z_hi))
            self.guard.move_arm_safe(arm, ret, cur_R, exclude_obstacles=ex_target, settle_s=0.30)
            self.guard.park_arms([arm], keep_grippers=False)
            return True

        # Planar / linear drawer & door pull along tangent u in controlled 4.5 cm steps
        perp_xy = np.array([-u[1], u[0]], dtype=np.float64)
        sel = self.guard.select_reachable_grasp(
            h_pt,
            u[:2] if grasp_mode == "topdown" else perp_xy,
            arms=[arm],
            mode="side" if grasp_mode == "side" else "topdown",
            side_approach_xy=-u[:2] if float(np.linalg.norm(u[:2])) > 0.1 else [1.0, 0.0],
            hover_dz=0.075,
            allow_pitched_reach=True,
        )
        if sel is None:
            sel = self.guard.select_reachable_grasp(h_pt, u[:2], arms=None, mode="topdown", hover_dz=0.08, allow_pitched_reach=True)
        if sel is None:
            sel = self.guard.select_reachable_grasp(h_pt, None, arms=None, mode="topdown", hover_dz=0.06, allow_pitched_reach=True)
        if sel is None:
            return False
        arm, R_grasp, _ = sel
        if self.guard.gripper_closure(arm) > 0.15:
            self.guard.set_gripper(arm, 0.0, settle_s=0.30)
        app_vec = R_grasp @ self.robot.arms[arm].approach_axis_local
        pre = h_pt - app_vec * 0.075
        pre[2] = float(np.clip(pre[2], self.guard.obstacles.table_z + 0.025, z_hi))
        if not self.guard.move_arm_safe(arm, pre, R_grasp, exclude_obstacles=ex_target, settle_s=0.35):
            return False
        if not self.guard.move_arm_safe(arm, h_pt, R_grasp, exclude_obstacles=ex_target, linear_cartesian=True, settle_s=0.40):
            return False
        self.guard.set_gripper(arm, 1.0, settle_s=0.70)
        grasp_pt = h_pt.copy()
        if not self.guard.is_holding(arm):
            for off in (np.array([0.0, 0.0, -0.014]), np.array([0.015, 0.0, -0.010])):
                self.guard.set_gripper(arm, 0.0, settle_s=0.30)
                cand_h = h_pt + off
                cand_h[2] = float(np.clip(cand_h[2], z_lo, z_hi))
                if self.guard.move_arm_safe(arm, cand_h, R_grasp, exclude_obstacles=ex_target, settle_s=0.35):
                    self.guard.set_gripper(arm, 1.0, settle_s=0.70)
                    grasp_pt = cand_h
                    if self.guard.is_holding(arm):
                        break

        n_steps = max(2, int(math.ceil(displacement_m / 0.045)))
        cur = grasp_pt.copy()
        for i in range(1, n_steps + 1):
            nxt = grasp_pt + u * (displacement_m * (i / float(n_steps)))
            nxt[2] = float(np.clip(nxt[2], z_lo, z_hi))
            ok = self.guard.move_arm_safe(arm, nxt, R_grasp, exclude_obstacles=ex_target, linear_cartesian=True, settle_s=0.40, speed_rad_per_step=0.04)
            if not ok:
                ok = self.guard.move_arm_safe(arm, nxt, R_grasp, exclude_obstacles=ex_target, linear_cartesian=False, settle_s=0.40, speed_rad_per_step=0.04)
            if not ok:
                break
            cur = nxt
        self.guard.set_gripper(arm, 0.0, settle_s=0.45)
        ret = cur - app_vec * 0.075
        ret[2] = float(np.clip(ret[2] + 0.04, z_lo, z_hi))
        self.guard.move_arm_safe(arm, ret, R_grasp, exclude_obstacles=ex_target, settle_s=0.30)
        self.guard.park_arms([arm], keep_grippers=False)
        return True

    # ------------------------------------------------------------------ 6-DoF reorient pick & place
    def reorient_pick_place(
        self,
        mover: Obj3D,
        dest_xyz: Sequence[float],
        *,
        dest_obj_id: Optional[int] = None,
        relation: str = "on",
        reorient_mode: str = "stand_upright",
        axis_dir_xy: Optional[Sequence[float]] = None,
    ) -> bool:
        """Pick a sideways/horizontal object around its waist, rotate 90 deg in clear air, and place upright."""
        dest = np.asarray(dest_xyz, dtype=np.float64)
        ex = [f"obj_{mover.obj_id}"] + ([f"obj_{dest_obj_id}"] if dest_obj_id is not None else [])
        long_xy = np.asarray(axis_dir_xy[:2] if axis_dir_xy is not None else mover.major_axis_xy[:2], dtype=np.float64)
        ln = float(np.linalg.norm(long_xy))
        long_u = long_xy / ln if ln > 1e-4 else np.array([1.0, 0.0], dtype=np.float64)
        close_xy = np.array([-long_u[1], long_u[0]], dtype=np.float64)

        grasp_z = max(self.guard.obstacles.table_z + 0.010, mover.bottom_z + 0.45 * mover.height)
        grasp_tip = np.array([float(mover.center[0]), float(mover.center[1]), grasp_z], dtype=np.float64)
        # Start strictly vertical (allow_pitched_reach=False) so 90-deg wrist rotation maps long_u cleanly to global Z!
        sel = self.guard.select_reachable_grasp(
            grasp_tip, close_xy, arms=None, mode="topdown", hover_dz=0.085, allow_pitched_reach=False
        )
        if sel is None:
            sel = self.guard.select_reachable_grasp(
                grasp_tip, close_xy, arms=None, mode="topdown", hover_dz=0.085, allow_pitched_reach=True
            )
        if sel is None:
            return False

        arm, R_grasp, _ = sel
        if self.guard.gripper_closure(arm) > 0.15:
            self.guard.set_gripper(arm, 0.0, settle_s=0.35)

        hover_tip = np.array([grasp_tip[0], grasp_tip[1], min(self.guard.obstacles.table_z + 0.18, grasp_tip[2] + 0.085)], dtype=np.float64)
        if not self.guard.move_arm_safe(arm, hover_tip, R_grasp, exclude_obstacles=ex, settle_s=0.35):
            return False
        if not self.guard.move_arm_safe(arm, grasp_tip, R_grasp, exclude_obstacles=ex, linear_cartesian=True, settle_s=0.40):
            return False
        self.guard.set_gripper(arm, 1.0, settle_s=0.75)
        if not self.guard.is_holding(arm):
            self.guard.set_gripper(arm, 0.0, settle_s=0.35)
            self.guard.park_arms([arm], keep_grippers=False)
            return False

        # Lift safely into unobstructed air before rotating
        obj_len = max(0.055, float(mover.length))
        z_air = min(self.guard.obstacles.table_z + 0.25, max(self.guard.obstacles.table_z + 0.16, 0.65 * obj_len + 0.075))
        lift_tip = np.array([grasp_tip[0], grasp_tip[1], z_air], dtype=np.float64)
        self.guard.move_arm_safe(arm, lift_tip, R_grasp, exclude_obstacles=ex, linear_cartesian=True, settle_s=0.40)

        # Compute 90-deg reorientation around the gripper's world jaw-closing axis (keeps jaws clamping the waist!)
        sp = self.robot.arms[arm]
        close_world = R_grasp @ sp.closing_axis_local
        close_world[2] = 0.0
        cn = float(np.linalg.norm(close_world))
        rot_ax = close_world / cn if cn > 1e-4 else np.array([0.0, 1.0, 0.0], dtype=np.float64)

        mode_l = str(reorient_mode or "stand_upright").lower()
        if mode_l == "yaw_90":
            cand_Rs = [rot_z(math.pi / 2.0) @ R_grasp, rot_z(-math.pi / 2.0) @ R_grasp]
            place_z = float(dest[2]) + max(0.010, grasp_z - mover.bottom_z) + 0.008
        else:
            # Choose sign(s): if explicit base direction axis_dir_xy given, prefer rotation sending long_u -> [0, 0, -1]
            signs = [1.0, -1.0]
            if axis_dir_xy is not None:
                v_plus = rot_axis_angle(rot_ax, math.pi / 2.0) @ np.array([long_u[0], long_u[1], 0.0])
                signs = [1.0, -1.0] if v_plus[2] < 0.0 else [-1.0, 1.0]
            cand_Rs = [rot_axis_angle(rot_ax, s * math.pi / 2.0) @ R_grasp for s in signs]
            # Also try pure global-Z yawed variants of the 90-deg rotated pose for extra IK reachability
            for R_base_rot in list(cand_Rs):
                for dy_deg in (45.0, -45.0, 90.0, -90.0, 180.0):
                    cand_Rs.append(rot_z(math.radians(dy_deg)) @ R_base_rot)
            place_z = float(dest[2]) + 0.46 * obj_len + (0.018 if relation == "in" else 0.004)

        dest_hover = np.array([float(dest[0]), float(dest[1]), min(self.guard.obstacles.table_z + 0.25, max(z_air, place_z + 0.075))], dtype=np.float64)
        dest_place = np.array([float(dest[0]), float(dest[1]), place_z], dtype=np.float64)

        # Batch free solve_ik to pick the cleanest reachable rotated orientation at BOTH dest_hover and dest_place!
        ik_cands = []
        for R_c in cand_Rs:
            ik_cands.append(self.guard._goal_dict(arm, tip_xyz=dest_hover, R_base=R_c))
            ik_cands.append(self.guard._goal_dict(arm, tip_xyz=dest_place, R_base=R_c))
        ik_res = self.proxy.solve_ik(ik_cands)
        R_rot: Optional[np.ndarray] = None
        for idx_r, R_c in enumerate(cand_Rs):
            if 2 * idx_r + 1 < len(ik_res) and ik_res[2 * idx_r].get("reachable") and ik_res[2 * idx_r + 1].get("reachable"):
                # Prefer orientations whose tool origin stays cleanly above tabletop
                tool_p = self.robot.fingertip_to_tool_pos(arm, dest_place, R_c)
                if tool_p[2] >= self.guard.obstacles.table_z + 0.03:
                    R_rot = R_c
                    break
        if R_rot is None:
            for idx_r, R_c in enumerate(cand_Rs):
                if 2 * idx_r + 1 < len(ik_res) and ik_res[2 * idx_r].get("reachable") and ik_res[2 * idx_r + 1].get("reachable"):
                    R_rot = R_c
                    break
        if R_rot is None:
            # Set back gently without dropping
            self.guard.move_arm_safe(arm, grasp_tip, R_grasp, exclude_obstacles=ex, settle_s=0.40)
            self.guard.set_gripper(arm, 0.0, settle_s=0.50)
            self.guard.park_arms([arm], keep_grippers=False)
            return False

        # Transit & rotate in clear air above destination, lower gently, release, and back out along -approach!
        ok_t = self.guard.move_arm_safe(arm, dest_hover, R_rot, exclude_obstacles=ex, settle_s=0.45, speed_rad_per_step=0.042)
        if not ok_t:
            self.guard.move_arm_safe(arm, lift_tip, R_rot, exclude_obstacles=ex, settle_s=0.35, speed_rad_per_step=0.042)
            ok_t = self.guard.move_arm_safe(arm, dest_hover, R_rot, exclude_obstacles=ex, settle_s=0.45, speed_rad_per_step=0.042)
        if not ok_t:
            self.guard.move_arm_safe(arm, grasp_tip, R_grasp, exclude_obstacles=ex, settle_s=0.40)
            self.guard.set_gripper(arm, 0.0, settle_s=0.50)
            self.guard.park_arms([arm], keep_grippers=False)
            return False

        self.guard.move_arm_safe(arm, dest_place, R_rot, exclude_obstacles=ex, linear_cartesian=True, settle_s=0.50, speed_rad_per_step=0.035)
        self.guard.set_gripper(arm, 0.0, settle_s=0.65)
        app_rot = R_rot @ sp.approach_axis_local
        # Back straight out horizontally along -approach BEFORE lifting vertically so fingers never nudge the upright item
        back_horiz = dest_place - np.array([app_rot[0], app_rot[1], 0.0], dtype=np.float64) * 0.085
        self.guard.move_arm_safe(arm, back_horiz, R_rot, exclude_obstacles=ex, linear_cartesian=True, settle_s=0.25)
        retract = back_horiz + np.array([0.0, 0.0, 0.065], dtype=np.float64)
        retract[2] = float(np.clip(retract[2], self.guard.obstacles.table_z + 0.08, self.guard.obstacles.table_z + 0.25))
        self.guard.move_arm_safe(arm, retract, R_rot, exclude_obstacles=ex, linear_cartesian=True, settle_s=0.30)
        self.guard.park_arms([arm], keep_grippers=False)
        return True

    # ------------------------------------------------------------------ push / press / twist
    def push_press_twist(
        self,
        mode: str,
        target_xyz: Sequence[float],
        *,
        direction_xyz: Optional[Sequence[float]] = None,
        distance_m: float = 0.12,
        twist_deg: float = 90.0,
        press_travel_m: float = 0.024,
        hold_s: float = 0.60,
        target_obj: Optional[Obj3D] = None,
    ) -> bool:
        """Contact manipulation for buttons/switches (press), wide objects (push), and rotary knobs/caps (twist)."""
        m = str(mode or "push").strip().lower()
        tgt = np.asarray(target_xyz, dtype=np.float64)
        ex = [f"obj_{target_obj.obj_id}"] if target_obj is not None else []
        z_table = self.guard.obstacles.table_z

        # Auto-exclude the contacted object from obstacle collision checking even when target_id was null
        if m in ("press", "twist"):
            for b in self.guard.obstacles.boxes:
                if (b.lo[0] - 0.05 <= tgt[0] <= b.hi[0] + 0.05) and (b.lo[1] - 0.05 <= tgt[1] <= b.hi[1] + 0.05):
                    if b.name not in ex:
                        ex.append(b.name)

        if m == "press":
            arm = self.robot.prefer_arm_order(tgt)[0]
            top_z = float(target_obj.top_z) if target_obj is not None else float(tgt[2])
            press_top = np.array([float(tgt[0]), float(tgt[1]), max(z_table + 0.015, top_z)], dtype=np.float64)
            hover_pt = press_top + np.array([0.0, 0.0, 0.065], dtype=np.float64)
            down_pt = np.array([press_top[0], press_top[1], max(z_table + 0.004, press_top[2] - float(press_travel_m))], dtype=np.float64)
            found = self.guard.find_reachable_pose(
                arm, press_top[:2], float(hover_pt[2]), float(press_top[2]) + 0.03, self.robot.topdown_R(arm, self.robot.natural_topdown_yaw(arm)),
                extra_tip_xyz=down_pt, allow_z_yaw=True, allow_pitched_reach=True,
            )
            R_press = found[1] if found is not None else self.robot.topdown_R(arm, self.robot.natural_topdown_yaw(arm))
            self.guard.set_gripper(arm, 1.0, settle_s=0.35)
            if not self.guard.move_arm_safe(arm, hover_pt, R_press, exclude_obstacles=ex, settle_s=0.30):
                return False
            ok_down = self.guard.move_arm_safe(
                arm, down_pt, R_press, exclude_obstacles=ex, linear_cartesian=True, settle_s=max(0.55, float(hold_s)), speed_rad_per_step=0.032
            )
            self.guard.move_arm_safe(arm, hover_pt, R_press, exclude_obstacles=ex, linear_cartesian=True, settle_s=0.30)
            self.guard.park_arms([arm], keep_grippers=False)
            return ok_down

        if m == "push":
            d_raw = np.asarray(direction_xyz[:2] if direction_xyz is not None else [1.0, 0.0], dtype=np.float64)
            dn = float(np.linalg.norm(d_raw))
            u2 = d_raw / dn if dn > 1e-4 else np.array([1.0, 0.0], dtype=np.float64)
            matched_box = None
            for b in self.guard.obstacles.boxes:
                bc = 0.5 * (b.lo[:2] + b.hi[:2])
                rel_v = bc - tgt[:2]
                along = float(rel_v @ u2)
                lat = float(np.linalg.norm(rel_v - u2 * along))
                if (float(np.linalg.norm(rel_v)) <= 0.13) or (-0.04 <= along <= 0.14 and lat <= 0.08):
                    if b.name not in ex:
                        ex.append(b.name)
                    if matched_box is None or float(np.linalg.norm(rel_v)) < float(np.linalg.norm(0.5 * (matched_box.lo[:2] + matched_box.hi[:2]) - tgt[:2])):
                        matched_box = b

            obj_half = (0.5 * max(target_obj.length, target_obj.width)) if target_obj is not None else (
                0.5 * max(float(matched_box.hi[0] - matched_box.lo[0]), float(matched_box.hi[1] - matched_box.lo[1])) if matched_box is not None else 0.055
            )
            push_z = max(z_table + 0.018, (target_obj.bottom_z + 0.45 * target_obj.height) if target_obj is not None else (
                (float(matched_box.lo[2]) + 0.45 * float(matched_box.hi[2] - matched_box.lo[2])) if matched_box is not None else float(tgt[2])
            ))
            # Detect whether VLM passed the rear contact face vs object center!
            ref_center_xy = target_obj.center[:2] if target_obj is not None else (
                0.5 * (matched_box.lo[:2] + matched_box.hi[:2]) if matched_box is not None else tgt[:2]
            )
            is_rear_face = float((ref_center_xy - tgt[:2]) @ u2) > 0.025
            if is_rear_face:
                start_xy = tgt[:2] - u2 * 0.035
                end_xy = tgt[:2] + u2 * (float(distance_m) + 0.030)
            else:
                back_r = obj_half + 0.035
                start_xy = tgt[:2] - u2 * back_r
                end_xy = tgt[:2] + u2 * max(0.06, float(distance_m) - obj_half + 0.045)
            start_pt = np.array([float(start_xy[0]), float(start_xy[1]), push_z], dtype=np.float64)
            mid_xy = 0.5 * (start_xy + end_xy)
            arm = self.robot.prefer_arm_order([mid_xy[0], mid_xy[1], push_z])[0]
            R_push = self.robot.topdown_R(arm, self.robot.natural_topdown_yaw(arm))
            hover_pt = np.array([start_pt[0], start_pt[1], min(z_table + 0.17, push_z + 0.085)], dtype=np.float64)
            found = self.guard.find_reachable_pose(
                arm, start_pt[:2], float(hover_pt[2]), push_z + 0.04, R_push, extra_tip_xyz=start_pt, allow_z_yaw=True, allow_pitched_reach=True
            )
            if found is not None:
                hover_pt, R_push = found
            self.guard.set_gripper(arm, 1.0, settle_s=0.35)
            if not self.guard.move_arm_safe(arm, hover_pt, R_push, exclude_obstacles=ex, settle_s=0.30):
                return False
            if not self.guard.move_arm_safe(arm, start_pt, R_push, exclude_obstacles=ex, linear_cartesian=True, settle_s=0.35):
                return False
            total_travel = float(np.linalg.norm(end_xy - start_xy))
            n_steps = max(2, int(math.ceil(total_travel / 0.042)))
            cur_pt = start_pt.copy()
            for i in range(1, n_steps + 1):
                xy_i = start_xy + (end_xy - start_xy) * (i / float(n_steps))
                nxt = np.array([float(xy_i[0]), float(xy_i[1]), push_z], dtype=np.float64)
                if not self.guard.move_arm_safe(arm, nxt, R_push, exclude_obstacles=ex, linear_cartesian=True, settle_s=0.35, speed_rad_per_step=0.040):
                    break
                cur_pt = nxt
            back_pt = np.array([cur_pt[0] - u2[0] * 0.045, cur_pt[1] - u2[1] * 0.045, push_z], dtype=np.float64)
            self.guard.move_arm_safe(arm, back_pt, R_push, exclude_obstacles=ex, linear_cartesian=True, settle_s=0.25)
            up_pt = np.array([back_pt[0], back_pt[1], min(z_table + 0.17, push_z + 0.09)], dtype=np.float64)
            self.guard.move_arm_safe(arm, up_pt, R_push, exclude_obstacles=ex, linear_cartesian=True, settle_s=0.25)
            self.guard.park_arms([arm], keep_grippers=False)
            return True

        if m == "twist":
            grasp_z = max(z_table + 0.038, (target_obj.top_z - 0.024) if target_obj is not None else float(tgt[2]))
            grasp_pt = np.array([float(tgt[0]), float(tgt[1]), grasp_z], dtype=np.float64)
            close_hint = None
            if target_obj is not None and (target_obj.length / max(0.010, target_obj.width)) >= 1.25:
                close_hint = np.array([-target_obj.major_axis_xy[1], target_obj.major_axis_xy[0]], dtype=np.float64)
            sel = self.guard.select_reachable_grasp(grasp_pt, close_hint, arms=None, mode="topdown", hover_dz=0.075, allow_pitched_reach=False)
            if sel is None:
                sel = self.guard.select_reachable_grasp(grasp_pt, close_hint, arms=None, mode="topdown", hover_dz=0.075, allow_pitched_reach=True)
            if sel is None:
                return False
            arm, R_base, _ = sel
            if self.guard.gripper_closure(arm) > 0.15:
                self.guard.set_gripper(arm, 0.0, settle_s=0.30)
            hover_pt = np.array([grasp_pt[0], grasp_pt[1], min(z_table + 0.175, grasp_pt[2] + 0.075)], dtype=np.float64)
            if not self.guard.move_arm_safe(arm, hover_pt, R_base, exclude_obstacles=ex, settle_s=0.30):
                return False

            remaining_deg = float(twist_deg)
            sign = 1.0 if remaining_deg >= 0.0 else -1.0
            total_done = 0.0
            max_cycles = max(1, min(5, int(math.ceil(abs(remaining_deg) / 95.0))))
            for _cycle in range(max_cycles):
                if abs(remaining_deg) < 8.0 or self.proxy.moves_remaining <= 3:
                    break
                if not self.guard.move_arm_safe(arm, grasp_pt, R_base, exclude_obstacles=ex, linear_cartesian=True, settle_s=0.35):
                    break
                self.guard.set_gripper(arm, 1.0, settle_s=0.65)
                if not self.guard.is_holding(arm):
                    # Try probing 1 cm lower onto knob shaft
                    self.guard.set_gripper(arm, 0.0, settle_s=0.25)
                    low_pt = np.array([grasp_pt[0], grasp_pt[1], max(z_table + 0.008, grasp_pt[2] - 0.012)], dtype=np.float64)
                    if self.guard.move_arm_safe(arm, low_pt, R_base, exclude_obstacles=ex, linear_cartesian=True, settle_s=0.35):
                        grasp_pt = low_pt
                        self.guard.set_gripper(arm, 1.0, settle_s=0.65)
                chunk = min(abs(remaining_deg), 100.0)
                n_inc = max(1, int(math.ceil(chunk / 45.0)))
                cur_ang = 0.0
                for step_i in range(1, n_inc + 1):
                    ang_deg = sign * (chunk * (step_i / float(n_inc)))
                    R_tw = rot_z(math.radians(ang_deg)) @ R_base
                    ok_tw = self.guard.move_arm_safe(arm, grasp_pt, R_tw, exclude_obstacles=ex, linear_cartesian=True, settle_s=0.40, speed_rad_per_step=0.040)
                    if not ok_tw:
                        break
                    cur_ang = ang_deg
                total_done += cur_ang
                remaining_deg -= cur_ang
                self.guard.set_gripper(arm, 0.0, settle_s=0.45)
                if abs(remaining_deg) >= 8.0:
                    # Lift, unwind wrist back to R_base, and re-grasp for next ratchet turn!
                    self.guard.move_arm_safe(arm, hover_pt, R_base, exclude_obstacles=ex, settle_s=0.30)

            self.guard.move_arm_safe(arm, hover_pt, R_base, exclude_obstacles=ex, linear_cartesian=True, settle_s=0.30)
            self.guard.park_arms([arm], keep_grippers=False)
            return abs(total_done) >= 20.0

        return False

    # ------------------------------------------------------------------ universal 6-DoF waypoints
    def cartesian_waypoints(
        self,
        waypoints: Sequence[Dict[str, Any]],
        *,
        arm: Optional[str] = None,
    ) -> bool:
        """General collision-checked 6-DoF Cartesian waypoint fallback for arbitrary manipulation maneuvers."""
        if not waypoints:
            return False
        first_xyz = next((wp.get("xyz") for wp in waypoints if isinstance(wp, dict) and wp.get("xyz")), None)
        arm_use = arm if (arm in self.robot.arms) else (
            self.robot.prefer_arm_order(first_xyz)[0] if first_xyz is not None else self.robot.arm_names[0]
        )
        nat_R = self.robot.topdown_R(arm_use, self.robot.natural_topdown_yaw(arm_use))
        any_ok = False
        for wp in list(waypoints)[:8]:
            if not isinstance(wp, dict) or self.proxy.finished or self.proxy.moves_remaining <= 1:
                break
            xyz = wp.get("xyz")
            grip = wp.get("gripper")
            settle_s = float(wp.get("settle_s") or 0.40)
            if xyz is not None and isinstance(xyz, (list, tuple)) and len(xyz) >= 2:
                z_val = float(xyz[2]) if len(xyz) >= 3 else (self.guard.obstacles.table_z + 0.05)
                tip = np.array([float(xyz[0]), float(xyz[1]), z_val], dtype=np.float64)
                rpy = wp.get("rpy_deg")
                if isinstance(rpy, (list, tuple)) and len(rpy) == 3:
                    R_goal = Rotation.from_euler("xyz", [float(v) for v in rpy], degrees=True).as_matrix() @ nat_R
                else:
                    R_goal = nat_R
                ok = self.guard.move_arm_safe(
                    arm_use,
                    tip,
                    R_goal,
                    gripper=(float(grip) if grip is not None else None),
                    linear_cartesian=bool(wp.get("linear", False)),
                    settle_s=settle_s,
                )
                any_ok = any_ok or ok
            elif grip is not None:
                ok = self.guard.set_gripper(arm_use, float(grip), settle_s=settle_s)
                any_ok = any_ok or ok
        self.guard.park_arms([arm_use], keep_grippers=False)
        return any_ok
