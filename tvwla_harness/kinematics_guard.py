"""Zero-budget kinematic modeling, swept-path collision checking, upright trajectory compilation,
and post-move settling for TVWLA-Harness on EmbodiGrade ``sim.tools/1``.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from protocol_client import EpisodeFinished, SimToolProxy


def quat_wxyz_to_mat(q_wxyz: Sequence[float]) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    q = q / max(1e-12, float(np.linalg.norm(q)))
    return Rotation.from_quat(q, scalar_first=True).as_matrix()


def mat_to_quat_wxyz(R: np.ndarray) -> List[float]:
    q = Rotation.from_matrix(np.asarray(R, dtype=np.float64)).as_quat(scalar_first=True)
    if q[0] < 0:
        q = -q
    return [float(x) for x in q]


def rot_z(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rot_axis_angle(axis: Sequence[float], angle_rad: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(u))
    if n < 1e-9 or abs(angle_rad) < 1e-9:
        return np.eye(3, dtype=np.float64)
    return Rotation.from_rotvec((u / n) * float(angle_rad)).as_matrix()


def tilt_angle_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Angle in degrees between the gravity-aligned local approach axes of R_a and R_b."""
    za = R_a[:, 2]
    zb = R_b[:, 2]
    # Also check global z-projection drift of all axes mapped by R_a @ R_b^T
    dR = R_a @ R_b.T
    v = dR @ np.array([0.0, 0.0, 1.0])
    cos_t = float(np.clip(v[2], -1.0, 1.0))
    return math.degrees(math.acos(cos_t))


@dataclass
class ArmSpec:
    name: str
    arm_slice: slice
    gripper_name: Optional[str]
    gripper_slice: Optional[slice]
    joint_limits: np.ndarray  # N x 2
    approach_axis_local: np.ndarray  # unit vector in tool frame pointing to fingertips
    closing_axis_local: np.ndarray  # unit vector in tool frame along jaw closing direction
    fingertip_m: float
    fingers_down_R: np.ndarray  # 3x3 reachable fingers-down orientation in robot_base
    mount_y_hint: float  # +Y left, -Y right in robot_base


@dataclass
class AABB3D:
    name: str
    lo: np.ndarray  # [x_min, y_min, z_min]
    hi: np.ndarray  # [x_max, y_max, z_max]
    is_fragile: bool = False

    def contains_with_margin(self, pts: np.ndarray, xy_margin: float, z_margin: float) -> np.ndarray:
        lo = self.lo - np.array([xy_margin, xy_margin, z_margin])
        hi = self.hi + np.array([xy_margin, xy_margin, z_margin])
        return np.all((pts >= lo[None, :]) & (pts <= hi[None, :]), axis=-1)


@dataclass
class SceneObstacleMap:
    """Episode-local 3D obstacle model built strictly from RGB multi-view perception."""

    table_z: float = 0.0
    boxes: List[AABB3D] = field(default_factory=list)

    def max_obstacle_z(self, exclude_names: Sequence[str] = ()) -> float:
        ex = set(exclude_names)
        zmax = self.table_z
        for b in self.boxes:
            if b.name not in ex:
                zmax = max(zmax, float(b.hi[2]))
        return zmax

    def _segment_hits_box_2d(
        self, xy_a: np.ndarray, xy_b: np.ndarray, b: AABB3D, radius: float
    ) -> bool:
        a = np.asarray(xy_a[:2], dtype=np.float64)
        c = np.asarray(xy_b[:2], dtype=np.float64)
        lo = b.lo[:2] - radius
        hi = b.hi[:2] + radius
        # Sample 13 points along the 2D segment for fast exact-enough AABB intersection
        ts = np.linspace(0.0, 1.0, 13)[:, None]
        pts = a[None, :] * (1.0 - ts) + c[None, :] * ts
        return bool(np.any((pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0]) & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1])))

    def corridor_max_obstacle_z(
        self,
        xy_a: Sequence[float],
        xy_b: Sequence[float],
        *,
        radius: float = 0.085,
        exclude_names: Sequence[str] = (),
    ) -> float:
        """Max obstacle top Z only along the 2D corridor from ``xy_a`` to ``xy_b``."""
        ex = set(exclude_names)
        a = np.asarray(xy_a[:2], dtype=np.float64)
        c = np.asarray(xy_b[:2], dtype=np.float64)
        zmax = self.table_z
        for b in self.boxes:
            if b.name in ex:
                continue
            r = radius + (0.015 if b.is_fragile else 0.0)
            if self._segment_hits_box_2d(a, c, b, r):
                zmax = max(zmax, float(b.hi[2]))
        return zmax

    def blocking_boxes_on_segment(
        self,
        xy_a: Sequence[float],
        xy_b: Sequence[float],
        z_clearance: float,
        *,
        radius: float = 0.065,
        exclude_names: Sequence[str] = (),
    ) -> List[AABB3D]:
        ex = set(exclude_names)
        a = np.asarray(xy_a[:2], dtype=np.float64)
        c = np.asarray(xy_b[:2], dtype=np.float64)
        out: List[AABB3D] = []
        for b in self.boxes:
            if b.name in ex:
                continue
            if float(b.hi[2]) + 0.02 >= z_clearance:
                r = radius + (0.015 if b.is_fragile else 0.0)
                if self._segment_hits_box_2d(a, c, b, r):
                    out.append(b)
        return out

    def plan_2d_bypass_waypoints(
        self,
        xy_start: Sequence[float],
        xy_goal: Sequence[float],
        z_plane: float,
        *,
        clearance_radius: float = 0.072,
        exclude_names: Sequence[str] = (),
    ) -> List[np.ndarray]:
        """Fast 2D grid A* around tall obstacles on ``z_plane``, returning 1-3 pruned 3D waypoints."""
        ex = set(exclude_names)
        active = [
            b for b in self.boxes
            if (b.name not in ex) and (float(b.hi[2]) + 0.025 >= float(z_plane))
        ]
        if not active:
            return []

        s_xy = np.asarray(xy_start[:2], dtype=np.float64)
        g_xy = np.asarray(xy_goal[:2], dtype=np.float64)
        res = 0.02
        x_min, x_max = 0.15, 0.55
        y_min, y_max = -0.40, 0.40
        nx = int(round((x_max - x_min) / res)) + 1
        ny = int(round((y_max - y_min) / res)) + 1

        def to_cell(xy: np.ndarray) -> Tuple[int, int]:
            ix = int(np.clip(round((float(xy[0]) - x_min) / res), 0, nx - 1))
            iy = int(np.clip(round((float(xy[1]) - y_min) / res), 0, ny - 1))
            return ix, iy

        def to_xy(ix: int, iy: int) -> np.ndarray:
            return np.array([x_min + ix * res, y_min + iy * res], dtype=np.float64)

        blocked = np.zeros((nx, ny), dtype=bool)
        xs = x_min + np.arange(nx) * res
        ys = y_min + np.arange(ny) * res
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        for b in active:
            rad = clearance_radius + (0.008 if b.is_fragile else 0.0)
            blocked |= (
                (gx >= float(b.lo[0]) - rad)
                & (gx <= float(b.hi[0]) + rad)
                & (gy >= float(b.lo[1]) - rad)
                & (gy <= float(b.hi[1]) + rad)
            )

        start = to_cell(s_xy)
        goal = to_cell(g_xy)
        # Ensure start and goal cells themselves are traversable
        blocked[start[0], start[1]] = False
        blocked[goal[0], goal[1]] = False

        # Quick check: if straight line is already free, no bypass needed
        def seg_free(p_a: np.ndarray, p_b: np.ndarray) -> bool:
            for b in active:
                rad = clearance_radius + (0.008 if b.is_fragile else 0.0)
                if self._segment_hits_box_2d(p_a, p_b, b, rad):
                    return False
            return True

        if seg_free(s_xy, g_xy):
            return []

        nbrs = (
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142),
        )
        g_cost: Dict[Tuple[int, int], float] = {start: 0.0}
        parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
        pq: List[Tuple[float, Tuple[int, int]]] = [
            (math.hypot(goal[0] - start[0], goal[1] - start[1]), start)
        ]
        found = False
        while pq:
            _, cur = heapq.heappop(pq)
            if cur == goal:
                found = True
                break
            cur_g = g_cost[cur]
            for dx, dy, step_c in nbrs:
                nx_i, ny_i = cur[0] + dx, cur[1] + dy
                if not (0 <= nx_i < nx and 0 <= ny_i < ny):
                    continue
                if blocked[nx_i, ny_i]:
                    continue
                nxt = (nx_i, ny_i)
                ng = cur_g + step_c
                if ng < g_cost.get(nxt, 1e18):
                    g_cost[nxt] = ng
                    parent[nxt] = cur
                    h = math.hypot(goal[0] - nx_i, goal[1] - ny_i)
                    heapq.heappush(pq, (ng + h, nxt))
        if not found:
            return []

        chain_xy: List[np.ndarray] = []
        cur = goal
        while cur != start:
            chain_xy.append(to_xy(cur[0], cur[1]))
            cur = parent[cur]
        chain_xy.append(s_xy)
        chain_xy.reverse()
        chain_xy[-1] = g_xy

        # Greedy line-of-sight pruning -> minimal 1..3 intermediate corner waypoints
        pruned: List[np.ndarray] = [chain_xy[0]]
        idx = 0
        while idx < len(chain_xy) - 1:
            far = len(chain_xy) - 1
            while far > idx + 1 and not seg_free(chain_xy[idx], chain_xy[far]):
                far -= 1
            pruned.append(chain_xy[far])
            idx = far
        # Exclude start & goal endpoints, cap to 3 waypoints
        mids = pruned[1:-1][:3]
        return [np.array([float(p[0]), float(p[1]), float(z_plane)], dtype=np.float64) for p in mids]

    def segment_collides(
        self,
        points: np.ndarray,
        *,
        exclude_names: Sequence[str] = (),
        xy_margin: float = 0.025,
        z_margin: float = 0.020,
        table_margin: float = -0.004,
        ignore_endpoints: int = 3,
        payload_hang_z: float = 0.0,
        payload_radius_xy: float = 0.0,
    ) -> Tuple[bool, str]:
        if len(points) == 0:
            return False, ""
        pts = np.asarray(points, dtype=np.float64)
        if np.any(pts[:, 2] < self.table_z + table_margin):
            return True, f"table_penetration(min_z={float(pts[:, 2].min()):.3f}, table_z={self.table_z:.3f})"
        # Check interior trajectory samples against non-excluded scene obstacles.
        interior = pts[ignore_endpoints : max(ignore_endpoints, len(pts) - ignore_endpoints)] if len(pts) > 2 * ignore_endpoints else pts
        interior_low = interior - np.array([0.0, 0.0, float(payload_hang_z)], dtype=np.float64) if payload_hang_z > 0.002 else None
        ex = set(exclude_names)
        for b in self.boxes:
            if b.name in ex:
                continue
            frag_xy = (0.008 if payload_radius_xy > 0.0 else 0.015) if b.is_fragile else 0.0
            m_xy = max(xy_margin, xy_margin + 0.5 * float(payload_radius_xy)) + frag_xy
            m_z = z_margin + (0.015 if b.is_fragile else 0.0)
            if np.any(b.contains_with_margin(interior, m_xy, m_z)):
                return True, f"obstacle_collision({b.name})"
            if interior_low is not None:
                m_xy_pay = max(xy_margin, float(payload_radius_xy)) + frag_xy
                if np.any(b.contains_with_margin(interior_low, m_xy_pay, m_z)):
                    return True, f"payload_obstacle_collision({b.name})"
        return False, ""


class RobotModel:
    """Dynamic kinematic description parsed from ``start.robot_description`` and ``info()``."""

    def __init__(self, card: Dict[str, Any], info_doc: Dict[str, Any], init_obs: Dict[str, Any]) -> None:
        self.robot_id: str = str(card.get("robot") or "unknown")
        self.step_dt: float = float(card.get("step_dt") or (1.0 / 30.0))
        self.action_dim: int = len(init_obs.get("hold_action") or ())
        self.arms: Dict[str, ArmSpec] = {}
        self.torso_name: Optional[str] = None
        self.torso_slice: Optional[slice] = None
        self.lower = np.full(self.action_dim, -np.inf, dtype=np.float64)
        self.upper = np.full(self.action_dim, np.inf, dtype=np.float64)
        self.joint_columns: List[int] = []
        self.grip_columns: List[int] = []

        parts = card.get("action_layout") or []
        grippers_by_parent: Dict[str, Dict[str, Any]] = {}
        for p in parts:
            sl = slice(int(p["slice"][0]), int(p["slice"][1]))
            kind = p.get("kind")
            if kind == "gripper":
                grippers_by_parent[str(p.get("parent") or "")] = p
                self.lower[sl] = 0.0
                self.upper[sl] = 1.0
                self.grip_columns.extend(range(sl.start, sl.stop))
            elif p.get("joint_limits") is not None:
                lim = np.asarray(p["joint_limits"], dtype=np.float64)
                self.lower[sl] = lim[:, 0]
                self.upper[sl] = lim[:, 1]
                self.joint_columns.extend(range(sl.start, sl.stop))
            if kind == "joints" and p.get("name") == "torso":
                self.torso_name = "torso"
                self.torso_slice = sl

        init_arms = (init_obs.get("robot_state") or {}).get("arms") or {}
        for p in parts:
            if p.get("kind") != "arm":
                continue
            name = str(p["name"])
            sl = slice(int(p["slice"][0]), int(p["slice"][1]))
            g = grippers_by_parent.get(name)
            g_sl = slice(int(g["slice"][0]), int(g["slice"][1])) if g else None
            tool = p.get("tool") or {}
            app_str = str(tool.get("approach_axis") or "+z")
            app_vec = np.zeros(3, dtype=np.float64)
            app_vec["xyz".index(app_str[1])] = 1.0 if app_str[0] == "+" else -1.0
            cls_str = str(tool.get("closing_axis") or "y")
            cls_vec = np.zeros(3, dtype=np.float64)
            cls_vec["xyz".index(cls_str[-1])] = 1.0
            fingertip_m = float(tool.get("fingertip_m") or 0.0)
            fd_q = tool.get("fingers_down_wxyz")
            if fd_q:
                fd_R = quat_wxyz_to_mat(fd_q)
            else:
                eef_q = (init_arms.get(name) or {}).get("eef_pose", {}).get("quaternion_wxyz", [1, 0, 0, 0])
                fd_R = quat_wxyz_to_mat(eef_q)
            # Estimate arm mount lateral coordinate from initial end-effector y position
            eef_pos = (init_arms.get(name) or {}).get("eef_pose", {}).get("position", [0.0, 0.0, 0.2])
            mount_y = float(eef_pos[1])
            lim = np.asarray(p.get("joint_limits") or [[-3.14, 3.14]] * (sl.stop - sl.start), dtype=np.float64)
            self.arms[name] = ArmSpec(
                name=name,
                arm_slice=sl,
                gripper_name=str(g["name"]) if g else None,
                gripper_slice=g_sl,
                joint_limits=lim,
                approach_axis_local=app_vec,
                closing_axis_local=cls_vec,
                fingertip_m=fingertip_m,
                fingers_down_R=fd_R,
                mount_y_hint=mount_y,
            )

        self.arm_names: Tuple[str, ...] = tuple(self.arms.keys())
        self.camera_names: Tuple[str, ...] = tuple(c["name"] for c in (card.get("cameras") or ()))

    def fingertip_offset_local(self, arm: str) -> np.ndarray:
        sp = self.arms[arm]
        return sp.approach_axis_local * sp.fingertip_m

    def fingertip_to_tool_pos(self, arm: str, tip_xyz: Sequence[float], R_base: np.ndarray) -> np.ndarray:
        return np.asarray(tip_xyz, dtype=np.float64) - (R_base @ self.fingertip_offset_local(arm))

    def tool_to_fingertip_pos(self, arm: str, tool_xyz: Sequence[float], R_base: np.ndarray) -> np.ndarray:
        return np.asarray(tool_xyz, dtype=np.float64) + (R_base @ self.fingertip_offset_local(arm))

    def topdown_R(self, arm: str, yaw_rad: float = 0.0) -> np.ndarray:
        return rot_z(float(yaw_rad)) @ self.arms[arm].fingers_down_R

    def pitched_reach_R(
        self,
        arm: str,
        tip_xyz: Sequence[float],
        yaw_rad: float = 0.0,
        pitch_deg: float = 20.0,
    ) -> np.ndarray:
        """Tilt topdown_R outward toward ``tip_xyz`` so the wrist pulls closer to the shoulder (~4-8 cm extra reach)."""
        R0 = self.topdown_R(arm, yaw_rad)
        if abs(float(pitch_deg)) < 1e-3:
            return R0
        mount = np.array([0.05, self.arms[arm].mount_y_hint], dtype=np.float64)
        tip_xy = np.asarray(tip_xyz[:2], dtype=np.float64)
        rad = tip_xy - mount
        rn = float(np.linalg.norm(rad))
        if rn < 1e-4:
            rad = np.array([1.0, 0.0], dtype=np.float64)
        else:
            rad = rad / rn
        axis = np.array([-rad[1], rad[0], 0.0], dtype=np.float64)
        ang = math.radians(abs(float(pitch_deg)))
        R_pos = rot_axis_angle(axis, ang) @ R0
        R_neg = rot_axis_angle(axis, -ang) @ R0
        t_pos = self.fingertip_to_tool_pos(arm, tip_xyz, R_pos)
        t_neg = self.fingertip_to_tool_pos(arm, tip_xyz, R_neg)
        d_pos = float(np.linalg.norm(t_pos[:2] - mount))
        d_neg = float(np.linalg.norm(t_neg[:2] - mount))
        return R_pos if d_pos <= d_neg else R_neg

    def natural_topdown_yaw(self, arm: str) -> float:
        """Zero-twist fingers-down yaw for this arm (left +Y -> 0.0, mirrored right -Y -> pi)."""
        return 0.0 if self.arms[arm].mount_y_hint >= 0.0 else math.pi

    def yaw_for_closing_dir(self, arm: str, close_dir_xy: Sequence[float]) -> float:
        """Return yaw in [-pi/2, pi/2] aligning the gripper's finger closing axis with ``close_dir_xy``."""
        sp = self.arms[arm]
        c0 = sp.fingers_down_R @ sp.closing_axis_local
        c0_xy = c0[:2]
        if float(np.linalg.norm(c0_xy)) < 1e-6:
            c0_xy = np.array([0.0, 1.0])
        d = np.asarray(close_dir_xy[:2], dtype=np.float64)
        if float(np.linalg.norm(d)) < 1e-6:
            return 0.0
        a0 = math.atan2(c0_xy[1], c0_xy[0])
        a1 = math.atan2(d[1], d[0])
        diff = (a1 - a0 + math.pi / 2.0) % math.pi - math.pi / 2.0
        return float(diff)

    def side_approach_R(self, arm: str, approach_dir_xy: Sequence[float], pitch_down_deg: float = 15.0) -> np.ndarray:
        """Build an orientation where the gripper approaches horizontally along ``approach_dir_xy``
        with parallel jaws opening horizontally (ideal for tall bottles/mugs/handles)."""
        sp = self.arms[arm]
        u = np.asarray([approach_dir_xy[0], approach_dir_xy[1], 0.0], dtype=np.float64)
        n = float(np.linalg.norm(u))
        u = u / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])
        # Tilt slightly downward for clearance
        pitch = math.radians(pitch_down_deg)
        app_world = u * math.cos(pitch) + np.array([0.0, 0.0, -math.sin(pitch)])
        app_world /= np.linalg.norm(app_world)
        # Jaws close horizontally perpendicular to approach
        close_world = np.cross(np.array([0.0, 0.0, 1.0]), u)
        close_world /= max(1e-9, float(np.linalg.norm(close_world)))
        third_world = np.cross(app_world, close_world)
        third_world /= max(1e-9, float(np.linalg.norm(third_world)))
        close_world = np.cross(third_world, app_world)

        a_loc = sp.approach_axis_local
        c_loc = sp.closing_axis_local
        t_loc = np.cross(a_loc, c_loc)
        B_world = np.column_stack((app_world, close_world, third_world))
        B_local = np.column_stack((a_loc, c_loc, t_loc))
        return B_world @ B_local.T

    def prefer_arm_order(self, xyz: Sequence[float]) -> List[str]:
        """Sort arms by lateral proximity to target Y in robot_base."""
        y = float(xyz[1])
        return sorted(self.arm_names, key=lambda a: abs(self.arms[a].mount_y_hint - y))


class KinematicsGuard:
    """Zero-budget IK/plan pre-checking, collision filtering, and settled trajectory execution."""

    def __init__(self, proxy: SimToolProxy, robot: RobotModel, obstacles: SceneObstacleMap) -> None:
        self.proxy = proxy
        self.robot = robot
        self.obstacles = obstacles
        self.initial_hold = np.asarray(proxy.observation["hold_action"], dtype=np.float64).copy()
        self.park_qpos: Dict[str, np.ndarray] = {
            arm: self.initial_hold[robot.arms[arm].arm_slice].copy() for arm in robot.arm_names
        }
        init_arms = (proxy.observation.get("robot_state") or {}).get("arms") or {}
        self.park_eef_pose: Dict[str, Dict[str, Any]] = {}
        for arm in robot.arm_names:
            eef = (init_arms.get(arm) or {}).get("eef_pose") or {}
            if "position" in eef and "quaternion_wxyz" in eef:
                self.park_eef_pose[arm] = {
                    "position": [round(float(x), 5) for x in eef["position"]],
                    "quaternion_wxyz": [float(x) for x in eef["quaternion_wxyz"]],
                }
        self.stereo_qpos: Dict[str, np.ndarray] = {}
        self._verify_tool_offsets()

    def _verify_tool_offsets(self) -> None:
        """Cross-check fingertip_offset_local against free forward_kinematics at frame 0."""
        hold = self.current_hold()
        for arm, sp in self.robot.arms.items():
            q_arm = hold[sp.arm_slice].tolist()
            res = self.proxy.forward_kinematics(arm, [q_arm])
            if not res or "fingertip" not in res[0]:
                continue
            pos = np.asarray(res[0]["position"], dtype=np.float64)
            R = quat_wxyz_to_mat(res[0]["quaternion_wxyz"])
            tip_fk = np.asarray(res[0]["fingertip"], dtype=np.float64)
            tip_est = self.robot.tool_to_fingertip_pos(arm, pos, R)
            if float(np.linalg.norm(tip_fk - tip_est)) > 0.003:
                # Calibrate exact local fingertip vector directly from free FK
                local_vec = R.T @ (tip_fk - pos)
                norm = float(np.linalg.norm(local_vec))
                if norm > 1e-4:
                    sp.approach_axis_local = local_vec / norm
                    sp.fingertip_m = norm

    # ------------------------------------------------------------------ state queries
    def current_hold(self) -> np.ndarray:
        return np.asarray(self.proxy.observation["hold_action"], dtype=np.float64).copy()

    def arm_pose(self, arm: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (tool_xyz, R_base, fingertip_xyz) in robot_base."""
        st = self.proxy.observation["robot_state"]["arms"][arm]["eef_pose"]
        pos = np.asarray(st["position"], dtype=np.float64)
        R = quat_wxyz_to_mat(st["quaternion_wxyz"])
        tip = self.robot.tool_to_fingertip_pos(arm, pos, R)
        return pos, R, tip

    def gripper_closure(self, arm: str) -> float:
        val = self.proxy.observation["robot_state"]["arms"][arm].get("gripper_closure")
        return 0.0 if val is None else float(val)

    def is_holding(self, arm: str) -> bool:
        """Parallel-jaw contact check: closed empty reads >= 0.975; held object stalls jaws < 0.96."""
        c = self.gripper_closure(arm)
        return 0.015 < c < 0.965

    def settle_rows(self, last_row: np.ndarray, settle_s: float) -> np.ndarray:
        n = max(1, int(math.ceil(float(settle_s) / self.robot.step_dt)))
        return np.repeat(last_row[None, :], n, axis=0)

    def _goal_dict(
        self,
        arm: str,
        *,
        tip_xyz: Optional[Sequence[float]] = None,
        R_base: Optional[np.ndarray] = None,
        gripper: Optional[float] = None,
    ) -> Dict[str, Any]:
        g: Dict[str, Any] = {"target": arm}
        cur_tool, cur_R, _ = self.arm_pose(arm)
        R_use = cur_R if R_base is None else np.asarray(R_base, dtype=np.float64)
        if R_base is not None:
            g["quaternion_wxyz"] = mat_to_quat_wxyz(R_use)
        if tip_xyz is not None:
            tool_pos = self.robot.fingertip_to_tool_pos(arm, tip_xyz, R_use)
            g["position"] = [round(float(x), 5) for x in tool_pos]
        if gripper is not None:
            g["gripper"] = float(np.clip(gripper, 0.0, 1.0))
        return g

    # ------------------------------------------------------------------ free IK selection
    @staticmethod
    def _abs_deg_diff(a_rad: float, b_rad: float) -> float:
        d = (a_rad - b_rad + math.pi) % (2.0 * math.pi) - math.pi
        return abs(math.degrees(d))

    def select_reachable_grasp(
        self,
        tip_xyz: Sequence[float],
        preferred_close_xy: Optional[Sequence[float]] = None,
        *,
        arms: Optional[Sequence[str]] = None,
        mode: str = "topdown",
        side_approach_xy: Optional[Sequence[float]] = None,
        gripper_opening_closure: float = 0.0,
        hover_dz: float = 0.11,
        dest_tip_xyz: Optional[Sequence[float]] = None,
        allow_pitched_reach: bool = True,
    ) -> Optional[Tuple[str, np.ndarray, float]]:
        """Batch-test candidate grasp & hover poses (plus optional dest above pose) in ONE free solve_ik call.

        Returns ``(best_arm, R_base, yaw_rad)`` whose BOTH grasp and hover poses are IK-reachable.
        """
        tip = np.asarray(tip_xyz, dtype=np.float64)
        eff_hover_z = min(self.obstacles.table_z + 0.165, float(tip[2]) + float(hover_dz))
        eff_hover_dz = max(0.045, eff_hover_z - float(tip[2]))
        dest_above: Optional[np.ndarray] = None
        if dest_tip_xyz is not None:
            dt = np.asarray(dest_tip_xyz, dtype=np.float64)
            dest_above = np.array(
                [dt[0], dt[1], min(self.obstacles.table_z + 0.165, float(dt[2]) + 0.09)],
                dtype=np.float64,
            )
        stride = 3 if dest_above is not None else 2

        arm_list = list(arms) if arms else self.robot.prefer_arm_order(tip)
        meta: List[Tuple[str, np.ndarray, float, float]] = []
        cands: List[Dict[str, Any]] = []

        for arm_rank, arm in enumerate(arm_list):
            if mode == "side":
                app_dir = side_approach_xy if side_approach_xy is not None else [1.0, -0.35 if self.robot.arms[arm].mount_y_hint > 0 else 0.35]
                for deg_off in (0.0, 20.0, -20.0, 40.0, -40.0):
                    u = rot_z(math.radians(deg_off))[:2, :2] @ np.asarray(app_dir[:2], dtype=np.float64)
                    R = self.robot.side_approach_R(arm, u, pitch_down_deg=12.0)
                    score = -arm_rank * 2.0 - abs(deg_off) * 0.02
                    meta.append((arm, R, math.radians(deg_off), score))
                    cands.append(self._goal_dict(arm, tip_xyz=tip, R_base=R, gripper=gripper_opening_closure))
                    pre_tip = tip - (R @ self.robot.arms[arm].approach_axis_local) * eff_hover_dz
                    cands.append(self._goal_dict(arm, tip_xyz=pre_tip, R_base=R, gripper=gripper_opening_closure))
                    if dest_above is not None:
                        cands.append(self._goal_dict(arm, tip_xyz=dest_above, R_base=R, gripper=gripper_opening_closure))
            else:
                nat_yaw = self.robot.natural_topdown_yaw(arm)
                if preferred_close_xy is None:
                    base_yaw = nat_yaw
                    dy_list = (0.0, 25.0, -25.0, 50.0, -50.0, 75.0, -75.0, 95.0, -95.0)
                else:
                    raw_yaw = self.robot.yaw_for_closing_dir(arm, preferred_close_xy)
                    # Parallel jaws are 180-deg symmetric: pick whichever of raw_yaw / raw_yaw+pi is closer to nat_yaw
                    alt_yaw = raw_yaw + math.pi
                    base_yaw = raw_yaw if self._abs_deg_diff(raw_yaw, nat_yaw) <= self._abs_deg_diff(alt_yaw, nat_yaw) else alt_yaw
                    dy_list = (0.0, 25.0, -25.0, 50.0, -50.0, 75.0, -75.0, 90.0, -90.0)
                for dy_deg in dy_list:
                    yaw = base_yaw + math.radians(dy_deg)
                    R = self.robot.topdown_R(arm, yaw)
                    nat_pen = self._abs_deg_diff(yaw, nat_yaw) * 0.012
                    score = -arm_rank * 2.0 - abs(dy_deg) * 0.016 - nat_pen
                    meta.append((arm, R, yaw, score))
                    cands.append(self._goal_dict(arm, tip_xyz=tip, R_base=R, gripper=gripper_opening_closure))
                    cands.append(
                        self._goal_dict(
                            arm,
                            tip_xyz=tip + np.array([0.0, 0.0, eff_hover_dz]),
                            R_base=R,
                            gripper=gripper_opening_closure,
                        )
                    )
                    if dest_above is not None:
                        cands.append(self._goal_dict(arm, tip_xyz=dest_above, R_base=R, gripper=gripper_opening_closure))
                if allow_pitched_reach:
                    sp = self.robot.arms[arm]
                    # Strictly lower priority than ANY 0-deg vertical grasp on either arm; rescues far-edge targets only
                    for pitch_deg, p_pen in ((18.0, 6.0), (28.0, 7.0)):
                        for dy_deg in (0.0, 35.0, -35.0, 75.0, -75.0):
                            yaw = base_yaw + math.radians(dy_deg)
                            R = self.robot.pitched_reach_R(arm, tip, yaw, pitch_deg=pitch_deg)
                            nat_pen = self._abs_deg_diff(yaw, nat_yaw) * 0.012
                            score = -arm_rank * 2.0 - abs(dy_deg) * 0.016 - nat_pen - p_pen
                            meta.append((arm, R, yaw, score))
                            cands.append(self._goal_dict(arm, tip_xyz=tip, R_base=R, gripper=gripper_opening_closure))
                            pre_tip = tip - (R @ sp.approach_axis_local) * eff_hover_dz
                            cands.append(self._goal_dict(arm, tip_xyz=pre_tip, R_base=R, gripper=gripper_opening_closure))
                            if dest_above is not None:
                                cands.append(self._goal_dict(arm, tip_xyz=dest_above, R_base=R, gripper=gripper_opening_closure))

        res = self.proxy.solve_ik(cands)
        best: Optional[Tuple[float, str, np.ndarray, float]] = None
        for i, (arm, R, yaw, score) in enumerate(meta):
            base_idx = stride * i
            if base_idx + 1 >= len(res):
                break
            if res[base_idx].get("reachable") and res[base_idx + 1].get("reachable"):
                eff_score = score
                if dest_above is not None and base_idx + 2 < len(res) and res[base_idx + 2].get("reachable"):
                    eff_score += 1.5
                if best is None or eff_score > best[0]:
                    best = (eff_score, arm, R, yaw)
        return None if best is None else (best[1], best[2], best[3])

    def select_upright_yaw_at(
        self,
        arm: str,
        tip_xyz: Sequence[float],
        R_current: np.ndarray,
        *,
        extra_tip_xyz: Optional[Sequence[float]] = None,
        preferred_close_xy: Optional[Sequence[float]] = None,
    ) -> Optional[np.ndarray]:
        """Choose a pure global-Z yaw rotation ``rot_z(dy) @ R_current`` reachable at ``tip_xyz``
        (and optional ``extra_tip_xyz``) with ZERO Roll/Pitch tilt (``tilt_angle_deg == 0.0``)."""
        cands: List[Dict[str, Any]] = []
        Rs: List[Tuple[np.ndarray, float]] = []
        stride = 2 if extra_tip_xyz is not None else 1
        sp = self.robot.arms[arm]
        pref_u: Optional[np.ndarray] = None
        if preferred_close_xy is not None:
            v = np.asarray(preferred_close_xy[:2], dtype=np.float64)
            n = float(np.linalg.norm(v))
            if n > 1e-6:
                pref_u = v / n

        for dy_deg in (0.0, 25.0, -25.0, 50.0, -50.0, 75.0, -75.0, 90.0, -90.0, 120.0, -120.0, 150.0, -150.0, 180.0):
            R_cand = rot_z(math.radians(dy_deg)) @ R_current
            score = -abs(dy_deg) * 0.015
            if pref_u is not None:
                c_world = (R_cand @ sp.closing_axis_local)[:2]
                cn = float(np.linalg.norm(c_world))
                if cn > 1e-6:
                    align = abs(float((c_world / cn) @ pref_u))
                    score += 1.8 * align
            Rs.append((R_cand, score))
            cands.append(self._goal_dict(arm, tip_xyz=tip_xyz, R_base=R_cand))
            if extra_tip_xyz is not None:
                cands.append(self._goal_dict(arm, tip_xyz=extra_tip_xyz, R_base=R_cand))

        res = self.proxy.solve_ik(cands)
        best: Optional[Tuple[float, np.ndarray]] = None
        for i, (R_cand, score) in enumerate(Rs):
            bi = stride * i
            if bi >= len(res):
                break
            ok0 = bool(res[bi].get("reachable"))
            ok1 = True if extra_tip_xyz is None else (bi + 1 < len(res) and bool(res[bi + 1].get("reachable")))
            if ok0 and ok1:
                if best is None or score > best[0]:
                    best = (score, R_cand)
        return None if best is None else best[1]

    def find_reachable_pose(
        self,
        arm: str,
        xy: Sequence[float],
        z_desired: float,
        z_min: float,
        R_ref: np.ndarray,
        *,
        extra_tip_xyz: Optional[Sequence[float]] = None,
        preferred_close_xy: Optional[Sequence[float]] = None,
        allow_z_yaw: bool = True,
        allow_pitched_reach: bool = False,
        xy_relax_radius: float = 0.0,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Robot-agnostic free ``solve_ik`` Z/yaw/pitch/XY-relaxation sweep.

        Returns highest-scoring reachable ``(tip_xyz, R)`` within ``[z_min, z_desired]`` at ``xy``
        (strictly 0 deg Roll/Pitch tilt when ``allow_pitched_reach=False``).
        """
        x0, y0 = float(xy[0]), float(xy[1])
        zlo = max(self.obstacles.table_z + 0.015, float(z_min))
        zhi = min(self.obstacles.table_z + 0.30, max(zlo, float(z_desired)))
        z_vals: List[float] = []
        z = zhi
        while z > zlo + 0.005 and len(z_vals) < 6:
            z_vals.append(z)
            z -= 0.025
        if not z_vals or abs(z_vals[-1] - zlo) > 0.004:
            z_vals.append(zlo)

        dy_vals = (0.0, 25.0, -25.0, 50.0, -50.0, 75.0, -75.0, 90.0, -90.0, 120.0, -120.0, 150.0, -150.0, 180.0) if allow_z_yaw else (0.0,)
        sp = self.robot.arms[arm]
        pref_u: Optional[np.ndarray] = None
        if preferred_close_xy is not None:
            v = np.asarray(preferred_close_xy[:2], dtype=np.float64)
            n = float(np.linalg.norm(v))
            if n > 1e-6:
                pref_u = v / n

        # Build XY list: exact target first, plus optional inward radial micro-relaxation toward shoulder
        xy_cands: List[Tuple[float, float, float]] = [(x0, y0, 0.0)]
        if xy_relax_radius > 0.004:
            sh = np.array([0.15, sp.mount_y_hint], dtype=np.float64)
            inw = sh - np.array([x0, y0], dtype=np.float64)
            inw_n = float(np.linalg.norm(inw))
            if inw_n > 1e-4:
                inw_u = inw / inw_n
                for dr in (0.015, min(0.028, float(xy_relax_radius))):
                    xy_cands.append((x0 + float(inw_u[0]) * dr, y0 + float(inw_u[1]) * dr, 1.6 + dr * 30.0))

        # Build orientation family: 0 deg pitch around R_ref, plus optional pitched reach orientations
        R_list: List[Tuple[np.ndarray, float]] = []
        for dy_deg in dy_vals:
            R_c = rot_z(math.radians(dy_deg)) @ R_ref
            sc_o = -abs(dy_deg) * 0.012
            if pref_u is not None:
                cw = (R_c @ sp.closing_axis_local)[:2]
                cn = float(np.linalg.norm(cw))
                if cn > 1e-6:
                    sc_o += 1.2 * abs(float((cw / cn) @ pref_u))
            R_list.append((R_c, sc_o))
        if allow_pitched_reach:
            nat_yaw = self.robot.natural_topdown_yaw(arm)
            for p_deg, p_pen in ((18.0, 0.70), (28.0, 1.25)):
                for dy_deg in (0.0, 45.0, -45.0, 90.0, -90.0):
                    R_p = self.robot.pitched_reach_R(arm, [x0, y0, zlo], nat_yaw + math.radians(dy_deg), pitch_deg=p_deg)
                    R_list.append((R_p, -p_pen - abs(dy_deg) * 0.012))

        cands: List[Dict[str, Any]] = []
        meta: List[Tuple[np.ndarray, np.ndarray, float, int]] = []
        # Map (xy_idx, R_idx) -> extra_tip_xyz check index
        extra_pairs: List[Tuple[int, int]] = []
        for xi, (xc, yc, xy_pen) in enumerate(xy_cands):
            for ri, (R_c, sc_o) in enumerate(R_list):
                pair_id = len(extra_pairs)
                extra_pairs.append((xi, ri))
                for zv in z_vals:
                    tip_c = np.array([xc, yc, zv], dtype=np.float64)
                    score = (zv - zlo) * 24.0 + sc_o - xy_pen
                    meta.append((tip_c, R_c, score, pair_id))
                    cands.append(self._goal_dict(arm, tip_xyz=tip_c, R_base=R_c))

        extra_offset = len(cands)
        if extra_tip_xyz is not None:
            ez = float(extra_tip_xyz[2])
            for xi, ri in extra_pairs:
                xc, yc, _ = xy_cands[xi]
                R_c = R_list[ri][0]
                cands.append(self._goal_dict(arm, tip_xyz=np.array([xc, yc, ez], dtype=np.float64), R_base=R_c))

        res = self.proxy.solve_ik(cands)
        extra_ok = [True] * len(extra_pairs)
        if extra_tip_xyz is not None:
            for pi in range(len(extra_pairs)):
                idx = extra_offset + pi
                extra_ok[pi] = idx < len(res) and bool(res[idx].get("reachable"))

        best_joint: Optional[Tuple[float, np.ndarray, np.ndarray]] = None
        best_any: Optional[Tuple[float, np.ndarray, np.ndarray]] = None
        for i, (tip_c, R_c, score, pair_id) in enumerate(meta):
            if i >= len(res) or not res[i].get("reachable"):
                continue
            if extra_ok[pair_id] and (best_joint is None or score > best_joint[0]):
                best_joint = (score, tip_c, R_c)
            if best_any is None or score > best_any[0]:
                best_any = (score, tip_c, R_c)

        chosen = best_joint or best_any
        return None if chosen is None else (chosen[1], chosen[2])

    def check_arm_reachable(
        self,
        arm: str,
        tip_xyz: Sequence[float],
        R_base: Optional[np.ndarray] = None,
        *,
        allow_pitched: bool = True,
    ) -> bool:
        if R_base is not None:
            res = self.proxy.solve_ik([self._goal_dict(arm, tip_xyz=tip_xyz, R_base=R_base)])
            return bool(res and res[0].get("reachable"))
        cands = [
            self._goal_dict(arm, tip_xyz=tip_xyz, R_base=self.robot.topdown_R(arm, math.radians(deg)))
            for deg in (0.0, 90.0, -90.0, 180.0)
        ]
        if allow_pitched:
            nat_yaw = self.robot.natural_topdown_yaw(arm)
            for p_deg in (18.0, 30.0):
                for deg in (0.0, 60.0, -60.0):
                    cands.append(
                        self._goal_dict(
                            arm,
                            tip_xyz=tip_xyz,
                            R_base=self.robot.pitched_reach_R(arm, tip_xyz, nat_yaw + math.radians(deg), pitch_deg=p_deg),
                        )
                    )
        res = self.proxy.solve_ik(cands)
        return any(r.get("reachable") for r in res)

    def move_to_stereo_overview(self, *, settle_s: float = 0.35) -> bool:
        """Position both arms into a wide-baseline downward observation rig in 1 simultaneous move.

        On robots like Dual-YAM whose default_qpos points wrist cameras outward/upward, this single
        1-move dual-arm setup aims both wrist cameras directly down across the tabletop so all 3
        cameras (head + left wrist + right wrist) provide simultaneous sub-centimeter stereo.
        """
        if self.proxy.finished or self.proxy.moves_remaining <= 1 or len(self.robot.arm_names) < 2:
            return False
        arms_sorted = sorted(self.robot.arm_names, key=lambda a: -self.robot.arms[a].mount_y_hint)
        l_arm, r_arm = arms_sorted[0], arms_sorted[1]
        z_obs = self.obstacles.table_z + 0.23
        # Inward roll + forward pitch toward tabletop center (x=0.38, y=0.0) while staying clear of cam_high
        R_l = rot_axis_angle([1.0, 0.0, 0.0], math.radians(-24.0)) @ rot_axis_angle([0.0, 1.0, 0.0], math.radians(-16.0)) @ self.robot.topdown_R(l_arm, 0.0)
        R_r = rot_axis_angle([1.0, 0.0, 0.0], math.radians(24.0)) @ rot_axis_angle([0.0, 1.0, 0.0], math.radians(-16.0)) @ self.robot.topdown_R(r_arm, math.radians(180.0))
        ok = self.move_dual_arms_safe(
            {
                l_arm: ([0.26, 0.32, z_obs], R_l, 0.0),
                r_arm: ([0.26, -0.32, z_obs], R_r, 0.0),
            },
            settle_s=settle_s,
        )
        if not ok:
            R_left_alt = rot_axis_angle([1.0, 0.0, 0.0], math.radians(-16.0)) @ rot_axis_angle([0.0, 1.0, 0.0], math.radians(-12.0)) @ self.robot.topdown_R(l_arm, 0.0)
            R_right_alt = rot_axis_angle([1.0, 0.0, 0.0], math.radians(16.0)) @ rot_axis_angle([0.0, 1.0, 0.0], math.radians(-12.0)) @ self.robot.topdown_R(r_arm, math.radians(180.0))
            ok = self.move_dual_arms_safe(
                {
                    l_arm: ([0.27, 0.33, z_obs], R_left_alt, 0.0),
                    r_arm: ([0.27, -0.33, z_obs], R_right_alt, 0.0),
                },
                settle_s=settle_s,
            )
        if not ok:
            # Fallback to pure fingers-down safe pose (tool_z <= 0.34 m)
            z_fb = self.obstacles.table_z + 0.19
            ok = self.move_dual_arms_safe(
                {
                    l_arm: ([0.28, 0.32, z_fb], self.robot.topdown_R(l_arm, 0.0), 0.0),
                    r_arm: ([0.28, -0.32, z_fb], self.robot.topdown_R(r_arm, math.radians(180.0)), 0.0),
                },
                settle_s=settle_s,
            )
        if ok:
            hold = self.current_hold()
            for a in (l_arm, r_arm):
                self.stereo_qpos[a] = hold[self.robot.arms[a].arm_slice].copy()
        return ok

    def _idle_co_tuck_goals(self, active_arm: str) -> List[Dict[str, Any]]:
        """Return park goals for any non-holding idle arm sitting far from tucked home pose."""
        hold = self.current_hold()
        goals: List[Dict[str, Any]] = []
        for other in self.robot.arm_names:
            if other == active_arm or self.is_holding(other) or other not in self.park_eef_pose:
                continue
            sl = self.robot.arms[other].arm_slice
            if float(np.max(np.abs(hold[sl] - self.park_qpos[other]))) > 0.20:
                pe = self.park_eef_pose[other]
                goals.append(
                    {
                        "target": other,
                        "position": pe["position"],
                        "quaternion_wxyz": pe["quaternion_wxyz"],
                    }
                )
        return goals

    # ------------------------------------------------------------------ safe execution
    def set_gripper(self, arm: str, closure: float, *, settle_s: float = 0.70) -> bool:
        """Open (0.0) or close (1.0) one gripper smoothly with settled hold rows."""
        sp = self.robot.arms[arm]
        if sp.gripper_slice is None:
            return True
        hold = self.current_hold()
        c0 = float(hold[sp.gripper_slice][0])
        c1 = float(np.clip(closure, 0.0, 1.0))
        n_ramp = max(4, int(math.ceil(0.30 / self.robot.step_dt)))
        rows = np.repeat(hold[None, :], n_ramp, axis=0)
        rows[:, sp.gripper_slice] = np.linspace(c0, c1, n_ramp)[:, None]
        rows = np.vstack([rows, self.settle_rows(rows[-1], settle_s)])
        pkt = self.proxy.move_actions(rows)
        return bool(pkt.get("ok"))

    def set_grippers_dual(self, arm_closures: Dict[str, float], *, settle_s: float = 0.70) -> bool:
        hold = self.current_hold()
        n_ramp = max(4, int(math.ceil(0.30 / self.robot.step_dt)))
        rows = np.repeat(hold[None, :], n_ramp, axis=0)
        for arm, closure in arm_closures.items():
            sp = self.robot.arms[arm]
            if sp.gripper_slice is None:
                continue
            c0 = float(hold[sp.gripper_slice][0])
            c1 = float(np.clip(closure, 0.0, 1.0))
            rows[:, sp.gripper_slice] = np.linspace(c0, c1, n_ramp)[:, None]
        rows = np.vstack([rows, self.settle_rows(rows[-1], settle_s)])
        pkt = self.proxy.move_actions(rows)
        return bool(pkt.get("ok"))

    def move_arm_safe(
        self,
        arm: str,
        tip_xyz: Sequence[float],
        R_base: Optional[np.ndarray] = None,
        *,
        gripper: Optional[float] = None,
        exclude_obstacles: Sequence[str] = (),
        settle_s: float = 0.45,
        keep_upright: bool = False,
        max_tilt_deg: float = 3.0,
        linear_cartesian: bool = False,
        speed_rad_per_step: float = 0.055,
        payload_hang_z: float = 0.0,
        payload_radius_xy: float = 0.0,
    ) -> bool:
        """Collision-checked, settled single-arm motion (never charges a move on failed plan)."""
        if self.proxy.finished or self.proxy.moves_remaining <= 0:
            return False
        _, cur_R, cur_tip = self.arm_pose(arm)
        R_goal = cur_R if R_base is None else np.asarray(R_base, dtype=np.float64)
        tip_goal = np.asarray(tip_xyz, dtype=np.float64).copy()
        # Hard reachability ceiling allowing pitched wrists up to +30 cm above table
        max_z_hard = self.obstacles.table_z + 0.30
        if tip_goal[2] > max_z_hard:
            tip_goal[2] = max_z_hard

        # If a high hover/transit/retract waypoint exceeds this arm's spherical reach at (x, y),
        # automatically adapt Z, Z-yaw, and optional pitched wrist in ONE free solve_ik sweep!
        if tip_goal[2] > self.obstacles.table_z + 0.085 and not linear_cartesian:
            if not self.check_arm_reachable(arm, tip_goal, R_goal):
                adapted = self.find_reachable_pose(
                    arm,
                    tip_goal[:2],
                    float(tip_goal[2]),
                    self.obstacles.table_z + 0.075,
                    R_goal,
                    allow_z_yaw=True,
                    allow_pitched_reach=(not keep_upright),
                )
                if adapted is not None:
                    tip_goal, R_goal = adapted

        if keep_upright or linear_cartesian:
            ok = self._execute_cartesian_compiled(
                arm,
                cur_tip,
                cur_R,
                tip_goal,
                R_goal,
                gripper=gripper,
                exclude_obstacles=exclude_obstacles,
                settle_s=settle_s,
                max_tilt_deg=max_tilt_deg if keep_upright else 180.0,
                speed_rad_per_step=min(speed_rad_per_step, 0.042 if keep_upright else speed_rad_per_step),
                max_dq_step=0.38 if keep_upright else 0.55,
                payload_hang_z=payload_hang_z,
                payload_radius_xy=payload_radius_xy,
            )
            if ok:
                return True
            if keep_upright:
                # Try two-stage upright using corridor-local obstacle clearance (clamped to reachable ceiling)
                corr_z = self.obstacles.corridor_max_obstacle_z(cur_tip[:2], tip_goal[:2], exclude_names=exclude_obstacles)
                z_hi = min(self.obstacles.table_z + 0.21, max(float(cur_tip[2]), float(tip_goal[2]), corr_z + 0.06 + payload_hang_z))
                if z_hi > float(cur_tip[2]) + 0.025 and self.proxy.moves_remaining >= 3:
                    w1 = np.array([cur_tip[0], cur_tip[1], z_hi])
                    w2 = np.array([tip_goal[0], tip_goal[1], z_hi])
                    if (
                        self._execute_cartesian_compiled(arm, cur_tip, cur_R, w1, cur_R, exclude_obstacles=exclude_obstacles, settle_s=0.25, max_tilt_deg=max_tilt_deg, speed_rad_per_step=0.04, payload_hang_z=payload_hang_z, payload_radius_xy=payload_radius_xy)
                        and self._execute_cartesian_compiled(arm, w1, cur_R, w2, R_goal, exclude_obstacles=exclude_obstacles, settle_s=0.25, max_tilt_deg=max_tilt_deg, speed_rad_per_step=0.04, payload_hang_z=payload_hang_z, payload_radius_xy=payload_radius_xy)
                        and self._execute_cartesian_compiled(arm, w2, R_goal, tip_goal, R_goal, gripper=gripper, exclude_obstacles=exclude_obstacles, settle_s=settle_s, max_tilt_deg=max_tilt_deg, speed_rad_per_step=0.04, payload_hang_z=payload_hang_z, payload_radius_xy=payload_radius_xy)
                    ):
                        return True

        # Standard cuRobo plan with swept-path & held-payload collision check
        goal = self._goal_dict(arm, tip_xyz=tip_goal, R_base=R_goal, gripper=gripper)
        pkt = self.proxy.plan([goal])
        if not pkt.get("ok"):
            idle_goals = self._idle_co_tuck_goals(arm)
            if idle_goals:
                pkt = self.proxy.plan([goal, *idle_goals])

        collides = False
        if pkt.get("ok"):
            rows = np.asarray(pkt["result"]["actions"], dtype=np.float64)
            path_pts = np.asarray(pkt["result"]["path"][arm].get("fingertip_positions") or pkt["result"]["path"][arm]["tool_positions"], dtype=np.float64)
            collides, _ = self.obstacles.segment_collides(
                path_pts,
                exclude_names=exclude_obstacles,
                payload_hang_z=payload_hang_z,
                payload_radius_xy=payload_radius_xy,
            )
            tilt_ok = True
            if keep_upright and len(rows) > 1:
                tilt_ok = self._check_rows_tilt(arm, rows, cur_R, max_tilt_deg)
            if not collides and tilt_ok:
                rows_settled = np.vstack([rows, self.settle_rows(rows[-1], settle_s)])
                mpkt = self.proxy.move_actions(rows_settled)
                return bool(mpkt.get("ok"))

        # Check for tall blocking obstacles along 2D corridor -> try 2D Grid A* bypass waypoints first!
        corr_z = self.obstacles.corridor_max_obstacle_z(cur_tip[:2], tip_goal[:2], exclude_names=exclude_obstacles)
        z_clear = min(
            self.obstacles.table_z + 0.22,
            max(float(cur_tip[2]) + 0.04, float(tip_goal[2]) + 0.05, corr_z + 0.055 + payload_hang_z),
        )
        z_bypass = min(self.obstacles.table_z + 0.165, max(float(cur_tip[2]), float(tip_goal[2]), self.obstacles.table_z + 0.11))
        astar_wps = self.obstacles.plan_2d_bypass_waypoints(
            cur_tip[:2],
            tip_goal[:2],
            z_bypass - payload_hang_z,
            clearance_radius=0.044 + 0.5 * payload_radius_xy,
            exclude_names=exclude_obstacles,
        )
        if astar_wps and self.proxy.moves_remaining >= len(astar_wps) + 1 and self.check_arm_reachable(arm, tip_goal, R_goal):
            all_wp_ok = True
            for wp in astar_wps:
                wp_pt = np.array([wp[0], wp[1], z_bypass], dtype=np.float64)
                found_wp = self.find_reachable_pose(
                    arm, wp_pt[:2], z_bypass, self.obstacles.table_z + 0.085, R_goal, allow_z_yaw=(not keep_upright), allow_pitched_reach=(not keep_upright)
                )
                wp_use, R_wp = found_wp if found_wp is not None else (wp_pt, R_goal)
                wp_pkt = self.proxy.plan([self._goal_dict(arm, tip_xyz=wp_use, R_base=R_wp)])
                if not wp_pkt.get("ok"):
                    all_wp_ok = False
                    break
                r_wp = np.asarray(wp_pkt["result"]["actions"], dtype=np.float64)
                p_wp = np.asarray(wp_pkt["result"]["path"][arm].get("fingertip_positions") or wp_pkt["result"]["path"][arm]["tool_positions"], dtype=np.float64)
                c_wp, _ = self.obstacles.segment_collides(
                    p_wp, exclude_names=exclude_obstacles, payload_hang_z=payload_hang_z, payload_radius_xy=payload_radius_xy
                )
                if c_wp or (keep_upright and not self._check_rows_tilt(arm, r_wp, cur_R, max_tilt_deg)):
                    all_wp_ok = False
                    break
                if not self.proxy.move_actions(np.vstack([r_wp, self.settle_rows(r_wp[-1], 0.20)])).get("ok"):
                    all_wp_ok = False
                    break
            if all_wp_ok:
                pkt_fin = self.proxy.plan([goal])
                if pkt_fin.get("ok"):
                    rows_fin = np.asarray(pkt_fin["result"]["actions"], dtype=np.float64)
                    p_fin = np.asarray(pkt_fin["result"]["path"][arm].get("fingertip_positions") or pkt_fin["result"]["path"][arm]["tool_positions"], dtype=np.float64)
                    c_fin, _ = self.obstacles.segment_collides(
                        p_fin, exclude_names=exclude_obstacles, ignore_endpoints=6, payload_hang_z=payload_hang_z, payload_radius_xy=payload_radius_xy
                    )
                    if not c_fin and (not keep_upright or self._check_rows_tilt(arm, rows_fin, cur_R, max_tilt_deg)):
                        if self.proxy.move_actions(np.vstack([rows_fin, self.settle_rows(rows_fin[-1], settle_s)])).get("ok"):
                            return True

        blockers = self.obstacles.blocking_boxes_on_segment(cur_tip[:2], tip_goal[:2], z_clear - payload_hang_z, exclude_names=exclude_obstacles)
        if blockers and self.proxy.moves_remaining >= 2:
            seg = tip_goal[:2] - cur_tip[:2]
            seg_n = float(np.linalg.norm(seg))
            if seg_n > 0.04:
                perp = np.array([-seg[1], seg[0]], dtype=np.float64) / seg_n
                mid_xy = 0.5 * (cur_tip[:2] + tip_goal[:2])
                b_center = np.mean([0.5 * (b.lo[:2] + b.hi[:2]) for b in blockers], axis=0)
                pref_sign = 1.0 if float((mid_xy - b_center) @ perp) >= 0.0 else -1.0
                for sign in (pref_sign, -pref_sign):
                    bypass_xy = mid_xy + perp * (sign * 0.135)
                    bypass_xy[0] = float(np.clip(bypass_xy[0], 0.20, 0.48))
                    bypass_xy[1] = float(np.clip(bypass_xy[1], -0.38, 0.38))
                    mid_pt = np.array([bypass_xy[0], bypass_xy[1], min(self.obstacles.table_z + 0.165, max(float(cur_tip[2]), float(tip_goal[2])) + 0.04)])
                    mid_pkt = self.proxy.plan([self._goal_dict(arm, tip_xyz=mid_pt, R_base=R_goal)])
                    if mid_pkt.get("ok"):
                        rows_first = np.asarray(mid_pkt["result"]["actions"], dtype=np.float64)
                        pts_first = np.asarray(mid_pkt["result"]["path"][arm].get("fingertip_positions") or mid_pkt["result"]["path"][arm]["tool_positions"], dtype=np.float64)
                        c_first, _ = self.obstacles.segment_collides(
                            pts_first, exclude_names=exclude_obstacles, payload_hang_z=payload_hang_z, payload_radius_xy=payload_radius_xy
                        )
                        if not c_first and (not keep_upright or self._check_rows_tilt(arm, rows_first, cur_R, max_tilt_deg)):
                            if self.proxy.move_actions(np.vstack([rows_first, self.settle_rows(rows_first[-1], 0.20)])).get("ok"):
                                pkt_second = self.proxy.plan([goal])
                                if pkt_second.get("ok"):
                                    rows_second = np.asarray(pkt_second["result"]["actions"], dtype=np.float64)
                                    if self.proxy.move_actions(np.vstack([rows_second, self.settle_rows(rows_second[-1], settle_s)])).get("ok"):
                                        return True

        # Reachable-ceiling vertical arc detour when direct path collided or failed plan
        if (not pkt.get("ok") or collides) and z_clear > max(float(cur_tip[2]), float(tip_goal[2])) + 0.015 and self.proxy.moves_remaining >= 2:
            mid_xy = 0.5 * (cur_tip[:2] + tip_goal[:2])
            found_arc = self.find_reachable_pose(
                arm, mid_xy, z_clear, max(float(cur_tip[2]), float(tip_goal[2])) + 0.02, R_goal, allow_z_yaw=(not keep_upright), allow_pitched_reach=(not keep_upright)
            )
            mid, R_mid = found_arc if found_arc is not None else (np.array([mid_xy[0], mid_xy[1], z_clear]), R_goal)
            mid_pkt = self.proxy.plan([self._goal_dict(arm, tip_xyz=mid, R_base=R_mid)])
            if mid_pkt.get("ok"):
                rows_arc1 = np.asarray(mid_pkt["result"]["actions"], dtype=np.float64)
                pts_arc1 = np.asarray(mid_pkt["result"]["path"][arm].get("fingertip_positions") or mid_pkt["result"]["path"][arm]["tool_positions"], dtype=np.float64)
                c_arc1, _ = self.obstacles.segment_collides(
                    pts_arc1, exclude_names=exclude_obstacles, payload_hang_z=payload_hang_z, payload_radius_xy=payload_radius_xy
                )
                if not c_arc1 and (not keep_upright or self._check_rows_tilt(arm, rows_arc1, cur_R, max_tilt_deg)) and self.proxy.move_actions(np.vstack([rows_arc1, self.settle_rows(rows_arc1[-1], 0.20)])).get("ok"):
                    pkt_arc2 = self.proxy.plan([goal])
                    if pkt_arc2.get("ok"):
                        rows_arc2 = np.asarray(pkt_arc2["result"]["actions"], dtype=np.float64)
                        return bool(self.proxy.move_actions(np.vstack([rows_arc2, self.settle_rows(rows_arc2[-1], settle_s)])).get("ok"))

        # Cartesian compiled fallback if cuRobo plan failed on a reachable pose
        if not pkt.get("ok"):
            if self._execute_cartesian_compiled(
                arm,
                cur_tip,
                cur_R,
                tip_goal,
                R_goal,
                gripper=gripper,
                exclude_obstacles=exclude_obstacles,
                settle_s=settle_s,
                max_tilt_deg=max_tilt_deg if keep_upright else 180.0,
                speed_rad_per_step=speed_rad_per_step,
                max_dq_step=0.38 if keep_upright else 0.60,
                payload_hang_z=payload_hang_z,
                payload_radius_xy=payload_radius_xy,
            ):
                return True
            if not keep_upright and not linear_cartesian:
                if self._execute_joint_ik_fallback(
                    arm,
                    tip_goal,
                    R_goal,
                    gripper=gripper,
                    exclude_obstacles=exclude_obstacles,
                    settle_s=settle_s,
                    speed_rad_per_step=speed_rad_per_step,
                    payload_hang_z=payload_hang_z,
                    payload_radius_xy=payload_radius_xy,
                ):
                    return True

        # Last resort if original plan succeeded AND did not collide with fragile bystanders
        if pkt.get("ok") and not collides:
            rows = np.asarray(pkt["result"]["actions"], dtype=np.float64)
            if not keep_upright or self._check_rows_tilt(arm, rows, cur_R, max_tilt_deg + 1.5):
                return bool(self.proxy.move_actions(np.vstack([rows, self.settle_rows(rows[-1], settle_s)])).get("ok"))
        return False

    def move_dual_arms_safe(
        self,
        arm_targets: Dict[str, Tuple[Sequence[float], Optional[np.ndarray], Optional[float]]],
        *,
        exclude_obstacles: Sequence[str] = (),
        settle_s: float = 0.45,
    ) -> bool:
        """Plan & execute simultaneous dual-arm goals in ONE move call (0 move cost if plan fails)."""
        if self.proxy.finished or self.proxy.moves_remaining <= 0:
            return False
        goals = [
            self._goal_dict(arm, tip_xyz=tip, R_base=R, gripper=g)
            for arm, (tip, R, g) in arm_targets.items()
        ]
        pkt = self.proxy.plan(goals)
        if not pkt.get("ok"):
            return False
        rows = np.asarray(pkt["result"]["actions"], dtype=np.float64)
        for arm in arm_targets:
            pdict = pkt["result"]["path"].get(arm) or {}
            pts = np.asarray(pdict.get("fingertip_positions") or pdict.get("tool_positions") or [], dtype=np.float64)
            collides, _ = self.obstacles.segment_collides(pts, exclude_names=exclude_obstacles)
            if collides:
                return False
        rows_settled = np.vstack([rows, self.settle_rows(rows[-1], settle_s)])
        return bool(self.proxy.move_actions(rows_settled).get("ok"))

    def park_arms(self, arms: Optional[Sequence[str]] = None, *, keep_grippers: bool = True, settle_s: float = 0.35) -> bool:
        """Collision-checked return to initial observation park pose (never sweeps blindly through obstacles)."""
        if self.proxy.finished or self.proxy.moves_remaining <= 0:
            return False
        targets = list(arms) if arms else list(self.robot.arm_names)
        hold = self.current_hold()
        goal_row = hold.copy()
        for arm in targets:
            sl = self.robot.arms[arm].arm_slice
            goal_row[sl] = self.park_qpos[arm]
            if not keep_grippers and self.robot.arms[arm].gripper_slice is not None:
                goal_row[self.robot.arms[arm].gripper_slice] = 0.0
        max_dq = float(np.max(np.abs(goal_row - hold)))
        if max_dq < 0.03:
            return True

        # Always plan and verify obstacle clearance when scene obstacles exist!
        if self.obstacles.boxes and all(a in self.park_eef_pose for a in targets):
            plan_goals = []
            for arm in targets:
                pe = self.park_eef_pose[arm]
                g: Dict[str, Any] = {
                    "target": arm,
                    "position": pe["position"],
                    "quaternion_wxyz": pe["quaternion_wxyz"],
                }
                if not keep_grippers:
                    g["gripper"] = 0.0
                plan_goals.append(g)
            pkt = self.proxy.plan(plan_goals)
            if pkt.get("ok"):
                rows = np.asarray(pkt["result"]["actions"], dtype=np.float64)
                any_hit = False
                for arm in targets:
                    pdict = pkt["result"]["path"].get(arm) or {}
                    for k in ("fingertip_positions", "tool_positions"):
                        pts = np.asarray(pdict.get(k) or [], dtype=np.float64)
                        if len(pts) and self.obstacles.segment_collides(pts)[0]:
                            any_hit = True
                            break
                if not any_hit:
                    return bool(self.proxy.move_actions(np.vstack([rows, self.settle_rows(rows[-1], settle_s)])).get("ok"))

            # Direct park collided with a tall bystander -> route safely via near-base clear pose first!
            for arm in targets:
                side_y = 0.30 if self.robot.arms[arm].mount_y_hint >= 0.0 else -0.30
                safe_tuck = np.array([0.22, side_y, self.obstacles.table_z + 0.19], dtype=np.float64)
                R_safe = self.robot.topdown_R(arm, self.robot.natural_topdown_yaw(arm))
                self.move_arm_safe(arm, safe_tuck, R_safe, gripper=(None if keep_grippers else 0.0), settle_s=0.25)
            # Re-check clean plan from elevated near-base tuck
            pkt_retry = self.proxy.plan(plan_goals)
            if pkt_retry.get("ok"):
                rows = np.asarray(pkt_retry["result"]["actions"], dtype=np.float64)
                any_hit = False
                for arm in targets:
                    pdict = pkt_retry["result"]["path"].get(arm) or {}
                    pts = np.asarray(pdict.get("fingertip_positions") or [], dtype=np.float64)
                    if len(pts) and self.obstacles.segment_collides(pts)[0]:
                        any_hit = True
                if not any_hit:
                    return bool(self.proxy.move_actions(np.vstack([rows, self.settle_rows(rows[-1], settle_s)])).get("ok"))
            # Stay safely parked at the elevated near-base pose rather than ever sweeping through obstacles!
            return True

        n = max(6, int(math.ceil(max_dq / 0.07)))
        alphas = np.linspace(0.0, 1.0, n)[:, None]
        rows = hold[None, :] * (1.0 - alphas) + goal_row[None, :] * alphas
        rows = np.vstack([rows, self.settle_rows(rows[-1], settle_s)])
        rows = np.clip(rows, self.robot.lower[None, :], self.robot.upper[None, :])
        return bool(self.proxy.move_actions(rows).get("ok"))

    def _check_rows_tilt(self, arm: str, rows: np.ndarray, ref_R: np.ndarray, max_tilt_deg: float) -> bool:
        sp = self.robot.arms[arm]
        idx = np.unique(np.linspace(0, len(rows) - 1, min(len(rows), 24), dtype=int))
        q_sub = rows[idx, sp.arm_slice]
        poses = self.proxy.forward_kinematics(arm, q_sub)
        for p in poses:
            R = quat_wxyz_to_mat(p["quaternion_wxyz"])
            if tilt_angle_deg(R, ref_R) > max_tilt_deg:
                return False
        return True

    def _execute_joint_ik_fallback(
        self,
        arm: str,
        goal_tip: np.ndarray,
        goal_R: np.ndarray,
        *,
        gripper: Optional[float] = None,
        exclude_obstacles: Sequence[str] = (),
        settle_s: float = 0.45,
        speed_rad_per_step: float = 0.055,
        payload_hang_z: float = 0.0,
        payload_radius_xy: float = 0.0,
    ) -> bool:
        """Single-goal free solve_ik + FK collision-checked smooth joint-space motion fallback."""
        ik_res = self.proxy.solve_ik([self._goal_dict(arm, tip_xyz=goal_tip, R_base=goal_R)])
        if not ik_res or not ik_res[0].get("reachable"):
            return False
        sp = self.robot.arms[arm]
        hold = self.current_hold()
        q0 = hold[sp.arm_slice].copy()
        q1 = np.asarray(ik_res[0]["joint_positions"], dtype=np.float64)
        dq = float(np.max(np.abs(q1 - q0)))
        if dq < 0.01:
            return True
        steps = max(4, int(math.ceil(dq / speed_rad_per_step)))
        rows = np.repeat(hold[None, :], steps, axis=0)
        alphas = np.linspace(1.0 / steps, 1.0, steps)[:, None]
        rows[:, sp.arm_slice] = q0[None, :] * (1.0 - alphas) + q1[None, :] * alphas
        rows = np.clip(rows, self.robot.lower[None, :], self.robot.upper[None, :])
        sample_idx = np.unique(np.linspace(0, len(rows) - 1, min(len(rows), 24), dtype=int))
        fk_poses = self.proxy.forward_kinematics(arm, rows[sample_idx, sp.arm_slice])
        tips_fk = np.asarray([p["fingertip"] for p in fk_poses], dtype=np.float64)
        collides, _ = self.obstacles.segment_collides(
            tips_fk,
            exclude_names=exclude_obstacles,
            payload_hang_z=payload_hang_z,
            payload_radius_xy=payload_radius_xy,
        )
        if collides:
            return False
        if gripper is not None and sp.gripper_slice is not None:
            c0 = float(rows[-1, sp.gripper_slice][0])
            c1 = float(np.clip(gripper, 0.0, 1.0))
            n_g = max(4, int(math.ceil(0.30 / self.robot.step_dt)))
            g_rows = np.repeat(rows[-1:], n_g, axis=0)
            g_rows[:, sp.gripper_slice] = np.linspace(c0, c1, n_g)[:, None]
            rows = np.vstack([rows, g_rows])
        rows = np.vstack([rows, self.settle_rows(rows[-1], settle_s)])
        return bool(self.proxy.move_actions(rows).get("ok"))

    def _execute_cartesian_compiled(
        self,
        arm: str,
        start_tip: np.ndarray,
        start_R: np.ndarray,
        goal_tip: np.ndarray,
        goal_R: np.ndarray,
        *,
        gripper: Optional[float] = None,
        exclude_obstacles: Sequence[str] = (),
        settle_s: float = 0.45,
        max_tilt_deg: float = 3.0,
        speed_rad_per_step: float = 0.045,
        max_dq_step: float = 0.38,
        payload_hang_z: float = 0.0,
        payload_radius_xy: float = 0.0,
    ) -> bool:
        """Compile a smooth Cartesian trajectory via batched FREE solve_ik + FK verification."""
        dist = float(np.linalg.norm(goal_tip - start_tip))
        rot_ang = float((Rotation.from_matrix(goal_R @ start_R.T)).magnitude())
        n_wp = max(2, min(28, int(math.ceil(max(dist / 0.018, rot_ang / 0.10)))))
        slerp = Slerp([0.0, 1.0], Rotation.from_matrix([start_R, goal_R]))
        ts = np.linspace(0.0, 1.0, n_wp)

        cands = []
        wp_tips = []
        for t in ts[1:]:
            p = start_tip * (1.0 - t) + goal_tip * t
            R = slerp([float(t)])[0].as_matrix()
            wp_tips.append(p)
            cands.append(self._goal_dict(arm, tip_xyz=p, R_base=R))

        ik_res = self.proxy.solve_ik(cands)
        if not ik_res or any(not r.get("reachable") for r in ik_res):
            return False

        sp = self.robot.arms[arm]
        hold = self.current_hold()
        q_list = [hold[sp.arm_slice].copy()]
        for r in ik_res:
            q_next = np.asarray(r["joint_positions"], dtype=np.float64)
            # Reject IK branch jumps (config flips) that could whip the wrist!
            if float(np.max(np.abs(q_next - q_list[-1]))) > max_dq_step:
                return False
            q_list.append(q_next)

        # Densify with smooth velocity cap <= speed_rad_per_step (zero slosh/jerk!)
        dense_rows: List[np.ndarray] = []
        for qa, qb in zip(q_list[:-1], q_list[1:]):
            dq = float(np.max(np.abs(qb - qa)))
            steps = max(1, int(math.ceil(dq / speed_rad_per_step)))
            for s in range(1, steps + 1):
                a = s / float(steps)
                row = hold.copy()
                row[sp.arm_slice] = qa * (1.0 - a) + qb * a
                dense_rows.append(row)

        if not dense_rows:
            return True
        rows = np.vstack(dense_rows)
        rows = np.clip(rows, self.robot.lower[None, :], self.robot.upper[None, :])

        # Verify actual fingertip path & tilt via FREE forward_kinematics!
        sample_idx = np.unique(np.linspace(0, len(rows) - 1, min(len(rows), 32), dtype=int))
        fk_poses = self.proxy.forward_kinematics(arm, rows[sample_idx, sp.arm_slice])
        tips_fk = np.asarray([p["fingertip"] for p in fk_poses], dtype=np.float64)
        collides, _ = self.obstacles.segment_collides(
            tips_fk,
            exclude_names=exclude_obstacles,
            payload_hang_z=payload_hang_z,
            payload_radius_xy=payload_radius_xy,
        )
        if collides:
            return False
        if max_tilt_deg < 90.0:
            for p in fk_poses:
                if tilt_angle_deg(quat_wxyz_to_mat(p["quaternion_wxyz"]), start_R) > max_tilt_deg + 0.5:
                    return False

        # Append optional gripper ramp after reaching target pose
        if gripper is not None and sp.gripper_slice is not None:
            c0 = float(rows[-1, sp.gripper_slice][0])
            c1 = float(np.clip(gripper, 0.0, 1.0))
            n_g = max(4, int(math.ceil(0.30 / self.robot.step_dt)))
            g_rows = np.repeat(rows[-1:], n_g, axis=0)
            g_rows[:, sp.gripper_slice] = np.linspace(c0, c1, n_g)[:, None]
            rows = np.vstack([rows, g_rows])

        rows = np.vstack([rows, self.settle_rows(rows[-1], settle_s)])
        return bool(self.proxy.move_actions(rows).get("ok"))
