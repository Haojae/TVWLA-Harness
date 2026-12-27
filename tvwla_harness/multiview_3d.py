"""Depth-less calibrated multi-view 3D reconstruction and active stereo engine for TVWLA-Harness.

Uses STRICTLY calibrated multi-view RGB images (``get_observation(cameras=[...])``), camera
intrinsics/extrinsics in ``robot_base``, robot proprioception, and frozen local open-vocabulary
vision models (GroundingDINO + OWLv2 + SAM 2.1). ZERO depth channels or privileged APIs are used.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from kinematics_guard import AABB3D, RobotModel, SceneObstacleMap, quat_wxyz_to_mat

VISION_URLS = [
    u.strip().rstrip("/")
    for u in os.environ.get("TVWLA_VISION_URLS", "http://127.0.0.1:18983").split(",")
    if u.strip()
] or ["http://127.0.0.1:18983"]
_VISION_RR_LOCK = threading.Lock()
_VISION_RR_IDX = [0]

UNIVERSAL_QUERIES = (
    "cube",
    "block",
    "cylinder",
    "cup",
    "mug",
    "bowl",
    "plate",
    "tray",
    "coaster",
    "pad",
    "bottle",
    "box",
    "drawer",
    "cabinet",
    "door",
    "lid",
    "handle",
    "ball",
    "sphere",
    "can",
    "spoon",
    "fork",
    "button",
    "knob",
    "dial",
    "switch",
    "cap",
    "jar",
    "crate",
    "puck",
    "pillar",
    "tool",
    "object",
)


# ------------------------------------------------------------------ vision service client
def _png_b64(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _vision_post(path: str, payload: Dict[str, Any], timeout: float = 90.0) -> Dict[str, Any]:
    with _VISION_RR_LOCK:
        idx = _VISION_RR_IDX[0]
        _VISION_RR_IDX[0] = idx + 1
    primary = VISION_URLS[idx % len(VISION_URLS)]
    urls = [primary] + [u for u in VISION_URLS if u != primary]
    body = json.dumps(payload).encode("utf-8")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    last_exc: Optional[Exception] = None
    for url in urls:
        req = urllib.request.Request(url + path, data=body, headers={"Content-Type": "application/json"})
        try:
            with opener.open(req, timeout=timeout) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            if not out.get("ok"):
                raise RuntimeError(out.get("error", "vision server error"))
            return out
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            last_exc = exc
    raise RuntimeError(f"vision server unreachable ({urls}): {last_exc}")


def vision_detect(rgb: np.ndarray, queries: Sequence[str], threshold: float = 0.16) -> List[Dict[str, Any]]:
    try:
        return _vision_post(
            "/detect",
            {"image_png_b64": _png_b64(rgb), "queries": list(dict.fromkeys(queries)), "threshold": threshold},
        )["detections"]
    except Exception:  # noqa: BLE001
        return []


def vision_segment(rgb: np.ndarray, prompts: Sequence[Dict[str, Any]]) -> List[np.ndarray]:
    if not prompts:
        return []
    try:
        out = _vision_post(
            "/segment",
            {"image_png_b64": _png_b64(rgb), "prompts": list(prompts)},
        )["masks"]
        masks: List[np.ndarray] = []
        for m in out:
            arr = np.asarray(Image.open(io.BytesIO(base64.b64decode(m["mask_png_b64"]))).convert("L")) > 127
            masks.append(arr)
        return masks
    except Exception:  # noqa: BLE001
        return []


# ------------------------------------------------------------------ camera & geometry
@dataclass
class CameraView:
    name: str
    rgb: np.ndarray  # H x W x 3 uint8
    K: np.ndarray  # 3 x 3 float64
    T_bc: np.ndarray  # 4 x 4 camera -> robot_base
    T_cb: np.ndarray  # 4 x 4 robot_base -> camera
    H: int
    W: int
    robot_mask: np.ndarray  # H x W bool

    @property
    def origin_base(self) -> np.ndarray:
        return self.T_bc[:3, 3]

    def project(self, pts_base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project N x 3 points in robot_base -> (u, v, z_cam)."""
        p = np.asarray(pts_base, dtype=np.float64)
        single = p.ndim == 1
        if single:
            p = p[None, :]
        c = p @ self.T_cb[:3, :3].T + self.T_cb[:3, 3]
        z = c[:, 2]
        safe_z = np.where(z > 1e-4, z, 1e-4)
        u = self.K[0, 0] * (c[:, 0] / safe_z) + self.K[0, 2]
        v = self.K[1, 1] * (c[:, 1] / safe_z) + self.K[1, 2]
        if single:
            return float(u[0]), float(v[0]), float(z[0])
        return u, v, z

    def pixel_ray_base(self, u: float, v: float) -> Tuple[np.ndarray, np.ndarray]:
        """Return (ray_origin_base, unit_ray_dir_base) for pixel (u, v)."""
        d_cam = np.linalg.inv(self.K) @ np.array([float(u), float(v), 1.0], dtype=np.float64)
        d_base = self.T_bc[:3, :3] @ d_cam
        d_base /= max(1e-12, float(np.linalg.norm(d_base)))
        return self.origin_base.copy(), d_base

    def intersect_plane_z(self, u: float, v: float, plane_z: float) -> Optional[np.ndarray]:
        o, d = self.pixel_ray_base(u, v)
        if abs(d[2]) < 1e-5:
            return None
        t = (plane_z - o[2]) / d[2]
        if t <= 0.02 or t > 4.0:
            return None
        return o + t * d


def triangulate_rays(rays: Sequence[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, float, float]:
    """Least-squares 3D intersection of calibrated rays ``[(origin, unit_dir), ...]``.

    Returns ``(point_3d, rms_ray_dist_m, max_baseline_angle_deg)``.
    """
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    dirs = []
    for o, d in rays:
        d = d / max(1e-12, float(np.linalg.norm(d)))
        dirs.append(d)
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    try:
        pt = np.linalg.solve(A + 1e-9 * np.eye(3), b)
    except np.linalg.LinAlgError:
        pt = np.mean([o for o, _ in rays], axis=0)
    dists = []
    for o, d in rays:
        v = pt - o
        perp = v - d * float(v @ d)
        dists.append(float(np.linalg.norm(perp)))
    max_ang = 0.0
    for i in range(len(dirs)):
        for j in range(i + 1, len(dirs)):
            c = float(np.clip(abs(dirs[i] @ dirs[j]), 0.0, 1.0))
            max_ang = max(max_ang, math.degrees(math.acos(c)))
    rms = math.sqrt(sum(x * x for x in dists) / max(1, len(dists)))
    return pt, rms, max_ang


def decode_camera_views(obs: Dict[str, Any], robot: RobotModel) -> Dict[str, CameraView]:
    """Decode all RGB images + calibrated extrinsics/intrinsics from a ``get_observation`` payload."""
    calibs = obs.get("cameras") or {}
    images = obs.get("images") or ()
    views: Dict[str, CameraView] = {}

    # Known robot kinematic points for approximate self-masking in non-self cameras
    robot_pts: List[np.ndarray] = []
    arms_state = (obs.get("robot_state") or {}).get("arms") or {}
    for arm_name, st in arms_state.items():
        eef = st.get("eef_pose") or {}
        if "position" in eef and "quaternion_wxyz" in eef:
            pos = np.asarray(eef["position"], dtype=np.float64)
            R = quat_wxyz_to_mat(eef["quaternion_wxyz"])
            tip = robot.tool_to_fingertip_pos(arm_name, pos, R)
            # Sample points along gripper and forearm backward toward shoulder mount
            shoulder = np.array([0.0, robot.arms[arm_name].mount_y_hint, 0.12], dtype=np.float64)
            for a in np.linspace(0.0, 1.0, 7):
                robot_pts.append(pos * (1.0 - a) + shoulder * a)
            for a in np.linspace(0.0, 1.0, 4):
                robot_pts.append(pos * (1.0 - a) + tip * a)

    for im_entry in images:
        name = str(im_entry["camera"])
        cal = calibs.get(name)
        if not cal:
            continue
        rgb = np.asarray(Image.open(io.BytesIO(im_entry["jpeg"])).convert("RGB"), dtype=np.uint8)
        H, W = rgb.shape[:2]
        K = np.asarray(cal["intrinsics"], dtype=np.float64).reshape(3, 3)
        ext = cal["extrinsics"]
        T_bc = np.eye(4, dtype=np.float64)
        T_bc[:3, :3] = quat_wxyz_to_mat(ext["quaternion_wxyz"])
        T_bc[:3, 3] = np.asarray(ext["position"], dtype=np.float64)
        T_cb = np.linalg.inv(T_bc)

        rmask = np.zeros((H, W), dtype=bool)
        # Project robot link samples into cam_high (masking arms/wrists out of tabletop discovery)
        if "high" in name and robot_pts:
            pts_arr = np.asarray(robot_pts, dtype=np.float64)
            c = pts_arr @ T_cb[:3, :3].T + T_cb[:3, 3]
            valid = c[:, 2] > 0.08
            if np.any(valid):
                u = (K[0, 0] * c[valid, 0] / c[valid, 2] + K[0, 2]).astype(int)
                v = (K[1, 1] * c[valid, 1] / c[valid, 2] + K[1, 2]).astype(int)
                for uu, vv in zip(u, v):
                    if 0 <= uu < W and 0 <= vv < H:
                        cv2.circle(rmask.view(np.uint8), (int(uu), int(vv)), 30, 1, -1)
        # Mask out robot chassis/table edges near top of cam_high (above tabletop far edge)
        if "high" in name:
            # Far tabletop edge x=0.72 at z=0.0 projects near v~220..260; mask sky/far wall above x=0.78, z=0.25
            far_top = np.array([[0.78, y, 0.24] for y in (-0.55, 0.0, 0.55)], dtype=np.float64)
            cf = far_top @ T_cb[:3, :3].T + T_cb[:3, 3]
            vf = K[1, 1] * cf[:, 1] / np.maximum(0.1, cf[:, 2]) + K[1, 2]
            v_cut = int(np.clip(np.min(vf) - 10, 0, H // 2))
            if v_cut > 0:
                rmask[:v_cut, :] = True
        views[name] = CameraView(
            name=name, rgb=rgb, K=K, T_bc=T_bc, T_cb=T_cb, H=H, W=W, robot_mask=rmask
        )
    return views


# ------------------------------------------------------------------ 2D mask proposals
@dataclass
class Mask2D:
    cam: str
    mask: np.ndarray  # H x W bool
    box_xyxy: Tuple[float, float, float, float]
    centroid_uv: Tuple[float, float]
    lab_mean: np.ndarray  # 3
    label: str
    score: float
    area: int


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.logical_and(a, b).sum())
    union = float(np.logical_or(a, b).sum())
    return inter / union if union > 0 else 0.0


def _table_roi_mask(view: CameraView, table_z: float) -> np.ndarray:
    """Project the reachable tabletop workspace rectangle into ``view`` to filter out far walls/floor."""
    xs = np.linspace(0.14, 0.66, 16)
    ys = np.linspace(-0.52, 0.52, 20)
    zs = np.array([table_z - 0.01, table_z + 0.18])
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    u, v, z = view.project(grid)
    ok = (z > 0.04) & (u >= 0) & (u < view.W) & (v >= 0) & (v < view.H)
    roi = np.zeros((view.H, view.W), dtype=np.uint8)
    if np.sum(ok) >= 4:
        pts = np.stack([u[ok], v[ok]], axis=-1).astype(np.int32)
        hull = cv2.convexHull(pts)
        cv2.fillConvexPoly(roi, hull, 1)
    else:
        roi[:, :] = 1
    return roi.astype(bool)


def propose_2d_instances(
    view: CameraView,
    queries: Sequence[str],
    *,
    table_z: float = 0.0,
    use_vision_server: bool = True,
) -> List[Mask2D]:
    """Generate clean 2D foreground object masks combining open-vocab SAM + LAB color contrast.

    LAB color/contrast segmentation ensures crisp proposals on untextured ``SIM_RENDERER=tiled``
    colliders as well as textured ``SIM_RENDERER=rtx`` scenes.
    """
    H, W = view.H, view.W
    roi = _table_roi_mask(view, table_z) & (~view.robot_mask)
    lab = cv2.cvtColor(view.rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Estimate dominant tabletop background LAB color inside the central ROI
    roi_lab = lab[roi]
    if len(roi_lab) < 100:
        return []
    bg_lab = np.median(roi_lab, axis=0)
    # Distance in LAB space: detect both chromatic objects AND achromatic white/gray/black objects
    diff = lab - bg_lab[None, None, :]
    chroma_only = np.sqrt(1.2 * (diff[..., 1] ** 2) + 1.2 * (diff[..., 2] ** 2))
    lum_diff = np.abs(diff[..., 0])

    raw_masks: List[Tuple[np.ndarray, str, float]] = []

    # 1) Open-vocabulary detector + SAM 2.1 masks (primary semantic proposals, immune to wood/patterned tabletops)
    roi_area = max(1, int(roi.sum()))
    roi_ys, roi_xs = np.nonzero(roi)
    rx0, rx1, ry0, ry1 = int(roi_xs.min()), int(roi_xs.max()), int(roi_ys.min()), int(roi_ys.max())
    sem_union = np.zeros((H, W), dtype=bool)
    if use_vision_server:
        all_q = list(dict.fromkeys([*queries, *UNIVERSAL_QUERIES]))[:24]
        dets = vision_detect(view.rgb, all_q, threshold=0.16)
        filtered_dets = []
        for d in dets:
            x0, y0, x1, y1 = [float(v) for v in d["box_xyxy"]]
            bw, bh = x1 - x0, y1 - y0
            if bw * bh > 0.42 * H * W or bw < 8 or bh < 8:
                continue
            cx, cy = int(np.clip(0.5 * (x0 + x1), 0, W - 1)), int(np.clip(0.5 * (y0 + y1), 0, H - 1))
            if not roi[cy, cx]:
                continue
            # Deduplicate overlapping boxes
            if any(
                (max(0.0, min(x1, o["box_xyxy"][2]) - max(x0, o["box_xyxy"][0]))
                 * max(0.0, min(y1, o["box_xyxy"][3]) - max(y0, o["box_xyxy"][1])))
                / max(1.0, bw * bh)
                > 0.72
                for o in filtered_dets
            ):
                continue
            filtered_dets.append(d)
            if len(filtered_dets) >= 18:
                break
        if filtered_dets:
            seg_masks = vision_segment(view.rgb, [{"box_xyxy": d["box_xyxy"]} for d in filtered_dets])
            for d, m in zip(filtered_dets, seg_masks):
                m_clean = m & roi
                area = int(m_clean.sum())
                if not (60 <= area <= int(0.28 * H * W)):
                    continue
                # Reject full tabletop/tablecloth background masks spanning > 22% of ROI and >= 3 ROI edges
                if area > int(0.22 * roi_area):
                    mys, mxs = np.nonzero(m_clean)
                    sides = int(mxs.min() <= rx0 + 6) + int(mxs.max() >= rx1 - 6) + int(mys.min() <= ry0 + 6) + int(mys.max() >= ry1 - 6)
                    if sides >= 3:
                        continue
                sc = float(d["score"])
                raw_masks.append((m_clean, str(d["query"]), sc))
                if sc >= 0.20:
                    sem_union |= m_clean

    # 2) Texture-adaptive LAB foreground connected components
    # Measure background LAB variance strictly on unoccupied tabletop pixels so wood-grain / checkerboard
    # tabletops automatically raise the LAB floor while uniform tiled/solid tabletops keep exact (11.5, 18.0).
    bg_mask = roi & (~sem_union)
    if int(bg_mask.sum()) < 200:
        bg_mask = roi
    bg_lab_adapt = np.median(lab[bg_mask], axis=0)
    diff_adapt = lab - bg_lab_adapt[None, None, :]
    chroma_adapt = np.sqrt(1.2 * (diff_adapt[..., 1] ** 2) + 1.2 * (diff_adapt[..., 2] ** 2))
    lum_adapt = np.abs(diff_adapt[..., 0])
    bg_c_vals = chroma_adapt[bg_mask]
    bg_l_vals = lum_adapt[bg_mask]
    mad_chroma = 1.4826 * float(np.median(np.abs(bg_c_vals - float(np.median(bg_c_vals)))))
    mad_lum = 1.4826 * float(np.median(bg_l_vals))
    thr_chroma = max(11.5, 3.2 * mad_chroma)
    thr_lum = max(18.0, 3.2 * mad_lum)

    roi_inner = cv2.erode(roi.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    fg = roi & ((chroma_adapt > thr_chroma) | (lum_adapt > thr_lum))
    # Morphological clean + watershed split on touching items
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_u8 = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, kernel)
    n_lab, labels = cv2.connectedComponents(fg_u8, connectivity=8)
    for k in range(1, n_lab):
        comp = labels == k
        area = int(comp.sum())
        if not (55 <= area <= int(0.24 * H * W)):
            continue
        # Reject elongated tabletop planks / stripes hugging the ROI perimeter
        if area > int(0.04 * H * W):
            perim = comp & (~(cv2.erode(comp.astype(np.uint8), kernel) > 0))
            perim_n = max(1, int(perim.sum()))
            if float((perim & (~roi_inner)).sum()) / float(perim_n) > 0.35:
                continue
        # Sub-cluster component by hue/chroma if two distinct colored objects touch
        comp_lab = lab[comp]
        if area > 400 and float(np.std(comp_lab[:, 1]) + np.std(comp_lab[:, 2])) > 22.0:
            Z = comp_lab[:, 1:3].astype(np.float32)
            _, k_labs, centers = cv2.kmeans(
                Z, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0), 3, cv2.KMEANS_PP_CENTERS
            )
            if float(np.linalg.norm(centers[0] - centers[1])) > 18.0:
                ys, xs = np.nonzero(comp)
                for cid in (0, 1):
                    sub = np.zeros((H, W), dtype=bool)
                    sel = k_labs.reshape(-1) == cid
                    sub[ys[sel], xs[sel]] = True
                    if int(sub.sum()) >= 55:
                        raw_masks.append((sub, "object", 0.55))
                continue
        raw_masks.append((comp, "object", 0.55))

    # Deduplicate masks via IoU (prefer higher detector score / cleaner mask)
    raw_masks.sort(key=lambda t: (-t[2], -int(t[0].sum())))
    kept: List[Mask2D] = []
    for m, label, score in raw_masks:
        if any(_mask_iou(m, k.mask) > 0.62 for k in kept):
            continue
        ys, xs = np.nonzero(m)
        if len(xs) < 40:
            continue
        box = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
        cu, cv_ = float(np.median(xs)), float(np.median(ys))
        lab_m = np.median(lab[m], axis=0)
        kept.append(
            Mask2D(
                cam=view.name,
                mask=m,
                box_xyxy=box,
                centroid_uv=(cu, cv_),
                lab_mean=lab_m,
                label=label,
                score=score,
                area=int(len(xs)),
            )
        )
    return kept


# ------------------------------------------------------------------ 3D reconstruction
@dataclass
class Obj3D:
    obj_id: int
    center: np.ndarray  # [x, y, z] in robot_base
    lo: np.ndarray  # [x_min, y_min, z_min]
    hi: np.ndarray  # [x_max, y_max, z_max]
    top_z: float
    bottom_z: float
    length: float
    width: float
    height: float
    major_axis_xy: np.ndarray  # unit 2D vector
    label: str
    views_matched: List[str] = field(default_factory=list)
    masks_by_cam: Dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    lab_mean: np.ndarray = field(default_factory=lambda: np.zeros(3), repr=False)
    uncertainty_m: float = 0.01
    baseline_angle_deg: float = 0.0

    def to_aabb(self, name: str, is_fragile: bool = False) -> AABB3D:
        return AABB3D(name=name, lo=self.lo.copy(), hi=self.hi.copy(), is_fragile=is_fragile)


class MultiViewReconstructor:
    """Calibrated multi-view 3D visual-hull + epipolar triangulation engine (zero depth)."""

    def __init__(self, robot: RobotModel, *, table_z_prior: float = 0.0) -> None:
        self.robot = robot
        self.table_z = float(table_z_prior)

    def reconstruct_scene(
        self,
        views: Dict[str, CameraView],
        queries: Sequence[str] = (),
        *,
        use_vision_server: bool = True,
    ) -> Tuple[List[Obj3D], SceneObstacleMap]:
        if not views:
            return [], SceneObstacleMap(table_z=self.table_z, boxes=[])

        masks_by_cam: Dict[str, List[Mask2D]] = {
            name: propose_2d_instances(v, queries, table_z=self.table_z, use_vision_server=use_vision_server)
            for name, v in views.items()
        }

        # Pick primary overhead view (prefer cam_high)
        primary_cam = next((n for n in views if "high" in n), next(iter(views)))
        secondary_cams = [n for n in views if n != primary_cam]

        objs: List[Obj3D] = []
        used_secondary: Dict[str, set] = {n: set() for n in secondary_cams}

        # 1) Match each primary-view object mask against secondary views using epipolar ray + LAB + visual hull
        for pm in masks_by_cam.get(primary_cam, ()):
            matched: Dict[str, Mask2D] = {primary_cam: pm}
            o1, d1 = views[primary_cam].pixel_ray_base(*pm.centroid_uv)

            for sc in secondary_cams:
                sv = views[sc]
                best_idx = -1
                best_cost = 1e9
                for j, sm in enumerate(masks_by_cam.get(sc, ())):
                    if j in used_secondary[sc]:
                        continue
                    o2, d2 = sv.pixel_ray_base(*sm.centroid_uv)
                    pt, rms, ang = triangulate_rays([(o1, d1), (o2, d2)])
                    if ang < 5.0 or rms > 0.055:
                        continue
                    # Must sit inside plausible tabletop workspace
                    if not (0.04 <= pt[0] <= 0.72 and -0.58 <= pt[1] <= 0.58 and self.table_z - 0.05 <= pt[2] <= self.table_z + 0.42):
                        continue
                    lab_d = float(np.linalg.norm((pm.lab_mean[1:] - sm.lab_mean[1:])))
                    cost = rms * 100.0 + 0.06 * lab_d
                    if cost < best_cost and lab_d < 38.0:
                        best_cost = cost
                        best_idx = j
                if best_idx >= 0:
                    matched[sc] = masks_by_cam[sc][best_idx]
                    used_secondary[sc].add(best_idx)

            obj = self._build_obj3d(len(objs) + 1, views, matched)
            if obj is not None:
                objs.append(obj)

        # 2) Also check if two secondary (wrist) views see an object occluded from primary_cam
        if len(secondary_cams) >= 2:
            c_a, c_b = secondary_cams[0], secondary_cams[1]
            for i, ma in enumerate(masks_by_cam.get(c_a, ())):
                if i in used_secondary[c_a]:
                    continue
                oa, da = views[c_a].pixel_ray_base(*ma.centroid_uv)
                for j, mb in enumerate(masks_by_cam.get(c_b, ())):
                    if j in used_secondary[c_b]:
                        continue
                    ob, db = views[c_b].pixel_ray_base(*mb.centroid_uv)
                    pt, rms, ang = triangulate_rays([(oa, da), (ob, db)])
                    if ang >= 8.0 and rms <= 0.035 and 0.04 <= pt[0] <= 0.72 and -0.58 <= pt[1] <= 0.58 and self.table_z - 0.03 <= pt[2] <= self.table_z + 0.35:
                        lab_d = float(np.linalg.norm(ma.lab_mean[1:] - mb.lab_mean[1:]))
                        if lab_d < 32.0:
                            obj = self._build_obj3d(len(objs) + 1, views, {c_a: ma, c_b: mb})
                            if obj is not None and all(float(np.linalg.norm(obj.center - ex.center)) > 0.035 for ex in objs):
                                objs.append(obj)
                                used_secondary[c_a].add(i)
                                used_secondary[c_b].add(j)
                                break

        # 3) Refine table_z from multi-view observed object bottoms (robust lower quantile)
        mv_bottoms = [o.bottom_z for o in objs if len(o.views_matched) >= 2 and -0.06 <= o.bottom_z <= 0.08]
        if len(mv_bottoms) >= 2:
            self.table_z = float(np.clip(np.percentile(mv_bottoms, 20), -0.05, 0.06))

        # Deduplicate close 3D objects & filter giant flat tabletop planks/mats
        deduped: List[Obj3D] = []
        objs.sort(key=lambda o: (-len(o.views_matched), o.uncertainty_m))
        for o in objs:
            if max(o.length, o.width) > 0.34 and o.height <= 0.022:
                continue
            if any(float(np.linalg.norm(o.center[:2] - k.center[:2])) < 0.028 and abs(o.center[2] - k.center[2]) < 0.035 for k in deduped):
                continue
            o.obj_id = len(deduped) + 1
            deduped.append(o)

        # Exclude flush tabletop pads/coasters (top_z <= table_z + 1.6 cm) from 3D obstacle collision boxes
        obs_map = SceneObstacleMap(
            table_z=self.table_z,
            boxes=[
                o.to_aabb(f"obj_{o.obj_id}", is_fragile=(o.height >= 0.08 and min(o.length, o.width) <= 0.07))
                for o in deduped
                if o.top_z > self.table_z + 0.016
            ],
        )
        return deduped, obs_map

    def _build_obj3d(self, obj_id: int, views: Dict[str, CameraView], matched: Dict[str, Mask2D]) -> Optional[Obj3D]:
        """Reconstruct 3D geometry via Space-Carving Visual Hull (multi-view) or plane projection (single-view)."""
        cam_names = list(matched.keys())
        label = next((m.label for m in matched.values() if m.label != "object"), "object")
        lab_mean = np.mean([m.lab_mean for m in matched.values()], axis=0)

        if len(cam_names) >= 2:
            # Coarse center from centroid ray triangulation
            rays = [views[c].pixel_ray_base(*matched[c].centroid_uv) for c in cam_names]
            pt_init, rms, ang = triangulate_rays(rays)

            # Fine 3D space-carving visual hull around pt_init (4 mm voxel grid, +-14 cm)
            half = 0.14
            step = 0.004
            xs = np.arange(max(0.02, pt_init[0] - half), min(0.76, pt_init[0] + half), step)
            ys = np.arange(max(-0.62, pt_init[1] - half), min(0.62, pt_init[1] + half), step)
            zs = np.arange(max(self.table_z - 0.02, pt_init[2] - half), min(self.table_z + 0.42, pt_init[2] + half), step)
            if len(xs) == 0 or len(ys) == 0 or len(zs) == 0:
                return None
            gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
            voxels = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)

            inside = np.ones(len(voxels), dtype=bool)
            for c in cam_names:
                v = views[c]
                m = matched[c].mask
                # Dilate mask by 1 px for calibration & JPEG boundary resilience without inflating visual hull
                m_dil = ndimage.binary_dilation(m, iterations=1)
                u, vv, zc = v.project(voxels)
                ui = np.rint(u).astype(np.int32)
                vi = np.rint(vv).astype(np.int32)
                in_img = (zc > 0.03) & (ui >= 0) & (ui < v.W) & (vi >= 0) & (vi < v.H)
                hit = np.zeros(len(voxels), dtype=bool)
                hit[in_img] = m_dil[vi[in_img], ui[in_img]]
                inside &= hit

            pts = voxels[inside]
            if len(pts) < 8:
                # Fallback to triangulated extrema rays
                pts = self._fallback_extrema_points(views, matched, pt_init)
            if len(pts) < 4:
                return None

            lo = np.percentile(pts, 5, axis=0)
            hi = np.percentile(pts, 95, axis=0)
            center = np.median(pts, axis=0)
            # Snap tabletop-resting object bottom cleanly to table_z (eliminates 2-view lower visual-hull cone)
            bottom_z = float(np.percentile(pts[:, 2], 10))
            if bottom_z <= self.table_z + 0.025:
                bottom_z = self.table_z
            top_z_hull = float(np.percentile(pts[:, 2], 90))
            # Suppress 2-view upper visual-hull horn when baseline is narrow
            if len(cam_names) == 2 and ang < 45.0:
                top_z_cap = bottom_z + max(0.008, 1.55 * max(0.004, float(pt_init[2]) - bottom_z))
                top_z = min(top_z_hull, top_z_cap)
            else:
                top_z = top_z_hull
            top_z = max(bottom_z + 0.006, top_z)
            height = max(0.006, top_z - bottom_z)

            xy = pts[:, :2]
            c_xy = np.median(xy, axis=0)
            cov = np.cov((xy - c_xy).T) if len(xy) > 3 else np.eye(2)
            w, vecs = np.linalg.eigh(cov)
            axis = vecs[:, int(np.argmax(w))]
            if axis[0] < 0:
                axis = -axis
            perp = np.array([-axis[1], axis[0]])
            pa, pb = (xy - c_xy) @ axis, (xy - c_xy) @ perp
            length = max(0.012, float(np.percentile(pa, 98) - np.percentile(pa, 2)))
            width = max(0.012, float(np.percentile(pb, 98) - np.percentile(pb, 2)))
            return Obj3D(
                obj_id=obj_id,
                center=np.array([float(center[0]), float(center[1]), float(0.5 * (bottom_z + top_z))]),
                lo=np.array([float(lo[0]), float(lo[1]), bottom_z]),
                hi=np.array([float(hi[0]), float(hi[1]), top_z]),
                top_z=top_z,
                bottom_z=bottom_z,
                length=length,
                width=width,
                height=height,
                major_axis_xy=axis,
                label=label,
                views_matched=cam_names,
                masks_by_cam={c: matched[c].mask for c in cam_names},
                lab_mean=lab_mean,
                uncertainty_m=max(0.004, rms),
                baseline_angle_deg=ang,
            )

        # Single-view fallback: intersect centroid pixel with tabletop plane
        c0 = cam_names[0]
        v0 = views[c0]
        m0 = matched[c0]
        x0, y0, x1, y1 = m0.box_xyxy
        p_cent = v0.intersect_plane_z(m0.centroid_uv[0], m0.centroid_uv[1], self.table_z + 0.012)
        if p_cent is None:
            p_cent = v0.intersect_plane_z(0.5 * (x0 + x1), y1, self.table_z)
        if p_cent is None:
            return None
        if not (0.12 <= p_cent[0] <= 0.66 and -0.52 <= p_cent[1] <= 0.52):
            return None
        p_left = v0.intersect_plane_z(x0, 0.5 * (y0 + y1), self.table_z + 0.012)
        p_right = v0.intersect_plane_z(x1, 0.5 * (y0 + y1), self.table_z + 0.012)
        est_w = float(np.linalg.norm(p_right[:2] - p_left[:2])) if (p_left is not None and p_right is not None) else 0.05
        est_w = float(np.clip(est_w, 0.02, 0.24))
        # Estimate conservative height (avoid oblique-angle blowup on flat coasters/pads)
        aspect_h = (y1 - y0) / max(1.0, (x1 - x0))
        est_h = float(np.clip(0.010 if aspect_h < 0.85 else min(0.11, 0.45 * est_w * (aspect_h - 0.50)), 0.008, 0.14))
        est_top_z = self.table_z + est_h
        return Obj3D(
            obj_id=obj_id,
            center=np.array([float(p_cent[0]), float(p_cent[1]), float(self.table_z + 0.5 * est_h)]),
            lo=np.array([float(p_cent[0] - 0.5 * est_w), float(p_cent[1] - 0.5 * est_w), self.table_z]),
            hi=np.array([float(p_cent[0] + 0.5 * est_w), float(p_cent[1] + 0.5 * est_w), est_top_z]),
            top_z=est_top_z,
            bottom_z=self.table_z,
            length=est_w,
            width=est_w,
            height=est_h,
            major_axis_xy=np.array([1.0, 0.0]),
            label=label,
            views_matched=[c0],
            masks_by_cam={c0: m0.mask},
            lab_mean=lab_mean,
            uncertainty_m=0.018,
            baseline_angle_deg=0.0,
        )

    def _fallback_extrema_points(
        self, views: Dict[str, CameraView], matched: Dict[str, Mask2D], center_init: np.ndarray
    ) -> np.ndarray:
        pts = [center_init]
        for idx_pt in ("top", "bot"):
            rays = []
            for c, m in matched.items():
                x0, y0, x1, y1 = m.box_xyxy
                uv = (0.5 * (x0 + x1), y0 if idx_pt == "top" else y1)
                rays.append(views[c].pixel_ray_base(*uv))
            p, rms, ang = triangulate_rays(rays)
            if ang >= 5.0 and rms < 0.06:
                pts.append(p)
        return np.asarray(pts, dtype=np.float64)

    def refine_target_close_range(
        self,
        views: Dict[str, CameraView],
        prior_xyz: Sequence[float],
        prior_lab: Optional[np.ndarray] = None,
        search_radius_m: float = 0.08,
    ) -> Optional[np.ndarray]:
        """Zero-extra-move close-range refinement from overhead wrist camera + head camera at pre-grasp hover."""
        prior = np.asarray(prior_xyz, dtype=np.float64)
        rays: List[Tuple[np.ndarray, np.ndarray]] = []

        for cname, view in views.items():
            u0, v0, z0 = view.project(prior)
            if not (z0 > 0.03 and 8 <= u0 < view.W - 8 and 8 <= v0 < view.H - 8):
                continue
            # Crop local window around projected prior (~search_radius_m)
            r_px = int(np.clip((view.K[0, 0] * search_radius_m) / max(0.08, z0), 24, 140))
            x0, x1 = max(0, int(u0) - r_px), min(view.W, int(u0) + r_px)
            y0, y1 = max(0, int(v0) - r_px), min(view.H, int(v0) + r_px)
            patch_rgb = view.rgb[y0:y1, x0:x1]
            if patch_rgb.size == 0:
                continue
            patch_lab = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            if prior_lab is not None and float(np.linalg.norm(prior_lab)) > 1.0:
                d = np.linalg.norm(patch_lab[:, :, 1:3] - prior_lab[1:3][None, None, :], axis=-1)
                cand = d < max(14.0, float(np.percentile(d, 22)))
            else:
                border = np.concatenate([patch_lab[0, :, :], patch_lab[-1, :, :], patch_lab[:, 0, :], patch_lab[:, -1, :]], axis=0)
                bg = np.median(border, axis=0)
                d = np.linalg.norm(patch_lab[:, :, 1:3] - bg[1:3][None, None, :], axis=-1)
                cand = d > 14.0
            if int(cand.sum()) < 25:
                continue
            # Choose connected component closest to (u0 - x0, v0 - y0)
            n_l, labs = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
            best_c = None
            best_dist = 1e9
            for k in range(1, n_l):
                ys, xs = np.nonzero(labs == k)
                if len(xs) < 20:
                    continue
                cu, cv_ = float(np.median(xs)) + x0, float(np.median(ys)) + y0
                dist_px = math.hypot(cu - u0, cv_ - v0)
                if dist_px < best_dist:
                    best_dist = dist_px
                    best_c = (cu, cv_)
            if best_c is not None and best_dist <= r_px * 0.9:
                rays.append(view.pixel_ray_base(*best_c))

        if len(rays) >= 2:
            pt, rms, ang = triangulate_rays(rays)
            if ang >= 8.0 and rms < 0.025 and float(np.linalg.norm(pt - prior)) <= search_radius_m:
                return pt
        if len(rays) == 1:
            # Intersect single close-range wrist ray with prior's Z plane
            o, d = rays[0]
            if abs(d[2]) > 0.25:
                t = (prior[2] - o[2]) / d[2]
                if 0.03 < t < 1.5:
                    pt = o + t * d
                    if float(np.linalg.norm(pt[:2] - prior[:2])) <= search_radius_m:
                        return pt
        return None


# ------------------------------------------------------------------ visualization for VLM
_PALETTE = (
    (230, 57, 70),
    (29, 132, 181),
    (42, 157, 143),
    (233, 196, 106),
    (155, 93, 229),
    (244, 162, 97),
    (0, 180, 216),
    (241, 91, 181),
)


def render_annotated_overview(view: CameraView, objs: Sequence[Obj3D]) -> np.ndarray:
    """Overlay numbered 3D-reconstructed object contours and IDs onto the primary camera view."""
    canvas = view.rgb.copy()
    for o in objs:
        col = _PALETTE[(o.obj_id - 1) % len(_PALETTE)]
        m = o.masks_by_cam.get(view.name)
        if m is not None and m.shape == canvas.shape[:2]:
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, cnts, -1, col, 2)
        u, v, z = view.project(o.center)
        if z > 0.05 and 0 <= u < view.W and 0 <= v < view.H:
            cx, cy = int(u), int(v)
            cv2.circle(canvas, (cx, cy), 11, col, -1)
            cv2.circle(canvas, (cx, cy), 11, (255, 255, 255), 1)
            cv2.putText(
                canvas,
                str(o.obj_id),
                (cx - 5 if o.obj_id < 10 else cx - 9, cy + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return canvas


def render_multiview_strip(views: Dict[str, CameraView]) -> np.ndarray:
    """Tile available camera views side-by-side with camera name banners for compact VLM inspection."""
    names = sorted(views.keys(), key=lambda n: (0 if "high" in n else 1, n))
    tiles = []
    target_h = 280
    for n in names:
        rgb = views[n].rgb
        scale = target_h / float(rgb.shape[0])
        tw = max(1, int(rgb.shape[1] * scale))
        im = cv2.resize(rgb, (tw, target_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(im, (0, 0), (min(tw, 190), 22), (20, 20, 20), -1)
        cv2.putText(im, n, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(im)
    return np.concatenate(tiles, axis=1)


def render_crops_montage(view: CameraView, objs: Sequence[Obj3D], cell: int = 160) -> Optional[np.ndarray]:
    if not objs:
        return None
    crops = []
    for o in objs[:12]:
        m = o.masks_by_cam.get(view.name)
        if m is not None and np.any(m):
            ys, xs = np.nonzero(m)
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
        else:
            u, v, z = view.project(o.center)
            if z <= 0.05:
                continue
            x0, x1 = int(u - 30), int(u + 30)
            y0, y1 = int(v - 30), int(v + 30)
        pad = max(16, int(0.35 * max(x1 - x0, y1 - y0)))
        x0, x1 = max(0, x0 - pad), min(view.W, x1 + pad)
        y0, y1 = max(0, y0 - pad), min(view.H, y1 + pad)
        crop = view.rgb[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        im = cv2.resize(crop, (cell, cell), interpolation=cv2.INTER_AREA)
        cv2.rectangle(im, (0, 0), (46, 22), (20, 20, 20), -1)
        cv2.putText(im, f"#{o.obj_id}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        crops.append(im)
    if not crops:
        return None
    cols = min(4, len(crops))
    rows = int(math.ceil(len(crops) / float(cols)))
    grid = np.full((rows * cell, cols * cell, 3), 240, dtype=np.uint8)
    for idx, im in enumerate(crops):
        r, c = divmod(idx, cols)
        grid[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = im
    return grid
