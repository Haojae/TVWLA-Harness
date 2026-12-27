"""Single frozen unified VLM planner and closed-loop multi-view verifier for TVWLA-Harness.

Strictly compliant with EmbodiGrade Protocol v1.0 Rules 1–4:
- ONE single frozen, task-agnostic system prompt shared identically across every task.
- ZERO task-ID, task-name, or object-name branching or lookup tables.
- Optional ``reference_image`` passed directly when provided by the official start packet.
"""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

from llm import VLMClient
from multiview_3d import (
    CameraView,
    Obj3D,
    render_annotated_overview,
    render_crops_montage,
    render_multiview_strip,
)

UNIFIED_SYSTEM_PROMPT = """You are TVWLA-Harness, a general-purpose 3D dual-arm tabletop robot manipulation planner.
You operate in the robot_base coordinate frame (meters):
  +X = forward away from robot base, +Y = left (left_arm side), -Y = right (right_arm side), +Z = up.
  The tabletop surface sits near z = table_z.
  In the overhead head camera looking forward (+X), the LEFT side of the image corresponds to +Y (left_arm side)
  and the RIGHT side of the image corresponds to -Y (right_arm side).

You receive calibrated multi-view RGB camera images (head + left wrist + right wrist), an annotated view
showing numbered 3D-reconstructed objects (#1..#N) with their measured 3D coordinates and sizes in robot_base,
zoomed object crops, and an optional reference target image when provided by the task.

Safety principles (critical — physical accidents heavily penalize score):
- Never knock over bystanders, tall bottles, pillars, or excluded objects.
- Always set "keep_upright": true when moving open cups, mugs, bowls, plates with contents, or bottles.
- Never assume an action succeeded without visual verification; never call "done" while required subgoals remain.
- When the task explicitly asks only to inspect/describe images without moving the robot, emit an empty "steps": []
  and set "is_inspection_only": true.

Return strictly valid JSON only."""


PLAN_USER_PROMPT = """Task instruction:
"{task}"

Robot state:
- Arms: {arms}
- Move budget remaining: {moves_remaining} / {moves_max}
- Estimated tabletop z: {table_z:.3f} m
{ref_note}
Measured 3D objects in robot_base (from multi-view RGB triangulation, zero depth):
{obj_table}

Images attached:
- Image 1: Multi-view RGB strip (head + wrist cameras).
- Image 2: Primary camera view with numbered 3D objects (#1..#{n_objs}).
{extra_images_note}

Produce a complete, ordered execution plan using ONLY the generic skill primitives below:
1. "pick_place": pick one object ("mover_id" or "mover_xyz") and place on/in a destination
   ("dest_id" OR explicit "dest_xyz": [x, y, z] in robot_base; "relation": "on" | "in"; "keep_upright": bool).
2. "reorient_pick_place": pick a sideways/tipped/horizontal object ("mover_id" or "mover_xyz"), rotate it in air to stand upright or reorient by 90 deg, and place it gently on "dest_id" or "dest_xyz"
   ("reorient_mode": "stand_upright" | "pitch_90" | "roll_90" | "yaw_90", optional "axis_dir_xy": [dx, dy] pointing from object center toward the end that should face DOWNWARD when stood upright).
3. "dual_parallel_pick_place": simultaneously pick+place TWO independent objects — one on left (+Y) and one on right (-Y)
   ("left_mover_id", "left_dest_id" or "left_dest_xyz", "right_mover_id", "right_dest_id" or "right_dest_xyz").
4. "pour": pick source container ("source_id"), pour into receiving container ("target_id"), and optionally set source back down ("tilt_deg": 115, "return_source": true).
5. "articulated_manipulate": open or close a drawer, cabinet door, or hinged lid
   ("target_id", "handle_xyz": [x, y, z], "pull_dir_xyz": [dx, dy, dz], optional "hinge_xyz": [x, y, z], "displacement_m": float, "use_push": bool, "grasp_mode": "topdown"|"side").
6. "push_press_twist": contact manipulation for buttons/switches, wide non-graspable boxes/crates, or rotary knobs/caps/dials:
   - "mode": "press" ("target_xyz": [x, y, z], "press_travel_m": 0.025, "hold_s": 0.6)
   - "mode": "push" ("target_id" or "target_xyz", "direction_xyz": [dx, dy, 0], "distance_m": float)
   - "mode": "twist" ("target_id" or "target_xyz", "twist_deg": float, e.g. 90 or -90 or 360)
7. "cartesian_waypoints": general 6-DoF waypoint fallback for any uncommon maneuver ("arm": "left_arm"|"right_arm"|"auto", "waypoints": [{{"xyz":[x,y,z], "rpy_deg":[r,p,y]|null, "gripper":0.0|1.0|null, "linear":false}}]).
8. "active_stereo_scan": move a wrist camera to inspect an occluded region ("target_xyz": [x, y, z]) before acting.

Return JSON ONLY matching this schema:
{{
  "is_inspection_only": false,
  "reasoning": "<concise geometric & safety analysis>",
  "steps": [
    {{
      "skill": "pick_place" | "reorient_pick_place" | "dual_parallel_pick_place" | "pour" | "articulated_manipulate" | "push_press_twist" | "cartesian_waypoints" | "active_stereo_scan",
      "description": "<what this subgoal achieves>",
      "mover_id": <int or null>,
      "mover_xyz": <[x, y, z] or null>,
      "dest_id": <int or null>,
      "dest_xyz": <[x, y, z] or null>,
      "relation": "on" | "in",
      "keep_upright": <bool>,
      "reorient_mode": "stand_upright",
      "axis_dir_xy": <[dx, dy] or null>,
      "source_id": <int or null>,
      "target_id": <int or null>,
      "tilt_deg": 115,
      "return_source": true,
      "left_mover_id": <int or null>,
      "left_dest_id": <int or null>,
      "left_dest_xyz": <[x, y, z] or null>,
      "right_mover_id": <int or null>,
      "right_dest_id": <int or null>,
      "right_dest_xyz": <[x, y, z] or null>,
      "handle_xyz": <[x, y, z] or null>,
      "hinge_xyz": <[x, y, z] or null>,
      "pull_dir_xyz": <[dx, dy, dz] or null>,
      "displacement_m": 0.16,
      "use_push": false,
      "grasp_mode": "topdown",
      "mode": "press" | "push" | "twist" | null,
      "direction_xyz": <[dx, dy, dz] or null>,
      "distance_m": 0.12,
      "twist_deg": 90.0,
      "press_travel_m": 0.025,
      "arm": "auto",
      "waypoints": null,
      "target_xyz": <[x, y, z] or null>
    }}
  ]
}}"""


VERIFY_USER_PROMPT = """Verify task completion from current multi-view observations.

Task instruction:
"{task}"

Move budget remaining: {moves_remaining} / {moves_max}
Completed actions so far:
{history}
{ref_note}
Current measured 3D objects in robot_base:
{obj_table}

Images attached:
- Image 1: Current multi-view RGB strip.
- Image 2: Current annotated view with numbered 3D objects (#1..#{n_objs}).
{extra_images_note}

Inspect carefully:
1. Is EVERY requirement of the task instruction satisfied and are all objects resting stably?
2. If a reference image was provided, do object positions and relative layout match the reference image?
   (Remember: LEFT in the head camera image = +Y, RIGHT in the head camera image = -Y.)
3. If ANYTHING is incomplete, dropped, misaligned, or needs another step (e.g., closing a drawer after placing inside, standing up a fallen/sideways object, pressing a button, or twisting a knob),
   set "task_complete": false and provide the next corrective "recovery_steps" using ONLY these 8 valid "skill" names:
   - "pick_place": {{"skill":"pick_place","description":"...","mover_id":<int|null>,"mover_xyz":<[x,y,z]|null>,"dest_id":<int|null>,"dest_xyz":<[x,y,z]|null>,"relation":"on"|"in","keep_upright":<bool>}}
   - "reorient_pick_place": {{"skill":"reorient_pick_place","description":"...","mover_id":<int|null>,"mover_xyz":<[x,y,z]|null>,"dest_id":<int|null>,"dest_xyz":<[x,y,z]|null>,"reorient_mode":"stand_upright"|"pitch_90"|"roll_90"|"yaw_90","axis_dir_xy":<[dx,dy]|null>}}
   - "dual_parallel_pick_place": {{"skill":"dual_parallel_pick_place","description":"...","left_mover_id":<int>,"left_dest_id":<int|null>,"left_dest_xyz":<[x,y,z]|null>,"right_mover_id":<int>,"right_dest_id":<int|null>,"right_dest_xyz":<[x,y,z]|null>}}
   - "pour": {{"skill":"pour","description":"...","source_id":<int>,"target_id":<int>,"tilt_deg":115,"return_source":true}}
   - "articulated_manipulate": {{"skill":"articulated_manipulate","description":"...","target_id":<int|null>,"handle_xyz":<[x,y,z]>,"hinge_xyz":<[x,y,z]|null>,"pull_dir_xyz":<[dx,dy,dz]>,"displacement_m":<float>,"use_push":<bool>,"grasp_mode":"topdown"|"side"}}
   - "push_press_twist": {{"skill":"push_press_twist","description":"...","mode":"press"|"push"|"twist","target_id":<int|null>,"target_xyz":<[x,y,z]|null>,"direction_xyz":<[dx,dy,dz]|null>,"distance_m":<float>,"twist_deg":<float>,"press_travel_m":0.025}}
   - "cartesian_waypoints": {{"skill":"cartesian_waypoints","description":"...","arm":"left_arm"|"right_arm"|"auto","waypoints":[{{"xyz":[x,y,z],"rpy_deg":null,"gripper":null,"linear":false}}]}}
   - "active_stereo_scan": {{"skill":"active_stereo_scan","description":"...","target_xyz":<[x,y,z]>}}
   NEVER emit "verify", "inspect", "grasp", "lift", or "release" as separate steps — multi-view verification runs automatically after your recovery_steps.

Return JSON ONLY:
{{
  "task_complete": <true | false>,
  "reason": "<brief visual & geometric verification>",
  "recovery_steps": [ ... ]
}}"""


def format_obj_table(objs: Sequence[Obj3D]) -> str:
    if not objs:
        return "  (no 3D objects segmented yet)"
    lines = []
    for o in objs:
        lines.append(
            f"  #{o.obj_id} ({o.label}): center=({o.center[0]:.3f}, {o.center[1]:.3f}, {o.center[2]:.3f}) m, "
            f"size={o.length*100:.1f}x{o.width*100:.1f}x{o.height*100:.1f} cm, "
            f"bounds_xy=([{o.lo[0]:.3f}..{o.hi[0]:.3f}], [{o.lo[1]:.3f}..{o.hi[1]:.3f}]), "
            f"top_z={o.top_z:.3f} m, major_xy=({o.major_axis_xy[0]:.2f},{o.major_axis_xy[1]:.2f}), views={len(o.views_matched)}"
        )
    return "\n".join(lines)


class UnifiedVLMPlanner:
    """Frozen single-prompt multimodal planner & closed-loop verifier."""

    def __init__(self, vlm: VLMClient, reference_image_bytes: Optional[bytes] = None) -> None:
        self.vlm = vlm
        self.reference_rgb: Optional[np.ndarray] = None
        if reference_image_bytes:
            self.reference_rgb = np.asarray(Image.open(io.BytesIO(reference_image_bytes)).convert("RGB"), dtype=np.uint8)

    def _build_visual_bundle(
        self, views: Dict[str, CameraView], objs: Sequence[Obj3D]
    ) -> tuple[List[np.ndarray], str]:
        primary = next((n for n in views if "high" in n), next(iter(views)))
        strip = render_multiview_strip(views)
        annotated = render_annotated_overview(views[primary], objs)
        images = [strip, annotated]
        notes = []
        crops = render_crops_montage(views[primary], objs)
        if crops is not None:
            images.append(crops)
            notes.append(f"- Image {len(images)}: Zoomed close-up crops of objects #1..#{min(12, len(objs))}.")
        if self.reference_rgb is not None:
            images.append(self.reference_rgb)
            notes.append(f"- Image {len(images)}: Official REFERENCE TARGET IMAGE showing the desired final layout.")
        return images, "\n".join(notes)

    def plan(
        self,
        task: str,
        views: Dict[str, CameraView],
        objs: Sequence[Obj3D],
        *,
        arms: Sequence[str],
        table_z: float,
        moves_remaining: int,
        moves_max: int,
    ) -> Dict[str, Any]:
        images, extra_note = self._build_visual_bundle(views, objs)
        ref_note = "- Reference image: PROVIDED (match its target spatial layout carefully!).\n" if self.reference_rgb is not None else ""
        prompt = PLAN_USER_PROMPT.format(
            task=task,
            arms=", ".join(arms),
            moves_remaining=moves_remaining,
            moves_max=moves_max,
            table_z=table_z,
            ref_note=ref_note,
            obj_table=format_obj_table(objs),
            n_objs=len(objs),
            extra_images_note=extra_note,
        )
        ans = self.vlm.ask_json(prompt, images, system=UNIFIED_SYSTEM_PROMPT, tag="plan_task")
        if not isinstance(ans, dict):
            return {"is_inspection_only": False, "steps": []}
        return ans

    def verify_and_recover(
        self,
        task: str,
        views: Dict[str, CameraView],
        objs: Sequence[Obj3D],
        history: Sequence[str],
        *,
        moves_remaining: int,
        moves_max: int,
    ) -> Dict[str, Any]:
        images, extra_note = self._build_visual_bundle(views, objs)
        ref_note = "- Reference image: PROVIDED — compare current scene against the reference image.\n" if self.reference_rgb is not None else ""
        prompt = VERIFY_USER_PROMPT.format(
            task=task,
            moves_remaining=moves_remaining,
            moves_max=moves_max,
            history="\n".join(f"  - {h}" for h in history) or "  (none yet)",
            ref_note=ref_note,
            obj_table=format_obj_table(objs),
            n_objs=len(objs),
            extra_images_note=extra_note,
        )
        ans = self.vlm.ask_json(prompt, images, system=UNIFIED_SYSTEM_PROMPT, tag="verify_and_recover")
        if not isinstance(ans, dict):
            return {"task_complete": False, "recovery_steps": []}
        return ans
