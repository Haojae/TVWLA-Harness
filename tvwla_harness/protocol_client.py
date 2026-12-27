"""EmbodiGrade ``sim.tools/1`` WebSocket protocol client and EVA MessagePack codec.

Strictly restricts all robot interactions to the 7 official ``STANDARD_TOOLS``:
``info``, ``get_observation``, ``forward_kinematics``, ``solve_ik``, ``plan``, ``move``, ``done``.
Zero privileged or depth-channel APIs are exposed or called.
"""

from __future__ import annotations

import asyncio
import json
import math
from typing import Any, Dict, List, Optional, Sequence

import msgpack
import numpy as np

POLICY_PROTOCOL = "sim.tools/1"
POLICY_ACTIVITY = f"{POLICY_PROTOCOL} activity"
STANDARD_TOOLS = frozenset(
    ("info", "get_observation", "forward_kinematics", "solve_ik", "plan", "move", "done")
)
_SOURCE_REQUIRED = frozenset(("move", "plan", "solve_ik"))


def _decode_obj(obj: Any) -> Any:
    """Recursively decode EVA MessagePack NumPy extensions and normalize map keys."""
    if isinstance(obj, dict):
        if obj.get(b"__ndarray__") or obj.get("__ndarray__"):
            data = obj.get(b"data") if b"data" in obj else obj["data"]
            dtype = obj.get(b"dtype") if b"dtype" in obj else obj["dtype"]
            shape = obj.get(b"shape") if b"shape" in obj else obj["shape"]
            if isinstance(dtype, bytes):
                dtype = dtype.decode("ascii")
            return np.frombuffer(data, dtype=np.dtype(dtype)).reshape(tuple(shape)).copy()
        if obj.get(b"__npgeneric__") or obj.get("__npgeneric__"):
            data = obj.get(b"data") if b"data" in obj else obj["data"]
            dtype = obj.get(b"dtype") if b"dtype" in obj else obj["dtype"]
            if isinstance(dtype, bytes):
                dtype = dtype.decode("ascii")
            return np.dtype(dtype).type(data).item()
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            key = k.decode("utf-8") if isinstance(k, bytes) else k
            out[key] = _decode_obj(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_decode_obj(x) for x in obj]
    return obj


def unpack_packet(raw: bytes | str) -> Dict[str, Any]:
    if isinstance(raw, str):
        return json.loads(raw)
    unpacked = msgpack.unpackb(raw, raw=False, strict_map_key=False)
    return _decode_obj(unpacked)


class EpisodeFinished(Exception):
    """Raised cleanly when the simulator marks the episode finished."""


class SimToolProxy:
    """Per-episode serial RPC proxy over a single ``sim.tools/1`` WebSocket connection."""

    def __init__(self, ws, start_packet: Dict[str, Any], loop: asyncio.AbstractEventLoop) -> None:
        self._ws = ws
        self._loop = loop
        self.start = start_packet
        self.trial_id: str = str(start_packet.get("trial_id") or "")
        self.task: str = str(start_packet.get("task") or "")
        self.robot_description: Dict[str, Any] = dict(start_packet.get("robot_description") or {})
        self.reference_image_bytes: Optional[bytes] = start_packet.get("reference_image")
        self.available_tools = frozenset(
            t["name"] for t in (start_packet.get("tools") or ()) if isinstance(t, dict) and "name" in t
        ) & STANDARD_TOOLS

        self.observation: Dict[str, Any] = dict(start_packet.get("observation") or {})
        self.source_observation: str = str(self.observation.get("source_observation") or "")
        self.status: Dict[str, Any] = dict(self.observation.get("status") or {})
        self.finished: bool = bool(start_packet.get("finished", False))
        self.stop_reason: Optional[str] = start_packet.get("stop_reason")
        self.call_log: List[Dict[str, Any]] = []
        self._heartbeat_task: Optional[asyncio.Task] = None
        self._ws_lock = asyncio.Lock()

    @property
    def moves_used(self) -> int:
        return int(self.status.get("inference_steps_used", 0))

    @property
    def moves_max(self) -> int:
        return int(self.status.get("max_inference_steps", 100))

    @property
    def moves_remaining(self) -> int:
        return max(0, self.moves_max - self.moves_used)

    async def send_activity(self) -> None:
        """Send a legitimate protocol activity keepalive while active inference is running."""
        if self.finished:
            return
        async with self._ws_lock:
            if not self.finished:
                await self._ws.send(POLICY_ACTIVITY)

    def run_blocking_with_heartbeat(self, fn, *args, interval_s: float = 40.0, **kwargs):
        """Run a blocking VLM/vision call in a worker thread while keeping the WebSocket alive."""
        fut = asyncio.run_coroutine_threadsafe(
            self._run_with_heartbeat_async(fn, args, kwargs, interval_s), self._loop
        )
        return fut.result()

    async def _run_with_heartbeat_async(self, fn, args, kwargs, interval_s: float):
        done_evt = asyncio.Event()

        async def _beat():
            while not done_evt.is_set():
                try:
                    await asyncio.wait_for(done_evt.wait(), timeout=interval_s)
                except asyncio.TimeoutError:
                    try:
                        await self.send_activity()
                    except Exception:  # noqa: BLE001
                        return

        beat_task = asyncio.create_task(_beat())
        try:
            return await asyncio.to_thread(fn, *args, **kwargs)
        finally:
            done_evt.set()
            await asyncio.gather(beat_task, return_exceptions=True)

    def call(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Synchronously invoke one official standard tool from the episode worker thread."""
        fut = asyncio.run_coroutine_threadsafe(self.acall(name, arguments or {}), self._loop)
        return fut.result()

    async def acall(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if name not in STANDARD_TOOLS:
            raise ValueError(f"Tool {name!r} is outside official STANDARD_TOOLS")
        if self.finished:
            raise EpisodeFinished(self.stop_reason or "finished")
        # Strictly forbid depth back-projection arguments in Zero-Shot mode.
        if name == "get_observation" and "pixels" in arguments:
            raise ValueError("pixels depth back-projection is forbidden in Zero-Shot mode")

        payload: Dict[str, Any] = {"name": name, "arguments": arguments}
        if name in _SOURCE_REQUIRED:
            payload["source_observation"] = self.source_observation

        async with self._ws_lock:
            await self._ws.send(json.dumps(payload, separators=(",", ":")))
            raw = await self._ws.recv()

        pkt = unpack_packet(raw)
        if "source_observation" in pkt and pkt["source_observation"]:
            self.source_observation = str(pkt["source_observation"])
        if isinstance(pkt.get("status"), dict):
            self.status = pkt["status"]
        if isinstance(pkt.get("result"), dict) and isinstance(pkt["result"].get("observation"), dict):
            obs = pkt["result"]["observation"]
            # Zero-Shot compliance: never retain or inspect any depth_frames if somehow present.
            obs.pop("depth_frames", None)
            self.observation = obs
            if obs.get("source_observation"):
                self.source_observation = str(obs["source_observation"])
            if isinstance(obs.get("status"), dict):
                self.status = obs["status"]
        self.finished = bool(pkt.get("finished", False))
        self.stop_reason = pkt.get("stop_reason")
        self.call_log.append(
            {
                "name": name,
                "ok": bool(pkt.get("ok", False)),
                "moves": self.moves_used,
                "finished": self.finished,
                "error": pkt.get("error"),
            }
        )
        return pkt

    # ------------------------------------------------------------------ typed standard tools
    def info(self) -> Dict[str, Any]:
        pkt = self.call("info", {})
        if not pkt.get("ok"):
            raise RuntimeError(f"info failed: {pkt.get('error')}")
        return pkt["result"]

    def get_observation(self, cameras: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        args: Dict[str, Any] = {}
        if cameras:
            args["cameras"] = list(dict.fromkeys(cameras))
        pkt = self.call("get_observation", args)
        if not pkt.get("ok"):
            raise RuntimeError(f"get_observation failed: {pkt.get('error')}")
        return pkt["result"]["observation"]

    def solve_ik(self, candidates: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not candidates:
            return []
        pkt = self.call("solve_ik", {"candidates": list(candidates)})
        if not pkt.get("ok"):
            return [{"reachable": False, "joint_positions": None, "error": pkt.get("error")} for _ in candidates]
        return list(pkt["result"].get("candidates") or [])

    def forward_kinematics(
        self,
        target: str,
        joint_positions: Sequence[Sequence[float]],
        torso_joint_positions: Optional[Sequence[Sequence[float]]] = None,
    ) -> List[Dict[str, Any]]:
        rows = [list(map(float, r)) for r in joint_positions]
        if not rows:
            return []
        out: List[Dict[str, Any]] = []
        # Official FK_ROWS limit is 64 rows per call; chunk automatically.
        for i in range(0, len(rows), 64):
            args: Dict[str, Any] = {"target": target, "joint_positions": rows[i : i + 64]}
            if torso_joint_positions is not None:
                args["torso_joint_positions"] = [list(map(float, r)) for r in torso_joint_positions[i : i + 64]]
            pkt = self.call("forward_kinematics", args)
            if not pkt.get("ok"):
                raise RuntimeError(f"forward_kinematics failed: {pkt.get('error')}")
            out.extend(pkt["result"]["poses"])
        return out

    def plan(self, goals: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        return self.call("plan", {"goals": list(goals)})

    def move_actions(self, actions: np.ndarray | Sequence[Sequence[float]]) -> Dict[str, Any]:
        arr = np.asarray(actions, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        # Enforce strict protocol step-delta safety: densify any adjacent row jump > 0.12
        # (including transition from current hold_action to row 0) so simulator's 1.0 limit is never hit.
        max_step = 0.12
        out_rows: List[np.ndarray] = []
        hold = self.observation.get("hold_action")
        prev: Optional[np.ndarray] = None
        if hold is not None and len(hold) == arr.shape[1]:
            prev = np.asarray(hold, dtype=np.float64)
        for row in arr:
            if prev is not None:
                diff = float(np.max(np.abs(row - prev)))
                if diff > max_step:
                    n_sub = int(math.ceil(diff / max_step))
                    for k in range(1, n_sub):
                        a = k / float(n_sub)
                        out_rows.append(prev * (1.0 - a) + row * a)
            out_rows.append(row)
            prev = row
        safe_arr = np.vstack(out_rows) if out_rows else arr
        pkt = self.call("move", {"actions": np.round(safe_arr, 6).tolist()})
        return pkt

    def move_goals(self, goals: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        return self.call("move", {"goals": list(goals)})

    def done(self) -> Dict[str, Any]:
        if self.finished:
            return {"ok": True, "finished": True, "stop_reason": self.stop_reason}
        return self.call("done", {})
