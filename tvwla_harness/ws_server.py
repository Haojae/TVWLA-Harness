#!/usr/bin/env python3
"""TVWLA-Harness ``sim.tools/1`` WebSocket server for EmbodiGrade Zero-Shot evaluation.

Usage:
  python ws_server.py --host 127.0.0.1 --port 8000

Each incoming WebSocket connection launches one completely isolated ``EpisodeRunner`` instance
with zero cross-episode memory or shared mutable state.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
import traceback

import websockets

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from episode_runner import EpisodeRunner  # noqa: E402
from protocol_client import SimToolProxy, unpack_packet  # noqa: E402


async def handle_episode(ws, *, use_vision_server: bool = True) -> None:
    loop = asyncio.get_running_loop()
    t0 = time.monotonic()
    trial_id = "unknown"
    try:
        raw_start = await ws.recv()
        start_pkt = unpack_packet(raw_start)
        trial_id = str(start_pkt.get("trial_id") or "unknown")
        proxy = SimToolProxy(ws, start_pkt, loop)
        print(
            f"[TVWLA-Harness] episode start trial={trial_id} budget={proxy.moves_max} finished={proxy.finished}",
            flush=True,
        )
        if not proxy.finished:
            runner = EpisodeRunner(proxy, use_vision_server=use_vision_server)
            summary = await asyncio.to_thread(runner.run)
            print(
                f"[TVWLA-Harness] episode end trial={trial_id} moves={summary.get('moves_used')} "
                f"stop={summary.get('stop_reason')} elapsed={time.monotonic() - t0:.1f}s "
                f"history={summary.get('history')}",
                flush=True,
            )
    except websockets.exceptions.ConnectionClosed:
        print(f"[TVWLA-Harness] connection closed trial={trial_id}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[TVWLA-Harness] episode error trial={trial_id}: {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()


async def serve(host: str, port: int, *, use_vision_server: bool = True) -> None:
    async with websockets.serve(
        lambda ws: handle_episode(ws, use_vision_server=use_vision_server),
        host,
        port,
        max_size=None,
        ping_interval=30,
        ping_timeout=60,
    ):
        print(f"[TVWLA-Harness] sim.tools/1 WebSocket server listening on ws://{host}:{port}", flush=True)
        await asyncio.Future()


def main() -> int:
    ap = argparse.ArgumentParser(description="TVWLA-Harness sim.tools/1 WebSocket server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-vision-server", action="store_true")
    args = ap.parse_args()
    asyncio.run(serve(args.host, args.port, use_vision_server=not args.no_vision_server))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
