"""
main.py  —  FastAPI WebSocket server for Lens-Draw-AI.

Start with:
    uvicorn main:app --host 0.0.0.0 --port 8000
"""

import asyncio
import json
import time
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from gesture_model import GestureBuffer, GestureLSTM
from hand_tracker import HandTracker

app = FastAPI(title="Lens-Draw-AI backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mutable connection registry — no lock needed because asyncio is single-threaded
_clients: set[WebSocket] = set()


_MODEL_TRAINED = False


def _load_model() -> GestureLSTM:
    global _MODEL_TRAINED
    model = GestureLSTM()
    model_path = Path("models/gesture_lstm.pth")
    if model_path.exists():
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        logger.info(f"Loaded gesture model from {model_path}")
        _MODEL_TRAINED = True
    else:
        logger.warning(
            "No trained model found — using rule-based gesture detection. "
            "Run: python gesture_trainer.py --collect/--train to improve accuracy."
        )
    model.eval()
    return model


def _rule_gesture(landmarks: list, wrist_velocity: list = None) -> tuple[str, float]:
    """
    Two-tier gesture classifier for maximum accuracy.

    Uses two extension thresholds:
      STRICT  (0.030) — only for DRAW, prevents false pointing detection
      RELAXED (0.018) — for open-hand GRAB/ERASE, easy to hold naturally

      PINCH  🤌  Thumb tip (4) close to index tip (8).
      DRAW   ☝  ONLY index strictly up; middle confirmed curled.
      GRAB   🖐  3+ fingers relaxed-extended, hand still.
      ERASE  👋  3+ fingers relaxed-extended + any horizontal wrist movement.
      CRUSH  ✊  ALL fingers tight (even relaxed=false), thumb very close to palm.
      IDLE      Everything else.
    """
    if not landmarks or len(landmarks) < 21:
        return "idle", 1.0

    lm = landmarks

    # ── PINCH: thumb tip (4) close to index tip (8) ──────────────────────────
    dx, dy = lm[4][0] - lm[8][0], lm[4][1] - lm[8][1]
    if (dx * dx + dy * dy) ** 0.5 < 0.060:
        return "pinch", 0.93

    fingers = [(8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)]

    # Strict = for DRAW only;  Relaxed = for open-hand detection
    def ext_strict(tip, pip, _):   return lm[tip][1] < lm[pip][1] - 0.030
    def ext_relaxed(tip, pip, _):  return lm[tip][1] < lm[pip][1] - 0.018

    s = [ext_strict(t, p, m)  for t, p, m in fingers]
    r = [ext_relaxed(t, p, m) for t, p, m in fingers]

    idx_s, mid_s, ring_s, pink_s = s

    # ── DRAW: ONLY index strictly up; others strictly NOT up ─────────────────
    if idx_s and not mid_s and not ring_s and not pink_s:
        # Confirm middle is clearly folded (tip below MCP)
        if lm[12][1] >= lm[9][1] - 0.015:
            return "draw", 0.97
        return "draw", 0.88

    # ── Open hand: 3+ fingers relaxed-extended ───────────────────────────────
    n_open = sum(r)
    if n_open >= 3:
        return "grab", 0.88                  # always grab — no velocity-based erase

    # ── CRUSH (single hand): deliberate tight fist ────────────────────────────
    # Requires ALL 4 fingers strictly un-extended AND ring+pinky tips clearly
    # below their own MCPs (fully curled) AND thumb close to palm centre.
    # This combination is only achievable with a deliberate fist — not by
    # natural writing transitions or brief gesture wobbles.
    if not any(r):                           # nothing extended even loosely
        ring_curled  = lm[16][1] > lm[13][1] - 0.010  # ring tip near/below MCP
        pinky_curled = lm[20][1] > lm[17][1] - 0.010  # pinky tip near/below MCP
        mid_curled   = lm[12][1] > lm[9][1]  - 0.010  # middle tip near/below MCP
        if ring_curled and pinky_curled and mid_curled:
            dx2, dy2 = lm[4][0] - lm[9][0], lm[4][1] - lm[9][1]
            if (dx2 * dx2 + dy2 * dy2) ** 0.5 < 0.065:  # was 0.09 — tighter fist
                return "crush", 0.93

    return "idle", 0.85


async def _camera_loop(model: GestureLSTM) -> None:
    tracker = HandTracker()
    gesture_buffer = GestureBuffer()
    loop = asyncio.get_event_loop()

    current_gesture = "idle"
    current_confidence = 1.0

    logger.info("Camera loop started — broadcasting at ~30 fps")

    try:
        while True:
            t0 = time.monotonic()

            # cap.read() is blocking — keep asyncio responsive
            frame_data = await loop.run_in_executor(None, tracker.get_frame_data)

            if frame_data is None:
                await asyncio.sleep(1 / 30)
                continue

            # ── Single-hand gesture (clap is now detected in frontend JS) ─────
            if frame_data["landmarks"]:
                if _MODEL_TRAINED:
                    flat = np.array(frame_data["landmarks"]).flatten().tolist()
                    ready = gesture_buffer.push(flat)
                    if ready:
                        current_gesture, current_confidence = gesture_buffer.infer(model)
                else:
                    current_gesture, current_confidence = _rule_gesture(
                        frame_data["landmarks"],
                        frame_data.get("wrist_velocity"),
                    )
            else:
                gesture_buffer.reset()
                current_gesture = "idle"
                current_confidence = 1.0

            payload = {
                **frame_data,
                "gesture": current_gesture,
                "gesture_confidence": round(current_confidence, 4),
                "ts": round(t0 * 1000),  # ms timestamp for client latency calc
            }
            msg = json.dumps(payload)

            # Broadcast — collect dead sockets and remove them after the loop
            dead: set[WebSocket] = set()
            for ws in list(_clients):
                try:
                    await ws.send_text(msg)
                except Exception:
                    dead.add(ws)
            _clients.difference_update(dead)

            # Pace to ~30 fps accounting for processing time
            elapsed = time.monotonic() - t0
            await asyncio.sleep(max(0.0, 1 / 30 - elapsed))

    finally:
        tracker.release()


@app.on_event("startup")
async def startup() -> None:
    model = _load_model()
    asyncio.create_task(_camera_loop(model))
    logger.info("Lens-Draw-AI server ready — connect at ws://localhost:8000/ws")


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    _clients.add(websocket)
    logger.info(f"Client connected — {len(_clients)} total")

    try:
        # Keep the connection alive; we only need to receive pings/close frames
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        _clients.discard(websocket)
        logger.info(f"Client disconnected — {len(_clients)} remaining")
