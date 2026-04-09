# Lens-Draw-AI

I built this because I kept thinking about what it would feel like to draw in the air and have something real appear — not a flat overlay, not a colour blob, but actual light geometry that floats in space, catches physics, and shatters like glass when you close your fist.

That's what this is.

A browser-based AR canvas that uses your webcam and a trained gesture model to let you paint neon plasma strokes in 3D space with your bare hands. No controller, no gloves, no depth sensor. Just a laptop and your fingers.

---

## What it does

- **Draw** — raise your index finger and move it around. A cyan plasma tube follows your fingertip in real time, rendered with UnrealBloom so it actually glows.
- **Solidify** — pinch your fingers together. The stroke crystallises, locks in place, and a chime rings out. It now has physics.
- **Shatter** — close your fist. The stroke explodes into 80 fragments, each bouncing off the floor and each other with a satisfying thud, flash, and camera shake.
- **Grab** — open palm with fingers spread. Your hand glows with a soft holographic aura.

The webcam feed is rendered through a cinematic GLSL shader — darkened, desaturated, with chromatic aberration and a radial vignette — so the neon strokes feel like they exist in the same dimly-lit room as you.

---

## Stack

**Backend:** Python · FastAPI · WebSocket · MediaPipe · PyTorch LSTM

**Frontend:** Vanilla JS · Three.js · Cannon-es · Web Audio API · GLSL

No React. No build step. Just open the HTML file.

---

## Requirements

- Python 3.10+
- A webcam
- Chrome 88+ (importmap + OffscreenCanvas support)
- ~2GB free RAM for MediaPipe + PyTorch on CPU

---

## Setup

### 1. Install backend dependencies

```bash
cd backend
pip install -r requirements.txt
```

MediaPipe is pinned to 0.10.14 — don't upgrade it, the solution API changed in later versions.

### 2. Train the gesture model (takes ~10 minutes total)

You'll collect 200 samples per gesture class. Each collection session takes about 90 seconds.

```bash
cd backend

# Idle — let your hand rest naturally on the desk, or just have no hand in frame
python gesture_trainer.py --collect --gesture idle

# Draw — hold your index finger up and move it around like you're writing
python gesture_trainer.py --collect --gesture draw

# Pinch — touch thumb tip to index tip, hold it
python gesture_trainer.py --collect --gesture pinch

# Grab — close your hand into a loose fist, fingers curled
python gesture_trainer.py --collect --gesture grab

# Crush — tight closed fist, like squeezing something
python gesture_trainer.py --collect --gesture crush
```

The script gives you a 3-second countdown before it starts collecting. Move naturally — varied positions and lighting give better generalisation.

After all five classes are collected:

```bash
python gesture_trainer.py --train
```

Training runs for 30 epochs on CPU (~2 minutes). You should see validation accuracy climb past 94% by epoch 20. The model saves to `models/gesture_lstm.pth`.

### 3. Start the backend

```bash
# from the backend/ directory
uvicorn main:app --host 0.0.0.0 --port 8000
```

You'll see: `Lens-Draw-AI server ready — connect at ws://localhost:8000/ws`

### 4. Open the frontend

The simplest option — just open `frontend/index.html` directly in Chrome. Because it uses `importmap` and no server-side code, a local file URL works fine.

If you prefer a dev server:

```bash
npx serve frontend
# then open http://localhost:3000
```

### 5. Click INITIALISE

This satisfies the browser's AudioContext autoplay policy and requests camera permission. Once the canvas appears and the HUD shows `CONNECTED`, you're live.

---

## Troubleshooting

**"CAMERA ERROR"** — Chrome blocked camera access. Check the camera icon in the address bar and allow permissions, then reload.

**HUD shows "RECONNECTING…"** — The backend isn't running. Make sure `uvicorn main:app` is running in the `backend/` directory on port 8000.

**Gestures aren't recognised / always show IDLE** — The model hasn't been trained yet, or the `.pth` file isn't in `backend/models/`. Run the training steps above.

**Webcam image is flipped the wrong way** — The shader flips horizontally by default (mirroring). If your system camera is already mirrored, comment out the `webcamTex.repeat.x = -1` line in `scene.js`.

**Low frame rate** — MediaPipe and PyTorch together can be heavy on older machines. Set `model_complexity=0` in `hand_tracker.py` to use the lighter landmark model.

---

## Architecture

```
Camera → OpenCV → MediaPipe → PyTorch LSTM
                                    ↓
                          FastAPI WebSocket (30fps JSON)
                                    ↓
                          Browser WebSocket client
                                    ↓
              game loop: physics → occlusion → brush → particles → Three.js
```

The backend and frontend are completely decoupled — the JSON message is the only contract. The backend never touches the DOM; the frontend never touches the camera.

---

## File map

```
backend/
  main.py            FastAPI server, WebSocket broadcast, asyncio camera loop
  hand_tracker.py    OpenCV capture + MediaPipe Hands + SelfieSegmentation
  gesture_model.py   PyTorch LSTM definition + GestureBuffer inference class
  gesture_trainer.py CLI for collecting samples and training the model
  requirements.txt

frontend/
  index.html         Shell + importmap (Three.js, Cannon-es via CDN)
  style.css          Viewport layout, HUD, start screen
  js/
    main.js          CONFIG, Logger, WebSocket client, game loop, aura effect
    scene.js         SceneManager: renderer, EffectComposer, heartbeat pulse
    brush.js         AetherBrush: draw→solidify→shatter state machine
    physics.js       AetherPhysics: Cannon-es world, fingertip bodies, shards
    occlusion.js     OcclusionMask: stencil buffer hand occlusion
    particles.js     ParticleSystem: ambient dust + fingertip sparks
    shaders.js       GLSL: cinematic webcam shader + stencil quad shader
```

---

## Gesture training tips

- **Lighting matters more than you expect.** Train in the same lighting conditions you'll use it in.
- **Vary your hand position** during collection — move it around the frame, closer, further, tilted. The model generalises much better with spatial variety than with 200 samples all in the same spot.
- **Crush vs Grab** are the hardest to separate. Crush should be a tight fist; Grab should be a relaxed, open curl. Exaggerate the difference during collection.
- If accuracy plateaus below 90%, collect 100 more samples of the confused class and retrain — `--collect` appends to existing data.

---

## Licence

MIT — see [LICENSE](LICENSE).  
Built by [Vaibhav Awasthi](https://github.com/vaibhavawasthi-dev).
