/**
 * main.js — Lens-Draw-AI orchestrator.
 */

import { SceneManager } from './scene.js';
import { AetherBrush, PALETTE } from './brush.js';
import { initOCR, recognizeCanvas } from './ocr.js';

// ── Config ────────────────────────────────────────────────────────────────────
const WS_URL            = 'ws://localhost:8000/ws';
const WS_RECONNECT_BASE = 1000;
const WS_RECONNECT_MAX  = 16000;

// ── Gesture metadata (icon + accent colour per gesture) ───────────────────────
const GESTURES = {
  idle:  { icon: '·',  label: 'IDLE',   color: '#888888', cursor: 22 },
  draw:  { icon: '☝',  label: 'DRAW',   color: '#00ffff', cursor: 22 },
  grab:  { icon: '🖐',  label: 'GRAB',   color: '#ffaa00', cursor: 34 },
  crush: { icon: '✊',  label: 'CRUSH',  color: '#ff33ff', cursor: 28 },
  pinch: { icon: '🤌',  label: 'PINCH',  color: '#88ff00', cursor: 22 },
};

// ── Shape picker modes (Q–I keyboard shortcuts) ───────────────────────────────
const SHAPE_MODES = [
  { type: 'write',   icon: '✍', label: 'WRITE',   key: 'q' },
  { type: 'sphere',  icon: '◉', label: 'SPHERE',  key: 'w' },
  { type: 'cone',    icon: '△', label: 'CONE',    key: 'e' },
  { type: 'cube',    icon: '⬡', label: 'CUBE',    key: 'r' },
  { type: 'star',    icon: '★', label: 'STAR',    key: 't' },
  { type: 'heart',   icon: '♥', label: 'HEART',   key: 'y' },
  { type: 'ball',    icon: '●', label: 'BALL',    key: 'u' },
  { type: 'diamond', icon: '◆', label: 'DIAMOND', key: 'i' },
];

// ── Shape display metadata ─────────────────────────────────────────────────────
const SHAPE_ICONS = {
  sphere: '◉', cone: '△', cube: '⬡',
  circle: '◯', rectangle: '▭', triangle: '△', line: '⁻', freehand: '〜',
  star: '★', heart: '♥', ball: '●', arrow: '→', diamond: '◆', moon: '☾', text: '✎',
};

// ── Gesture smoother ──────────────────────────────────────────────────────────
const GEST_CONFIRM = { idle:2, draw:1, pinch:5, grab:4, crush:2 };
let _confirmedGest  = 'idle';
let _candidateGest  = 'idle';
let _candidateCount = 0;

function smoothGesture(raw) {
  if (raw === _candidateGest) {
    _candidateCount++;
    const needed = GEST_CONFIRM[raw] ?? 3;
    if (_candidateCount >= needed) _confirmedGest = raw;
  } else {
    _candidateGest  = raw;
    _candidateCount = 1;
    if (raw === 'draw') { _confirmedGest = 'draw'; }
  }
  return _confirmedGest;
}

// ── Frontend Clap Detector ────────────────────────────────────────────────────
// Runs entirely in JS — more reliable than backend because we keep the distance
// history even when MediaPipe loses one hand at clap impact.
//
// Two paths:
//   A) Both hands visible + distance crosses threshold while approaching
//   B) Had 2 hands, now 0/1 (palms physically overlapped = clap impact)
const ClapDetector = {
  _win:       [],   // rolling inter_hand_dist (last 30 frames)
  _prevDist:  1.0,
  _twoFrames: 0,    // countdown after losing 2nd hand
  _cd:        0,    // cooldown frames
  _logTick:   0,

  update(frame) {
    if (this._cd > 0) this._cd--;

    const nHands = frame?.all_landmarks?.length ?? 0;
    const dist   = (typeof frame?.inter_hand_dist === 'number')
                   ? frame.inter_hand_dist : 1.0;

    if (nHands >= 2) {
      this._win.push(dist);
      if (this._win.length > 30) this._win.shift();

      const maxR = Math.max(...this._win);
      const velo = this._prevDist - dist;   // positive = approaching

      if (++this._logTick % 12 === 0) { /* tick */ }

      // Path A: both visible, close + actively approaching fast
      if (this._cd === 0 && dist < 0.38 && maxR > 0.50 && velo > 0.022) {
        this._cd = 25; this._prevDist = dist; this._twoFrames = 8;
        return true;
      }

      this._prevDist  = dist;
      this._twoFrames = 8;

    } else if (this._twoFrames > 0) {
      // Had 2 hands recently — may have merged at clap impact
      this._twoFrames--;
      const maxR = this._win.length ? Math.max(...this._win) : 0;

      // Path B: hands vanished while close and were far recently
      if (this._cd === 0 && this._prevDist < 0.35 && maxR > 0.52) {
        this._cd = 25; this._twoFrames = 0;
        return true;
      }
    } else {
      this._win = []; this._prevDist = 1.0;
    }
    return false;
  },

  reset() { this._win=[]; this._prevDist=1.0; this._twoFrames=0; this._cd=0; },
};

// ── Landmark Smoother ─────────────────────────────────────────────────────────
// Adaptive exponential smoothing applied to all 21 hand landmarks each frame.
// Alpha is computed per-frame from wrist velocity so fast motion stays
// responsive while slow/idle motion is heavily stabilised.
const LandmarkSmoother = {
  _prev:    null,   // smoothed landmarks from previous frame  (21 × [x,y,z])
  _prevAll: null,   // smoothed all_landmarks from previous frame (N × 21 × [x,y,z])

  // Weighted-average of two 21-landmark arrays.
  _lerp(curr, prev, alpha) {
    const inv = 1 - alpha;
    return curr.map((c, i) => [
      alpha * c[0] + inv * prev[i][0],
      alpha * c[1] + inv * prev[i][1],
      alpha * c[2] + inv * prev[i][2],
    ]);
  },

  // Mean Euclidean distance across all landmarks (normalised 0-1 space).
  _velocity(curr, prev) {
    let sum = 0;
    for (let i = 0; i < curr.length; i++) {
      const dx = curr[i][0] - prev[i][0];
      const dy = curr[i][1] - prev[i][1];
      sum += Math.sqrt(dx * dx + dy * dy);
    }
    return sum / curr.length;
  },

  // Map velocity → alpha.
  // slow (< 0.005) → 0.75  (heavy smoothing)
  // fast (> 0.030) → 0.45  (light smoothing, keeps responsiveness)
  _alpha(vel) {
    const t = Math.min(1, Math.max(0, (vel - 0.005) / 0.025));
    return 0.75 - t * 0.30;
  },

  // Returns a new frame object with smoothed landmarks; raw frame is untouched.
  smooth(frame) {
    if (!frame) return frame;

    // ── Primary hand ─────────────────────────────────────────────────────────
    let smoothedLm = frame.landmarks;
    if (smoothedLm && smoothedLm.length === 21) {
      if (this._prev && this._prev.length === 21) {
        const alpha = this._alpha(this._velocity(smoothedLm, this._prev));
        smoothedLm  = this._lerp(smoothedLm, this._prev, alpha);
      }
      this._prev = smoothedLm;
    } else {
      this._prev = null;
    }

    // ── All hands (clap / two-hand detection) ─────────────────────────────────
    let smoothedAll = frame.all_landmarks;
    if (Array.isArray(smoothedAll) && smoothedAll.length > 0) {
      smoothedAll = smoothedAll.map((hand, hi) => {
        if (!hand || hand.length !== 21) return hand;
        const prevHand = this._prevAll?.[hi];
        if (prevHand && prevHand.length === 21) {
          const alpha = this._alpha(this._velocity(hand, prevHand));
          return this._lerp(hand, prevHand, alpha);
        }
        return hand;
      });
      this._prevAll = smoothedAll;
    } else {
      this._prevAll = null;
    }

    // Derive smoothed index tip directly from smoothed landmark array.
    const smoothedTip = smoothedLm?.length >= 9 ? smoothedLm[8] : frame.index_tip;

    return {
      ...frame,
      landmarks:     smoothedLm,
      all_landmarks: smoothedAll,
      index_tip:     smoothedTip,
    };
  },
};

// ── Frame Interpolator ────────────────────────────────────────────────────────
// Buffers the last two backend frames (received at ~30 fps) and lerps landmark
// positions to the current render timestamp (~60 fps), producing visually smooth
// motion without touching the WebSocket layer or adding perceptible latency.
//
// Pipeline:  wsClient.latestFrame → FrameInterpolator → LandmarkSmoother → consumers
const FrameInterpolator = {
  _prev:        null,   // { frame, wallTs }  — second-to-last backend frame
  _curr:        null,   // { frame, wallTs }  — latest backend frame
  _lastBackendTs: -1,   // backend `ts` field of the last frame we promoted to _curr

  // Linear interpolate between two 21-landmark arrays at factor t ∈ [0,1].
  _lerpLm(a, b, t) {
    const s = 1 - t;
    return b.map((bc, i) => [
      a[i][0] * s + bc[0] * t,
      a[i][1] * s + bc[1] * t,
      a[i][2] * s + bc[2] * t,
    ]);
  },

  // Build an interpolated frame object; non-positional fields come from _curr.
  _blend(alpha) {
    const p = this._prev.frame, c = this._curr.frame;

    // Primary hand landmarks
    const lm = (p.landmarks?.length === 21 && c.landmarks?.length === 21)
      ? this._lerpLm(p.landmarks, c.landmarks, alpha)
      : c.landmarks;

    // All hands (clap / two-hand path uses positional data too)
    let allLm = c.all_landmarks;
    if (Array.isArray(p.all_landmarks) && Array.isArray(c.all_landmarks)
        && p.all_landmarks.length === c.all_landmarks.length) {
      allLm = c.all_landmarks.map((hand, hi) => {
        const ph = p.all_landmarks[hi];
        return (ph?.length === 21 && hand?.length === 21)
          ? this._lerpLm(ph, hand, alpha)
          : hand;
      });
    }

    return {
      ...c,
      landmarks:     lm,
      all_landmarks: allLm,
      index_tip:     lm?.length >= 9 ? lm[8] : c.index_tip,
    };
  },

  // Call once per render tick.  renderTs = performance.now() value for this tick.
  // Returns a frame whose landmark positions are interpolated to renderTs.
  update(rawFrame, renderTs) {
    if (!rawFrame) return null;

    // Detect a new backend frame by its monotonic timestamp field.
    const bts = rawFrame.ts ?? -1;
    if (bts !== this._lastBackendTs) {
      this._lastBackendTs = bts;
      this._prev = this._curr;
      this._curr = { frame: rawFrame, wallTs: renderTs };
    }

    // Only one frame in buffer — nothing to interpolate yet.
    if (!this._prev) return this._curr.frame;

    const frameDur = this._curr.wallTs - this._prev.wallTs;
    // Guard: frames arrived in the same render tick or impossibly close.
    if (frameDur < 1) return this._curr.frame;

    const alpha = Math.min(1, Math.max(0, (renderTs - this._prev.wallTs) / frameDur));
    return this._blend(alpha);
  },
};

// ── Logger ────────────────────────────────────────────────────────────────────
const Logger = {
  log:   (...a) => console.log  ('[LENS]', ...a),
  warn:  (...a) => console.warn ('[LENS]', ...a),
  error: (...a) => console.error('[LENS]', ...a),
};

// ── WebSocket client ──────────────────────────────────────────────────────────
class WSClient {
  constructor(url) {
    this._url     = url;
    this._backoff = WS_RECONNECT_BASE;
    this.latestFrame = null;
    this._connect();
  }

  _connect() {
    setStatus('CONNECTING');
    this._ws = new WebSocket(this._url);

    this._ws.onopen = () => {
      Logger.log('WebSocket connected');
      setStatus('CONNECTED');
      this._backoff = WS_RECONNECT_BASE;
    };

    this._ws.onmessage = (ev) => {
      try { this.latestFrame = JSON.parse(ev.data); } catch (_) {}
    };

    this._ws.onclose = () => {
      setStatus('RECONNECTING');
      setTimeout(() => {
        this._backoff = Math.min(this._backoff * 2, WS_RECONNECT_MAX);
        this._connect();
      }, this._backoff);
    };

    this._ws.onerror = () => this._ws.close();
  }
}

// ── HUD helpers ───────────────────────────────────────────────────────────────
function setStatus(msg) {
  const el  = document.getElementById('status-text');
  const dot = document.getElementById('status-dot');
  if (el) el.textContent = msg;
  if (dot) {
    const col = msg === 'CONNECTED'    ? '#00ffcc'
              : msg === 'RECONNECTING' ? '#ffaa00'
              : '#00ffff';
    dot.style.background = col;
    dot.style.boxShadow  = `0 0 8px ${col}`;
  }
}

function setField(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
}

// Gesture guide strip removed — active gesture shown in bottom pill only
function updateGestureGuide(_gesture) { /* no-op */ }

// Shape snap toast (slides in bottom-left for 1.8s)
let _toastTimer = null;
function showShapeToast(type) {
  const toast = document.getElementById('shape-toast');
  if (!toast) return;
  const icon = SHAPE_ICONS[type] || '✓';
  toast.innerHTML = `<span class="toast-icon">${icon}</span> ${type.toUpperCase()} SNAPPED`;
  toast.classList.add('show');
  clearTimeout(_toastTimer);
  _toastTimer = setTimeout(() => toast.classList.remove('show'), 1900);
}

// ── Boot ──────────────────────────────────────────────────────────────────────
async function boot() {
  const loadingEl = document.getElementById('start-loading');
  const errorEl   = document.getElementById('start-error');
  const startBtn  = document.getElementById('start-btn');
  if (loadingEl) loadingEl.style.display = 'block';
  if (startBtn)  startBtn.disabled = true;

  const startScreen = document.getElementById('start-screen');
  if (startScreen) startScreen.style.display = 'none';

  let scene;
  try {
    scene = new SceneManager(document.getElementById('canvas'));
  } catch (err) {
    Logger.error('Scene init failed:', err);
    if (startScreen) startScreen.style.display = 'flex';
    if (errorEl)     errorEl.textContent = `INIT ERROR: ${err.message}`;
    if (loadingEl)   loadingEl.style.display = 'none';
    if (startBtn)    startBtn.disabled = false;
    return;
  }

  // ── 2D draw canvas ────────────────────────────────────────────────────────
  const drawCanvas = document.getElementById('draw-canvas');
  drawCanvas.width  = window.innerWidth;
  drawCanvas.height = window.innerHeight;

  const brush = new AetherBrush(drawCanvas);

  // ── Wire callbacks ────────────────────────────────────────────────────────
  brush.onShapeSnapped = (type) => showShapeToast(type);
  brush.onShatter      = () => scene.triggerShake?.();

  // ── OCR: start loading in background; wire request handler ───────────────
  initOCR().catch(() => {});
  brush.onOCRRequest = (canvas) => recognizeCanvas(canvas);

  // ── Colour palette ────────────────────────────────────────────────────────
  let currentColorIdx = 0;
  const paletteEl = document.getElementById('palette');

  PALETTE.forEach((col, i) => {
    const sw = document.createElement('div');
    sw.className = 'swatch' + (i === 0 ? ' active' : '');
    sw.style.background = col.hex;
    sw.title = `${col.name}  [${i + 1}]`;
    sw.addEventListener('click', () => {
      currentColorIdx = i;
      brush.setColor(col.hex, col.name);
      document.querySelectorAll('.swatch').forEach((s, j) =>
        s.classList.toggle('active', j === i)
      );
      refreshColorField();
    });
    paletteEl.appendChild(sw);
  });

  function refreshColorField() {
    const col = PALETTE[currentColorIdx];
    const dot = document.getElementById('color-dot');
    const lbl = document.getElementById('info-color');
    if (dot) { dot.style.background = col.hex; dot.style.boxShadow = `0 0 6px ${col.hex}`; }
    if (lbl) lbl.textContent = col.name;
  }
  refreshColorField();

  // ── Shape picker ──────────────────────────────────────────────────────────
  const shapePicker = document.getElementById('shape-picker');

  function applyShapeMode(type) {
    brush.setShapeMode(type);
    document.querySelectorAll('.shape-btn').forEach((b, i) => {
      b.classList.toggle('active', SHAPE_MODES[i].type === type);
    });
  }

  SHAPE_MODES.forEach(sm => {
    const btn = document.createElement('button');
    btn.className = 'shape-btn' + (sm.type === 'write' ? ' active' : '');
    btn.textContent = sm.icon;
    btn.title = `${sm.label}  [${sm.key.toUpperCase()}]`;
    btn.addEventListener('click', () => applyShapeMode(sm.type));
    shapePicker.appendChild(btn);
  });

  // ── Brush size ─────────────────────────────────────────────────────────────
  let brushSize = 8;
  brush.setLineWidth(brushSize);

  function setBrushSize(w) {
    brushSize = Math.max(2, Math.min(40, w));
    brush.setLineWidth(brushSize);
    setField('info-brush', brushSize + 'px');
  }

  document.getElementById('brush-up')  ?.addEventListener('click', () => setBrushSize(brushSize + 2));
  document.getElementById('brush-down')?.addEventListener('click', () => setBrushSize(brushSize - 2));
  document.getElementById('clear-btn') ?.addEventListener('click', () => brush.clear());
  document.getElementById('save-btn')  ?.addEventListener('click', () => brush.save());

  // ── Keyboard shortcuts ────────────────────────────────────────────────────
  document.addEventListener('keydown', e => {
    if (e.key === 'c' || e.key === 'C') brush.clear();
    if (e.key === 's' || e.key === 'S') brush.save();
    if (e.key === 'x' || e.key === 'X') { brush.triggerClap(); }
    if (e.key === '+' || e.key === '=') setBrushSize(brushSize + 2);
    if (e.key === '-' || e.key === '_') setBrushSize(brushSize - 2);
    // Shape mode shortcuts Q–I (use e.code = physical key, works on all keyboard layouts)
    const _codeMap = { KeyQ:0,KeyW:1,KeyE:2,KeyR:3,KeyT:4,KeyY:5,KeyU:6,KeyI:7 };
    const _modeIdx = _codeMap[e.code];
    if (_modeIdx !== undefined) applyShapeMode(SHAPE_MODES[_modeIdx].type);
    const n = parseInt(e.key);
    if (n >= 1 && n <= PALETTE.length) {
      currentColorIdx = n - 1;
      const col = PALETTE[currentColorIdx];
      brush.setColor(col.hex, col.name);
      document.querySelectorAll('.swatch').forEach((s, j) =>
        s.classList.toggle('active', j === currentColorIdx)
      );
      refreshColorField();
    }
  });

  // ── Cursor dot (CSS div tracks fingertip) ─────────────────────────────────
  const cursorDot = document.getElementById('cursor-dot');

  function updateCursor(frame) {
    const tip     = frame?.index_tip;
    const palm    = frame?.landmarks?.[9];  // lm[9] = palm centre (mid-MCP), not wrist
    const hasHand = Array.isArray(frame?.landmarks) && frame.landmarks.length >= 21;
    const gesture = frame?.gesture ?? 'idle';
    const gInfo   = GESTURES[gesture] || GESTURES.idle;

    if (!hasHand || !tip) {
      if (cursorDot) cursorDot.style.opacity = '0';
      return;
    }

    // Use palm position when grabbing/crushing, fingertip when drawing
    const useP = (gesture === 'grab' || gesture === 'crush') && palm;
    const lm   = useP ? palm : tip;

    const x = (1 - lm[0]) * window.innerWidth;
    const y = lm[1]        * window.innerHeight;

    if (cursorDot) {
      cursorDot.style.opacity     = '1';
      cursorDot.style.left        = x + 'px';
      cursorDot.style.top         = y + 'px';
      cursorDot.style.width       = gInfo.cursor + 'px';
      cursorDot.style.height      = gInfo.cursor + 'px';
      cursorDot.style.borderColor = gInfo.color;
      cursorDot.style.boxShadow   = `0 0 10px ${gInfo.color}, 0 0 22px ${gInfo.color}55`;

      const drawing = gesture === 'draw';
      const crushing = gesture === 'crush';
      cursorDot.style.background  = drawing  ? gInfo.color + '33'
                                  : crushing ? gInfo.color + '22'
                                  : 'transparent';
      cursorDot.style.borderStyle = crushing ? 'dashed' : 'solid';
      cursorDot.style.transform   = `translate(-50%,-50%) scale(${drawing ? 1.2 : crushing ? 1.4 : 1.0})`;
    }
  }

  // ── FPS ───────────────────────────────────────────────────────────────────
  let fps = 0, fpsFrames = 0, fpsClock = 0;

  // ── WebSocket ─────────────────────────────────────────────────────────────
  const wsClient = new WSClient(WS_URL);
  let lastTime = performance.now();

  // ── Game loop ─────────────────────────────────────────────────────────────
  function loop(ts) {
    const dt = Math.min((ts - lastTime) / 1000, 0.05);
    lastTime = ts;

    fpsFrames++;
    fpsClock += dt;
    if (fpsClock >= 1) {
      fps = Math.round(fpsFrames / fpsClock);
      fpsFrames = 0; fpsClock = 0;
    }

    const frame      = wsClient.latestFrame;                        // raw — for gesture/clap/webcam
    const interpFrame = FrameInterpolator.update(frame, ts);        // positional lerp to render time
    const gesture    = smoothGesture(frame?.gesture ?? 'idle');     // gesture from raw (not positional)
    const gInfo      = GESTURES[gesture] || GESTURES.idle;
    const twoHands   = Array.isArray(frame?.all_landmarks) && frame.all_landmarks.length >= 2;
    // Adaptive exponential smoothing on top of the interpolated positions.
    const smoothFrame = LandmarkSmoother.smooth(interpFrame ? { ...interpFrame, gesture } : null);

    // Webcam background
    if (frame?.frame_b64) scene.pushFrame(frame.frame_b64);

    // ── Clap detection (frontend — bypasses gesture debouncer) ───────────────
    if (ClapDetector.update(frame)) {
      brush.triggerClap();
    }

    // 2D drawing + interaction (smoothed gesture)
    brush.update(dt, smoothFrame);

    // Scene update + render
    scene.update(dt, smoothFrame);
    scene.render();

    // Cursor (smoothed gesture)
    updateCursor(smoothFrame);

    // Gesture guide strip
    updateGestureGuide(gesture);

    // ── Info panel ──────────────────────────────────────────────────────────
    const handFound = Array.isArray(frame?.landmarks) && frame.landmarks.length >= 21;

    let modeStr = 'READY';
    if (brush.isDrawing)           modeStr = 'DRAWING…';
    else if (gesture === 'pinch')  modeStr = '🤌 OCR SCAN…';
    else if (gesture === 'grab')   modeStr = '⬡ GRAB / MOVE';
    else if (gesture === 'crush')  modeStr = twoHands ? '👏 CLAP TO CRUSH!' : '💥 FIST CRUSH!';
    else if (brush.shapeMode === 'write') {
      modeStr = '✍ WRITE';
    }
    else {
      const sm = SHAPE_MODES.find(s => s.type === brush.shapeMode);
      modeStr = (sm?.icon || '◈') + ' ' + (sm?.label || brush.shapeMode) + ' MODE';
    }
    if (brush.lastShapeType && brush.shapeMode !== 'write' && modeStr === 'READY')
      modeStr = (SHAPE_ICONS[brush.lastShapeType] || '') + ' ' + brush.lastShapeType.toUpperCase();

    // Show live palm distance when 2 hands visible — helps confirm clap threshold
    const palmDist = frame?.inter_hand_dist ?? null;
    const handStr  = twoHands
      ? `👐 DIST ${palmDist !== null ? palmDist.toFixed(2) : '?'}`
      : handFound ? '✅  DETECTED' : '❌  NONE';

    setField('info-mode',    modeStr);
    setField('info-brush',   brushSize + 'px');
    setField('info-hand',    handStr);
    setField('info-fps',     fps + ' fps');

    // Gesture readout pill (bottom centre) — animated on change
    const pill = document.getElementById('gesture-pill');
    const gr   = document.getElementById('gesture-readout');
    const gicn = document.getElementById('gesture-icon');
    const newLabel = gesture === 'crush' && twoHands ? 'CLAP' : gInfo.label;
    const newIcon  = gesture === 'crush' && twoHands ? '👏'   : gInfo.icon;
    if (pill) pill.dataset.gesture = gesture;
    if (gr && gr.textContent !== newLabel) {
      gr.classList.add('changing');
      gicn?.classList.add('changing');
      setTimeout(() => {
        if (gr)   gr.textContent   = newLabel;
        if (gicn) gicn.textContent = newIcon;
        gr.classList.remove('changing');
        gicn?.classList.remove('changing');
      }, 150);
    }

    requestAnimationFrame(loop);
  }

  requestAnimationFrame(loop);
}

// ── Entry ─────────────────────────────────────────────────────────────────────
const _errEl   = document.getElementById('start-error');
if (_errEl) _errEl.textContent = '';

const _overlay = document.getElementById('start-screen');
const _btn     = document.getElementById('start-btn');

function _onStart(e) {
  e.stopPropagation();
  _overlay?.removeEventListener('click', _onStart);
  _btn?.removeEventListener('click', _onStart);
  boot();
}

if (_btn)     _btn.addEventListener('click', _onStart);
if (_overlay) _overlay.addEventListener('click', _onStart);
