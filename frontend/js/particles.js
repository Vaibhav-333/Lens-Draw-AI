import * as THREE from 'three';

const DUST_COUNT     = 120;
const SPARK_POOL     = 60;
const SPARK_PER_FRAME = 6;
const SPARK_LIFETIME = 0.4;      // seconds
const SPARK_CONE_DEG = 30;
const DRAW_SOUND_MAX_GAIN = 0.05;

// Minimal value noise for 3D drift — no library needed at this count
function vnoise(x, y, z) {
  const n = Math.sin(x * 127.1 + y * 311.7 + z * 74.9) * 43758.5453;
  return n - Math.floor(n);
}

export class ParticleSystem {
  constructor(scene, audioCtx) {
    this._scene    = scene;
    this._audioCtx = audioCtx;

    this._dustMeshes = [];
    this._dustState  = [];
    this._initDust();

    // Ring-buffer of pre-allocated spark meshes
    this._sparkPool  = [];
    this._sparkState = [];
    this._sparkHead  = 0;
    this._initSparks();

    // Persistent fingertip PointLight ("plasma torch")
    this._tipLight = new THREE.PointLight(0x00ffff, 1.2, 0.4);
    this._tipLight.visible = false;
    scene.add(this._tipLight);

    // Web Audio
    this._drawOsc   = null;
    this._drawGain  = null;
    this._drawPlaying = false;
  }

  _initDust() {
    const geo = new THREE.SphereGeometry(0.003, 4, 4);

    for (let i = 0; i < DUST_COUNT; i++) {
      const mat = new THREE.MeshBasicMaterial({
        color: 0x001133,
        transparent: true,
        opacity: 0.05 + Math.random() * 0.2,
        depthWrite: false,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(
        (Math.random() - 0.5) * 4,
        (Math.random() - 0.5) * 3,
        (Math.random() - 0.5) * 2,
      );
      this._scene.add(mesh);
      this._dustMeshes.push(mesh);
      this._dustState.push({
        vx: (Math.random() - 0.5) * 0.02,
        vy:  0.005 + Math.random() * 0.01,
        vz: (Math.random() - 0.5) * 0.01,
        phase: Math.random() * Math.PI * 2,
        colorPhase: Math.random(),
      });
    }
  }

  _initSparks() {
    const geo = new THREE.SphereGeometry(0.006, 4, 4);

    for (let i = 0; i < SPARK_POOL; i++) {
      const mat = new THREE.MeshBasicMaterial({
        color: 0x00ffff,
        transparent: true,
        opacity: 0,
        depthWrite: false,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.visible = false;
      this._scene.add(mesh);
      this._sparkPool.push(mesh);
      this._sparkState.push({
        active: false, age: 0, lifetime: SPARK_LIFETIME,
        vx: 0, vy: 0, vz: 0,
      });
    }
  }

  update(dt, frame) {
    this._updateDust(dt);
    this._updateSparks(dt);

    const isDrawing = frame && frame.gesture === 'draw';
    const tip = frame && frame.index_tip;

    if (isDrawing && tip && tip.length >= 3) {
      const wx = (tip[0] - 0.5) * 3.5;
      const wy = -(tip[1] - 0.5) * 2.0;
      const wz =  tip[2] * -2.0;
      this._emitSparks(wx, wy, wz, frame.wrist_velocity);
      this._tipLight.position.set(wx, wy, wz);
      this._tipLight.visible = true;
      // Flicker at 12 Hz
      this._tipLight.intensity = 1.2 + Math.sin(performance.now() / 1000 * 12 * Math.PI * 2) * 0.15;
      this._startDrawSound(frame.wrist_velocity);
    } else {
      this._tipLight.visible = false;
      this._stopDrawSound();
    }
  }

  _updateDust(dt) {
    const t = performance.now() / 1000;
    for (let i = 0; i < DUST_COUNT; i++) {
      const m = this._dustMeshes[i];
      const s = this._dustState[i];

      // Perlin-ish drift
      s.vx += (vnoise(m.position.x, m.position.y, t * 0.1 + s.phase) - 0.5) * 0.001;
      s.vy += (vnoise(m.position.y, m.position.z, t * 0.08) - 0.5) * 0.0005;
      s.vz += (vnoise(m.position.z, m.position.x, t * 0.12) - 0.5) * 0.001;

      // Dampen velocity drift
      s.vx *= 0.99;
      s.vz *= 0.99;

      m.position.x += s.vx;
      m.position.y += s.vy * dt * 30;
      m.position.z += s.vz;

      // Wrap bounds
      if (m.position.y >  1.8) m.position.y = -1.8;
      if (m.position.x >  2.2) m.position.x = -2.2;
      if (m.position.x < -2.2) m.position.x =  2.2;
      if (m.position.z >  1.2) m.position.z = -1.2;
      if (m.position.z < -1.2) m.position.z =  1.2;

      // Slow colour cycle between dark blue and dark teal
      s.colorPhase = (s.colorPhase + dt * 0.03) % 1.0;
      const c = s.colorPhase;
      // lerp 0x001133 → 0x003322
      const r = Math.round(0x00 + 0x00 * c);
      const g = Math.round(0x11 + (0x33 - 0x11) * c);
      const b = Math.round(0x33 + (0x22 - 0x33) * c);
      m.material.color.setRGB(r / 255, g / 255, b / 255);
    }
  }

  _emitSparks(x, y, z, vel) {
    const up = new THREE.Vector3(0, 1, 0);
    const coneRad = (SPARK_CONE_DEG * Math.PI) / 180;

    for (let i = 0; i < SPARK_PER_FRAME; i++) {
      const idx = this._sparkHead % SPARK_POOL;
      this._sparkHead++;

      const m = this._sparkPool[idx];
      const s = this._sparkState[idx];

      m.position.set(
        x + (Math.random() - 0.5) * 0.02,
        y + (Math.random() - 0.5) * 0.02,
        z + (Math.random() - 0.5) * 0.02,
      );
      m.visible = true;

      // Random direction within cone
      const theta = Math.random() * coneRad;
      const phi   = Math.random() * Math.PI * 2;
      const sinT  = Math.sin(theta);
      const dir   = new THREE.Vector3(
        sinT * Math.cos(phi),
        Math.cos(theta),
        sinT * Math.sin(phi),
      );
      // Rotate cone to point upward/forward based on velocity hint
      if (vel && (vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2) > 0.01) {
        const hint = new THREE.Vector3(vel[0], -vel[1], vel[2]).normalize();
        const q = new THREE.Quaternion().setFromUnitVectors(up, hint);
        dir.applyQuaternion(q);
      }

      const speed = 0.5 + Math.random() * 0.8;
      s.vx = dir.x * speed;
      s.vy = dir.y * speed;
      s.vz = dir.z * speed;
      s.age = 0;
      s.active = true;
      m.material.opacity = 1.0;
    }
  }

  _updateSparks(dt) {
    for (let i = 0; i < SPARK_POOL; i++) {
      const s = this._sparkState[i];
      if (!s.active) continue;

      const m = this._sparkPool[i];
      s.age += dt;

      if (s.age >= SPARK_LIFETIME) {
        s.active = false;
        m.visible = false;
        m.material.opacity = 0;
        continue;
      }

      m.position.x += s.vx * dt;
      m.position.y += s.vy * dt - 0.5 * dt * dt; // tiny gravity on sparks
      m.position.z += s.vz * dt;
      m.material.opacity = 1.0 - s.age / SPARK_LIFETIME;
    }
  }

  _startDrawSound(vel) {
    if (!this._audioCtx || this._drawPlaying) return;

    const velMag = vel ? Math.sqrt(vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2) : 0;

    this._drawGain = this._audioCtx.createGain();
    this._drawGain.gain.value = Math.min(velMag * 0.1, DRAW_SOUND_MAX_GAIN);
    this._drawGain.connect(this._audioCtx.destination);

    this._drawOsc = this._audioCtx.createOscillator();
    this._drawOsc.type = 'sawtooth';
    this._drawOsc.frequency.value = 80;
    this._drawOsc.connect(this._drawGain);
    this._drawOsc.start();
    this._drawPlaying = true;
  }

  _stopDrawSound() {
    if (!this._drawPlaying) return;
    try {
      this._drawOsc.stop();
      this._drawOsc.disconnect();
      this._drawGain.disconnect();
    } catch (_) { /* already stopped */ }
    this._drawOsc = null;
    this._drawGain = null;
    this._drawPlaying = false;
  }

  // Update draw sound gain in real time based on brush velocity
  setDrawVelocity(v) {
    if (this._drawGain) {
      this._drawGain.gain.setTargetAtTime(
        Math.min(v * 0.1, DRAW_SOUND_MAX_GAIN),
        this._audioCtx.currentTime,
        0.05,
      );
    }
  }

  dispose() {
    this._stopDrawSound();
    this._dustMeshes.forEach(m => {
      m.geometry.dispose();
      m.material.dispose();
      this._scene.remove(m);
    });
    this._sparkPool.forEach(m => {
      m.geometry.dispose();
      m.material.dispose();
      this._scene.remove(m);
    });
    this._scene.remove(this._tipLight);
  }
}
