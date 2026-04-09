import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
const HEARTBEAT_INTERVAL = 2500;
const HEARTBEAT_DURATION  = 400;
const FOV_BASE = 75;
const FOV_MAX  = 82;

// Background plane sized to overfill the camera view at z=-5
// (camera at z=2, plane at z=-5 → distance 7, FOV 75° → visible height ~10.7)
const BG_Z = -5;
const BG_W = 26;
const BG_H = 16;

export class SceneManager {
  constructor(canvas) {
    this._canvas = canvas;

    this._renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      stencil: false,   // not needed now that occlusion is simplified
      alpha: false,
    });
    this._renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this._renderer.outputColorSpace = THREE.SRGBColorSpace;
    // No tone mapping — the background is a real video feed and should look
    // exactly as the camera captured it, without the ACESFilmic/Reinhard lift.
    this._renderer.toneMapping = THREE.NoToneMapping;
    this._renderer.autoClear   = true;
    this._renderer.shadowMap.enabled = false;

    const w = canvas.clientWidth  || window.innerWidth;
    const h = canvas.clientHeight || window.innerHeight;
    this._renderer.setSize(w, h, false);

    // ── Scene ────────────────────────────────────────────────────────────
    this.scene  = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(FOV_BASE, w / h, 0.01, 100);
    this.camera.position.set(0, 0, 2);

    // ── Webcam background plane ──────────────────────────────────────────
    // Lives inside the scene so EffectComposer handles it correctly.
    // Uses MeshBasicMaterial so scene lights don't affect it.
    this._bgCanvas = new OffscreenCanvas(960, 540);
    this._bgCtx    = this._bgCanvas.getContext('2d');

    this._webcamTex = new THREE.CanvasTexture(this._bgCanvas);
    this._webcamTex.colorSpace = THREE.SRGBColorSpace;
    // Horizontal mirror — selfie view
    this._webcamTex.wrapS    = THREE.RepeatWrapping;
    this._webcamTex.repeat.x = -1;
    this._webcamTex.offset.x =  1;

    this._bgMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(BG_W, BG_H),
      new THREE.MeshBasicMaterial({ map: this._webcamTex, depthWrite: false, depthTest: false }),
    );
    this._bgMesh.position.set(0, 0, BG_Z);
    this._bgMesh.renderOrder = -100;
    this.scene.add(this._bgMesh);

    // Frame decode pipeline state
    this._pendingFrame  = null;
    this._decodingFrame = false;

    // ── Composer ─────────────────────────────────────────────────────────
    // No bloom pass — glow is achieved via additive-blended geometry in brush.js.
    // This keeps the background pixel-accurate and prevents any washout.
    this._composer = new EffectComposer(this._renderer);
    this._composer.addPass(new RenderPass(this.scene, this.camera));
    this._composer.addPass(new OutputPass());

    // ── Heartbeat + FOV + shake state ────────────────────────────────────
    this._heartbeatTimer   = 0;
    this._heartbeatActive  = false;
    this._heartbeatElapsed = 0;
    this._heartbeatBloom   = 0;  // unused now, kept for future
    this._targetFov        = FOV_BASE;
    this._shakeTimer       = 0;
    this._cameraBasePos    = this.camera.position.clone();

    window.addEventListener('resize', () => this._onResize());
  }

  get renderer() { return this._renderer; }

  // ── Frame streaming ───────────────────────────────────────────────────
  pushFrame(base64Jpg) {
    if (!base64Jpg) return;
    this._pendingFrame = base64Jpg;
    if (!this._decodingFrame) this._decodeNext();
  }

  async _decodeNext() {
    if (!this._pendingFrame) return;
    this._decodingFrame = true;
    const b64 = this._pendingFrame;
    this._pendingFrame = null;
    try {
      const raw   = atob(b64);
      const bytes = Uint8Array.from({ length: raw.length }, (_, i) => raw.charCodeAt(i));
      const blob  = new Blob([bytes], { type: 'image/jpeg' });
      const bmp   = await createImageBitmap(blob);
      this._bgCtx.drawImage(bmp, 0, 0, 960, 540);
      bmp.close();
      this._webcamTex.needsUpdate = true;
    } catch (_) { /* dropped frame */ }
    this._decodingFrame = false;
    if (this._pendingFrame) this._decodeNext();
  }

  // ── Per-frame update ──────────────────────────────────────────────────
  update(dt, frame) {
    // FOV shift on fast wrist movement
    if (frame) {
      const vel = frame.wrist_velocity;
      const mag = vel ? Math.sqrt(vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2) : 0;
      this._targetFov = mag > 0.3 ? FOV_MAX : FOV_BASE;
    }
    this.camera.fov = THREE.MathUtils.lerp(this.camera.fov, this._targetFov, dt * 3);
    this.camera.updateProjectionMatrix();

    // Camera shake
    if (this._shakeTimer > 0) {
      this._shakeTimer -= dt;
      const s = 0.012 * (this._shakeTimer / 0.5);
      this.camera.position.x = this._cameraBasePos.x + (Math.random() - 0.5) * s * 2;
      this.camera.position.y = this._cameraBasePos.y + (Math.random() - 0.5) * s;
    } else {
      this.camera.position.lerp(this._cameraBasePos, dt * 10);
    }
  }

  triggerShake() { this._shakeTimer = 0.45; }

  render() {
    this._composer.render();
  }

  _onResize() {
    const w = this._canvas.clientWidth;
    const h = this._canvas.clientHeight;
    this._renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this._composer.setSize(w, h);
  }

  dispose() {
    this._webcamTex.dispose();
    this._renderer.dispose();
  }
}
