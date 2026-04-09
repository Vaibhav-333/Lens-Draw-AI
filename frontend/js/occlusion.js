import * as THREE from 'three';
import { STENCIL_VERT_SHADER, STENCIL_FRAG_SHADER } from './shaders.js';

// Stencil ref values
const PERSON_REF = 1;

export class OcclusionMask {
  constructor(renderer, scene) {
    this._renderer = renderer;
    this._scene    = scene;

    // Offscreen canvas for decoding the base64 mask PNG
    this._canvas = new OffscreenCanvas(320, 240);
    this._ctx    = this._canvas.getContext('2d');

    // DataTexture fed from pixel data
    this._maskData    = new Uint8Array(320 * 240 * 4);
    this._maskTexture = new THREE.DataTexture(
      this._maskData, 320, 240, THREE.RGBAFormat,
    );
    this._maskTexture.needsUpdate = true;

    // Full-screen quad to write stencil values
    const geo = new THREE.PlaneGeometry(2, 2);
    const mat = new THREE.ShaderMaterial({
      uniforms: { uMask: { value: this._maskTexture } },
      vertexShader:   STENCIL_VERT_SHADER,
      fragmentShader: STENCIL_FRAG_SHADER,
      colorWrite:   false,    // don't touch colour buffer
      depthWrite:   false,
      depthTest:    false,
      stencilWrite: true,
      stencilFunc:  THREE.AlwaysStencilFunc,
      stencilRef:   PERSON_REF,
      stencilFail:  THREE.ReplaceStencilOp,
      stencilZFail: THREE.ReplaceStencilOp,
      stencilZPass: THREE.ReplaceStencilOp,
    });
    this._stencilQuad = new THREE.Mesh(geo, mat);
    this._stencilQuad.frustumCulled = false;
    this._stencilQuad.renderOrder  = -1;  // always before scene objects

    // Separate mini-scene so we can render it manually before main scene
    this._stencilScene  = new THREE.Scene();
    this._stencilCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this._stencilScene.add(this._stencilQuad);

    this._lastUpdateMs = 0;
    this._enabled      = true;

    // Track 3D objects that should be occluded
    this._occludedObjects = new Set();
  }

  // Register a Three.js Object3D to be hidden behind the user's hand
  registerObject(obj) {
    this._occludedObjects.add(obj);
    obj.traverse(child => {
      if (child.isMesh) {
        child.material.stencilWrite = true;
        child.material.stencilFunc  = THREE.NotEqualStencilFunc;
        child.material.stencilRef   = PERSON_REF;
        child.material.stencilFail  = THREE.KeepStencilOp;
        child.material.stencilZFail = THREE.KeepStencilOp;
        child.material.stencilZPass = THREE.KeepStencilOp;
      }
    });
  }

  unregisterObject(obj) {
    this._occludedObjects.delete(obj);
    obj.traverse(child => {
      if (child.isMesh) {
        child.material.stencilWrite = false;
        child.material.stencilFunc  = THREE.AlwaysStencilFunc;
      }
    });
  }

  // Async — call with await in the game loop
  async updateMask(base64Png, wsLatencyMs) {
    if (!base64Png) return;

    // Graceful skip on high latency — stale mask is worse than no mask
    if (wsLatencyMs > 100) return;

    try {
      const blob   = await fetch(`data:image/png;base64,${base64Png}`).then(r => r.blob());
      const bitmap = await createImageBitmap(blob, { resizeWidth: 320, resizeHeight: 240 });

      this._ctx.drawImage(bitmap, 0, 0, 320, 240);
      bitmap.close();

      const imageData = this._ctx.getImageData(0, 0, 320, 240);
      const pixels    = imageData.data;  // RGBA

      // Fill our DataTexture buffer — only R channel needed but copy all for safety
      for (let i = 0; i < 320 * 240; i++) {
        const src = i * 4;
        // PNG from backend is grayscale-encoded binary (0 or 255 in R channel)
        const val = pixels[src] > 127 ? 255 : 0;
        this._maskData[src]     = val;
        this._maskData[src + 1] = val;
        this._maskData[src + 2] = val;
        this._maskData[src + 3] = 255;
      }

      this._maskTexture.needsUpdate = true;
      this._lastUpdateMs = performance.now();
    } catch (_) {
      // Network/decode failure — skip silently, don't crash the render loop
    }
  }

  // Render the stencil quad BEFORE the main EffectComposer.render() call
  renderStencil() {
    if (!this._enabled) return;

    // If mask is stale (>150ms), skip to avoid ghosting artefacts
    if (performance.now() - this._lastUpdateMs > 150) return;

    const renderer = this._renderer;
    const gl       = renderer.getContext();

    renderer.state.buffers.stencil.setTest(true);
    renderer.state.buffers.stencil.setFunc(
      gl.ALWAYS, PERSON_REF, 0xff,
    );
    renderer.state.buffers.stencil.setOp(
      gl.REPLACE, gl.REPLACE, gl.REPLACE,
    );

    renderer.clearStencil();
    renderer.render(this._stencilScene, this._stencilCamera);
  }

  set enabled(v) { this._enabled = v; }
  get enabled()  { return this._enabled; }

  dispose() {
    this._maskTexture.dispose();
    this._stencilQuad.geometry.dispose();
    this._stencilQuad.material.dispose();
  }
}
