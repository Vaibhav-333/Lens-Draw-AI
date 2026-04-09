// All cinematic post-processing for the webcam background lives here.
// The shader is applied as a Three.js ShaderPass in scene.js.

export const WEBCAM_VERT_SHADER = /* glsl */`
  varying vec2 vUv;

  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

// Effects applied in this order to avoid compounding artifacts:
//   1. chromatic aberration  (before vignette so CA doesn't bleed past edge)
//   2. darkness veil
//   3. desaturation
//   4. scanline overlay
//   5. radial vignette
//   6. brightness lift      (lerped in JS, passed as uBrightness uniform)
export const WEBCAM_FRAG_SHADER = /* glsl */`
  uniform sampler2D tDiffuse;
  uniform float uBrightness;
  uniform vec2 uResolution;

  varying vec2 vUv;

  void main() {
    // --- 1. Chromatic aberration ---
    // Offset scales with distance from centre, giving that "holographic scanner"
    // lens-fringe effect at the screen edges while staying clean in the middle.
    vec2 centre = vUv - 0.5;
    float aberrationStrength = 0.003;
    vec2 offset = centre * aberrationStrength;

    float r = texture2D(tDiffuse, vUv + offset).r;
    float g = texture2D(tDiffuse, vUv).g;
    float b = texture2D(tDiffuse, vUv - offset).b;
    vec3 color = vec3(r, g, b);

    // --- 2. Darkness veil ---
    color *= 0.55;

    // --- 3. Desaturation ---
    float luminance = dot(color, vec3(0.299, 0.587, 0.114));
    color = mix(color, vec3(luminance), 0.3);

    // --- 4. Scanlines ---
    // Ultra-subtle — reinforces the "smart glass HUD" feel without being distracting
    float line = mod(floor(vUv.y * uResolution.y), 2.0);
    color -= line * 0.03;

    // --- 5. Radial vignette ---
    float dist = length(centre);
    float vignette = smoothstep(0.95, 0.35, dist) * 0.85;
    // Clamp so the very centre never fully whites out
    vignette = clamp(vignette, 0.0, 1.0);
    color *= vignette;

    // --- 6. Brightness lift (drawing mode feedback) ---
    // JS lerps uBrightness toward 0.08 while the user is drawing,
    // making neon glow feel like it's actually illuminating the room.
    color += uBrightness;

    gl_FragColor = vec4(color, 1.0);
  }
`;

// Simple full-screen quad used by the occlusion stencil pass
export const STENCIL_VERT_SHADER = /* glsl */`
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

export const STENCIL_FRAG_SHADER = /* glsl */`
  uniform sampler2D uMask;
  varying vec2 vUv;

  void main() {
    float mask = texture2D(uMask, vUv).r;
    // Discard fragments where the mask says "person" — this writes stencil
    // only for background pixels. Virtual objects are then restricted to these.
    if (mask > 0.5) discard;
    gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);
  }
`;
