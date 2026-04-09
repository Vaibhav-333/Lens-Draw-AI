/**
 * brush.js — Air-drawing with plexus point-cloud on snapped shapes.
 *
 * Visual model:
 *   • While drawing  → solid glowing stroke + sparkle trail
 *   • After snap     → shape rendered as drifting star-dot constellation
 *   • Text label     → neon text surrounded by plexus halo cloud
 *
 * Gestures: ☝ DRAW  🤌 PINCH(OCR)  🖐 GRAB  👋 ERASE  ✊ CRUSH
 */

// ── Colour palette ────────────────────────────────────────────────────────────
export const PALETTE = [
  { hex: '#ffffff', name: 'WHITE'   },
  { hex: '#ff3333', name: 'RED'     },
  { hex: '#33ee33', name: 'GREEN'   },
  { hex: '#3399ff', name: 'BLUE'    },
  { hex: '#ffee00', name: 'YELLOW'  },
  { hex: '#ff33ff', name: 'MAGENTA' },
  { hex: '#00ffff', name: 'CYAN'    },
  { hex: '#ff8800', name: 'ORANGE'  },
  { hex: '#ffaacc', name: 'PINK'    },
];

// ── Constants ─────────────────────────────────────────────────────────────────
const PLEXUS_DIST   = 110; // px — max distance for constellation line
const SHAPE_PTS     = 60;  // plexus dots per snapped shape (reduced fill)
const DRAW_GRACE    = 20;  // grace frames (~667ms) — bridges gaps between letters
const MAX_PENDING   = 8;   // max OCR stroke buffer
const JUMP_THRESH   = 120; // px — only teleport-level jumps break stroke (fast writing = ~80px/frame)

// Shapes that get the plexus star-dot constellation effect
const PLEXUS_SHAPES = new Set(['sphere', 'cone', 'cube', 'circle', 'star', 'heart']);

// MediaPipe hand connections (index pairs into 21-landmark array)
const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],          // thumb
  [0,5],[5,6],[6,7],[7,8],          // index
  [0,9],[9,10],[10,11],[11,12],     // middle
  [0,13],[13,14],[14,15],[15,16],   // ring
  [0,17],[17,18],[18,19],[19,20],   // pinky
  [5,9],[9,13],[13,17],             // palm knuckle bridge
];

// ── Magic word → shape type ───────────────────────────────────────────────────
const MAGIC = {
  ball:'ball', sphere:'ball',
  circle:'circle', ring:'circle', oval:'circle',
  star:'star',
  heart:'heart', love:'heart',
  triangle:'triangle', tri:'triangle', pyramid:'triangle',
  rectangle:'rectangle', rect:'rectangle', box:'rectangle', square:'rectangle',
  arrow:'arrow',
  diamond:'diamond', rhombus:'diamond',
  moon:'moon', crescent:'moon',
};

// ── Math helpers ──────────────────────────────────────────────────────────────
const D = (ax, ay, bx, by) => Math.sqrt((bx - ax) ** 2 + (by - ay) ** 2);

function centroid(pts) {
  let sx = 0, sy = 0;
  for (const p of pts) { sx += p.x; sy += p.y; }
  return { x: sx / pts.length, y: sy / pts.length };
}
function bbox(pts) {
  let x0=Infinity, y0=Infinity, x1=-Infinity, y1=-Infinity;
  for (const p of pts) {
    if (p.x < x0) x0=p.x; if (p.y < y0) y0=p.y;
    if (p.x > x1) x1=p.x; if (p.y > y1) y1=p.y;
  }
  return { x0, y0, x1, y1, w: x1-x0, h: y1-y0 };
}
function perpDist(p, a, b) {
  const dx=b.x-a.x, dy=b.y-a.y, len=Math.sqrt(dx*dx+dy*dy);
  return len<1e-6 ? D(p.x,p.y,a.x,a.y)
    : Math.abs(dx*(a.y-p.y)-(a.x-p.x)*dy)/len;
}
function rdp(pts, eps) {
  if (pts.length<=2) return pts;
  let maxD=0, maxI=0;
  for (let i=1; i<pts.length-1; i++) {
    const d=perpDist(pts[i],pts[0],pts[pts.length-1]);
    if (d>maxD) { maxD=d; maxI=i; }
  }
  if (maxD>eps) {
    return [...rdp(pts.slice(0,maxI+1),eps).slice(0,-1), ...rdp(pts.slice(maxI),eps)];
  }
  return [pts[0], pts[pts.length-1]];
}

// Light moving-average smoothing — removes jitter before rendering live stroke
function _smoothPts(pts, f=0.30) {
  if (pts.length < 3) return pts;
  const out=[pts[0]];
  for (let i=1;i<pts.length-1;i++) {
    out.push({
      x: pts[i].x*(1-f)+(pts[i-1].x+pts[i+1].x)*(f/2),
      y: pts[i].y*(1-f)+(pts[i-1].y+pts[i+1].y)*(f/2),
    });
  }
  out.push(pts[pts.length-1]);
  return out;
}

// ── Shape classifier ──────────────────────────────────────────────────────────
// Detects shapes from hand drawing:
//   sphere — circle gesture (smooth, low radius variance)
//   cone   — triangle gesture (3 corners)
//   cube   — rectangle/square gesture (4–6 corners)
//
// Pipeline:
//   1. Circularity gate  — radius coefficient-of-variation < 0.22 → always sphere
//   2. RDP simplification at 4% span — coarser than before to absorb jitter
//   3. Corner detection at 0.80 rad threshold (~46°)
//   4. Corner merging    — deduplicate detections closer than 12% of span
//   5. Count-based classification with sphere as catch-all
function classifyPath(raw) {
  if (raw.length < 6) return null;
  const c=centroid(raw), bb=bbox(raw);
  const span=Math.max(bb.w, bb.h);
  if (span < 25) return null;

  // Precompute centroid radii — used for sphere sizing and circularity test
  const radii = raw.map(p=>D(p.x,p.y,c.x,c.y));
  const mean  = radii.reduce((s,r)=>s+r,0)/radii.length;

  const first=raw[0], last=raw[raw.length-1];
  // 90% closure — air drawing rarely returns exactly to start point
  const isClosed = D(first.x,first.y,last.x,last.y) < span*0.90;

  // ── Open path → line or freehand ──────────────────────────────────────────
  if (!isClosed) {
    const simp=rdp(raw, span*0.04);
    if (simp.length<=3) return { type:'line', x1:first.x,y1:first.y,
                                  x2:last.x,y2:last.y,
                                  cx:(first.x+last.x)/2, cy:(first.y+last.y)/2, bb };
    return { type:'freehand', points:raw, cx:c.x, cy:c.y, bb };
  }

  // ── Circularity gate ───────────────────────────────────────────────────────
  // Coefficient of variation of radii: low → points are equidistant from centre → circle.
  // Threshold 0.22 catches wobbly air-drawn circles while excluding triangles (CV ~0.35+).
  const variance = radii.reduce((s,r)=>s+(r-mean)**2, 0)/radii.length;
  const radiusCV = Math.sqrt(variance)/(mean||1);
  if (radiusCV < 0.22) {
    return { type:'sphere', cx:c.x, cy:c.y, r:mean, bb };
  }

  // ── Simplify path (4% epsilon — absorbs jitter without losing polygon corners)
  const simp = rdp(raw, span * 0.04);
  const n = simp.length - 1;  // cyclic: last ≈ first, discard it
  if (n < 3) return { type:'sphere', cx:c.x, cy:c.y, r:mean, bb };

  // ── Detect corners via cyclic turning-angle ────────────────────────────────
  // Threshold 0.80 rad (~46°) — slightly lower than before so rounded polygon
  // corners (hand-drawn at ~55–70°) are still reliably detected.
  const CORNER_THRESH = 0.80;
  const rawCorners = [];
  for (let i=0; i<n; i++) {
    const prev = simp[(i-1+n) % n];
    const curr = simp[i];
    const next = simp[(i+1) % n];
    const a1   = Math.atan2(curr.y-prev.y, curr.x-prev.x);
    const a2   = Math.atan2(next.y-curr.y, next.x-curr.x);
    let diff   = Math.abs(a2-a1);
    if (diff > Math.PI) diff = 2*Math.PI - diff;
    if (diff > CORNER_THRESH) rawCorners.push({ pt:curr, angle:diff });
  }

  // ── Merge nearby corners ───────────────────────────────────────────────────
  // One rounded hand-drawn corner often triggers 2 detections < 12% span apart.
  // Keep only the sharper one so a rounded rectangle doesn't count as 6 corners.
  const MIN_SEP = span * 0.12;
  const corners = [];
  for (const ca of rawCorners) {
    const near = corners.find(cb => D(ca.pt.x,ca.pt.y,cb.pt.x,cb.pt.y) < MIN_SEP);
    if (near) { if (ca.angle > near.angle) { near.pt=ca.pt; near.angle=ca.angle; } }
    else corners.push({ ...ca });
  }
  const nCorners = corners.length;

  // console.log(`[CLASSIFY] radiusCV=${radiusCV.toFixed(2)} simp=${n} corners=${nCorners}`);

  // ── CONE: 3 sharp corners (triangle) ──────────────────────────────────────
  if (nCorners === 3) {
    corners.sort((a,b)=>b.angle-a.angle);
    return { type:'cone', vertices:corners.map(ca=>ca.pt), cx:c.x, cy:c.y, bb };
  }

  // ── CUBE: 4–6 corners (rectangle/square; allow extra from wobbly sides) ────
  if (nCorners >= 4 && nCorners <= 6) {
    return { type:'cube',
      vertices:[{x:bb.x0,y:bb.y0},{x:bb.x1,y:bb.y0},
                {x:bb.x1,y:bb.y1},{x:bb.x0,y:bb.y1}],
      cx:c.x, cy:c.y, bb };
  }

  // ── SPHERE: 0–2 corners (imperfect circle) or 7+ (over-faceted noise) ──────
  return { type:'sphere', cx:c.x, cy:c.y, r:mean, bb };
}

// ── InkStroke — lightweight grabbable/crushable stroke for write mode ────────
class InkStroke {
  constructor(points, color, lineWidth) {
    this.points=points; this.color=color; this.lineWidth=lineWidth;
    this.dx=0; this.dy=0;
    this.grabbed=false; this._grabOX=0; this._grabOY=0;
    // Precompute bbox for hit-testing and centroid
    let x0=Infinity, y0=Infinity, x1=-Infinity, y1=-Infinity;
    for (const p of points) {
      if (p.x<x0) x0=p.x; if (p.y<y0) y0=p.y;
      if (p.x>x1) x1=p.x; if (p.y>y1) y1=p.y;
    }
    this._x0=x0; this._y0=y0; this._x1=x1; this._y1=y1;
  }
  cx()          { return (this._x0+this._x1)/2 + this.dx; }
  cy()          { return (this._y0+this._y1)/2 + this.dy; }
  grabRadius()  { return Math.max(this._x1-this._x0, this._y1-this._y0)/2 + 45; }
  hitTest(px,py){
    const pad=45;
    return px>=this._x0+this.dx-pad && px<=this._x1+this.dx+pad &&
           py>=this._y0+this.dy-pad && py<=this._y1+this.dy+pad;
  }
  startGrab(px,py){ this.grabbed=true;  this._grabOX=this.dx-px; this._grabOY=this.dy-py; }
  moveTo(px,py)   { if(this.grabbed){ this.dx=px+this._grabOX; this.dy=py+this._grabOY; } }
  release()       { this.grabbed=false; }
}

// ── ShapeObject — interaction state + plexus cloud data ───────────────────────
class ShapeObject {
  constructor(shape, color, lineWidth) {
    this.shape=shape; this.color=color; this.lineWidth=lineWidth;
    this.dx=0; this.dy=0;
    this.vx=0; this.vy=0;   // shape-level velocity (repulsion)
    this.grabbed=false; this._grabOX=0; this._grabOY=0;
    this._snapAnim=1.0; this._hoverGlow=0; this._isPending=false;
    this._plexusPts   = this._genPts(shape);
    // Cache smoothed path once — avoids per-frame _smoothPts() recomputation
    this._smoothedPts = (shape.type === 'freehand') ? _smoothPts(shape.points || []) : null;
  }

  cx() { return this.shape.cx + this.dx; }
  cy() { return this.shape.cy + this.dy; }

  grabRadius() {
    const s=this.shape;
    if (s.type==='text') return (s.fontSize||50)*(s.text?.length||4)*0.45+45;
    if (['sphere','circle','ball','star','heart','diamond','moon'].includes(s.type)) return s.r+55;
    return s.bb ? Math.max(s.bb.w,s.bb.h)/2+55 : 85;
  }

  hitTest(px,py)   { return D(px,py,this.cx(),this.cy()) < this.grabRadius(); }
  startGrab(px,py) { this.grabbed=true; this._grabOX=this.dx-px; this._grabOY=this.dy-py; }
  moveTo(px,py)    { if(this.grabbed){this.dx=px+this._grabOX; this.dy=py+this._grabOY;} }
  release()        { this.grabbed=false; }

  _tickDrift() {
    for (const p of this._plexusPts) {
      p.dox+=p.dvx; p.doy+=p.dvy;
      p.dvx+=(Math.random()-.5)*.025; p.dvy+=(Math.random()-.5)*.025;
      p.dvx*=.97; p.dvy*=.97;
      p.dox*=.998; p.doy*=.998;   // spring back
    }
    // Apply and dampen shape-level repulsion velocity
    this.dx += this.vx;
    this.dy += this.vy;
    this.vx *= 0.88;
    this.vy *= 0.88;
  }

  // Generate local-space plexus points for each shape type
  _genPts(s) {
    // Only the 5 designated shapes get the plexus star-dot effect
    if (!PLEXUS_SHAPES.has(s.type)) return [];
    const pts=[], N=SHAPE_PTS;
    const j=()=>(Math.random()-.5)*5;
    const d=()=>(Math.random()-.5)*.20;
    const mk=(lx,ly)=>({lx,ly,dvx:d(),dvy:d(),dox:0,doy:0});

    switch (s.type) {

      // ── SPHERE: globe latitude rings + dense interior fill ─────────────────
      case 'sphere':
      case 'circle': {
        const RINGS = 9;
        for (let ring=0; ring<RINGS; ring++) {
          const lat  = -Math.PI/2 + (ring+0.5)*Math.PI/RINGS;
          const cosL = Math.cos(lat), sinL = Math.sin(lat);
          const ringR = cosL * s.r, ringY = sinL * s.r;
          // More dots at equator (cosL large), fewer at poles
          const rCount = Math.max(3, Math.round(N * cosL / RINGS * 1.8));
          for (let i=0; i<rCount; i++) {
            const a = (i/rCount)*Math.PI*2;
            pts.push(mk(ringR*Math.cos(a)+j(), ringY+j()));
          }
        }
        // Fill interior so it looks truly solid
        while (pts.length < N) {
          const a=Math.random()*Math.PI*2, r=Math.sqrt(Math.random())*s.r*.88;
          pts.push(mk(r*Math.cos(a)+j(), r*Math.sin(a)+j()));
        }
        break;
      }

      // ── CUBE: isometric 3D projection — dots along all 12 edges ───────────
      case 'cube': {
        const h = s.r * 0.62;
        // 8 unit-cube corners in 3D
        const v3 = [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                    [-1,-1, 1],[1,-1, 1],[1,1, 1],[-1,1, 1]];
        // Isometric projection: flat top-down view
        const iso = ([x,y,z]) => ({
          lx: (x-z)*h*0.75,
          ly: -y*h + (x+z)*h*0.38,
        });
        const edges = [[0,1],[1,2],[2,3],[3,0],  // back face
                       [4,5],[5,6],[6,7],[7,4],  // front face
                       [0,4],[1,5],[2,6],[3,7]]; // connecting edges
        const perE = Math.floor(N*0.80/edges.length);
        for (const [a,b] of edges) {
          const pa=iso(v3[a]), pb=iso(v3[b]);
          for (let i=0; i<=perE; i++) {
            const t=i/perE;
            pts.push(mk(pa.lx+(pb.lx-pa.lx)*t+j(), pa.ly+(pb.ly-pa.ly)*t+j()));
          }
        }
        // Sparse interior
        while (pts.length < N) {
          pts.push(mk((Math.random()-.5)*h*1.3+j(), (Math.random()-.5)*h*1.3+j()));
        }
        break;
      }

      // ── CONE: two slant edges + elliptical base ────────────────────────────
      case 'cone': {
        const apexY  = -s.r;
        const baseY  =  s.r * 0.52;
        const baseRX =  s.r * 0.78;
        const baseRY =  s.r * 0.22;  // flattened ellipse gives 3D depth
        // Left and right slant edges (apex → base rim)
        const edgeDots = Math.floor(N*0.30);
        for (let i=0; i<=edgeDots; i++) {
          const t=i/edgeDots;
          pts.push(mk(-baseRX*t+j(), apexY+(baseY-apexY)*t+j()));
          pts.push(mk( baseRX*t+j(), apexY+(baseY-apexY)*t+j()));
        }
        // Elliptical base
        const baseDots = Math.floor(N*0.28);
        for (let i=0; i<baseDots; i++) {
          const a=(i/baseDots)*Math.PI*2;
          pts.push(mk(baseRX*Math.cos(a)+j(), baseY+baseRY*Math.sin(a)+j()));
        }
        // Interior surface fill — denser near base, sparser near apex
        while (pts.length < N) {
          const t=Math.random();
          const hw=baseRX*t;
          pts.push(mk((Math.random()-.5)*2*hw+j(), apexY+(baseY-apexY)*t+j()));
        }
        break;
      }

      case 'ball': {
        // 70% perimeter ring + 30% interior
        const nRim=Math.floor(N*0.7);
        for (let i=0;i<nRim;i++) {
          const a=(i/nRim)*Math.PI*2;
          pts.push(mk((s.r+j())*Math.cos(a),(s.r+j())*Math.sin(a)));
        }
        for (let i=nRim;i<N;i++) {
          const a=Math.random()*Math.PI*2, r=Math.sqrt(Math.random())*s.r*.6;
          pts.push(mk(r*Math.cos(a)+j(),r*Math.sin(a)+j()));
        }
        break;
      }
      case 'star': {
        const ir=s.r*.4;
        // 90% along star outline — shape must be clearly recognisable
        const nRim=Math.floor(N*0.90);
        for (let i=0;i<nRim;i++) {
          const a=(i/nRim)*Math.PI*2-Math.PI/2, rad=i%2===0?s.r:ir;
          pts.push(mk(rad*Math.cos(a)+j(),rad*Math.sin(a)+j()));
        }
        // Tiny centre cluster
        for (let i=nRim;i<N;i++) {
          const a=Math.random()*Math.PI*2, r=Math.random()*ir*.5;
          pts.push(mk(r*Math.cos(a)+j(),r*Math.sin(a)+j()));
        }
        break;
      }
      case 'heart': {
        const sc=s.r/13;
        // 90% perimeter, 10% interior — keep heart silhouette clean
        const nRim=Math.floor(N*0.90);
        for (let i=0;i<nRim;i++) {
          const t=(i/nRim)*Math.PI*2;
          pts.push(mk(
            16*Math.sin(t)**3*sc+j(),
            -(13*Math.cos(t)-5*Math.cos(2*t)-2*Math.cos(3*t)-Math.cos(4*t))*sc+j()
          ));
        }
        for (let i=nRim;i<N;i++) {
          const a=Math.random()*Math.PI*2, r=Math.random()*s.r*.25;
          pts.push(mk(r*Math.cos(a)+(Math.random()-.5)*s.r*.15+j(),r*Math.sin(a)*0.8+j()));
        }
        break;
      }
      case 'diamond': {
        const co=[{x:0,y:-s.r},{x:s.r*.65,y:0},{x:0,y:s.r},{x:-s.r*.65,y:0}];
        const pe=Math.floor(N/4);
        for (let e=0;e<4;e++) {
          const a=co[e],b=co[(e+1)%4];
          for (let i=0;i<pe;i++) { const t=i/pe; pts.push(mk(a.x+(b.x-a.x)*t+j(),a.y+(b.y-a.y)*t+j())); }
        }
        break;
      }
      case 'moon': {
        for (let i=0;i<N;i++) {
          const a=(i/N)*Math.PI*1.4-Math.PI*.7;
          pts.push(mk(s.r*Math.cos(a)+j(),s.r*Math.sin(a)+j()));
        }
        break;
      }
      case 'arrow': {
        const ax=s.x2-s.x1,ay=s.y2-s.y1;
        for (let i=0;i<N;i++) { const t=i/N; pts.push(mk(s.x1+ax*t-s.cx+j(),s.y1+ay*t-s.cy+j())); }
        break;
      }
      case 'triangle': case 'rectangle': {
        // OCR-spawned legacy types — perimeter dots
        const v=s.vertices;
        const nRim=Math.floor(N*0.85), pe=Math.floor(nRim/v.length);
        for (let e=0;e<v.length;e++) {
          const a=v[e],b=v[(e+1)%v.length];
          for (let i=0;i<pe;i++) { const t=i/pe; pts.push(mk(a.x+(b.x-a.x)*t-s.cx+j(),a.y+(b.y-a.y)*t-s.cy+j())); }
        }
        const nFill=N-pts.length;
        const bbW=s.bb?.w||100, bbH=s.bb?.h||100;
        for (let i=0;i<nFill;i++) pts.push(mk((Math.random()-.5)*bbW*.45+j(),(Math.random()-.5)*bbH*.45+j()));
        break;
      }
      case 'text': {
        // Elliptical halo around the text — dots orbit the text bounding box
        const tw=(s.fontSize||50)*(s.text?.length||4)*.45;
        const th=(s.fontSize||50)*.65;
        for (let i=0;i<N;i++) {
          const a=(i/N)*Math.PI*2;
          const rx=tw*.85+(Math.random()-.5)*18;
          const ry=th*.95+(Math.random()-.5)*12;
          pts.push(mk(Math.cos(a)*rx+j(),Math.sin(a)*ry+j()));
        }
        break;
      }
      case 'freehand': case 'line': {
        const rp=s.points||[{x:s.x1,y:s.y1},{x:s.x2,y:s.y2}];
        const step=Math.max(1,Math.floor(rp.length/N));
        for (let i=0;i<rp.length;i+=step) pts.push(mk(rp[i].x-s.cx+j(),rp[i].y-s.cy+j()));
        break;
      }
      default: {
        const w=s.bb?.w||80,h=s.bb?.h||40;
        for (let i=0;i<N;i++) pts.push(mk((Math.random()-.5)*w*.7,(Math.random()-.5)*h*.7));
      }
    }
    return pts;
  }
}

// ── AetherBrush ───────────────────────────────────────────────────────────────
export class AetherBrush {
  constructor(drawCanvas) {
    this._canvas=drawCanvas; this._ctx=drawCanvas.getContext('2d');
    this._color=PALETTE[0].hex; this._colorName=PALETTE[0].name; this._lineWidth=8;

    // Stroke recognition
    this._rawPoints=[]; this._wasDrawing=false; this._drawGrace=0;
    this._postDrawLock=0;  // frames to block crush after last draw stroke

    // Gesture state
    this._wasPinching=false;
    this._prevGesture='idle';

    // Shapes and interaction
    this._shapes=[]; this._grabbed=null;
    this._grabFrames=0;       // frames held in grab — gating crush
    this._crushCooldown=0;    // frames to block crush after release
    this._crushFrames=0;      // consecutive confirmed-crush frames (dwell gate)

    // Sparkle trail (while drawing)
    this._trail=[];

    // Guard: frames since last confirmed grab — blocks accidental grab→crush
    this._grabEndTimer = 0;
    // Guard: crush is blocked until user confirms an open-palm after each draw stroke
    this._hadGrabAfterDraw = true;  // true initially (no draw yet, allow crush on existing shapes)

    // OCR: raw stroke buffer (ALL strokes, regardless of shape classification)
    this._rawStrokeBuffer=[];  // always populated on every stroke finalize
    this._pendingStrokes=[];   // freehand/line shapes tagged for OCR visual clear

    // Effect particles
    this._particles=[];

    // Erase flash (clear button animation only)
    this._eraseAnim=0;
    this._lastShapeType='';

    // Shape mode — 'write' = permanent ink strokes, any shape name = forced snap
    this._shapeMode='write';

    // Permanent ink strokes (write mode) — simple {points,color,lineWidth} objects
    this._inkStrokes=[];

    // Hand skeleton landmarks (from latest frame — supports multi-hand)
    this._landmarks=null;       // primary hand (21 pts)
    this._allLandmarks=null;    // all hands (array of 21-pt arrays)

    // Callbacks
    this.onShatter=null; this.onShapeSnapped=null;
    this.onOCRRequest=null;  // async (canvas) => string|null
  }

  get isDrawing()     { return this._wasDrawing; }
  get lastShapeType() { return this._lastShapeType; }
  get colorName()     { return this._colorName; }
  get lineWidth()     { return this._lineWidth; }

  // ── Public: trigger a clap/crush from outside (frontend detector or keyboard) ─
  triggerClap() {
    if (this._crushCooldown > 0 || this._postDrawLock > 0) return;
    const tgt = this._grabbed ?? this._nearestShape(null, null);
    if (!tgt) return;
    if (this._grabbed) this._grabbed = null;
    this._shatter(tgt);
    this._crushCooldown = 55;
    if (this.onShatter) this.onShatter();
  }

  setColor(hex,name)  { this._color=hex; this._colorName=name||hex; }
  setLineWidth(w)     { this._lineWidth=Math.max(2,Math.min(40,w)); }
  setShapeMode(type)  { this._shapeMode = type; }
  get shapeMode()     { return this._shapeMode; }

  clear() {
    this._shapes=[]; this._trail=[]; this._particles=[];
    this._grabbed=null; this._rawPoints=[];
    this._pendingStrokes=[]; this._rawStrokeBuffer=[];
    this._inkStrokes=[];
    this._eraseAnim=0;
    this._ctx.clearRect(0,0,this._canvas.width,this._canvas.height);
  }

  save() {
    try {
      const a=document.createElement('a');
      a.download=`lens-draw-${Date.now()}.png`;
      a.href=this._canvas.toDataURL('image/png'); a.click();
    } catch(_){}
  }

  // ── Per-frame update ────────────────────────────────────────────────────────
  update(dt, frame) {
    if (!frame) return;
    const gesture=frame.gesture??'idle';
    const tip=frame.index_tip, palm=frame.landmarks?.[9];  // lm[9]=palm centre (mid-MCP), not wrist
    const hasHand=Array.isArray(frame.landmarks)&&frame.landmarks.length>=21;
    const W=this._canvas.width, H=this._canvas.height;

    const tx=tip?(1-tip[0])*W:null, ty=tip?tip[1]*H:null;
    const px=palm?(1-palm[0])*W:null, py=palm?palm[1]*H:null;

    // ── Post-draw lockout countdown ───────────────────────────────────────
    if (this._postDrawLock > 0) this._postDrawLock--;

    // ── Grab-end timer: decays for 40 frames after any grab frame ends ────
    // Blocks accidental grab→idle→crush transitions even when crushCooldown
    // has expired (e.g. user held a shape for >35 frames then lost grab briefly)
    if (gesture === 'grab') {
      this._grabEndTimer = 40;
      this._hadGrabAfterDraw = true;  // open palm seen — crush unlocked
    } else if (this._grabEndTimer > 0) {
      this._grabEndTimer--;
    }

    // ── DRAW with grace-period ────────────────────────────────────────────
    const isDrawNow=gesture==='draw'&&hasHand&&tx!==null;
    if (isDrawNow) {
      this._drawGrace=DRAW_GRACE; this._wasDrawing=true;
      this._postDrawLock=22;  // refresh every draw frame — resets after ~730ms idle
      this._addPoint(tx,ty);
      if (this._shapeMode !== 'write' && Math.random()<.55) this._emitTrail(tx,ty);
    } else if (this._wasDrawing) {
      this._drawGrace--;
      if (this._drawGrace<=0) {
        this._wasDrawing=false;
        this._finalizeStroke();
        // Hold block after stroke finalises — hand needs time to fully relax
        // before crush or pinch-OCR can fire (prevents silent shape deletion).
        this._postDrawLock = Math.max(this._postDrawLock, 65);
        // Require open-palm confirmation before crush can fire again
        this._hadGrabAfterDraw = false;
      }
    }

    // ── PINCH → OCR ───────────────────────────────────────────────────────
    // Blocked while _postDrawLock is active — prevents hand-relaxation after
    // drawing or grab-release from accidentally triggering OCR & wiping shapes.
    if (gesture==='pinch' && this._postDrawLock === 0) {
      if (!this._wasPinching) { this._wasPinching=true; this._onPinch(tx,ty); }
    } else if (gesture !== 'pinch') {
      this._wasPinching = false;
    }

    // ── Track grab duration + crush cooldown ─────────────────────────────
    if (this._crushCooldown > 0) this._crushCooldown--;
    if (this._grabbed && gesture === 'grab') {
      this._grabFrames++;
    } else if (this._prevGesture === 'grab' && gesture !== 'grab') {
      // Left grab — ALWAYS block crush and pinch for a moment, regardless of
      // what the next gesture is (covers the grab → crush accidental case).
      this._grabFrames = 0;
      this._crushCooldown = Math.max(this._crushCooldown, 35);
      this._postDrawLock  = Math.max(this._postDrawLock,  35);
    }
    this._prevGesture    = gesture;
    this._landmarks      = frame.landmarks ?? null;
    this._allLandmarks   = frame.all_landmarks ?? null;

    // ── Crush dwell counter — must hold fist for 15 render frames (~250ms) ──
    // This prevents the natural gripping motion (open→close hand to grab a shape)
    // from being misread as a crush and instantly destroying the shape.
    if (gesture === 'crush') { this._crushFrames++; } else { this._crushFrames = 0; }

    // ── GRAB / CRUSH ─────────────────────────────────────────────────────
    if (!this._wasDrawing) {
      if (gesture==='grab'&&px!==null) {
        if (!this._grabbed) {
          let best=null,bestD=Infinity;
          for (const s of this._shapes) {
            const dd=D(px,py,s.cx(),s.cy());
            if (s.hitTest(px,py)&&dd<bestD) { best=s; bestD=dd; }
          }
          for (const s of this._inkStrokes) {
            const dd=D(px,py,s.cx(),s.cy());
            if (s.hitTest(px,py)&&dd<bestD) { best=s; bestD=dd; }
          }
          if (best) { this._grabbed=best; best.startGrab(px,py); this._grabFrames=0; }
        } else { this._grabbed.moveTo(px,py); }
      } else if (gesture==='crush'
                 && this._crushFrames >= 4           // ← hold fist ~65ms (prevents grip flicker)
                 && this._crushCooldown === 0
                 && this._postDrawLock === 0
                 && this._grabEndTimer  === 0        // ← blocked after grab ends
                 && this._hadGrabAfterDraw) {       // ← require open-palm after draw
        // Grabbed shape: crush it directly.
        // Free fist: only crush a shape that is within reach — prevents destroying
        // shapes across the screen by waving a fist nowhere near them.
        const tgt = this._grabbed ?? this._nearestShapeInRange(px, py);
        if (tgt) {
          if (this._grabbed) { this._grabbed=null; }
          this._shatter(tgt);
          this._crushCooldown = 55;
        }
      } else if (gesture!=='grab' && gesture!=='crush') {
        if (this._grabbed) { this._grabbed.release(); this._grabbed=null; }
      }
    }

    // ── Hover glow ────────────────────────────────────────────────────────
    if (!this._wasDrawing && px!==null && gesture!=='grab' && gesture!=='crush') {
      for (const s of this._shapes) {
        const dd=D(px,py,s.cx(),s.cy()), gr=s.grabRadius()*1.3;
        const target=dd<gr?Math.max(0,1-dd/gr):0;
        s._hoverGlow+=(target-s._hoverGlow)*Math.min(1,dt*8);
      }
    }

    // ── Magnetic repulsion — palm field pushes solidified shapes away ─────
    if (px !== null && !this._wasDrawing) {
      for (const s of this._shapes) {
        if (s.grabbed) continue;
        const scx = s.cx(), scy = s.cy();
        const dist = D(px, py, scx, scy);
        if (dist > 0 && dist < 100) {
          const force = ((100 - dist) / 100) * 0.6;
          s.vx += (scx - px) / dist * force;
          s.vy += (scy - py) / dist * force;
        }
      }
    }

    // ── Tick ──────────────────────────────────────────────────────────────
    this._tickTrail(dt);
    for (const s of this._shapes) {
      s._tickDrift();
      if (s._snapAnim>0) s._snapAnim=Math.max(0,s._snapAnim-dt*2.5);
    }
    this._tickParticles(dt);
    if (this._eraseAnim>0) this._eraseAnim=Math.max(0,this._eraseAnim-dt*3.5);

    this._redraw(tx,ty,gesture);
  }

  // ── Drawing internals ───────────────────────────────────────────────────────
  _addPoint(x,y) {
    const pts=this._rawPoints;
    if (pts.length > 0) {
      const last = pts[pts.length-1];
      const d = D(x,y,last.x,last.y);
      // Skip sub-pixel jitter (min 3px for performance — fewer points = less lag)
      if (d < 3) return;
      // Jump detection: finger teleported (hand re-detected glitch).
      // Discard the buffered stroke silently — no shape spawned, no stretch line.
      if (d > JUMP_THRESH) {
        this._rawPoints = [{x,y}];
        this._drawGrace = DRAW_GRACE;
        return;
      }
    }
    pts.push({x,y});
    if (pts.length > 500) pts.shift();  // cap at 500 pts — was 2000, caused render lag
  }

  _emitTrail(x,y) {
    this._trail.push({
      x:x+(Math.random()-.5)*10, y:y+(Math.random()-.5)*10,
      vx:(Math.random()-.5)*.9, vy:(Math.random()-.5)*.9-.35,
      life:.9, r:Math.random()*2.5+.8, color:this._color,
    });
    if (this._trail.length>90) this._trail.shift();
  }

  _tickTrail(dt) {
    for (const p of this._trail) { p.x+=p.vx; p.y+=p.vy; p.life-=dt*4.5; }
    this._trail=this._trail.filter(p=>p.life>0);
  }

  // Build a shape of a specific type using geometry derived from the drawn stroke.
  _buildForcedShape(type, cx, cy, r, bb) {
    switch (type) {
      case 'sphere': return { type:'sphere', cx, cy, r, bb };
      case 'cone': {
        const v = [{x:cx, y:cy-r}, {x:cx+r*.866, y:cy+r*.5}, {x:cx-r*.866, y:cy+r*.5}];
        return { type:'cone', vertices:v, cx, cy, bb };
      }
      case 'cube': {
        const v = [{x:bb.x0,y:bb.y0},{x:bb.x1,y:bb.y0},{x:bb.x1,y:bb.y1},{x:bb.x0,y:bb.y1}];
        return { type:'cube', vertices:v, cx, cy, bb };
      }
      case 'star':    return { type:'star',    cx, cy, r, bb };
      case 'heart':   return { type:'heart',   cx, cy, r, bb };
      case 'ball':    return { type:'ball',    cx, cy, r, bb };
      case 'diamond': return { type:'diamond', cx, cy, r, bb };
      case 'moon':    return { type:'moon',    cx, cy, r, bb };
      default:        return null;
    }
  }

  _finalizeStroke() {
    const raw=this._rawPoints.slice(); this._rawPoints=[];
    if (raw.length<8) return;

    // ── WRITE MODE: store raw ink, skip all classification ────────────────────
    // No smoothing passes, no RDP, no ShapeObject — minimal CPU cost.
    // Points go to OCR buffer so pinch-OCR can still recognise handwriting.
    if (this._shapeMode === 'write') {
      this._inkStrokes.push(new InkStroke(raw, this._color, this._lineWidth));
      this._rawStrokeBuffer.push({ points:raw.slice() });
      if (this._rawStrokeBuffer.length>30) this._rawStrokeBuffer.shift();
      return;
    }

    // ── SHAPE MODE: 3-pass smooth → classify → force selected type ───────────
    const pts = raw.length > 16 ? _smoothPts(_smoothPts(_smoothPts(raw))) : raw;
    let shape = classifyPath(pts); if (!shape) return;

    const c = centroid(pts), bb = bbox(pts);
    const r = Math.max(bb.w, bb.h) / 2;
    const forced = this._buildForcedShape(this._shapeMode, c.x, c.y, r, bb);
    if (forced) shape = forced;

    this._lastShapeType=shape.type;
    const obj=new ShapeObject(shape,this._color,this._lineWidth);

    this._rawStrokeBuffer.push({points:pts.slice()});
    if (this._rawStrokeBuffer.length>30) this._rawStrokeBuffer.shift();

    this._shapes.push(obj);
    this._burst(shape.cx,shape.cy,this._color,16);
    if (this.onShapeSnapped) this.onShapeSnapped(shape.type);
  }

  // ── OCR / magic-word engine ─────────────────────────────────────────────────
  _onPinch(tx,ty) {
    // Need at least one stroke and OCR handler wired
    if (!this._rawStrokeBuffer.length || !this.onOCRRequest) return;
    const cx=tx??this._canvas.width/2, cy=ty??this._canvas.height/2;

    // Build OCR canvas from ALL recent raw strokes (captures every letter regardless of shape type)
    const ocrCanvas=this._buildOCRCanvas(this._rawStrokeBuffer);

    // Clear OCR buffer — shapes stay visible until crushed
    this._rawStrokeBuffer=[];
    this._pendingStrokes=[];

    if (ocrCanvas) {
      this.onOCRRequest(ocrCanvas).then(text=>{ if(text) this._applyWord(text,cx,cy); });
    }
  }

  _buildOCRCanvas(strokes) {
    let x0=Infinity,y0=Infinity,x1=-Infinity,y1=-Infinity;
    for (const st of strokes) for (const p of st.points) {
      if(p.x<x0)x0=p.x; if(p.y<y0)y0=p.y; if(p.x>x1)x1=p.x; if(p.y>y1)y1=p.y;
    }
    if (x0===Infinity) return null;
    const W=800,H=300,m=40;
    const scale=Math.min((W-m*2)/Math.max(x1-x0,1),(H-m*2)/Math.max(y1-y0,1),3.5);
    const ox=(W-(x1-x0)*scale)/2-x0*scale, oy=(H-(y1-y0)*scale)/2-y0*scale;
    const oc=document.createElement('canvas'); oc.width=W; oc.height=H;
    const c=oc.getContext('2d');
    c.fillStyle='#fff'; c.fillRect(0,0,W,H);
    c.strokeStyle='#000'; c.lineWidth=5; c.lineCap='round'; c.lineJoin='round';
    for (const st of strokes) {
      if (st.points.length<2) continue;
      c.beginPath(); c.moveTo(st.points[0].x*scale+ox,st.points[0].y*scale+oy);
      for (let i=1;i<st.points.length;i++) c.lineTo(st.points[i].x*scale+ox,st.points[i].y*scale+oy);
      c.stroke();
    }
    return oc;
  }

  _applyWord(raw,cx,cy) {
    const text=raw.toLowerCase().replace(/[^a-z ]/g,'').trim();
    if (!text) return;
    const r=Math.min(this._canvas.width,this._canvas.height)*.15;
    // Magic shape check first (circle, star, heart, etc.)
    for (const [word,type] of Object.entries(MAGIC)) {
      if (text.includes(word)) { this._spawnNamed(type,cx,cy,r); return; }
    }
    // Everything else → floating text label (names, words, etc.)
    if (text.length < 32) this._spawnText(text.toUpperCase(),cx,cy);
  }

  _spawnNamed(type,cx,cy,r) {
    const b=_bb(cx,cy,r); let s;
    switch(type) {
      case 'ball':      s={type:'ball',cx,cy,r,bb:b}; break;
      case 'star':      s={type:'star',cx,cy,r,bb:b}; break;
      case 'heart':     s={type:'heart',cx,cy,r,bb:b}; break;
      case 'diamond':   s={type:'diamond',cx,cy,r,bb:b}; break;
      case 'moon':      s={type:'moon',cx,cy,r,bb:b}; break;
      case 'circle':    s={type:'circle',cx,cy,r,bb:b}; break;
      case 'arrow':     s={type:'arrow',x1:cx-r,y1:cy,x2:cx+r,y2:cy,cx,cy,bb:_bb(cx,cy,r*.5)}; break;
      case 'triangle': {
        const v=[{x:cx,y:cy-r},{x:cx+r*.866,y:cy+r*.5},{x:cx-r*.866,y:cy+r*.5}];
        s={type:'triangle',vertices:v,cx,cy,bb:b}; break;
      }
      case 'rectangle': {
        const v=[{x:cx-r,y:cy-r*.6},{x:cx+r,y:cy-r*.6},{x:cx+r,y:cy+r*.6},{x:cx-r,y:cy+r*.6}];
        s={type:'rectangle',vertices:v,cx,cy,bb:b}; break;
      }
      default: return;
    }
    const obj=new ShapeObject(s,this._color,this._lineWidth);
    this._shapes.push(obj);
    this._burst(cx,cy,this._color,24);
    this._lastShapeType=type;
    if (this.onShapeSnapped) this.onShapeSnapped(type);
  }

  _spawnText(text,cx,cy) {
    const fs=Math.max(40,Math.min(72,this._canvas.width*.055));
    const s={type:'text',text,cx,cy,fontSize:fs,
      bb:{x0:cx-fs*text.length*.35,y0:cy-fs,x1:cx+fs*text.length*.35,y1:cy+fs,
          w:fs*text.length*.7,h:fs*2}};
    const obj=new ShapeObject(s,this._color,this._lineWidth);
    this._shapes.push(obj);
    this._burst(cx,cy,this._color,22);
    this._lastShapeType='text';
    if (this.onShapeSnapped) this.onShapeSnapped('text');
  }

  // ── Find nearest shape/ink to a point (for clap crush — no distance limit) ──
  _nearestShape(px, py) {
    const hasShapes = this._shapes.length > 0;
    const hasInk    = this._inkStrokes.length > 0;
    if (!hasShapes && !hasInk) return null;
    if (px === null || py === null) {
      if (hasShapes) return this._shapes[this._shapes.length - 1];
      return this._inkStrokes[this._inkStrokes.length - 1];
    }
    let best = null, bestD = Infinity;
    for (const s of this._shapes) {
      const dd = D(px, py, s.cx(), s.cy());
      if (dd < bestD) { best = s; bestD = dd; }
    }
    for (const s of this._inkStrokes) {
      const dd = D(px, py, s.cx(), s.cy());
      if (dd < bestD) { best = s; bestD = dd; }
    }
    return best;
  }

  // ── Find nearest shape/ink within fist reach (for single-hand crush) ────────
  _nearestShapeInRange(px, py) {
    if (px === null || py === null) return null;
    let best = null, bestD = Infinity;
    for (const s of this._shapes) {
      const dd = D(px, py, s.cx(), s.cy());
      if (dd < s.grabRadius() * 2 && dd < bestD) { best = s; bestD = dd; }
    }
    for (const s of this._inkStrokes) {
      const dd = D(px, py, s.cx(), s.cy());
      if (dd < s.grabRadius() * 2 && dd < bestD) { best = s; bestD = dd; }
    }
    return best;
  }

  // ── Effect particles ────────────────────────────────────────────────────────
  _burst(cx,cy,color,n) {
    for (let i=0;i<n;i++) {
      const a=(i/n)*Math.PI*2, sp=Math.random()*3+1;
      this._particles.push({x:cx,y:cy,vx:Math.cos(a)*sp,vy:Math.sin(a)*sp,
                             life:1.0,color,r:Math.random()*3+1.5,type:'snap'});
    }
  }

  _startErase() {
    this._eraseAnim=1.0;
    const W=this._canvas.width,H=this._canvas.height;
    for (let i=0;i<55;i++) {
      const a=Math.random()*Math.PI*2,sp=Math.random()*8+2;
      this._particles.push({x:Math.random()*W,y:Math.random()*H,
        vx:Math.cos(a)*sp,vy:Math.sin(a)*sp,life:1.0,
        color:'#ff2244',r:Math.random()*5+2,type:'erase'});
    }
    setTimeout(()=>{
      this._shapes=[]; this._trail=[]; this._grabbed=null;
      this._pendingStrokes=[];
      this._particles=this._particles.filter(p=>p.type!=='snap');
    },220);
  }

  _shatter(s) {
    // ── Ink stroke shatter — particles fly from points along the path ─────────
    if (s instanceof InkStroke) {
      const cx=s.cx(), cy=s.cy(), col=s.color;
      const pts=s.points, step=Math.max(1,Math.floor(pts.length/28));
      for (let i=0; i<pts.length; i+=step) {
        const wx=pts[i].x+s.dx, wy=pts[i].y+s.dy;
        const a=Math.atan2(wy-cy, wx-cx)+(Math.random()-.5)*1.2;
        const sp=Math.random()*9+2;
        this._particles.push({ x:wx, y:wy,
          vx:Math.cos(a)*sp, vy:Math.sin(a)*sp-2.5,
          life:1.0, color:col, r:Math.random()*3+1, type:'shatter' });
      }
      for (let i=0; i<25; i++) {
        const a=Math.random()*Math.PI*2, sp=Math.random()*10+3;
        this._particles.push({ x:cx+(Math.random()-.5)*30, y:cy+(Math.random()-.5)*20,
          vx:Math.cos(a)*sp, vy:Math.sin(a)*sp-4,
          life:1.0, color:col, r:Math.random()*3+1, type:'shatter' });
      }
      this._inkStrokes=this._inkStrokes.filter(st=>st!==s);
      if (this.onShatter) this.onShatter();
      return;
    }

    const cx=s.cx(), cy=s.cy(), r=s.grabRadius(), col=s.color;

    // ── 0. Text-specific: scatter particles across the text bounding box ─────
    if (s.shape.type === 'text') {
      const tw = (s.shape.bb?.w || 200) * 0.55;
      const th = (s.shape.bb?.h || 60)  * 0.55;
      for (let i = 0; i < 50; i++) {
        const px = cx + (Math.random() - .5) * tw * 2;
        const py = cy + (Math.random() - .5) * th * 2;
        const a  = Math.random() * Math.PI * 2;
        const sp = Math.random() * 9 + 2;
        this._particles.push({ x:px, y:py,
          vx:Math.cos(a)*sp, vy:Math.sin(a)*sp - 3,
          life:1.0, color:col, r:Math.random()*3.5+0.8, type:'shatter' });
      }
    }

    // ── 1. Plexus dots fly outward from their actual world positions ─────────
    // This makes the constellation visibly explode rather than a generic burst.
    const plexPts = s._plexusPts.length > 0 ? s._plexusPts : [];
    for (const p of plexPts) {
      const wx = cx + p.lx + p.dox;
      const wy = cy + p.ly + p.doy;
      const angle = Math.atan2(wy - cy, wx - cx) + (Math.random() - .5) * 0.9;
      const sp    = Math.random() * 10 + 3;
      this._particles.push({
        x: wx, y: wy,
        vx: Math.cos(angle) * sp, vy: Math.sin(angle) * sp - 3.5,
        life: 1.0, color: col, r: Math.random() * 3 + 1, type: 'shatter',
      });
    }

    // ── 2. Central violent burst — fast shards radiating outward ─────────────
    for (let i = 0; i < 55; i++) {
      const a  = (i / 55) * Math.PI * 2 + Math.random() * 0.5;
      const sp = Math.random() * 13 + 4;
      this._particles.push({
        x: cx + (Math.random() - .5) * r * .35,
        y: cy + (Math.random() - .5) * r * .35,
        vx: Math.cos(a) * sp, vy: Math.sin(a) * sp - 5,
        life: 1.0, color: col, r: Math.random() * 4.5 + 1.5, type: 'shatter',
      });
    }

    // ── 3. Fine glitter spray — tiny bright specks ────────────────────────────
    for (let i = 0; i < 30; i++) {
      const a  = Math.random() * Math.PI * 2;
      const sp = Math.random() * 6 + 1;
      this._particles.push({
        x: cx + (Math.random() - .5) * r * .5,
        y: cy + (Math.random() - .5) * r * .5,
        vx: Math.cos(a) * sp, vy: Math.sin(a) * sp - 2,
        life: 1.0, color: '#ffffff', r: Math.random() * 1.8 + 0.5, type: 'shatter',
      });
    }

    this._shapes = this._shapes.filter(sh => sh !== s);
    if (this.onShatter) this.onShatter();
  }

  _tickParticles(dt) {
    for (const p of this._particles) {
      p.x += p.vx * 2;
      p.y += p.vy * 2;
      if (p.type === 'shatter') {
        p.vy  += 0.38;   // gravity — pieces arc downward
        p.vx  *= 0.97;   // air resistance
        p.vy  *= 0.97;
        p.life -= dt * 0.85; // slow fade so they travel far before disappearing
      } else {
        p.life -= dt * (p.type === 'snap' ? 2.5 : 1.1);
      }
    }
    this._particles = this._particles.filter(p => p.life > 0);
  }

  // ── Ink stroke renderer (write mode) ─────────────────────────────────────
  // Renders stored handwriting as smooth quadratic-bezier paths.
  // One ctx.stroke() per stroke is unavoidable (different colors/widths) but
  // quadratic bezier is far cheaper than re-running smoothing passes every frame.
  _drawInkStrokes(ctx) {
    if (!this._inkStrokes.length) return;
    ctx.lineCap='round'; ctx.lineJoin='round';
    for (const stroke of this._inkStrokes) {
      const pts=stroke.points;
      if (pts.length<2) continue;
      ctx.save();
      ctx.translate(stroke.dx, stroke.dy);
      ctx.beginPath();
      ctx.strokeStyle=stroke.color;
      ctx.lineWidth=stroke.lineWidth;
      ctx.shadowColor=stroke.color;
      ctx.shadowBlur=stroke.lineWidth*1.4;
      ctx.moveTo(pts[0].x, pts[0].y);
      if (pts.length===2) {
        ctx.lineTo(pts[1].x, pts[1].y);
      } else {
        for (let i=1; i<pts.length-1; i++) {
          const mx=(pts[i].x+pts[i+1].x)*0.5;
          const my=(pts[i].y+pts[i+1].y)*0.5;
          ctx.quadraticCurveTo(pts[i].x, pts[i].y, mx, my);
        }
        ctx.lineTo(pts[pts.length-1].x, pts[pts.length-1].y);
      }
      ctx.stroke();
      ctx.restore();
    }
    ctx.shadowBlur=0;
  }

  // ── Pseudo-shadows — blurry ellipse on the floor plane ────────────────────
  // Shadow size and opacity scale inversely with altitude (distance above floor).
  // The floor sits at 92% of canvas height; shapes near the top cast faint,
  // small shadows while shapes near the floor cast large, opaque ones.
  _drawShadows(ctx) {
    const H      = this._canvas.height;
    const FLOOR  = H * 0.92;
    const MAX_ALT = H * 0.80;

    for (const s of this._shapes) {
      const alt     = Math.max(0, FLOOR - s.cy());
      const t       = Math.min(1, alt / MAX_ALT);   // 0 = on floor, 1 = at top
      const opacity = 0.55 * (1 - t * 0.88);        // 0.55 → ~0.07 as shape rises
      if (opacity < 0.03) continue;

      const r  = s.grabRadius();
      const rx = r * (0.55 + 0.45 * (1 - t));       // wider when closer to floor
      const ry = rx * 0.22;                           // flat ellipse → perspective depth

      ctx.save();
      ctx.globalAlpha = opacity;
      ctx.translate(s.cx(), FLOOR);
      ctx.scale(1, ry / rx);                          // squish circle into ellipse
      const grad = ctx.createRadialGradient(0, 0, 0, 0, 0, rx);
      grad.addColorStop(0,   'rgba(0,0,0,0.80)');
      grad.addColorStop(0.45,'rgba(0,0,0,0.35)');
      grad.addColorStop(1,   'rgba(0,0,0,0)');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(0, 0, rx, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }

  // ── Full canvas render ──────────────────────────────────────────────────────
  _redraw(tx,ty,gesture) {
    const ctx=this._ctx;
    ctx.clearRect(0,0,this._canvas.width,this._canvas.height);

    // ── Shadows drawn first — appear beneath all shapes ─────────────────────
    this._drawShadows(ctx);

    // ── Ink strokes (write mode) — rendered before shapes ────────────────────
    this._drawInkStrokes(ctx);

    // ── 0. Solid rendering for non-plexus shapes ─────────────────────────────
    for (const s of this._shapes) {
      if (!PLEXUS_SHAPES.has(s.shape.type) && s.shape.type !== 'text') {
        this._drawSolidShape(ctx, s);
      }
    }

    // ── 1. Collect plexus world-space points (circle/rect/tri/star/heart only) ─
    const allPts=[];
    for (const s of this._shapes) {
      if (!PLEXUS_SHAPES.has(s.shape.type)) continue;
      const wcx=s.cx(), wcy=s.cy();
      const boost=1+s._snapAnim*2.0;
      for (const p of s._plexusPts) {
        allPts.push({x:wcx+p.lx+p.dox, y:wcy+p.ly+p.doy,
                     color:s.color, r:2.8*boost, grabbed:s.grabbed});
      }
    }

    // ── 2. Constellation lines — all segments batched into ONE stroke call ──
    // Previously each line had its own ctx.stroke() — with N shapes × 60pts
    // that was O(n²) GPU flushes per frame. Now: one path, one stroke.
    ctx.lineCap='round'; ctx.shadowBlur=0;
    if (allPts.length > 1) {
      const D2 = PLEXUS_DIST * PLEXUS_DIST;
      ctx.beginPath();
      ctx.strokeStyle = 'rgba(80,220,255,0.50)';
      ctx.lineWidth   = 1.5;
      for (let i=0;i<allPts.length;i++) {
        const pi=allPts[i];
        for (let j=i+1;j<allPts.length;j++) {
          const pj=allPts[j];
          const dx=pj.x-pi.x, dy=pj.y-pi.y;
          if (Math.abs(dx)>PLEXUS_DIST||Math.abs(dy)>PLEXUS_DIST) continue;
          if (dx*dx+dy*dy>=D2) continue;
          ctx.moveTo(pi.x,pi.y); ctx.lineTo(pj.x,pj.y);
        }
      }
      ctx.stroke();
    }

    // ── 3. Star dots — batched by color to minimise fill/shadowBlur switches ─
    ctx.globalAlpha = 0.95;
    let _lastDotColor = null;
    for (const p of allPts) {
      if (p.color !== _lastDotColor) {
        if (_lastDotColor !== null) ctx.fill();
        ctx.fillStyle   = p.color;
        ctx.shadowColor = p.color;
        ctx.shadowBlur  = 28;
        ctx.beginPath();
        _lastDotColor = p.color;
      }
      ctx.moveTo(p.x + p.r, p.y);
      ctx.arc(p.x, p.y, p.r, 0, Math.PI*2);
    }
    if (_lastDotColor !== null) ctx.fill();
    ctx.globalAlpha=1; ctx.shadowBlur=0;

    // ── 4. Text labels rendered ON TOP of their plexus halo ─────────────────
    for (const s of this._shapes) {
      if (s.shape.type!=='text') continue;
      ctx.save(); ctx.translate(s.dx,s.dy);
      const {cx,cy,text,fontSize}=s.shape;
      const eg=s._snapAnim*5+s._hoverGlow*3;
      ctx.font=`bold ${fontSize}px 'Courier New',monospace`;
      ctx.textAlign='center'; ctx.textBaseline='middle';
      ctx.shadowColor=s.color; ctx.shadowBlur=fontSize*.55+eg*10;
      ctx.fillStyle=s.color; ctx.fillText(text,cx,cy);
      ctx.restore();
    }

    // ── 5. Sparkle trail (while drawing) ─────────────────────────────────────
    for (const p of this._trail) {
      ctx.globalAlpha=Math.max(0,p.life*.8);
      ctx.fillStyle=p.color; ctx.shadowColor=p.color; ctx.shadowBlur=p.r*5;
      ctx.beginPath(); ctx.arc(p.x,p.y,p.r,0,Math.PI*2); ctx.fill();
    }
    ctx.globalAlpha=1; ctx.shadowBlur=0;

    // ── 6. Live solid stroke — Catmull-Rom spline, lag-free ──────────────────
    // Only smooth the most recent window for speed; older segments are stable.
    const raw=this._rawPoints;
    if (raw.length>=2) {
      // Smooth a small trailing window only — rest of path is already stable
      const TAIL=Math.min(raw.length, 12);
      const stableEnd=raw.length-TAIL;
      // Build smoothed array: stable pts as-is, smoothed tail
      const pts = stableEnd > 0
        ? raw.slice(0, stableEnd).concat(_smoothPts(raw.slice(stableEnd-1)))
        : _smoothPts(raw);

      ctx.beginPath();
      ctx.strokeStyle=this._color; ctx.lineWidth=this._lineWidth;
      ctx.lineCap='round'; ctx.lineJoin='round';
      ctx.shadowColor=this._color; ctx.shadowBlur=this._lineWidth*1.8;
      ctx.moveTo(pts[0].x, pts[0].y);
      if (pts.length===2) {
        ctx.lineTo(pts[1].x, pts[1].y);
      } else {
        for (let i=0; i<pts.length-1; i++) {
          const p0=pts[Math.max(0,i-1)];
          const p1=pts[i];
          const p2=pts[i+1];
          const p3=pts[Math.min(pts.length-1,i+2)];
          const cp1x=p1.x+(p2.x-p0.x)/6;
          const cp1y=p1.y+(p2.y-p0.y)/6;
          const cp2x=p2.x-(p3.x-p1.x)/6;
          const cp2y=p2.y-(p3.y-p1.y)/6;
          ctx.bezierCurveTo(cp1x,cp1y,cp2x,cp2y,p2.x,p2.y);
        }
      }
      ctx.stroke(); ctx.shadowBlur=0;
    }

    // ── 7. Grab rings ─────────────────────────────────────────────────────────
    for (const s of this._shapes) {
      if (!(s.grabbed||s._hoverGlow>.15)) continue;
      ctx.save(); ctx.translate(s.dx,s.dy);
      const alpha=s.grabbed?.6:s._hoverGlow*.45;
      ctx.shadowBlur=0; ctx.strokeStyle=`rgba(255,255,255,${alpha})`;
      ctx.lineWidth=1.5; ctx.setLineDash([6,4]);
      ctx.lineDashOffset=-(performance.now()/250)*4;
      ctx.beginPath(); ctx.arc(s.shape.cx,s.shape.cy,s.grabRadius()-12,0,Math.PI*2);
      ctx.stroke(); ctx.setLineDash([]); ctx.restore();
    }
    // Dashed bounding-rect ring for grabbed ink strokes
    for (const s of this._inkStrokes) {
      if (!s.grabbed) continue;
      const pad=14, off=-(performance.now()/250)*4;
      ctx.save(); ctx.translate(s.dx, s.dy);
      ctx.shadowBlur=0; ctx.strokeStyle='rgba(255,255,255,0.60)';
      ctx.lineWidth=1.5; ctx.setLineDash([6,4]); ctx.lineDashOffset=off;
      ctx.beginPath();
      ctx.rect(s._x0-pad, s._y0-pad, (s._x1-s._x0)+pad*2, (s._y1-s._y0)+pad*2);
      ctx.stroke(); ctx.setLineDash([]); ctx.restore();
    }

    // ── 8. Snap / shatter / erase effect particles ────────────────────────────
    for (const p of this._particles) {
      ctx.globalAlpha = Math.max(0, p.life);
      ctx.fillStyle   = p.color;
      ctx.shadowColor = p.color;
      // Shatter fragments glow harder so they're visible against dark background
      ctx.shadowBlur  = p.type === 'shatter' ? p.r * 8 : p.r * 4;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1; ctx.shadowBlur = 0;

    // ── 9. Erase flash overlay ────────────────────────────────────────────────
    if (this._eraseAnim>0) {
      ctx.globalAlpha=this._eraseAnim**2*.48;
      ctx.fillStyle='#ff1144';
      ctx.fillRect(0,0,this._canvas.width,this._canvas.height);
      ctx.globalAlpha=1;
    }

    // ── 10. MediaPipe hand skeleton overlay ──────────────────────────────────
    this._drawHandSkeleton(ctx);
  }

  // ── Solid shape renderer (for non-plexus shapes) ───────────────────────────
  _drawSolidShape(ctx, s) {
    const sh = s.shape;
    const boost = 1 + s._snapAnim * 1.5;
    const glow  = (s.lineWidth || 3) * 2.5 + s._hoverGlow * 10;

    ctx.save();
    ctx.translate(s.dx, s.dy);
    ctx.strokeStyle = s.color;
    ctx.lineWidth   = (s.lineWidth || 3) * boost;
    ctx.lineCap     = 'round';
    ctx.lineJoin    = 'round';
    ctx.shadowColor = s.color;
    ctx.shadowBlur  = glow * boost;
    ctx.globalAlpha = 0.92;

    switch (sh.type) {
      case 'ball': {
        const g = ctx.createRadialGradient(sh.cx,sh.cy,0, sh.cx,sh.cy,sh.r);
        g.addColorStop(0,   s.color + 'cc');
        g.addColorStop(0.6, s.color + '55');
        g.addColorStop(1,   s.color + '11');
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(sh.cx, sh.cy, sh.r, 0, Math.PI*2);
        ctx.fill();
        ctx.strokeStyle = s.color; ctx.lineWidth = 2.5;
        ctx.stroke();
        break;
      }
      case 'diamond': {
        const {cx,cy,r} = sh;
        ctx.fillStyle = s.color + '22';
        ctx.beginPath();
        ctx.moveTo(cx, cy-r);
        ctx.lineTo(cx+r*.65, cy);
        ctx.lineTo(cx, cy+r);
        ctx.lineTo(cx-r*.65, cy);
        ctx.closePath();
        ctx.fill(); ctx.stroke();
        break;
      }
      case 'moon': {
        const {cx,cy,r} = sh;
        ctx.beginPath();
        ctx.arc(cx, cy, r, -Math.PI*.75, Math.PI*.75);
        ctx.stroke();
        // inner cutout arc for crescent look
        ctx.beginPath();
        ctx.arc(cx+r*.42, cy, r*.72, Math.PI*.72, -Math.PI*.72, true);
        ctx.stroke();
        break;
      }
      case 'arrow': {
        const {x1,y1,x2,y2} = sh;
        const ang = Math.atan2(y2-y1, x2-x1);
        const hs  = 20;
        ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke();
        ctx.fillStyle = s.color;
        ctx.beginPath();
        ctx.moveTo(x2, y2);
        ctx.lineTo(x2 - hs*Math.cos(ang-.4), y2 - hs*Math.sin(ang-.4));
        ctx.lineTo(x2 - hs*Math.cos(ang+.4), y2 - hs*Math.sin(ang+.4));
        ctx.closePath();
        ctx.fill(); ctx.stroke();
        break;
      }
      case 'line': {
        ctx.beginPath();
        ctx.moveTo(sh.x1, sh.y1); ctx.lineTo(sh.x2, sh.y2);
        ctx.stroke();
        break;
      }
      case 'freehand': {
        const rawp = sh.points;
        if (!rawp || rawp.length < 2) break;
        const pts = s._smoothedPts || _smoothPts(rawp);  // use cached if available
        ctx.beginPath();
        ctx.moveTo(pts[0].x, pts[0].y);
        if (pts.length === 2) {
          ctx.lineTo(pts[1].x, pts[1].y);
        } else {
          for (let i=0; i<pts.length-1; i++) {
            const p0=pts[Math.max(0,i-1)], p1=pts[i];
            const p2=pts[i+1], p3=pts[Math.min(pts.length-1,i+2)];
            ctx.bezierCurveTo(
              p1.x+(p2.x-p0.x)/6, p1.y+(p2.y-p0.y)/6,
              p2.x-(p3.x-p1.x)/6, p2.y-(p3.y-p1.y)/6,
              p2.x, p2.y
            );
          }
        }
        ctx.stroke();
        break;
      }
    }

    ctx.restore();
    ctx.shadowBlur  = 0;
    ctx.globalAlpha = 1;
  }

  // ── MediaPipe hand skeleton (supports 1 or 2 hands) ───────────────────────
  _drawHandSkeleton(ctx) {
    // Build list of hands to draw: prefer all_landmarks (multi-hand), fall back to primary
    const hands = (this._allLandmarks && this._allLandmarks.length > 0)
      ? this._allLandmarks
      : (this._landmarks && this._landmarks.length >= 21 ? [this._landmarks] : []);
    if (!hands.length) return;

    const W = this._canvas.width, H = this._canvas.height;
    const TIPS = new Set([4, 8, 12, 16, 20]);

    ctx.save();
    ctx.lineCap = 'round';

    for (const lm of hands) {
      if (lm.length < 21) continue;
      const sx = i => (1 - lm[i][0]) * W;   // mirror X to match drawing canvas
      const sy = i => lm[i][1] * H;

      // Skeleton lines — batched into one stroke call
      ctx.strokeStyle = 'rgba(255,255,255,0.15)';
      ctx.lineWidth   = 1.2;
      ctx.shadowBlur  = 0;
      ctx.beginPath();
      for (const [a, b] of HAND_CONNECTIONS) {
        ctx.moveTo(sx(a), sy(a));
        ctx.lineTo(sx(b), sy(b));
      }
      ctx.stroke();

      // Joint dots — fingertips slightly more visible, knuckles minimal
      for (let i = 0; i < 21; i++) {
        const tip = TIPS.has(i);
        ctx.beginPath();
        ctx.arc(sx(i), sy(i), tip ? 4 : 2, 0, Math.PI*2);
        ctx.fillStyle   = tip ? 'rgba(255,255,255,0.65)' : 'rgba(255,255,255,0.25)';
        ctx.shadowColor = tip ? 'rgba(255,255,255,0.5)' : 'transparent';
        ctx.shadowBlur  = tip ? 6 : 0;
        ctx.fill();
      }
    }

    ctx.restore();
    ctx.shadowBlur = 0;
  }

  dispose() {}
}

// ── Helpers ───────────────────────────────────────────────────────────────────
function _bb(cx,cy,r) { return {x0:cx-r,y0:cy-r,x1:cx+r,y1:cy+r,w:r*2,h:r*2}; }
