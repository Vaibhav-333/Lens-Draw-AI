import * as CANNON from 'cannon-es';

// Normalised landmark coords → world-space mapping
// Landmarks arrive in [0,1] screen space; we map to a [-1.75, 1.75] × [-1, 1] world window.
const LM_TO_WORLD_X =  3.5;
const LM_TO_WORLD_Y = -2.0;
const LM_TO_WORLD_Z = -2.0;

// Fingertip landmark indices (thumb, index, middle, ring, pinky)
const FINGERTIP_IDX = [4, 8, 12, 16, 20];

function lmToWorld(lm) {
  return new CANNON.Vec3(
    (lm[0] - 0.5) * LM_TO_WORLD_X,
    (lm[1] - 0.5) * LM_TO_WORLD_Y,
     lm[2]        * LM_TO_WORLD_Z,
  );
}

export class AetherPhysics {
  constructor() {
    this.world = new CANNON.World({ gravity: new CANNON.Vec3(0, -4.5, 0) });
    this.world.broadphase = new CANNON.SAPBroadphase(this.world);
    this.world.allowSleep = true;

    // Contact material for bouncy shards
    const shardMat = new CANNON.Material('shard');
    const floorMat = new CANNON.Material('floor');
    const contact = new CANNON.ContactMaterial(shardMat, floorMat, {
      restitution: 0.55,
      friction: 0.3,
    });
    this.world.addContactMaterial(contact);
    this._shardMat = shardMat;

    // Static floor plane at y = -1.2
    const floorBody = new CANNON.Body({ mass: 0, material: floorMat });
    floorBody.addShape(new CANNON.Plane());
    floorBody.quaternion.setFromEuler(-Math.PI / 2, 0, 0);
    floorBody.position.set(0, -1.2, 0);
    this.world.addBody(floorBody);

    // 5 kinematic fingertip colliders (mass=0 so they don't fall)
    this._fingertips = FINGERTIP_IDX.map(() => {
      const body = new CANNON.Body({ mass: 0, shape: new CANNON.Sphere(0.04) });
      body.collisionFilterGroup = 2;
      body.collisionFilterMask  = 1;
      this.world.addBody(body);
      return body;
    });

    // Active solidified tube body (there can only be one at a time in this demo)
    this._tubeBody = null;

    // Shard bodies: [{body, spawnTime}]
    this._shards = [];

    // Palm height tracking for lift detection
    this._prevPalmY = 0;
  }

  // Called every frame — moves kinematic fingertip colliders
  updateFingertips(landmarks) {
    if (!landmarks || landmarks.length < 21) return;

    FINGERTIP_IDX.forEach((lmIdx, i) => {
      const pos = lmToWorld(landmarks[lmIdx]);
      this._fingertips[i].position.copy(pos);
      this._fingertips[i].velocity.set(0, 0, 0);
    });

    // Track palm for lift detection
    this._prevPalmY = this._currentPalmY ?? lmToWorld(landmarks[0]).y;
    this._currentPalmY = lmToWorld(landmarks[0]).y;
  }

  // Advance the physics world
  step(dt) {
    this.world.step(1 / 60, dt, 3);
    this._checkLift();
    this._cullOldShards();
  }

  // Create a compound physics body approximating the solidified tube.
  // tubePoints: array of THREE.Vector3 (world space)
  solidify(tubePoints) {
    if (this._tubeBody) {
      this.world.removeBody(this._tubeBody);
    }

    const segments = Math.min(12, Math.max(8, Math.floor(tubePoints.length / 5)));
    const step = Math.floor(tubePoints.length / segments);

    const body = new CANNON.Body({ mass: 0.1, material: this._shardMat });
    body.collisionFilterGroup = 1;
    body.collisionFilterMask  = 2;

    for (let i = 0; i < segments; i++) {
      const pt = tubePoints[Math.min(i * step, tubePoints.length - 1)];
      const shape = new CANNON.Box(new CANNON.Vec3(0.05, 0.008, 0.05));
      body.addShape(shape, new CANNON.Vec3(pt.x, pt.y, pt.z));
    }

    // Centre the body at tube centroid so local offsets work correctly
    const centroid = tubePoints.reduce(
      (acc, p) => acc.vadd(new CANNON.Vec3(p.x, p.y, p.z)),
      new CANNON.Vec3(),
    );
    centroid.scale(1 / tubePoints.length, centroid);
    body.position.copy(centroid);

    this.world.addBody(body);
    this._tubeBody = body;
    return body;
  }

  // Explode the current tube into N shard bodies.
  // Returns array of { body, position (CANNON.Vec3) }.
  shatter(tubePoints, N = 80) {
    if (this._tubeBody) {
      this.world.removeBody(this._tubeBody);
      this._tubeBody = null;
    }

    const centroid = tubePoints.reduce(
      (acc, p) => ({ x: acc.x + p.x, y: acc.y + p.y, z: acc.z + p.z }),
      { x: 0, y: 0, z: 0 },
    );
    centroid.x /= tubePoints.length;
    centroid.y /= tubePoints.length;
    centroid.z /= tubePoints.length;

    const results = [];

    for (let i = 0; i < N; i++) {
      // Place shard at a random position along the curve
      const srcPt = tubePoints[Math.floor(Math.random() * tubePoints.length)];

      const body = new CANNON.Body({
        mass: 0.01,
        shape: new CANNON.Box(new CANNON.Vec3(0.01, 0.01, 0.01)),
        material: this._shardMat,
        linearDamping: 0.1,
        angularDamping: 0.3,
      });
      body.collisionFilterGroup = 1;
      body.collisionFilterMask  = 1;
      body.position.set(
        srcPt.x + (Math.random() - 0.5) * 0.05,
        srcPt.y + (Math.random() - 0.5) * 0.05,
        srcPt.z + (Math.random() - 0.5) * 0.05,
      );

      // Radial impulse: outward from centroid + upward bias
      const dx = body.position.x - centroid.x;
      const dy = body.position.y - centroid.y;
      const dz = body.position.z - centroid.z;
      const len = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1;
      const mag = 2.5 + Math.random() * 3.0;

      body.applyImpulse(
        new CANNON.Vec3(
          (dx / len) * mag,
          (dy / len) * mag + 0.4 * mag,
          (dz / len) * mag,
        ),
        body.position,
      );
      body.angularVelocity.set(
        (Math.random() - 0.5) * 20,
        (Math.random() - 0.5) * 20,
        (Math.random() - 0.5) * 20,
      );

      this.world.addBody(body);
      this._shards.push({ body, spawnTime: performance.now() });
      results.push({ body, position: body.position });
    }

    return results;
  }

  _checkLift() {
    if (!this._currentPalmY) return;

    // Hand is rising (y increases in world when landmark y decreases)
    const isRising = this._currentPalmY > this._prevPalmY + 0.001;
    if (!isRising) return;

    const palm = new CANNON.Vec3(0, this._currentPalmY, 0);

    for (const { body } of this._shards) {
      const dist = body.position.distanceTo(palm);
      if (dist < 0.15) {
        body.applyForce(new CANNON.Vec3(0, 6.0, 0), body.position);
      }
    }
  }

  _cullOldShards() {
    const now = performance.now();
    this._shards = this._shards.filter(({ body, spawnTime }) => {
      if (now - spawnTime > 2000) {
        this.world.removeBody(body);
        return false;
      }
      return true;
    });
  }

  // Sync a THREE.Object3D's position/rotation from a CANNON body.
  // Call per-shard in the game loop.
  static syncMesh(mesh, body) {
    mesh.position.copy(body.position);
    mesh.quaternion.copy(body.quaternion);
  }

  get shards() { return this._shards; }

  dispose() {
    this._shards.forEach(({ body }) => this.world.removeBody(body));
    this._fingertips.forEach(b => this.world.removeBody(b));
  }
}
