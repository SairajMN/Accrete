import * as THREE from 'three/webgpu';
import {
  StressTelemetry,
  Vec3Like,
  doseToHeatFactor,
  evaluateSolarFlareStress,
  generateFibonacciDirections,
  marchColumnDensity,
  sphericalToDirection,
} from './physics';

interface ImpactFlash {
  mesh: THREE.Mesh;
  ring: THREE.Mesh;
  age: number;
  duration: number;
}

interface ImpactorStreak {
  mesh: THREE.Mesh;
  start: THREE.Vector3;
  end: THREE.Vector3;
  age: number;
  duration: number;
  onImpact: () => void;
  impacted: boolean;
}

const _dir = new THREE.Vector3();
const _up = new THREE.Vector3(0, 1, 0);
const _quat = new THREE.Quaternion();
const _tmp = new THREE.Vector3();
const _right = new THREE.Vector3();
const _perp = new THREE.Vector3();

/**
 * Handles directional solar flare radiation raymarching, collimated flare stream visuals,
 * live Crew Core & coral attenuation heatmaps, and hypervelocity micrometeoroid impact flashes.
 */
export class StressSolver {
  public readonly root = new THREE.Group();
  private readonly flareGroup = new THREE.Group();
  private readonly fxGroup = new THREE.Group();

  public azimuthDeg = 42;
  public elevationDeg = 28;
  public flareActive = true;
  public flareIntensity = 1.0;

  public craterCount = 0;
  public spalledMassKg = 0;

  private readonly sampleDirs = generateFibonacciDirections(128);
  private readonly flashes: ImpactFlash[] = [];
  private readonly streaks: ImpactorStreak[] = [];

  private flareStreamMesh: THREE.InstancedMesh;
  private flareStreamPhases: Float32Array;
  private flareStreamOffsets: Float32Array;
  private flareEmitterRing: THREE.Group;

  private lastStress: StressTelemetry = {
    flareAzimuthDeg: 42,
    flareElevationDeg: 28,
    flareActive: true,
    flareIntensity: 1.0,
    coreDoseMsvHr: 980,
    attenuationPct: 0,
    meanColumnMm: 0,
    minColumnMm: 0,
    breachFraction: 1,
    craterCount: 0,
    spalledMassKg: 0,
    integrityPct: 100,
    verdict: 'BREACH',
  };

  private flashGeo: THREE.SphereGeometry;
  private ringGeo: THREE.RingGeometry;
  private streakGeo: THREE.CylinderGeometry;

  constructor() {
    this.root.add(this.flareGroup);
    this.root.add(this.fxGroup);
    this.flareGroup.visible = false;

    this.flashGeo = new THREE.SphereGeometry(0.095, 12, 10);
    this.ringGeo = new THREE.RingGeometry(0.16, 0.185, 32);
    this.streakGeo = new THREE.CylinderGeometry(0.012, 0.045, 1.0, 6);

    // Build sleek precision directional flare emitter reticle gizmo
    this.flareEmitterRing = new THREE.Group();
    const outer = new THREE.Mesh(
      new THREE.TorusGeometry(0.42, 0.008, 6, 36),
      new THREE.MeshBasicMaterial({ color: '#f59e0b', transparent: true, opacity: 0.72 }),
    );
    const inner = new THREE.Mesh(
      new THREE.TorusGeometry(0.18, 0.006, 6, 24),
      new THREE.MeshBasicMaterial({ color: '#fafafa', transparent: true, opacity: 0.8 }),
    );
    const core = new THREE.Mesh(
      new THREE.SphereGeometry(0.036, 10, 8),
      new THREE.MeshBasicMaterial({ color: '#fafafa' }),
    );
    this.flareEmitterRing.add(outer, inner, core);
    this.flareGroup.add(this.flareEmitterRing);

    // Subtle directional flare ray axis line
    const beamPts = [new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, -1)];
    const beamGeo = new THREE.BufferGeometry().setFromPoints(beamPts);
    const beamLine = new THREE.Line(
      beamGeo,
      new THREE.LineBasicMaterial({ color: '#f59e0b', transparent: true, opacity: 0.35 }),
    );
    beamLine.scale.z = 5.4;
    this.flareEmitterRing.add(beamLine);

    // Sleek collimated incoming solar proton streaks
    const count = 84;
    const sGeo = new THREE.CylinderGeometry(0.003, 0.011, 1.45, 4);
    sGeo.rotateX(Math.PI / 2);
    const sMat = new THREE.MeshBasicMaterial({
      color: '#ffffff',
      transparent: true,
      opacity: 0.48,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.flareStreamMesh = new THREE.InstancedMesh(sGeo, sMat, count);
    this.flareStreamMesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(count * 3), 3);
    this.flareStreamMesh.frustumCulled = false;
    this.flareStreamPhases = new Float32Array(count);
    this.flareStreamOffsets = new Float32Array(count * 2);

    let seed = 9001;
    const rand = () => {
      seed = (seed * 48271) % 2147483647;
      return seed / 2147483647;
    };

    const col = new THREE.Color();
    for (let i = 0; i < count; i++) {
      this.flareStreamPhases[i] = rand();
      const ang = rand() * Math.PI * 2;
      const rad = Math.sqrt(rand()) * 2.8;
      this.flareStreamOffsets[i * 2] = Math.cos(ang) * rad;
      this.flareStreamOffsets[i * 2 + 1] = Math.sin(ang) * rad;
      col.set('#f59e0b').lerp(new THREE.Color('#ef4444'), rand() * 0.65);
      this.flareStreamMesh.setColorAt(i, col);
    }
    this.flareStreamMesh.instanceColor.needsUpdate = true;
    this.flareGroup.add(this.flareStreamMesh);
    this.updateFlareTransform();
  }

  public getTelemetry(): StressTelemetry {
    return this.lastStress;
  }

  public setVisible(visible: boolean): void {
    this.flareGroup.visible = visible && this.flareActive;
  }

  public setFlareAngles(azimuthDeg: number, elevationDeg: number): void {
    this.azimuthDeg = ((azimuthDeg % 360) + 360) % 360;
    this.elevationDeg = Math.max(-70, Math.min(82, elevationDeg));
    this.updateFlareTransform();
  }

  public setFlareActive(active: boolean, modeVisible: boolean): void {
    this.flareActive = active;
    this.flareGroup.visible = modeVisible && active;
  }

  public resetDamages(): void {
    this.craterCount = 0;
    this.spalledMassKg = 0;
  }

  private updateFlareTransform(): void {
    const d = sphericalToDirection(this.azimuthDeg, this.elevationDeg);
    this.flareEmitterRing.position.set(d.x * 6.8, d.y * 6.8, d.z * 6.8);
    this.flareEmitterRing.lookAt(0, 0, 0);
  }

  /**
   * Computes solar flare radiation shielding telemetry via voxel column-density raymarching.
   */
  public evaluate(
    coreCenter: Vec3Like,
    coreRadius: number,
    voxelGrid: Uint16Array,
    gridSize: number,
    nominalAccretedMassKg: number,
  ): StressTelemetry {
    const res = evaluateSolarFlareStress(
      coreCenter,
      coreRadius,
      voxelGrid,
      gridSize,
      this.azimuthDeg,
      this.elevationDeg,
      this.flareActive ? this.flareIntensity : 0.25,
      this.sampleDirs,
    );

    const totalRefMass = Math.max(10, nominalAccretedMassKg + this.spalledMassKg);
    const integrityPct = Math.max(0, Math.min(100, 100 - (this.spalledMassKg / totalRefMass) * 100 - this.craterCount * 2.5));

    this.lastStress = {
      flareAzimuthDeg: this.azimuthDeg,
      flareElevationDeg: this.elevationDeg,
      flareActive: this.flareActive,
      flareIntensity: this.flareIntensity,
      coreDoseMsvHr: res.coreDoseMsvHr,
      attenuationPct: res.attenuationPct,
      meanColumnMm: res.meanColumnMm,
      minColumnMm: res.minColumnMm,
      breachFraction: res.breachFraction,
      craterCount: this.craterCount,
      spalledMassKg: this.spalledMassKg,
      integrityPct,
      verdict: res.verdict,
    };

    return this.lastStress;
  }

  /**
   * Evaluates normalized heatmap exposure [0..1] for an individual world coordinate (used to shade coral nodules).
   */
  public samplePointHeat(
    x: number,
    y: number,
    z: number,
    coreCenter: Vec3Like,
    coreRadius: number,
    voxelGrid: Uint16Array,
    gridSize: number,
  ): number {
    const flareDir = sphericalToDirection(this.azimuthDeg, this.elevationDeg);
    const rx = x - coreCenter.x;
    const ry = y - coreCenter.y;
    const rz = z - coreCenter.z;
    const len = Math.sqrt(rx * rx + ry * ry + rz * rz);
    if (len < 1e-4) return 0.5;
    const dir = { x: rx / len, y: ry / len, z: rz / len };

    const col = marchColumnDensity(
      coreCenter,
      coreRadius,
      dir,
      voxelGrid,
      gridSize,
      undefined,
      this.flareIntensity,
    );
    const sunFacing = Math.max(0.28, Math.min(1.0, (dir.x * flareDir.x + dir.y * flareDir.y + dir.z * flareDir.z) * 0.55 + 0.55));
    return Math.min(1, doseToHeatFactor(col.doseMsvHr) * (0.55 + 0.55 * sunFacing));
  }

  /**
   * Launches a hypervelocity micrometeoroid streak toward a clicked habitat point.
   */
  public fireMicrometeoroid(
    impactPoint: THREE.Vector3,
    cameraPos: THREE.Vector3,
    onImpact: () => number,
  ): void {
    const incomingDir = cameraPos.clone().sub(impactPoint).normalize();
    // Slight realistic oblique angle so the streak reads cleanly in 3D
    incomingDir.x += 0.14;
    incomingDir.y += 0.12;
    incomingDir.normalize();

    const start = impactPoint.clone().addScaledVector(incomingDir, 6.2);
    const mat = new THREE.MeshBasicMaterial({
      color: '#fafafa',
      transparent: true,
      opacity: 0.95,
      blending: THREE.AdditiveBlending,
    });
    const mesh = new THREE.Mesh(this.streakGeo, mat);
    _quat.setFromUnitVectors(_up, incomingDir);
    mesh.quaternion.copy(_quat);
    mesh.scale.set(1, 1.9, 1);
    mesh.position.copy(start);
    this.fxGroup.add(mesh);

    this.streaks.push({
      mesh,
      start,
      end: impactPoint.clone(),
      age: 0,
      duration: 0.14,
      impacted: false,
      onImpact: () => {
        const lostKg = onImpact();
        this.craterCount += 1;
        this.spalledMassKg += lostKg;
        this.spawnImpactFlash(impactPoint, incomingDir);
      },
    });
  }

  private spawnImpactFlash(point: THREE.Vector3, normal: THREE.Vector3): void {
    const flashMat = new THREE.MeshBasicMaterial({
      color: '#fef3c7',
      transparent: true,
      opacity: 0.62,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const flash = new THREE.Mesh(this.flashGeo, flashMat);
    flash.position.copy(point);
    this.fxGroup.add(flash);

    const ringGeo = new THREE.RingGeometry(0.19, 0.205, 36);
    const ringMat = new THREE.MeshBasicMaterial({
      color: '#f59e0b',
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.72,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.position.copy(point);
    ring.lookAt(point.clone().add(normal));
    this.fxGroup.add(ring);

    this.flashes.push({ mesh: flash, ring, age: 0, duration: 0.55 });
  }

  public update(dt: number, timeSec: number): void {
    // Animate incoming collimated solar flare streaks
    if (this.flareGroup.visible) {
      const f = sphericalToDirection(this.azimuthDeg, this.elevationDeg);
      _dir.set(-f.x, -f.y, -f.z).normalize();
      _right.crossVectors(_dir, Math.abs(_dir.y) > 0.9 ? new THREE.Vector3(1, 0, 0) : _up).normalize();
      _perp.crossVectors(_right, _dir).normalize();
      _quat.setFromUnitVectors(new THREE.Vector3(0, 0, 1), _dir);

      const mat4 = new THREE.Matrix4();
      const sc = new THREE.Vector3();
      const count = this.flareStreamPhases.length;
      const speed = 0.85 * (0.65 + 0.35 * this.flareIntensity);

      for (let i = 0; i < count; i++) {
        const phase = (this.flareStreamPhases[i] + timeSec * speed) % 1;
        const distAlong = -6.8 + phase * 13.6;
        const ox = this.flareStreamOffsets[i * 2];
        const oy = this.flareStreamOffsets[i * 2 + 1];
        _tmp.set(
          -_dir.x * (-distAlong) + _right.x * ox + _perp.x * oy,
          -_dir.y * (-distAlong) + _right.y * ox + _perp.y * oy,
          -_dir.z * (-distAlong) + _right.z * ox + _perp.z * oy,
        );
        const fade = Math.sin(phase * Math.PI);
        sc.set(0.6 + fade * 0.6, 0.6 + fade * 0.6, 0.5 + fade * 1.15);
        mat4.compose(_tmp, _quat, sc);
        this.flareStreamMesh.setMatrixAt(i, mat4);
      }
      this.flareStreamMesh.instanceMatrix.needsUpdate = true;
    }

    // Update micrometeoroid streaks
    for (let i = this.streaks.length - 1; i >= 0; i--) {
      const s = this.streaks[i];
      s.age += dt;
      const t = Math.min(1, s.age / s.duration);
      s.mesh.position.lerpVectors(s.start, s.end, t);
      if (t >= 1 && !s.impacted) {
        s.impacted = true;
        s.onImpact();
        this.fxGroup.remove(s.mesh);
        (s.mesh.material as THREE.Material).dispose();
        this.streaks.splice(i, 1);
      }
    }

    // Update thermal impact flashes & expanding shock rings
    for (let i = this.flashes.length - 1; i >= 0; i--) {
      const fl = this.flashes[i];
      fl.age += dt;
      const t = Math.min(1, fl.age / fl.duration);
      const easeOut = 1 - Math.pow(1 - t, 3);
      fl.mesh.scale.setScalar(1 + easeOut * 3.2);
      const fMat = fl.mesh.material as THREE.MeshBasicMaterial;
      fMat.opacity = (1 - t) * (1 - t);
      fMat.color.set('#fef08a').lerp(new THREE.Color('#f43f5e'), t);

      fl.ring.scale.setScalar(1 + easeOut * 5.8);
      (fl.ring.material as THREE.MeshBasicMaterial).opacity = (1 - t) * 0.8;

      if (t >= 1) {
        this.fxGroup.remove(fl.mesh);
        this.fxGroup.remove(fl.ring);
        fMat.dispose();
        (fl.ring.material as THREE.Material).dispose();
        this.flashes.splice(i, 1);
      }
    }
  }

  public dispose(): void {
    this.flashGeo.dispose();
    this.ringGeo.dispose();
    this.streakGeo.dispose();
    this.flareStreamMesh.geometry.dispose();
    (this.flareStreamMesh.material as THREE.Material).dispose();
  }
}
