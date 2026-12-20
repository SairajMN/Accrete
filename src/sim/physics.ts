export type AppMode = 'skeleton' | 'accrete' | 'stress';
export type PresetId = 'GEODESIC_DOME' | 'TORUS_RING' | 'SPINAL_TRUSS';
export type VoltageValue = -50 | 0 | 50;
export type ShieldVerdict = 'PASS' | 'WARNING' | 'BREACH';

export interface Vec3Like {
  x: number;
  y: number;
  z: number;
}

export interface SkeletonNode {
  id: number;
  x: number;
  y: number;
  z: number;
  voltage: VoltageValue;
  label?: string;
}

export interface SkeletonStrut {
  a: number;
  b: number;
}

export interface SkeletonGraph {
  preset: PresetId;
  nodes: SkeletonNode[];
  struts: SkeletonStrut[];
  coreCenter: Vec3Like;
  coreRadius: number;
  boundsRadius: number;
}

export interface AccreteTelemetry {
  totalParticles: number;
  accretedCount: number;
  freeCount: number;
  spalledCount: number;
  massKg: number;
  shellCoveragePct: number;
  avgWallThicknessMm: number;
  depositionRate: number;
  occupiedVoxels: number;
}

export interface StressTelemetry {
  flareAzimuthDeg: number;
  flareElevationDeg: number;
  flareActive: boolean;
  flareIntensity: number;
  coreDoseMsvHr: number;
  attenuationPct: number;
  meanColumnMm: number;
  minColumnMm: number;
  breachFraction: number;
  craterCount: number;
  spalledMassKg: number;
  integrityPct: number;
  verdict: ShieldVerdict;
}

export interface FieldSample {
  ex: number;
  ey: number;
  ez: number;
  magnitude: number;
  potential: number;
}

export interface VolumeConfig {
  gridSize: number;
  halfExtent: number;
}

export const VOLUME_HALF_EXTENT = 5.6;
export const WEBGPU_GRID_SIZE = 96;
export const FALLBACK_GRID_SIZE = 48;
export const MAX_NODES = 64;
export const MAX_STRUTS = 128;

export const UNSHIELDED_FLARE_DOSE_MSV_HR = 980;
export const ATTENUATION_COEFF_PER_UNIT = 0.72; // Beer-Lambert attenuation factor per voxel density unit

const EDGE_KEY = (a: number, b: number) => (a < b ? `${a}:${b}` : `${b}:${a}`);

function addUniqueStruts(pairs: Array<[number, number]>, nodeCount: number): SkeletonStrut[] {
  const seen = new Set<string>();
  const struts: SkeletonStrut[] = [];
  for (const [a, b] of pairs) {
    if (a === b || a < 0 || b < 0 || a >= nodeCount || b >= nodeCount) continue;
    const key = EDGE_KEY(a, b);
    if (seen.has(key)) continue;
    seen.add(key);
    struts.push({ a, b });
    if (struts.length >= MAX_STRUTS) break;
  }
  return struts;
}

/**
 * Generates one of three architecturally grounded deep-space truss presets.
 * All node counts stay strictly <= MAX_NODES (64) and struts <= MAX_STRUTS (128).
 */
export function buildPreset(preset: PresetId): SkeletonGraph {
  const nodes: SkeletonNode[] = [];
  const pairs: Array<[number, number]> = [];

  if (preset === 'GEODESIC_DOME') {
    // Hemispherical geodesic vault with open airlock gantry portal (+Z)
    const R = 3.1;
    const baseY = -1.25;
    const ringCount = 10;
    const upperCount = 6;

    // Base ring (0..9) — leave a crisp airlock portal gap between node 2 and 3 (front +Z)
    for (let i = 0; i < ringCount; i++) {
      const ang = (i / ringCount) * Math.PI * 2 + Math.PI / 10;
      const isAirlockEdge = i === 2 || i === 3;
      nodes.push({
        id: nodes.length,
        x: Math.cos(ang) * R,
        y: baseY,
        z: Math.sin(ang) * R,
        voltage: isAirlockEdge ? -50 : 50,
      });
    }

    // Mid latitude ring (10..15)
    for (let i = 0; i < upperCount; i++) {
      const ang = (i / upperCount) * Math.PI * 2 + 0.2;
      const rMid = R * 0.72;
      const yMid = baseY + R * 0.62;
      // Front-facing node set negative to sculpt an asymmetric observation viewport window
      nodes.push({
        id: nodes.length,
        x: Math.cos(ang) * rMid,
        y: yMid,
        z: Math.sin(ang) * rMid,
        voltage: Math.sin(ang) > 0.78 ? -50 : 50,
      });
    }

    // Crown apex ring (16..18) + zenith peak (19)
    for (let i = 0; i < 3; i++) {
      const ang = (i / 3) * Math.PI * 2 - Math.PI / 6;
      nodes.push({
        id: nodes.length,
        x: Math.cos(ang) * (R * 0.3),
        y: baseY + R * 0.96,
        z: Math.sin(ang) * (R * 0.3),
        voltage: 50,
      });
    }
    const apexId = nodes.length;
    nodes.push({ id: apexId, x: 0, y: baseY + R * 1.12, z: 0, voltage: 50 });

    // Airlock gantry portal extension (+Z)
    const pLeft = nodes.length;
    nodes.push({ id: pLeft, x: -0.95, y: baseY, z: R + 0.95, voltage: -50 });
    const pRight = nodes.length;
    nodes.push({ id: pRight, x: 0.95, y: baseY, z: R + 0.95, voltage: -50 });
    const pTopL = nodes.length;
    nodes.push({ id: pTopL, x: -0.82, y: baseY + 1.45, z: R + 0.55, voltage: -50 });
    const pTopR = nodes.length;
    nodes.push({ id: pTopR, x: 0.82, y: baseY + 1.45, z: R + 0.55, voltage: -50 });

    // Inner base anchor triad (kept neutral)
    for (let i = 0; i < 3; i++) {
      const ang = (i / 3) * Math.PI * 2 - Math.PI / 2;
      nodes.push({
        id: nodes.length,
        x: Math.cos(ang) * 1.55,
        y: baseY,
        z: Math.sin(ang) * 1.55,
        voltage: 0,
      });
    }

    // Struts: base ring (skip gap between 2 and 3 for entry airlock)
    for (let i = 0; i < ringCount; i++) {
      const next = (i + 1) % ringCount;
      if (i === 2) continue;
      pairs.push([i, next]);
    }

    // Mid ring & diagonals to base ring
    for (let i = 0; i < upperCount; i++) {
      const u = 10 + i;
      const uNext = 10 + ((i + 1) % upperCount);
      pairs.push([u, uNext]);

      // Connect to two closest base nodes
      const uNode = nodes[u];
      const ranked = Array.from({ length: ringCount }, (_, idx) => idx).sort((a, b) => {
        const da = distSq(uNode, nodes[a]);
        const db = distSq(uNode, nodes[b]);
        return da - db;
      });
      pairs.push([u, ranked[0]]);
      pairs.push([u, ranked[1]]);
    }

    // Crown ring to mid ring and apex
    for (let i = 0; i < 3; i++) {
      const c = 16 + i;
      pairs.push([c, 16 + ((i + 1) % 3)]);
      pairs.push([c, apexId]);
      const m1 = 10 + i * 2;
      const m2 = 10 + ((i * 2 + 1) % upperCount);
      const m3 = 10 + ((i * 2 + 5) % upperCount);
      pairs.push([c, m1], [c, m2], [c, m3]);
    }

    // Portal frame linked to base nodes 2 & 3
    pairs.push([2, pRight], [3, pLeft], [pRight, pTopR], [pLeft, pTopL], [pTopL, pTopR], [2, pTopR], [3, pTopL]);

    // Inner deck spokes to Crew Core anchors
    const anchorStart = pTopR + 1;
    pairs.push([anchorStart, anchorStart + 1], [anchorStart + 1, anchorStart + 2], [anchorStart + 2, anchorStart]);
    pairs.push([anchorStart, 7], [anchorStart, 8]);
    pairs.push([anchorStart + 1, 0], [anchorStart + 1, 1]);
    pairs.push([anchorStart + 2, 4], [anchorStart + 2, 5]);

    return {
      preset,
      nodes,
      struts: addUniqueStruts(pairs, nodes.length),
      coreCenter: { x: 0, y: baseY + 1.05, z: -0.08 },
      coreRadius: 0.72,
      boundsRadius: 4.1,
    };
  }

  if (preset === 'TORUS_RING') {
    // Spinning-style dual-ring torus skeleton with radial spokes to core hub
    const segs = 12;
    const majorR = 2.85;
    const minorR = 0.88;

    // Outer ring (0..11) — primary positively charged shield band
    for (let i = 0; i < segs; i++) {
      const ang = (i / segs) * Math.PI * 2;
      nodes.push({
        id: nodes.length,
        x: Math.cos(ang) * (majorR + minorR * 0.85),
        y: 0,
        z: Math.sin(ang) * (majorR + minorR * 0.85),
        voltage: 50,
      });
    }
    // Upper ring (12..23)
    for (let i = 0; i < segs; i++) {
      const ang = (i / segs) * Math.PI * 2;
      nodes.push({
        id: nodes.length,
        x: Math.cos(ang) * (majorR - minorR * 0.15),
        y: minorR,
        z: Math.sin(ang) * (majorR - minorR * 0.15),
        voltage: i % 4 === 0 ? -50 : 50,
      });
    }
    // Lower ring (24..35)
    for (let i = 0; i < segs; i++) {
      const ang = (i / segs) * Math.PI * 2;
      nodes.push({
        id: nodes.length,
        x: Math.cos(ang) * (majorR - minorR * 0.15),
        y: -minorR,
        z: Math.sin(ang) * (majorR - minorR * 0.15),
        voltage: 50,
      });
    }
    // Inner axial hub ring (36..39)
    const hubStart = nodes.length;
    for (let i = 0; i < 4; i++) {
      const ang = (i / 4) * Math.PI * 2;
      nodes.push({
        id: nodes.length,
        x: Math.cos(ang) * 1.12,
        y: 0,
        z: Math.sin(ang) * 1.12,
        voltage: 0,
      });
    }

    for (let i = 0; i < segs; i++) {
      const n = (i + 1) % segs;
      pairs.push([i, n]); // outer hoop
      pairs.push([12 + i, 12 + n]); // upper hoop
      pairs.push([24 + i, 24 + n]); // lower hoop
      pairs.push([i, 12 + i]); // outer->upper rib
      pairs.push([i, 24 + i]); // outer->lower rib
      pairs.push([12 + i, 24 + n]); // cross truss
    }

    for (let i = 0; i < 4; i++) {
      const h = hubStart + i;
      const ringIdx = i * 3;
      pairs.push([h, 12 + ringIdx], [h, 24 + ringIdx]);
      pairs.push([h, hubStart + ((i + 1) % 4)]);
    }

    return {
      preset,
      nodes,
      struts: addUniqueStruts(pairs, nodes.length),
      coreCenter: { x: 0, y: 0, z: 0 },
      coreRadius: 0.72,
      boundsRadius: 3.9,
    };
  }

  // SPINAL_TRUSS: Deep-space cylindrical habitat core with octagonal bulkheads & cross-bracing
  const rings = 4;
  const sides = 6;
  const zSpan = 4.9;
  const radius = 1.85;

  for (let r = 0; r < rings; r++) {
    const z = -zSpan * 0.5 + (r / (rings - 1)) * zSpan;
    const isEnd = r === 0 || r === rings - 1;
    const ringR = isEnd ? radius * 0.86 : radius;
    for (let s = 0; s < sides; s++) {
      const ang = (s / sides) * Math.PI * 2 + Math.PI / 6;
      // Leave dorsal viewport bay negative on mid-rings for asymmetric shielding demos
      const isViewport = !isEnd && s === 1;
      nodes.push({
        id: nodes.length,
        x: Math.cos(ang) * ringR,
        y: Math.sin(ang) * ringR,
        z,
        voltage: isViewport ? -50 : 50,
      });
    }
  }

  // Forward & aft docking collars
  const aftTip = nodes.length;
  nodes.push({ id: aftTip, x: 0, y: 0, z: -zSpan * 0.5 - 1.05, voltage: -50 });
  const fwdTip = nodes.length;
  nodes.push({ id: fwdTip, x: 0, y: 0, z: zSpan * 0.5 + 1.05, voltage: 50 });

  for (let r = 0; r < rings; r++) {
    const base = r * sides;
    for (let s = 0; s < sides; s++) {
      const sNext = (s + 1) % sides;
      pairs.push([base + s, base + sNext]);
      if (r < rings - 1) {
        const nextBase = (r + 1) * sides;
        pairs.push([base + s, nextBase + s]);
        if ((r + s) % 2 === 0) {
          pairs.push([base + s, nextBase + sNext]);
        }
      }
    }
  }

  for (let s = 0; s < sides; s++) {
    pairs.push([aftTip, s]);
    pairs.push([fwdTip, (rings - 1) * sides + s]);
  }

  return {
    preset,
    nodes,
    struts: addUniqueStruts(pairs, nodes.length),
    coreCenter: { x: 0, y: 0, z: 0 },
    coreRadius: 0.72,
    boundsRadius: 3.7,
  };
}

export function distSq(a: Vec3Like, b: Vec3Like): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = a.z - b.z;
  return dx * dx + dy * dy + dz * dz;
}

export function pointToSegmentDistSq(
  px: number,
  py: number,
  pz: number,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
): number {
  const abx = bx - ax;
  const aby = by - ay;
  const abz = bz - az;
  const lenSq = abx * abx + aby * aby + abz * abz;
  if (lenSq < 1e-8) {
    const dx = px - ax;
    const dy = py - ay;
    const dz = pz - az;
    return dx * dx + dy * dy + dz * dz;
  }
  const t = Math.max(0, Math.min(1, ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / lenSq));
  const cx = ax + abx * t;
  const cy = ay + aby * t;
  const cz = az + abz * t;
  const dx = px - cx;
  const dy = py - cy;
  const dz = pz - cz;
  return dx * dx + dy * dy + dz * dz;
}

/**
 * Evaluates the electrostatic field vector E and scalar potential at position (px, py, pz)
 * induced by charged skeleton joints. Positive test charge feels F = q * E.
 */
export function evaluateElectrostaticField(
  px: number,
  py: number,
  pz: number,
  nodes: readonly SkeletonNode[],
  fieldStrength = 1.0,
  softening = 0.22,
): FieldSample {
  let ex = 0;
  let ey = 0;
  let ez = 0;
  let potential = 0;

  for (let i = 0; i < nodes.length; i++) {
    const n = nodes[i];
    if (n.voltage === 0) continue;
    const dx = px - n.x;
    const dy = py - n.y;
    const dz = pz - n.z;
    const r2 = dx * dx + dy * dy + dz * dz + softening;
    const invR = 1 / Math.sqrt(r2);
    const invR3 = invR / r2;
    const k = (n.voltage / 50) * fieldStrength;
    ex += dx * invR3 * k;
    ey += dy * invR3 * k;
    ez += dz * invR3 * k;
    potential += k * invR;
  }

  return {
    ex,
    ey,
    ez,
    magnitude: Math.sqrt(ex * ex + ey * ey + ez * ez),
    potential,
  };
}

export function cycleVoltage(current: VoltageValue): VoltageValue {
  if (current === 50) return -50;
  if (current === -50) return 0;
  return 50;
}

export function worldToVoxel(
  x: number,
  y: number,
  z: number,
  gridSize: number,
  halfExtent = VOLUME_HALF_EXTENT,
): { ix: number; iy: number; iz: number; inside: boolean; index: number } {
  const invSpan = gridSize / (halfExtent * 2);
  const ix = Math.floor((x + halfExtent) * invSpan);
  const iy = Math.floor((y + halfExtent) * invSpan);
  const iz = Math.floor((z + halfExtent) * invSpan);
  const inside = ix >= 0 && iy >= 0 && iz >= 0 && ix < gridSize && iy < gridSize && iz < gridSize;
  const index = inside ? ix + iy * gridSize + iz * gridSize * gridSize : -1;
  return { ix, iy, iz, inside, index };
}

export function voxelToWorld(
  ix: number,
  iy: number,
  iz: number,
  gridSize: number,
  halfExtent = VOLUME_HALF_EXTENT,
): Vec3Like {
  const cell = (halfExtent * 2) / gridSize;
  return {
    x: -halfExtent + (ix + 0.5) * cell,
    y: -halfExtent + (iy + 0.5) * cell,
    z: -halfExtent + (iz + 0.5) * cell,
  };
}

/**
 * Generates Fibonacci-sphere unit ray directions for isotropic/flare-weighted shielding analysis.
 */
export function generateFibonacciDirections(count: number): Float32Array {
  const dirs = new Float32Array(count * 3);
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < count; i++) {
    const y = 1 - (i / Math.max(1, count - 1)) * 2;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = goldenAngle * i;
    dirs[i * 3] = Math.cos(theta) * r;
    dirs[i * 3 + 1] = y;
    dirs[i * 3 + 2] = Math.sin(theta) * r;
  }
  return dirs;
}

export function sphericalToDirection(azimuthDeg: number, elevationDeg: number): Vec3Like {
  const az = (azimuthDeg * Math.PI) / 180;
  const el = (elevationDeg * Math.PI) / 180;
  const cosEl = Math.cos(el);
  return {
    x: Math.cos(az) * cosEl,
    y: Math.sin(el),
    z: Math.sin(az) * cosEl,
  };
}

export interface ColumnDensityResult {
  columnDensity: number;
  thicknessMm: number;
  attenuationPct: number;
  doseMsvHr: number;
}

/**
 * Marches a single ray from the Crew Core surface outward through the 3D voxel occupancy grid
 * to measure accumulated Fe-Ni mineral coral shielding column density.
 */
export function marchColumnDensity(
  coreCenter: Vec3Like,
  coreRadius: number,
  dir: Vec3Like,
  voxelGrid: Uint16Array | Uint32Array | Float32Array,
  gridSize: number,
  halfExtent = VOLUME_HALF_EXTENT,
  flareIntensity = 1.0,
): ColumnDensityResult {
  const voxelSize = (halfExtent * 2) / gridSize;
  const stepSize = voxelSize * 0.65;
  const maxDist = halfExtent * 1.45;
  let density = 0;

  for (let d = coreRadius * 1.02; d < maxDist; d += stepSize) {
    const x = coreCenter.x + dir.x * d;
    const y = coreCenter.y + dir.y * d;
    const z = coreCenter.z + dir.z * d;
    const v = worldToVoxel(x, y, z, gridSize, halfExtent);
    if (!v.inside) break;
    const val = voxelGrid[v.index];
    if (val > 0) {
      // Compress massive stacks smoothly so single-cell noise doesn't spoof full shielding
      density += Math.min(val, 6) * 0.58;
    }
  }

  const thicknessMm = density * 24.5;
  const transmission = Math.exp(-density * ATTENUATION_COEFF_PER_UNIT);
  const attenuationPct = Math.max(0, Math.min(99.9, (1 - transmission) * 100));
  const doseMsvHr = UNSHIELDED_FLARE_DOSE_MSV_HR * flareIntensity * transmission;

  return {
    columnDensity: density,
    thicknessMm,
    attenuationPct,
    doseMsvHr,
  };
}

/**
 * Computes full habitat solar-flare attenuation metrics weighted toward the incoming flare vector.
 */
export function evaluateSolarFlareStress(
  coreCenter: Vec3Like,
  coreRadius: number,
  voxelGrid: Uint16Array | Uint32Array | Float32Array,
  gridSize: number,
  flareAzimuthDeg: number,
  flareElevationDeg: number,
  flareIntensity = 1.0,
  sampleDirs?: Float32Array,
  halfExtent = VOLUME_HALF_EXTENT,
): {
  coreDoseMsvHr: number;
  attenuationPct: number;
  meanColumnMm: number;
  minColumnMm: number;
  breachFraction: number;
  verdict: ShieldVerdict;
  flareDir: Vec3Like;
} {
  const flareDir = sphericalToDirection(flareAzimuthDeg, flareElevationDeg);
  const dirs = sampleDirs ?? generateFibonacciDirections(128);
  const count = dirs.length / 3;

  let weightedDose = 0;
  let weightedMm = 0;
  let weightSum = 0;
  let minMm = Infinity;
  let breachWeight = 0;

  for (let i = 0; i < count; i++) {
    const dx = dirs[i * 3];
    const dy = dirs[i * 3 + 1];
    const dz = dirs[i * 3 + 2];
    const alignment = dx * flareDir.x + dy * flareDir.y + dz * flareDir.z;
    // Focus dose weighting on the sunlit hemisphere facing the solar flare
    if (alignment <= 0.15) continue;
    const w = Math.pow(alignment, 2.2);
    const res = marchColumnDensity(
      coreCenter,
      coreRadius,
      { x: dx, y: dy, z: dz },
      voxelGrid,
      gridSize,
      halfExtent,
      flareIntensity,
    );
    weightedDose += res.doseMsvHr * w;
    weightedMm += res.thicknessMm * w;
    if (res.thicknessMm < minMm) minMm = res.thicknessMm;
    if (res.doseMsvHr > 220) breachWeight += w;
    weightSum += w;
  }

  if (weightSum < 1e-6) {
    return {
      coreDoseMsvHr: UNSHIELDED_FLARE_DOSE_MSV_HR * flareIntensity,
      attenuationPct: 0,
      meanColumnMm: 0,
      minColumnMm: 0,
      breachFraction: 1,
      verdict: 'BREACH',
      flareDir,
    };
  }

  const coreDoseMsvHr = weightedDose / weightSum;
  const meanColumnMm = weightedMm / weightSum;
  const breachFraction = breachWeight / weightSum;
  const baseDose = Math.max(1, UNSHIELDED_FLARE_DOSE_MSV_HR * flareIntensity);
  const attenuationPct = Math.max(0, Math.min(99.9, (1 - coreDoseMsvHr / baseDose) * 100));

  let verdict: ShieldVerdict = 'PASS';
  if (coreDoseMsvHr > 180 || breachFraction > 0.25) {
    verdict = 'BREACH';
  } else if (coreDoseMsvHr > 65 || breachFraction > 0.08) {
    verdict = 'WARNING';
  }

  return {
    coreDoseMsvHr,
    attenuationPct,
    meanColumnMm,
    minColumnMm: Number.isFinite(minMm) ? minMm : 0,
    breachFraction,
    verdict,
    flareDir,
  };
}

/**
 * Excavates a spherical crater from the voxel grid and returns removed density units.
 */
export function excavateVoxelCrater(
  impact: Vec3Like,
  radius: number,
  voxelGrid: Uint16Array | Uint32Array,
  gridSize: number,
  halfExtent = VOLUME_HALF_EXTENT,
): number {
  const cell = (halfExtent * 2) / gridSize;
  const rCells = Math.ceil(radius / cell);
  const center = worldToVoxel(impact.x, impact.y, impact.z, gridSize, halfExtent);
  let removed = 0;

  for (let dz = -rCells; dz <= rCells; dz++) {
    const iz = center.iz + dz;
    if (iz < 0 || iz >= gridSize) continue;
    for (let dy = -rCells; dy <= rCells; dy++) {
      const iy = center.iy + dy;
      if (iy < 0 || iy >= gridSize) continue;
      for (let dx = -rCells; dx <= rCells; dx++) {
        const ix = center.ix + dx;
        if (ix < 0 || ix >= gridSize) continue;
        const dist = Math.sqrt(dx * dx + dy * dy + dz * dz) * cell;
        if (dist <= radius) {
          const idx = ix + iy * gridSize + iz * gridSize * gridSize;
          if (voxelGrid[idx] > 0) {
            removed += voxelGrid[idx];
            voxelGrid[idx] = 0;
          }
        }
      }
    }
  }
  return removed;
}

/**
 * Maps radiation dose (mSv/hr) to an obsidian -> amber -> lethal crimson normalized intensity [0..1].
 */
export function doseToHeatFactor(doseMsvHr: number): number {
  if (doseMsvHr <= 45) return Math.max(0, doseMsvHr / 45) * 0.14;
  if (doseMsvHr <= 260) return 0.14 + ((doseMsvHr - 45) / 215) * 0.44;
  return Math.min(1, 0.58 + ((doseMsvHr - 260) / 360) * 0.42);
}

/**
 * Maps cooling temperature [0..1] to physical blackbody-tinted iron-nickel hex RGB (0..1).
 */
export function temperatureToCoralColor(temp: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, temp));
  if (t < 0.25) {
    // Cooled matte gunmetal (#3f3f46) -> dark warm oxide (#64493b)
    const k = t / 0.25;
    return [0.247 + k * 0.145, 0.247 + k * 0.04, 0.275 - k * 0.045];
  }
  if (t < 0.65) {
    // Dark oxide -> glowing ember amber (#f59e0b)
    const k = (t - 0.25) / 0.4;
    return [0.392 + k * 0.568, 0.287 + k * 0.332, 0.23 - k * 0.187];
  }
  // Incandescent amber -> tungsten white (#fafafa)
  const k = (t - 0.65) / 0.35;
  return [0.96 + k * 0.02, 0.619 + k * 0.361, 0.043 + k * 0.937];
}

export function computeAccreteTelemetry(
  totalParticles: number,
  accretedCount: number,
  spalledCount: number,
  occupiedVoxels: number,
  depositionRate: number,
  nominalShellVoxels: number,
  massPerParticleKg = 0.042,
): AccreteTelemetry {
  const freeCount = Math.max(0, totalParticles - accretedCount - spalledCount);
  const massKg = accretedCount * massPerParticleKg;
  const shellCoveragePct = Math.max(
    0,
    Math.min(100, (occupiedVoxels / Math.max(1, nominalShellVoxels)) * 100),
  );
  // Rough sintered wall thickness estimate from occupied voxels & particle packing
  const avgWallThicknessMm =
    occupiedVoxels > 0 ? Math.min(480, (accretedCount / occupiedVoxels) * 18.5 + shellCoveragePct * 1.15) : 0;

  return {
    totalParticles,
    accretedCount,
    freeCount,
    spalledCount,
    massKg,
    shellCoveragePct,
    avgWallThicknessMm,
    depositionRate,
    occupiedVoxels,
  };
}

export function formatMass(kg: number): string {
  if (kg >= 1000) return `${(kg / 1000).toFixed(2)} t`;
  return `${kg.toFixed(1)} kg`;
}

export function formatRate(ionsPerSec: number): string {
  if (ionsPerSec >= 1000) return `${(ionsPerSec / 1000).toFixed(1)}k /s`;
  return `${Math.round(ionsPerSec)} /s`;
}
