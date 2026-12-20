import test from 'node:test';
import assert from 'node:assert/strict';
import {
  MAX_NODES,
  MAX_STRUTS,
  buildPreset,
  cycleVoltage,
  evaluateElectrostaticField,
  evaluateSolarFlareStress,
  excavateVoxelCrater,
  marchColumnDensity,
  pointToSegmentDistSq,
  sphericalToDirection,
  worldToVoxel,
  computeAccreteTelemetry,
} from './physics';

test('all three skeleton presets stay within GPU storage limits and valid indices', () => {
  const presets = ['GEODESIC_DOME', 'TORUS_RING', 'SPINAL_TRUSS'] as const;
  for (const id of presets) {
    const g = buildPreset(id);
    assert.ok(g.nodes.length >= 12 && g.nodes.length <= MAX_NODES, `${id} node count invalid: ${g.nodes.length}`);
    assert.ok(g.struts.length >= 12 && g.struts.length <= MAX_STRUTS, `${id} strut count invalid: ${g.struts.length}`);
    const seen = new Set<string>();
    for (const s of g.struts) {
      assert.ok(s.a >= 0 && s.a < g.nodes.length);
      assert.ok(s.b >= 0 && s.b < g.nodes.length);
      assert.notEqual(s.a, s.b);
      const key = s.a < s.b ? `${s.a}:${s.b}` : `${s.b}:${s.a}`;
      assert.equal(seen.has(key), false, `duplicate strut in ${id}: ${key}`);
      seen.add(key);
    }
    assert.ok(g.nodes.some((n) => n.voltage === 50), `${id} should have anodes`);
    assert.ok(g.nodes.some((n) => n.voltage === -50), `${id} should have cathodes`);
  }
});

test('electrostatic field obeys Coulomb polarity and distance falloff', () => {
  const anode = [{ id: 0, x: 0, y: 0, z: 0, voltage: 50 as const }];
  const near = evaluateElectrostaticField(1, 0, 0, anode);
  const far = evaluateElectrostaticField(2, 0, 0, anode);
  assert.ok(near.ex > 0, 'positive node pushes positive test charge outward along +X');
  assert.ok(near.magnitude > far.magnitude, 'field decays with distance');
  assert.ok(near.potential > far.potential, 'potential decays with distance');

  const cathode = [{ id: 0, x: 0, y: 0, z: 0, voltage: -50 as const }];
  const neg = evaluateElectrostaticField(1, 0, 0, cathode);
  assert.ok(neg.ex < 0, 'negative node pulls positive test charge inward');
});

test('voltage cycle wraps +50 -> -50 -> 0 -> +50', () => {
  assert.equal(cycleVoltage(50), -50);
  assert.equal(cycleVoltage(-50), 0);
  assert.equal(cycleVoltage(0), 50);
});

test('pointToSegmentDistSq finds perpendicular distance and clamps endpoints', () => {
  assert.equal(pointToSegmentDistSq(0, 2, 0, -3, 0, 0, 3, 0, 0), 4);
  assert.equal(pointToSegmentDistSq(5, 0, 0, -3, 0, 0, 3, 0, 0), 4);
});

test('solar flare attenuation raymarch detects BREACH when unshielded and PASS behind thick coral wall', () => {
  const gridSize = 48;
  const emptyGrid = new Uint16Array(gridSize * gridSize * gridSize);
  const unshielded = evaluateSolarFlareStress({ x: 0, y: 0, z: 0 }, 0.7, emptyGrid, gridSize, 0, 0, 1.0);
  assert.equal(unshielded.verdict, 'BREACH');
  assert.equal(unshielded.attenuationPct, 0);
  assert.ok(unshielded.coreDoseMsvHr > 900);

  // Build thick curved shield shell around Crew Core
  const thickGrid = new Uint16Array(gridSize * gridSize * gridSize);
  for (let z = 0; z < gridSize; z++) {
    for (let y = 0; y < gridSize; y++) {
      for (let x = 0; x < gridSize; x++) {
        const vx = ((x + 0.5) / gridSize) * 11.2 - 5.6;
        const vy = ((y + 0.5) / gridSize) * 11.2 - 5.6;
        const vz = ((z + 0.5) / gridSize) * 11.2 - 5.6;
        const r = Math.sqrt(vx * vx + vy * vy + vz * vz);
        if (r >= 1.6 && r <= 2.9) {
          thickGrid[x + y * gridSize + z * gridSize * gridSize] = 4;
        }
      }
    }
  }
  const shielded = evaluateSolarFlareStress({ x: 0, y: 0, z: 0 }, 0.7, thickGrid, gridSize, 30, 15, 1.0);
  assert.equal(shielded.verdict, 'PASS');
  assert.ok(shielded.attenuationPct > 85);
  assert.ok(shielded.coreDoseMsvHr < 100);
});

test('micrometeoroid crater excavation removes voxel density and raises column dose', () => {
  const gridSize = 48;
  const grid = new Uint16Array(gridSize * gridSize * gridSize);
  const dir = sphericalToDirection(0, 0);
  for (let x = 1.4; x <= 2.4; x += 0.1) {
    const v = worldToVoxel(x, 0, 0, gridSize);
    if (v.inside) grid[v.index] = 5;
  }

  const before = marchColumnDensity({ x: 0, y: 0, z: 0 }, 0.7, dir, grid, gridSize);
  const removed = excavateVoxelCrater({ x: 1.9, y: 0, z: 0 }, 0.7, grid, gridSize);
  const after = marchColumnDensity({ x: 0, y: 0, z: 0 }, 0.7, dir, grid, gridSize);

  assert.ok(removed > 0, 'crater must remove occupied voxels');
  assert.ok(after.doseMsvHr > before.doseMsvHr, 'removing shielding raises radiation dose');
});

test('telemetry calculation bounds coverage and yields finite values', () => {
  const t = computeAccreteTelemetry(250000, 12000, 200, 1500, 420, 4000);
  assert.equal(t.freeCount, 237800);
  assert.ok(t.massKg > 0 && Number.isFinite(t.massKg));
  assert.ok(t.shellCoveragePct > 0 && t.shellCoveragePct <= 100);
  assert.ok(t.avgWallThicknessMm > 0);
});
