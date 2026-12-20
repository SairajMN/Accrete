import * as THREE from 'three/webgpu';
import {
  MAX_NODES,
  MAX_STRUTS,
  PresetId,
  SkeletonGraph,
  SkeletonNode,
  VoltageValue,
  buildPreset,
  cycleVoltage,
  distSq,
  evaluateElectrostaticField,
} from '../sim/physics';

export interface FieldLineData {
  positions: Float32Array;
  colors: Float32Array;
  count: number;
}

const COLOR_ANODE = new THREE.Color('#34d399');
const COLOR_CATHODE = new THREE.Color('#f43f5e');
const COLOR_NEUTRAL = new THREE.Color('#52525b');
const COLOR_SELECTED = new THREE.Color('#fafafa');

const _vA = new THREE.Vector3();
const _vB = new THREE.Vector3();
const _dir = new THREE.Vector3();
const _up = new THREE.Vector3(0, 1, 0);
const _quat = new THREE.Quaternion();
const _mat = new THREE.Matrix4();
const _scale = new THREE.Vector3();
const _tmpColor = new THREE.Color();

export class SkeletonManager {
  public readonly root = new THREE.Group();
  public readonly backdropGroup = new THREE.Group();
  public readonly skeletonGroup = new THREE.Group();
  public readonly fieldLinesGroup = new THREE.Group();
  public readonly coreGroup = new THREE.Group();
  public readonly workPlaneGroup = new THREE.Group();

  public graph: SkeletonGraph;
  public selectedNodeId: number | null = 0;
  public showFieldLines = true;
  public workPlaneY = -1.25;

  // Raycast targets for CAD editing
  public readonly nodePickMeshes: THREE.Mesh[] = [];
  public readonly workPlaneCollider: THREE.Mesh;
  public readonly hoverReticle: THREE.Group;

  // Core materials for Stress Test tinting
  private coreHullMat: THREE.MeshStandardMaterial;
  private coreRimMat: THREE.MeshBasicMaterial;
  private coreHeatGlowMat: THREE.MeshBasicMaterial;

  // Shared hardware geometries & materials (zero recreation leak)
  private hubGeo: THREE.OctahedronGeometry;
  private collarGeo: THREE.TorusGeometry;
  private indicatorGeo: THREE.TorusGeometry;
  private rodGeo: THREE.CylinderGeometry;
  private sleeveGeo: THREE.CylinderGeometry;
  private pickGeo: THREE.SphereGeometry;

  private titaniumMat: THREE.MeshStandardMaterial;
  private ceramicMat: THREE.MeshStandardMaterial;
  private strutMat: THREE.MeshStandardMaterial;
  private sleeveMat: THREE.MeshStandardMaterial;
  private anodeMat: THREE.MeshStandardMaterial;
  private cathodeMat: THREE.MeshStandardMaterial;
  private neutralMat: THREE.MeshStandardMaterial;
  private pickMat: THREE.MeshBasicMaterial;

  private fieldLinesObj: THREE.LineSegments | null = null;
  private workPlaneVisual: THREE.GridHelper | null = null;

  constructor(initialPreset: PresetId = 'GEODESIC_DOME') {
    this.graph = buildPreset(initialPreset);
    this.workPlaneY = initialPreset === 'GEODESIC_DOME' ? -1.25 : 0;

    this.root.add(this.backdropGroup);
    this.root.add(this.workPlaneGroup);
    this.root.add(this.skeletonGroup);
    this.root.add(this.coreGroup);
    this.root.add(this.fieldLinesGroup);

    // Hardware geometries
    this.hubGeo = new THREE.OctahedronGeometry(0.115, 1);
    this.collarGeo = new THREE.TorusGeometry(0.118, 0.022, 8, 16);
    this.indicatorGeo = new THREE.TorusGeometry(0.155, 0.011, 6, 20);
    this.rodGeo = new THREE.CylinderGeometry(0.026, 0.026, 1, 8, 1);
    this.sleeveGeo = new THREE.CylinderGeometry(0.044, 0.048, 0.14, 8, 1);
    this.pickGeo = new THREE.SphereGeometry(0.24, 10, 8);

    // High-contrast aerospace PBR finishes (varying roughness >= 0.25 between adjacent parts)
    this.titaniumMat = new THREE.MeshStandardMaterial({
      color: '#71717a',
      metalness: 0.92,
      roughness: 0.26,
    });
    this.ceramicMat = new THREE.MeshStandardMaterial({
      color: '#1e1e22',
      metalness: 0.12,
      roughness: 0.82,
    });
    this.strutMat = new THREE.MeshStandardMaterial({
      color: '#52525b',
      metalness: 0.88,
      roughness: 0.34,
    });
    this.sleeveMat = new THREE.MeshStandardMaterial({
      color: '#3f3f46',
      metalness: 0.9,
      roughness: 0.48,
    });
    this.anodeMat = new THREE.MeshStandardMaterial({
      color: '#34d399',
      emissive: '#10b981',
      emissiveIntensity: 1.35,
      metalness: 0.2,
      roughness: 0.3,
    });
    this.cathodeMat = new THREE.MeshStandardMaterial({
      color: '#f43f5e',
      emissive: '#e11d48',
      emissiveIntensity: 1.35,
      metalness: 0.2,
      roughness: 0.3,
    });
    this.neutralMat = new THREE.MeshStandardMaterial({
      color: '#52525b',
      emissive: '#18181b',
      emissiveIntensity: 0.2,
      metalness: 0.4,
      roughness: 0.55,
    });
    this.pickMat = new THREE.MeshBasicMaterial({
      visible: false,
    });

    // Core composite material refs
    this.coreHullMat = new THREE.MeshStandardMaterial({
      color: '#27272a',
      metalness: 0.84,
      roughness: 0.38,
    });
    this.coreRimMat = new THREE.MeshBasicMaterial({
      color: '#f59e0b',
      transparent: true,
      opacity: 0.45,
    });
    this.coreHeatGlowMat = new THREE.MeshBasicMaterial({
      color: '#f43f5e',
      transparent: true,
      opacity: 0.0,
      wireframe: true,
    });

    // Invisible work plane collider for CAD node placement
    const planeGeo = new THREE.PlaneGeometry(14, 14);
    planeGeo.rotateX(-Math.PI / 2);
    this.workPlaneCollider = new THREE.Mesh(
      planeGeo,
      new THREE.MeshBasicMaterial({ visible: false }),
    );
    this.workPlaneCollider.position.y = this.workPlaneY;
    this.workPlaneGroup.add(this.workPlaneCollider);

    // Subtle crisp placement reticle on hover
    this.hoverReticle = this.createHoverReticle();
    this.hoverReticle.visible = false;
    this.workPlaneGroup.add(this.hoverReticle);

    this.buildBackdrop();
    this.buildWorkPlaneGuide();
    this.buildCrewCore();
    this.rebuildGeometry();
    this.rebuildFieldLines();
  }

  private createHoverReticle(): THREE.Group {
    const g = new THREE.Group();
    const ringGeo = new THREE.RingGeometry(0.14, 0.165, 24);
    ringGeo.rotateX(-Math.PI / 2);
    const mat = new THREE.MeshBasicMaterial({
      color: '#fafafa',
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.65,
      depthWrite: false,
    });
    g.add(new THREE.Mesh(ringGeo, mat));

    const pts = [
      new THREE.Vector3(-0.24, 0, 0),
      new THREE.Vector3(-0.08, 0, 0),
      new THREE.Vector3(0.08, 0, 0),
      new THREE.Vector3(0.24, 0, 0),
      new THREE.Vector3(0, 0, -0.24),
      new THREE.Vector3(0, 0, -0.08),
      new THREE.Vector3(0, 0, 0.08),
      new THREE.Vector3(0, 0, 0.24),
    ];
    const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
    g.add(new THREE.LineSegments(lineGeo, new THREE.LineBasicMaterial({ color: '#a1a1aa', transparent: true, opacity: 0.5 })));
    return g;
  }

  private buildBackdrop(): void {
    // 1. Subtle calibrated deep-space starfield with physically plausible temperature spread
    const starCount = 1400;
    const starPos = new Float32Array(starCount * 3);
    const starCol = new Float32Array(starCount * 3);

    let seed = 133791;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };

    for (let i = 0; i < starCount; i++) {
      const u = rand() * 2 - 1;
      const theta = rand() * Math.PI * 2;
      const r = 42 + rand() * 38;
      const sr = Math.sqrt(Math.max(0, 1 - u * u));
      starPos[i * 3] = Math.cos(theta) * sr * r;
      starPos[i * 3 + 1] = u * r;
      starPos[i * 3 + 2] = Math.sin(theta) * sr * r;

      const brightness = 0.22 + Math.pow(rand(), 2.8) * 0.68;
      const temp = rand();
      if (temp < 0.25) {
        // Warm K-type tint
        starCol[i * 3] = brightness;
        starCol[i * 3 + 1] = brightness * 0.88;
        starCol[i * 3 + 2] = brightness * 0.72;
      } else if (temp > 0.78) {
        // Crisp cool B/A-type tint
        starCol[i * 3] = brightness * 0.82;
        starCol[i * 3 + 1] = brightness * 0.9;
        starCol[i * 3 + 2] = brightness;
      } else {
        starCol[i * 3] = brightness;
        starCol[i * 3 + 1] = brightness;
        starCol[i * 3 + 2] = brightness;
      }
    }

    const starGeo = new THREE.BufferGeometry();
    starGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
    starGeo.setAttribute('color', new THREE.BufferAttribute(starCol, 3));
    const starMat = new THREE.PointsMaterial({
      size: 0.14,
      vertexColors: true,
      transparent: true,
      opacity: 0.82,
      sizeAttenuation: true,
      depthWrite: false,
    });
    this.backdropGroup.add(new THREE.Points(starGeo, starMat));

    // 2. Crisp faint 3D aerospace coordinate axis hairlines (#18181b - #27272a)
    const axisVerts: number[] = [];
    const axisCols: number[] = [];
    const extent = 9.0;
    const pushSeg = (x1: number, y1: number, z1: number, x2: number, y2: number, z2: number, hex: string) => {
      axisVerts.push(x1, y1, z1, x2, y2, z2);
      const c = new THREE.Color(hex);
      axisCols.push(c.r, c.g, c.b, c.r, c.g, c.b);
    };

    pushSeg(-extent, 0, 0, extent, 0, 0, '#27272a');
    pushSeg(0, -extent * 0.65, 0, 0, extent * 0.65, 0, '#222226');
    pushSeg(0, 0, -extent, 0, 0, extent, '#27272a');

    // Subtle meter ticks on X and Z axes
    for (let m = -8; m <= 8; m++) {
      if (m === 0) continue;
      const tick = m % 2 === 0 ? 0.16 : 0.08;
      pushSeg(m, -tick * 0.3, -tick, m, -tick * 0.3, tick, '#27272a');
      pushSeg(-tick, -tick * 0.3, m, tick, -tick * 0.3, m, '#27272a');
    }

    const axisGeo = new THREE.BufferGeometry();
    axisGeo.setAttribute('position', new THREE.Float32BufferAttribute(axisVerts, 3));
    axisGeo.setAttribute('color', new THREE.Float32BufferAttribute(axisCols, 3));
    this.backdropGroup.add(
      new THREE.LineSegments(
        axisGeo,
        new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.7 }),
      ),
    );

    // 3. Concentric engineering reference range rings
    const ringMat = new THREE.LineBasicMaterial({
      color: '#1f1f24',
      transparent: true,
      opacity: 0.75,
    });
    for (const r of [2.0, 4.0, 5.6, 7.2]) {
      const segs = 96;
      const pts: THREE.Vector3[] = [];
      for (let i = 0; i <= segs; i++) {
        const a = (i / segs) * Math.PI * 2;
        pts.push(new THREE.Vector3(Math.cos(a) * r, -1.25, Math.sin(a) * r));
      }
      const g = new THREE.BufferGeometry().setFromPoints(pts);
      const line = new THREE.Line(g, ringMat);
      line.name = `range_ring_${r}`;
      this.backdropGroup.add(line);
    }

    // 4. Outer dust plume emitter boundary hint (subtle dashed equatorial arcs)
    const emitterPts: number[] = [];
    const eR = 5.6;
    for (let i = 0; i < 64; i += 2) {
      const a0 = (i / 64) * Math.PI * 2;
      const a1 = ((i + 0.85) / 64) * Math.PI * 2;
      emitterPts.push(Math.cos(a0) * eR, 0, Math.sin(a0) * eR, Math.cos(a1) * eR, 0, Math.sin(a1) * eR);
    }
    const emitterGeo = new THREE.BufferGeometry();
    emitterGeo.setAttribute('position', new THREE.Float32BufferAttribute(emitterPts, 3));
    this.backdropGroup.add(
      new THREE.LineSegments(
        emitterGeo,
        new THREE.LineBasicMaterial({ color: '#27272a', transparent: true, opacity: 0.55 }),
      ),
    );
  }

  private buildWorkPlaneGuide(): void {
    const grid = new THREE.GridHelper(10, 20, '#27272a', '#18181b');
    grid.position.y = this.workPlaneY - 0.01;
    const mat = grid.material as THREE.Material;
    mat.transparent = true;
    mat.opacity = 0.55;
    this.workPlaneVisual = grid;
    this.workPlaneGroup.add(grid);
  }

  /**
   * Builds the Crew Core reference habitat module as a composite 8-part aerospace pressure assembly.
   */
  private buildCrewCore(): void {
    const r = this.graph.coreRadius;
    this.coreGroup.clear();
    this.coreGroup.position.set(
      this.graph.coreCenter.x,
      this.graph.coreCenter.y,
      this.graph.coreCenter.z,
    );

    // Part 1: Main faceted pressure vessel hull
    const hull = new THREE.Mesh(new THREE.IcosahedronGeometry(r * 0.84, 2), this.coreHullMat);
    hull.castShadow = true;
    hull.receiveShadow = true;
    this.coreGroup.add(hull);

    // Part 2: Equatorial docking/service collar
    const beltMat = new THREE.MeshStandardMaterial({
      color: '#52525b',
      metalness: 0.92,
      roughness: 0.24,
    });
    const belt = new THREE.Mesh(new THREE.TorusGeometry(r * 0.86, 0.065, 10, 32), beltMat);
    belt.rotation.x = Math.PI / 2;
    this.coreGroup.add(belt);

    // Part 3 & 4: Polar bulkhead docking hatches
    const hatchMat = new THREE.MeshStandardMaterial({
      color: '#18181b',
      metalness: 0.35,
      roughness: 0.72,
    });
    const topHatch = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.34, r * 0.42, 0.16, 12), hatchMat);
    topHatch.position.y = r * 0.76;
    this.coreGroup.add(topHatch);

    const botHatch = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.42, r * 0.34, 0.16, 12), hatchMat);
    botHatch.position.y = -r * 0.76;
    this.coreGroup.add(botHatch);

    // Part 5: Four radial titanium structural ribs
    const ribGeo = new THREE.TorusGeometry(r * 0.85, 0.022, 6, 28);
    const ribMat = new THREE.MeshStandardMaterial({
      color: '#71717a',
      metalness: 0.94,
      roughness: 0.22,
    });
    for (let i = 0; i < 2; i++) {
      const rib = new THREE.Mesh(ribGeo, ribMat);
      rib.rotation.y = (i * Math.PI) / 2;
      this.coreGroup.add(rib);
    }

    // Part 6: Forward observation cupola frame + dark glazed viewport
    const cupolaFrame = new THREE.Mesh(new THREE.TorusGeometry(r * 0.24, 0.032, 8, 16), beltMat);
    cupolaFrame.position.set(0, 0.06, r * 0.82);
    this.coreGroup.add(cupolaFrame);

    const glassMat = new THREE.MeshStandardMaterial({
      color: '#09090b',
      metalness: 0.95,
      roughness: 0.08,
      emissive: '#f59e0b',
      emissiveIntensity: 0.22,
    });
    const glass = new THREE.Mesh(new THREE.CircleGeometry(r * 0.22, 16), glassMat);
    glass.position.set(0, 0.06, r * 0.835);
    this.coreGroup.add(glass);

    // Part 7: Subtle amber instrumentation equator ring
    const ring = new THREE.Mesh(new THREE.TorusGeometry(r * 0.93, 0.008, 6, 48), this.coreRimMat);
    ring.rotation.x = Math.PI / 2;
    this.coreGroup.add(ring);

    // Part 8: Radiation dose wireframe envelope (only visible during Stress Test)
    const heatShell = new THREE.Mesh(new THREE.IcosahedronGeometry(r * 1.05, 1), this.coreHeatGlowMat);
    this.coreGroup.add(heatShell);
  }

  public setCoreRadiationTint(heatFactor: number, active: boolean): void {
    if (!active) {
      this.coreHullMat.emissive.set('#000000');
      this.coreHullMat.emissiveIntensity = 0;
      this.coreRimMat.color.set('#f59e0b');
      this.coreRimMat.opacity = 0.45;
      this.coreHeatGlowMat.opacity = 0;
      return;
    }
    const h = Math.max(0, Math.min(1, heatFactor));
    if (h < 0.25) {
      _tmpColor.set('#1e293b').lerp(new THREE.Color('#34d399'), 0.25);
      this.coreHeatGlowMat.opacity = 0.1;
    } else if (h < 0.6) {
      _tmpColor.set('#f59e0b');
      this.coreHeatGlowMat.opacity = 0.28 + h * 0.2;
    } else {
      _tmpColor.set('#f43f5e');
      this.coreHeatGlowMat.opacity = 0.48 + h * 0.25;
    }
    this.coreHullMat.emissive.copy(_tmpColor);
    this.coreHullMat.emissiveIntensity = 0.15 + h * 0.95;
    this.coreRimMat.color.copy(_tmpColor);
    this.coreRimMat.opacity = 0.4 + h * 0.55;
    this.coreHeatGlowMat.color.copy(_tmpColor);
  }

  public setWorkPlaneY(y: number): void {
    this.workPlaneY = Math.max(-2.6, Math.min(2.6, y));
    this.workPlaneCollider.position.y = this.workPlaneY;
    if (this.workPlaneVisual) {
      this.workPlaneVisual.position.y = this.workPlaneY - 0.01;
    }
  }

  public setModeVisibility(mode: 'skeleton' | 'accrete' | 'stress'): void {
    if (this.workPlaneVisual) {
      this.workPlaneVisual.visible = mode === 'skeleton';
    }
    this.hoverReticle.visible = false;
    this.fieldLinesGroup.visible = this.showFieldLines && mode !== 'stress';
  }

  public setShowFieldLines(visible: boolean, mode: 'skeleton' | 'accrete' | 'stress'): void {
    this.showFieldLines = visible;
    this.fieldLinesGroup.visible = visible && mode !== 'stress';
    if (visible) {
      this.rebuildFieldLines();
    }
  }

  public loadPreset(preset: PresetId): SkeletonGraph {
    this.graph = buildPreset(preset);
    this.selectedNodeId = 0;
    this.setWorkPlaneY(preset === 'GEODESIC_DOME' ? -1.25 : 0);

    // Sync range rings Y level with preset datum
    for (const child of this.backdropGroup.children) {
      if (child.name.startsWith('range_ring_')) {
        child.position.y = preset === 'GEODESIC_DOME' ? 0 : -0.1;
      }
    }

    this.coreGroup.position.set(
      this.graph.coreCenter.x,
      this.graph.coreCenter.y,
      this.graph.coreCenter.z,
    );
    this.rebuildGeometry();
    this.rebuildFieldLines();
    return this.graph;
  }

  public rebuildGeometry(): void {
    this.skeletonGroup.clear();
    this.nodePickMeshes.length = 0;

    const nodes = this.graph.nodes;
    const struts = this.graph.struts;

    // 1. Struts (Instanced tension rods + dual crimped end sleeves)
    if (struts.length > 0) {
      const rodMesh = new THREE.InstancedMesh(this.rodGeo, this.strutMat, struts.length);
      const sleeveMesh = new THREE.InstancedMesh(this.sleeveGeo, this.sleeveMat, struts.length * 2);
      rodMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      sleeveMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

      for (let i = 0; i < struts.length; i++) {
        const s = struts[i];
        const a = nodes[s.a];
        const b = nodes[s.b];
        if (!a || !b) continue;
        _vA.set(a.x, a.y, a.z);
        _vB.set(b.x, b.y, b.z);
        _dir.subVectors(_vB, _vA);
        const len = _dir.length();
        if (len < 1e-4) continue;
        _dir.divideScalar(len);
        _quat.setFromUnitVectors(_up, _dir);

        // Main rod
        _scale.set(1, len, 1);
        _mat.compose(_vA.clone().lerp(_vB, 0.5), _quat, _scale);
        rodMesh.setMatrixAt(i, _mat);

        // Subtle polarity tint along conductive busbar
        const avgV = (a.voltage + b.voltage) * 0.5;
        if (avgV > 10) {
          _tmpColor.set('#3f4f4a').lerp(COLOR_ANODE, 0.22);
        } else if (avgV < -10) {
          _tmpColor.set('#4c3a3e').lerp(COLOR_CATHODE, 0.22);
        } else {
          _tmpColor.set('#52525b');
        }
        rodMesh.setColorAt(i, _tmpColor);

        // End sleeve collars
        _scale.set(1, 1, 1);
        const off = Math.min(0.18, len * 0.22);
        _mat.compose(_vA.clone().addScaledVector(_dir, off), _quat, _scale);
        sleeveMesh.setMatrixAt(i * 2, _mat);
        _mat.compose(_vB.clone().addScaledVector(_dir, -off), _quat, _scale);
        sleeveMesh.setMatrixAt(i * 2 + 1, _mat);
      }

      rodMesh.instanceMatrix.needsUpdate = true;
      if (rodMesh.instanceColor) rodMesh.instanceColor.needsUpdate = true;
      sleeveMesh.instanceMatrix.needsUpdate = true;
      rodMesh.computeBoundingSphere();
      sleeveMesh.computeBoundingSphere();
      this.skeletonGroup.add(rodMesh);
      this.skeletonGroup.add(sleeveMesh);
    }

    // 2. Nodes (Composite machined hubs + insulator collars + polarity rings + pick proxies)
    const nodeCount = nodes.length;
    if (nodeCount > 0) {
      const hubs = new THREE.InstancedMesh(this.hubGeo, this.titaniumMat, nodeCount);
      const collars = new THREE.InstancedMesh(this.collarGeo, this.ceramicMat, nodeCount);

      for (let i = 0; i < nodeCount; i++) {
        const n = nodes[i];
        _vA.set(n.x, n.y, n.z);
        _quat.identity();
        _scale.set(1, 1, 1);
        _mat.compose(_vA, _quat, _scale);
        hubs.setMatrixAt(i, _mat);

        _quat.setFromEuler(new THREE.Euler(Math.PI / 2, 0, 0));
        _mat.compose(_vA, _quat, _scale);
        collars.setMatrixAt(i, _mat);

        // Individual polarity ring for crisp selective glow
        const ringMat =
          n.voltage > 0
            ? this.anodeMat
            : n.voltage < 0
              ? this.cathodeMat
              : this.neutralMat;
        const ring = new THREE.Mesh(this.indicatorGeo, ringMat);
        ring.position.set(n.x, n.y, n.z);
        ring.rotation.x = Math.PI / 2;
        this.skeletonGroup.add(ring);

        // Highlight active/selected anchor node with crisp thin white CAD ring
        if (this.selectedNodeId === n.id) {
          const selRing = new THREE.Mesh(
            new THREE.TorusGeometry(0.215, 0.008, 6, 24),
            new THREE.MeshBasicMaterial({ color: COLOR_SELECTED, transparent: true, opacity: 0.72 }),
          );
          selRing.position.set(n.x, n.y, n.z);
          selRing.rotation.x = Math.PI / 2;
          this.skeletonGroup.add(selRing);
        }

        // Invisible pick proxy sphere for comfortable clicking
        const pick = new THREE.Mesh(this.pickGeo, this.pickMat);
        pick.position.set(n.x, n.y, n.z);
        pick.userData = { nodeId: n.id };
        this.skeletonGroup.add(pick);
        this.nodePickMeshes.push(pick);
      }

      hubs.computeBoundingSphere();
      collars.computeBoundingSphere();
      this.skeletonGroup.add(hubs);
      this.skeletonGroup.add(collars);
    }
  }

  /**
   * Cycles a joint's electrostatic polarity (+50 kV -> -50 kV -> 0 kV) and updates visuals/field lines.
   */
  public cycleNodeVoltage(nodeId: number): SkeletonNode | null {
    const node = this.graph.nodes.find((n) => n.id === nodeId);
    if (!node) return null;
    node.voltage = cycleVoltage(node.voltage);
    this.selectedNodeId = nodeId;
    this.rebuildGeometry();
    this.rebuildFieldLines();
    return node;
  }

  public setAllVoltages(voltage: VoltageValue): void {
    for (const n of this.graph.nodes) {
      n.voltage = voltage;
    }
    this.rebuildGeometry();
    this.rebuildFieldLines();
  }

  /**
   * Adds a new joint on the work plane (or arbitrary 3D coord) and auto-links struts.
   */
  public addNodeAt(x: number, y: number, z: number, voltage: VoltageValue = 50): SkeletonNode | null {
    if (this.graph.nodes.length >= MAX_NODES) return null;
    const clampedX = Math.max(-4.6, Math.min(4.6, x));
    const clampedY = Math.max(-3.6, Math.min(3.6, y));
    const clampedZ = Math.max(-4.6, Math.min(4.6, z));

    const newNode: SkeletonNode = {
      id: this.graph.nodes.length,
      x: clampedX,
      y: clampedY,
      z: clampedZ,
      voltage,
    };

    // Link to selected node first, plus closest neighboring node for structural triangulation
    const existing = this.graph.nodes;
    const candidates = existing
      .map((n) => ({ id: n.id, d: distSq(n, newNode) }))
      .sort((a, b) => a.d - b.d);

    existing.push(newNode);

    const links = new Set<number>();
    if (this.selectedNodeId !== null && this.selectedNodeId < existing.length - 1) {
      links.add(this.selectedNodeId);
    }
    for (const c of candidates) {
      if (links.size >= 2) break;
      if (c.d < 16.0) links.add(c.id);
    }

    for (const targetId of links) {
      if (this.graph.struts.length >= MAX_STRUTS) break;
      this.graph.struts.push({ a: newNode.id, b: targetId });
    }

    this.selectedNodeId = newNode.id;
    this.rebuildGeometry();
    this.rebuildFieldLines();
    return newNode;
  }

  /**
   * Generates crisp procedural 3D electrostatic field streamlines radiating from +kV anodes
   * and curving along real Coulomb vector fields toward -kV cathodes.
   */
  public rebuildFieldLines(fieldStrength = 1.0): void {
    if (this.fieldLinesObj) {
      this.fieldLinesObj.geometry.dispose();
      (this.fieldLinesObj.material as THREE.Material).dispose();
      this.fieldLinesGroup.remove(this.fieldLinesObj);
      this.fieldLinesObj = null;
    }

    const nodes = this.graph.nodes;
    const seeds = nodes.filter((n) => n.voltage !== 0);
    if (seeds.length === 0) return;

    const verts: number[] = [];
    const cols: number[] = [];

    const maxLines = 84;
    const anodes = nodes.filter((n) => n.voltage > 0);
    const cathodes = nodes.filter((n) => n.voltage < 0);
    const sources = anodes.length > 0 ? anodes : cathodes;
    const sign = anodes.length > 0 ? 1 : -1;
    const raysPerNode = Math.max(2, Math.min(5, Math.floor(maxLines / Math.max(1, sources.length))));

    const baseDirs = [
      [0.85, 0.35, 0.38],
      [-0.85, 0.35, 0.38],
      [0.0, 0.88, -0.47],
      [0.35, -0.82, 0.45],
      [-0.38, -0.45, -0.8],
    ];

    const steps = 18;
    const stepLen = 0.21;

    for (let sIdx = 0; sIdx < sources.length; sIdx++) {
      const node = sources[sIdx];
      for (let r = 0; r < raysPerNode; r++) {
        const bd = baseDirs[(r + sIdx) % baseDirs.length];
        let px = node.x + bd[0] * 0.26;
        let py = node.y + bd[1] * 0.26;
        let pz = node.z + bd[2] * 0.26;

        for (let k = 0; k < steps; k++) {
          const f = evaluateElectrostaticField(px, py, pz, nodes, fieldStrength, 0.16);
          if (f.magnitude < 1e-4) break;
          const inv = (stepLen / f.magnitude) * sign;
          const nx = px + f.ex * inv;
          const ny = py + f.ey * inv;
          const nz = pz + f.ez * inv;

          // Stop if reaching a cathode/anode sink or outer boundary
          const outOfBounds = px * px + py * py + pz * pz > 5.4 * 5.4;
          if (outOfBounds) break;

          let hitSink = false;
          for (let j = 0; j < nodes.length; j++) {
            const other = nodes[j];
            if (other.id === node.id || other.voltage * sign >= 0) continue;
            const ddx = nx - other.x;
            const ddy = ny - other.y;
            const ddz = nz - other.z;
            if (ddx * ddx + ddy * ddy + ddz * ddz < 0.08) {
              hitSink = true;
              break;
            }
          }

          const t0 = k / steps;
          const t1 = (k + 1) / steps;
          const fade0 = 1 - t0 * 0.85;
          const fade1 = 1 - t1 * 0.85;

          const c0 = sign > 0 ? COLOR_ANODE : COLOR_CATHODE;
          const c1 = hitSink ? (sign > 0 ? COLOR_CATHODE : COLOR_ANODE) : COLOR_NEUTRAL;

          verts.push(px, py, pz, nx, ny, nz);
          cols.push(
            (c0.r * (1 - t0) + c1.r * t0) * fade0,
            (c0.g * (1 - t0) + c1.g * t0) * fade0,
            (c0.b * (1 - t0) + c1.b * t0) * fade0,
            (c0.r * (1 - t1) + c1.r * t1) * fade1,
            (c0.g * (1 - t1) + c1.g * t1) * fade1,
            (c0.b * (1 - t1) + c1.b * t1) * fade1,
          );

          px = nx;
          py = ny;
          pz = nz;
          if (hitSink) break;
        }
      }
    }

    if (verts.length === 0) return;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(cols, 3));
    const mat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.fieldLinesObj = new THREE.LineSegments(geo, mat);
    this.fieldLinesGroup.add(this.fieldLinesObj);
  }

  public dispose(): void {
    this.hubGeo.dispose();
    this.collarGeo.dispose();
    this.indicatorGeo.dispose();
    this.rodGeo.dispose();
    this.sleeveGeo.dispose();
    this.pickGeo.dispose();
    this.titaniumMat.dispose();
    this.ceramicMat.dispose();
    this.strutMat.dispose();
    this.sleeveMat.dispose();
    this.anodeMat.dispose();
    this.cathodeMat.dispose();
    this.neutralMat.dispose();
    this.pickMat.dispose();
    this.coreHullMat.dispose();
    this.coreRimMat.dispose();
    this.coreHeatGlowMat.dispose();
    if (this.fieldLinesObj) {
      this.fieldLinesObj.geometry.dispose();
      (this.fieldLinesObj.material as THREE.Material).dispose();
    }
  }
}
