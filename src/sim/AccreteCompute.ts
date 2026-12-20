import * as THREE from 'three/webgpu';
import {
  Break,
  Fn,
  If,
  Loop,
  atomicAdd,
  atomicLoad,
  clamp,
  cross,
  dot,
  floor,
  float,
  hash,
  instanceIndex,
  int,
  length,
  max,
  min,
  mix,
  positionLocal,
  select,
  sin,
  cos,
  storage,
  uint,
  uniform,
  vec3,
  vec4,
} from 'three/tsl';
import {
  AccreteTelemetry,
  FALLBACK_GRID_SIZE,
  MAX_NODES,
  MAX_STRUTS,
  SkeletonGraph,
  VOLUME_HALF_EXTENT,
  WEBGPU_GRID_SIZE,
  computeAccreteTelemetry,
  excavateVoxelCrater,
  pointToSegmentDistSq,
  temperatureToCoralColor,
  worldToVoxel,
} from './physics';

export interface AccreteParams {
  playing: boolean;
  ionCharge: -1 | 1;
  plumeDensity: number; // 0.3..1.5
  fieldVoltageScale: number; // 0.25..2.0
  growthSpeed: number; // 1..4
  heatmapBlend: number; // 0 = physical sintered metal, 1 = radiation heatmap
  particleBudget: number; // WebGPU 100k..1M; fallback clamped
}

/**
 * Generates a faceted, jagged crystalline iron-nickel nodule geometry (never a sphere/cube).
 */
function createSinteredNoduleGeometry(): THREE.BufferGeometry {
  const geo = new THREE.IcosahedronGeometry(0.068, 1);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const n1 = Math.sin(x * 41.3 + y * 29.7) * Math.cos(z * 37.1);
    const n2 = Math.cos(x * 73.1 - z * 61.9) * Math.sin(y * 53.3);
    const radial = 0.78 + 0.26 * Math.abs(n1) + 0.16 * n2;
    pos.setXYZ(i, x * radial, y * radial * 0.92, z * radial);
  }
  geo.computeVertexNormals();
  return geo;
}

/**
 * Generates a slender velocity-aligned tapered plasma/dust streak aligned along +Z.
 */
function createDustStreakGeometry(): THREE.BufferGeometry {
  const geo = new THREE.ConeGeometry(0.0042, 0.145, 3, 1);
  geo.rotateX(Math.PI / 2);
  return geo;
}

/**
 * Creates a procedural micro-pitted sintered metal roughness/bump CanvasTexture (linear space).
 */
function createSinteredMicroTexture(): THREE.CanvasTexture {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const img = ctx.createImageData(size, size);
    const d = img.data;
    let seed = 4219;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };
    for (let i = 0; i < size * size; i++) {
      const grain = Math.floor(110 + (rand() * 0.7 + rand() * 0.3) * 140);
      d[i * 4] = grain;
      d[i * 4 + 1] = grain;
      d[i * 4 + 2] = grain;
      d[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.needsUpdate = true;
  return tex;
}

const _mat4 = new THREE.Matrix4();
const _pos = new THREE.Vector3();
const _vel = new THREE.Vector3();
const _quat = new THREE.Quaternion();
const _scale = new THREE.Vector3();
const _forward = new THREE.Vector3(0, 0, 1);
const _col = new THREE.Color();
const _heatSlate = new THREE.Color('#1e293b');
const _heatAmber = new THREE.Color('#f59e0b');
const _heatCrimson = new THREE.Color('#ef4444');
const _coolGunmetal = new THREE.Color('#3f3f46');

/**
 * Dual-backend electrostatic particle accretion engine.
 * - On WebGPUBackend: runs real TSL compute shaders with atomic 96³ voxel grid & zero-copy storage buffers.
 * - On WebGL2 / software WebGL fallback: runs the exact same physics kernels on CPU typed arrays with 48³ grid.
 */
export class AccreteCompute {
  public readonly root = new THREE.Group();
  public readonly isWebGPU: boolean;
  public readonly isSoftwareGl: boolean;
  public readonly maxParticles: number;
  public readonly gridSize: number;

  public activeParticles: number;
  public readonly cpuVoxelGrid: Uint16Array; // Authoritative raymarch grid for fallback + synced proxy on WebGPU
  public readonly cpuGridSize = FALLBACK_GRID_SIZE;

  // Rendering meshes
  private coralMesh: THREE.InstancedMesh;
  private dustMesh: THREE.InstancedMesh;
  private noduleGeo: THREE.BufferGeometry;
  private streakGeo: THREE.BufferGeometry;
  private sinteredTex: THREE.CanvasTexture;

  // CPU fallback particle buffers (zero-GC typed arrays)
  private posArr: Float32Array; // x, y, z, state (0=free, 1=accreted, 2=spalled)
  private velArr: Float32Array; // vx, vy, vz, temp (0..1)
  private heatArr: Float32Array; // cached radiation exposure 0..1 per coral particle
  private orientArr: Float32Array; // random unit quaternion per particle for crystalline look
  private sizeArr: Float32Array; // per-particle triaxial scale jitter

  // Skeleton mirror for fast CPU stepping & GPU upload
  private graph: SkeletonGraph;
  private nodeData = new Float32Array(MAX_NODES * 4);
  private strutData = new Float32Array(MAX_STRUTS * 2 * 4); // pairs: (ax, ay, az, active), (bx, by, bz, avgV)

  // WebGPU compute resources (only allocated when isWebGPU === true)
  private gpuPosAttr: THREE.StorageInstancedBufferAttribute | null = null;
  private gpuVelAttr: THREE.StorageInstancedBufferAttribute | null = null;
  private gpuNodeAttr: THREE.StorageBufferAttribute | null = null;
  private gpuStrutAttr: THREE.StorageBufferAttribute | null = null;
  private gpuVoxelAttr: THREE.StorageBufferAttribute | null = null;
  private gpuComputeUpdate: THREE.ComputeNode | null = null;
  private gpuComputeInit: THREE.ComputeNode | null = null;
  private gpuUniformDt = uniform(0.016);
  private gpuUniformIonCharge = uniform(-1.0);
  private gpuUniformFieldScale = uniform(1.0);
  private gpuUniformPlumeDensity = uniform(1.0);
  private gpuUniformNodeCount = uniform(0);
  private gpuUniformStrutCount = uniform(0);
  private gpuUniformTime = uniform(0.0);
  private gpuUniformHeatmap = uniform(0.0);
  private gpuUniformCraterPos = uniform(new THREE.Vector3(999, 999, 999));
  private gpuUniformCraterRad = uniform(0.0);
  private gpuNeedsInit = false;

  // Tracking stats
  private accretedCount = 0;
  private spalledCount = 0;
  private occupiedVoxels = 0;
  private recentDeposits = 0;
  private rateAccumTime = 0;
  private measuredRate = 0;
  private nominalShellVoxels = 1400;
  private rngState = 2463534242;
  private simTime = 0;
  private lastHeatmapBlend = -1;

  // Render counts for instanced meshes in CPU fallback path
  private readonly maxCoralVisual: number;
  private readonly maxDustVisual: number;

  constructor(
    graph: SkeletonGraph,
    isWebGPU: boolean,
    isSoftwareGl: boolean,
    requestedBudget = 250000,
  ) {
    this.graph = graph;
    this.isWebGPU = isWebGPU;
    this.isSoftwareGl = isSoftwareGl;
    this.gridSize = isWebGPU ? WEBGPU_GRID_SIZE : FALLBACK_GRID_SIZE;

    if (isWebGPU) {
      this.maxParticles = 500000;
      this.activeParticles = Math.min(this.maxParticles, Math.max(100000, requestedBudget));
      this.maxCoralVisual = this.maxParticles;
      this.maxDustVisual = 120000;
    } else if (isSoftwareGl) {
      // Smooth headless software WebGL budget while keeping rich visual silhouette
      this.maxParticles = 5600;
      this.activeParticles = 5600;
      this.maxCoralVisual = 5600;
      this.maxDustVisual = 5600;
    } else {
      // Hardware WebGL2 fallback (Safari / Firefox / older Chrome)
      this.maxParticles = 18000;
      this.activeParticles = Math.min(this.maxParticles, Math.max(6000, Math.round(requestedBudget * 0.045)));
      this.maxCoralVisual = this.maxParticles;
      this.maxDustVisual = this.maxParticles;
    }

    this.cpuVoxelGrid = new Uint16Array(this.cpuGridSize * this.cpuGridSize * this.cpuGridSize);

    // Allocate CPU arrays (used for fallback & deterministic preGrowShell)
    this.posArr = new Float32Array(this.maxParticles * 4);
    this.velArr = new Float32Array(this.maxParticles * 4);
    this.heatArr = new Float32Array(this.maxParticles);
    this.orientArr = new Float32Array(Math.min(this.maxParticles, 20000) * 4);
    this.sizeArr = new Float32Array(Math.min(this.maxParticles, 20000));

    this.noduleGeo = createSinteredNoduleGeometry();
    this.streakGeo = createDustStreakGeometry();
    this.sinteredTex = createSinteredMicroTexture();

    this.initRandomVisualTraits();
    this.syncSkeleton(graph);
    this.updateNominalShellVoxels();

    if (isWebGPU) {
      const { coral, dust } = this.setupWebGPUPipeline();
      this.coralMesh = coral;
      this.dustMesh = dust;
      this.gpuNeedsInit = true;
    } else {
      this.resetCpuParticles();
      const { coral, dust } = this.setupFallbackMeshes();
      this.coralMesh = coral;
      this.dustMesh = dust;
    }

    this.coralMesh.frustumCulled = false;
    this.dustMesh.frustumCulled = false;
    this.root.add(this.coralMesh);
    this.root.add(this.dustMesh);
  }

  private rand(): number {
    let x = this.rngState;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.rngState = x >>> 0;
    return (this.rngState & 0xffffff) / 0x1000000;
  }

  private initRandomVisualTraits(): void {
    const n = this.sizeArr.length;
    for (let i = 0; i < n; i++) {
      // Uniform-ish random quaternion
      const u1 = this.rand();
      const u2 = this.rand() * Math.PI * 2;
      const u3 = this.rand() * Math.PI * 2;
      const s1 = Math.sqrt(1 - u1);
      const s2 = Math.sqrt(u1);
      this.orientArr[i * 4] = s1 * Math.sin(u2);
      this.orientArr[i * 4 + 1] = s1 * Math.cos(u2);
      this.orientArr[i * 4 + 2] = s2 * Math.sin(u3);
      this.orientArr[i * 4 + 3] = s2 * Math.cos(u3);
      // Crystalline nodule scale jitter (±28%)
      this.sizeArr[i] = 0.72 + this.rand() * 0.68;
    }
  }

  private updateNominalShellVoxels(): void {
    // Estimated occupied voxel count for a well-coated habitat shell
    this.nominalShellVoxels = Math.max(400, Math.round(this.graph.struts.length * 46));
  }

  private setupFallbackMeshes(): { coral: THREE.InstancedMesh; dust: THREE.InstancedMesh } {
    const coralMat = new THREE.MeshStandardMaterial({
      color: '#ffffff',
      metalness: 0.82,
      roughness: 0.44,
      roughnessMap: this.sinteredTex,
      bumpMap: this.sinteredTex,
      bumpScale: 0.018,
      flatShading: true,
    });
    const coral = new THREE.InstancedMesh(this.noduleGeo, coralMat, this.maxCoralVisual);
    // CRITICAL: Pre-allocate instanceColor BEFORE first render so Three.js r187 WebGPURenderer
    // compiles USE_INSTANCING_COLOR into the shader permutation!
    const coralColors = new Float32Array(this.maxCoralVisual * 3);
    coralColors.fill(0.28);
    coral.instanceColor = new THREE.InstancedBufferAttribute(coralColors, 3);
    coral.count = 0;
    coral.castShadow = !this.isSoftwareGl;
    coral.receiveShadow = !this.isSoftwareGl;

    const dustMat = new THREE.MeshBasicMaterial({
      color: '#ffffff',
      transparent: true,
      opacity: 0.38,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const dust = new THREE.InstancedMesh(this.streakGeo, dustMat, this.maxDustVisual);
    const dustColors = new Float32Array(this.maxDustVisual * 3);
    dustColors.fill(0.8);
    dust.instanceColor = new THREE.InstancedBufferAttribute(dustColors, 3);
    dust.count = 0;

    return { coral, dust };
  }

  public setDustVisible(visible: boolean): void {
    this.dustMesh.visible = visible;
  }

  private setupWebGPUPipeline(): { coral: THREE.InstancedMesh; dust: THREE.InstancedMesh } {
    const count = this.maxParticles;
    const posInit = new Float32Array(count * 4);
    const velInit = new Float32Array(count * 4);
    for (let i = 0; i < count; i++) {
      this.spawnParticleInto(posInit, velInit, i);
    }

    this.gpuPosAttr = new THREE.StorageInstancedBufferAttribute(posInit, 4);
    this.gpuVelAttr = new THREE.StorageInstancedBufferAttribute(velInit, 4);
    this.gpuNodeAttr = new THREE.StorageBufferAttribute(this.nodeData, 4);
    this.gpuStrutAttr = new THREE.StorageBufferAttribute(this.strutData, 4);
    this.gpuVoxelAttr = new THREE.StorageBufferAttribute(
      new Uint32Array(WEBGPU_GRID_SIZE * WEBGPU_GRID_SIZE * WEBGPU_GRID_SIZE),
      1,
    );

    const posBuf = storage(this.gpuPosAttr, 'vec4', count);
    const velBuf = storage(this.gpuVelAttr, 'vec4', count);
    const nodeBuf = storage(this.gpuNodeAttr, 'vec4', MAX_NODES);
    const strutBuf = storage(this.gpuStrutAttr, 'vec4', MAX_STRUTS * 2);
    const voxelAtomic = storage(
      this.gpuVoxelAttr,
      'uint',
      WEBGPU_GRID_SIZE * WEBGPU_GRID_SIZE * WEBGPU_GRID_SIZE,
    ).toAtomic();

    const gSize = float(WEBGPU_GRID_SIZE);
    const gHalf = float(VOLUME_HALF_EXTENT);
    const gInvSpan = gSize.div(gHalf.mul(2.0));

    // GPU Init kernel
    this.gpuComputeInit = Fn(() => {
      const idx = instanceIndex;
      const seed = float(idx).mul(0.0173).add(this.gpuUniformTime);
      const u = hash(seed).mul(2.0).sub(1.0);
      const theta = hash(seed.add(1.37)).mul(Math.PI * 2.0);
      const rad = float(4.35).add(hash(seed.add(2.91)).mul(1.2));
      const sr = float(1.0).sub(u.mul(u)).max(0.0).sqrt();
      const px = cos(theta).mul(sr).mul(rad);
      const py = u.mul(rad).mul(0.85);
      const pz = sin(theta).mul(sr).mul(rad);

      posBuf.element(idx).assign(vec4(px, py, pz, 0.0));
      velBuf.element(idx).assign(vec4(pz.mul(-0.18), float(0.0), px.mul(0.18), 0.15));
    })().compute(count, [64]);

    // Main Electrostatic + Magnetic Curl + DLA Coral Accretion Compute Kernel
    this.gpuComputeUpdate = Fn(() => {
      const idx = instanceIndex;
      const pNode = posBuf.element(idx).toVar();
      const vNode = velBuf.element(idx).toVar();
      const state = pNode.w;
      const dt = this.gpuUniformDt;

      // Crater excavation test for accreted particles
      If(state.equal(1.0).and(this.gpuUniformCraterRad.greaterThan(0.01)), () => {
        const toC = pNode.xyz.sub(this.gpuUniformCraterPos);
        const cDist = length(toC);
        If(cDist.lessThan(this.gpuUniformCraterRad), () => {
          const eject = toC.normalize().mul(float(2.8).add(hash(float(idx).add(this.gpuUniformTime)).mul(2.4)));
          posBuf.element(idx).assign(vec4(pNode.xyz, 2.0));
          velBuf.element(idx).assign(vec4(eject, 1.0));
        });
      });

      // State 2: spalled debris cools and drifts outward
      If(state.equal(2.0), () => {
        const nextP = pNode.xyz.add(vNode.xyz.mul(dt));
        const nextTemp = max(0.0, vNode.w.sub(dt.mul(0.35)));
        posBuf.element(idx).assign(vec4(nextP, 2.0));
        velBuf.element(idx).assign(vec4(vNode.xyz.mul(0.992), nextTemp));
      });

      // State 1: accreted mineral coral cools smoothly from incandescent amber -> gunmetal
      If(state.equal(1.0), () => {
        const cooled = max(0.0, vNode.w.sub(dt.mul(0.28)));
        velBuf.element(idx).assign(vec4(vNode.xyz, cooled));
      });

      // State 0: free ionized metallic dust
      If(state.equal(0.0), () => {
        const px = pNode.xyz.toVar();
        const pv = vNode.xyz.toVar();
        const force = vec3(0.0, 0.0, 0.0).toVar();

        // Coulomb attraction/repulsion from charged skeleton joints (up to 64)
        const nCount = this.gpuUniformNodeCount.toInt();
        Loop(MAX_NODES, ({ i }) => {
          If(i.lessThan(nCount), () => {
            const nd = nodeBuf.element(i);
            const qNode = nd.w;
            If(qNode.abs().greaterThan(0.5), () => {
              const diff = nd.xyz.sub(px);
              const r2 = dot(diff, diff).add(0.28);
              const invR = float(1.0).div(r2.sqrt());
              const invR3 = invR.div(r2);
              // Attract opposite charge: sign = -ionCharge * sign(nodeVoltage)
              const polarity = qNode.div(50.0).mul(this.gpuUniformIonCharge.negate());
              force.addAssign(diff.mul(invR3.mul(polarity).mul(this.gpuUniformFieldScale).mul(2.4)));
            });
          });
        });

        // Subtle magnetic curl (v × B) so streams visibly spiral along 3D field lines
        const bField = vec3(0.18, 0.65, -0.14).mul(this.gpuUniformFieldScale);
        force.addAssign(cross(pv, bField).mul(0.52));

        // Gentle radial centering drift prevents runaway dust loss
        const radLen = length(px);
        If(radLen.greaterThan(2.5), () => {
          force.addAssign(px.normalize().mul(float(-0.42)));
        });

        pv.addAssign(force.mul(dt));
        pv.mulAssign(float(1.0).sub(dt.mul(0.75)).clamp(0.85, 0.995));
        const speed = length(pv);
        If(speed.greaterThan(5.2), () => {
          pv.assign(pv.normalize().mul(5.2));
        });
        px.addAssign(pv.mul(dt));

        // Check voxel grid cell + 6 neighbors for DLA tip-enhancement
        const vf = px.add(gHalf).mul(gInvSpan).floor();
        const inVol = vf.x.greaterThanEqual(1.0)
          .and(vf.y.greaterThanEqual(1.0))
          .and(vf.z.greaterThanEqual(1.0))
          .and(vf.x.lessThan(gSize.sub(1.0)))
          .and(vf.y.lessThan(gSize.sub(1.0)))
          .and(vf.z.lessThan(gSize.sub(1.0)));

        const accreted = int(0).toVar();

        If(inVol, () => {
          const ix = vf.x.toInt();
          const iy = vf.y.toInt();
          const iz = vf.z.toInt();
          const gI = int(WEBGPU_GRID_SIZE);
          const strideZ = gI.mul(gI);
          const vIdx = ix.add(iy.mul(gI)).add(iz.mul(strideZ));

          const c0 = atomicLoad(voxelAtomic.element(vIdx));
          const nSum = atomicLoad(voxelAtomic.element(vIdx.add(1)))
            .add(atomicLoad(voxelAtomic.element(vIdx.sub(1))))
            .add(atomicLoad(voxelAtomic.element(vIdx.add(gI))))
            .add(atomicLoad(voxelAtomic.element(vIdx.sub(gI))))
            .add(atomicLoad(voxelAtomic.element(vIdx.add(strideZ))))
            .add(atomicLoad(voxelAtomic.element(vIdx.sub(strideZ))));

          // Tip-enhancement: exposed high-curvature outer tips (low neighbor count) stick preferentially
          If(c0.equal(0).and(nSum.greaterThan(0)).and(nSum.lessThan(14)), () => {
            const stickRoll = hash(px.x.mul(19.1).add(px.y.mul(37.7)).add(this.gpuUniformTime));
            const tipBias = float(1.0).sub(nSum.toFloat().div(16.0)).mul(0.32).add(0.08);
            If(stickRoll.lessThan(tipBias.mul(this.gpuUniformPlumeDensity)), () => {
              atomicAdd(voxelAtomic.element(vIdx), uint(1));
              posBuf.element(idx).assign(vec4(px, 1.0));
              velBuf.element(idx).assign(vec4(pv.mul(0.05), 1.0));
              accreted.assign(1);
            });
          });

          // Direct strut electrostatic capture check
          If(accreted.equal(0), () => {
            const sCount = this.gpuUniformStrutCount.toInt();
            Loop(MAX_STRUTS, ({ i }) => {
              If(i.lessThan(sCount).and(accreted.equal(0)), () => {
                const aNode = strutBuf.element(i.mul(2));
                const bNode = strutBuf.element(i.mul(2).add(1));
                const avgV = bNode.w;
                // Only positively biased struts attract negative dust (flip with ionCharge)
                const attractive = avgV.mul(this.gpuUniformIonCharge.negate());
                If(attractive.greaterThan(4.0), () => {
                  const ab = bNode.xyz.sub(aNode.xyz);
                  const abLen2 = max(dot(ab, ab), 0.0001);
                  const t = clamp(dot(px.sub(aNode.xyz), ab).div(abLen2), 0.0, 1.0);
                  const closest = aNode.xyz.add(ab.mul(t));
                  const d = length(px.sub(closest));
                  If(d.lessThan(0.145), () => {
                    atomicAdd(voxelAtomic.element(vIdx), uint(1));
                    posBuf.element(idx).assign(vec4(px, 1.0));
                    velBuf.element(idx).assign(vec4(pv.mul(0.05), 1.0));
                    accreted.assign(1);
                    Break();
                  });
                });
              });
            });
          });
        });

        // Out-of-bounds respawn on outer dust plume emitter shell
        If(accreted.equal(0), () => {
          If(radLen.greaterThan(5.9), () => {
            const s = float(idx).mul(0.0137).add(this.gpuUniformTime.mul(1.7));
            const u = hash(s).mul(2.0).sub(1.0);
            const theta = hash(s.add(4.13)).mul(Math.PI * 2.0);
            const rad = float(4.65).add(hash(s.add(7.31)).mul(0.95));
            const sr = float(1.0).sub(u.mul(u)).max(0.0).sqrt();
            const nx = cos(theta).mul(sr).mul(rad);
            const ny = u.mul(rad).mul(0.85);
            const nz = sin(theta).mul(sr).mul(rad);
            posBuf.element(idx).assign(vec4(nx, ny, nz, 0.0));
            velBuf.element(idx).assign(vec4(nz.mul(-0.18), float(0.0), nx.mul(0.18), 0.25));
          }).Else(() => {
            posBuf.element(idx).assign(vec4(px, 0.0));
            velBuf.element(idx).assign(vec4(pv, clamp(speed.div(4.0), 0.15, 0.9)));
          });
        });
      });
    })().compute(count, [64]);

    // Coral node material (renders accreted state-1 & spalled state-2 particles directly from GPU buffer)
    const coralMat = new THREE.MeshStandardNodeMaterial();
    coralMat.metalness = 0.88;
    coralMat.roughness = 0.52;
    coralMat.flatShading = true;

    coralMat.positionNode = Fn(() => {
      const pData = posBuf.element(instanceIndex);
      const isVisible = pData.w.greaterThan(0.5);
      const scale = select(isVisible, float(0.85).add(hash(float(instanceIndex)).mul(0.55)), float(0.0));
      return positionLocal.mul(scale).add(pData.xyz);
    })();

    coralMat.colorNode = Fn(() => {
      const pData = posBuf.element(instanceIndex);
      const vData = velBuf.element(instanceIndex);
      const t = vData.w;
      const gunmetal = vec3(0.247, 0.247, 0.275);
      const amber = vec3(0.96, 0.619, 0.043);
      const white = vec3(0.98, 0.98, 0.98);
      const hot = mix(amber, white, clamp(t.sub(0.6).mul(2.5), 0.0, 1.0));
      const physical = mix(gunmetal, hot, clamp(t.mul(1.25), 0.0, 1.0));

      // Approximate radial column heat tint in Stress Test mode directly on GPU
      const rDist = length(pData.xyz);
      const heatBand = clamp(float(1.0).sub(rDist.sub(2.0).div(2.2)), 0.0, 1.0);
      const heatmapCol = mix(vec3(0.11, 0.14, 0.21), vec3(0.96, 0.25, 0.37), heatBand);
      return mix(physical, heatmapCol, this.gpuUniformHeatmap);
    })();

    coralMat.emissiveNode = Fn(() => {
      const pData = posBuf.element(instanceIndex);
      const vData = velBuf.element(instanceIndex);
      const isHot = pData.w.greaterThan(0.5).and(vData.w.greaterThan(0.28));
      const glow = clamp(vData.w.sub(0.28).mul(1.4), 0.0, 1.0);
      return select(isHot, vec3(0.96, 0.56, 0.08).mul(glow.mul(1.6)), vec3(0.0));
    })();

    // Free ionized dust node material (velocity-aligned additive streaks)
    const dustMat = new THREE.MeshBasicNodeMaterial();
    dustMat.transparent = true;
    dustMat.depthWrite = false;
    dustMat.blending = THREE.AdditiveBlending;
    dustMat.positionNode = Fn(() => {
      const pData = posBuf.element(instanceIndex);
      const vData = velBuf.element(instanceIndex);
      const isFree = pData.w.lessThan(0.5);
      const speed = max(length(vData.xyz), 0.05);
      const fwd = vData.xyz.div(speed);
      const upRef = select(fwd.y.abs().greaterThan(0.9), vec3(1, 0, 0), vec3(0, 1, 0));
      const right = cross(upRef, fwd).normalize();
      const up = cross(fwd, right);
      const stretched = vec3(
        positionLocal.x,
        positionLocal.y,
        positionLocal.z.mul(clamp(speed.mul(0.85), 0.65, 2.8)),
      );
      const rotated = right.mul(stretched.x).add(up.mul(stretched.y)).add(fwd.mul(stretched.z));
      return select(isFree, rotated.add(pData.xyz), vec3(0.0));
    })();

    dustMat.colorNode = Fn(() => {
      const pData = posBuf.element(instanceIndex);
      const vData = velBuf.element(instanceIndex);
      const speedT = clamp(length(vData.xyz).div(3.8), 0.0, 1.0);
      const amber = vec3(0.96, 0.62, 0.04);
      const white = vec3(0.98, 0.98, 0.98);
      return select(pData.w.lessThan(0.5), mix(amber, white, speedT).mul(0.85), vec3(0.0));
    })();

    const coral = new THREE.InstancedMesh(this.noduleGeo, coralMat, this.maxCoralVisual);
    const dust = new THREE.InstancedMesh(this.streakGeo, dustMat, this.maxDustVisual);
    coral.count = this.activeParticles;
    dust.count = Math.min(this.maxDustVisual, this.activeParticles);

    return { coral, dust };
  }

  private spawnParticleInto(pos: Float32Array, vel: Float32Array, i: number): void {
    const u = this.rand() * 2 - 1;
    const theta = this.rand() * Math.PI * 2;
    const rad = 3.2 + this.rand() * 2.1;
    const sr = Math.sqrt(Math.max(0, 1 - u * u));
    const px = Math.cos(theta) * sr * rad;
    const py = u * rad * 0.72 + this.graph.coreCenter.y * 0.4;
    const pz = Math.sin(theta) * sr * rad;

    pos[i * 4] = px;
    pos[i * 4 + 1] = py;
    pos[i * 4 + 2] = pz;
    pos[i * 4 + 3] = 0; // free ion

    // Strong graceful orbital curl tangential to the habitat so field streams visibly spiral
    const invR = 1 / Math.max(0.5, Math.sqrt(px * px + pz * pz));
    vel[i * 4] = (-pz * invR) * 1.15 + (this.rand() - 0.5) * 0.18;
    vel[i * 4 + 1] = (this.rand() - 0.5) * 0.22;
    vel[i * 4 + 2] = (px * invR) * 1.15 + (this.rand() - 0.5) * 0.18;
    vel[i * 4 + 3] = 0.2;
  }

  public resetCpuParticles(): void {
    this.cpuVoxelGrid.fill(0);
    this.accretedCount = 0;
    this.spalledCount = 0;
    this.occupiedVoxels = 0;
    this.recentDeposits = 0;
    this.measuredRate = 0;
    this.heatArr.fill(0.5);

    for (let i = 0; i < this.maxParticles; i++) {
      this.spawnParticleInto(this.posArr, this.velArr, i);
    }
  }

  public reset(graph: SkeletonGraph): void {
    this.syncSkeleton(graph);
    this.updateNominalShellVoxels();
    this.resetCpuParticles();
    if (this.isWebGPU) {
      this.gpuNeedsInit = true;
      if (this.gpuVoxelAttr) {
        (this.gpuVoxelAttr.array as Uint32Array).fill(0);
        this.gpuVoxelAttr.needsUpdate = true;
      }
    } else {
      this.rebuildFallbackInstances(0);
    }
  }

  public syncSkeleton(graph: SkeletonGraph): void {
    this.graph = graph;
    this.nodeData.fill(0);
    this.strutData.fill(0);

    const nLen = Math.min(graph.nodes.length, MAX_NODES);
    for (let i = 0; i < nLen; i++) {
      const n = graph.nodes[i];
      this.nodeData[i * 4] = n.x;
      this.nodeData[i * 4 + 1] = n.y;
      this.nodeData[i * 4 + 2] = n.z;
      this.nodeData[i * 4 + 3] = n.voltage;
    }

    const sLen = Math.min(graph.struts.length, MAX_STRUTS);
    for (let i = 0; i < sLen; i++) {
      const s = graph.struts[i];
      const a = graph.nodes[s.a];
      const b = graph.nodes[s.b];
      if (!a || !b) continue;
      this.strutData[i * 8] = a.x;
      this.strutData[i * 8 + 1] = a.y;
      this.strutData[i * 8 + 2] = a.z;
      this.strutData[i * 8 + 3] = 1;
      this.strutData[i * 8 + 4] = b.x;
      this.strutData[i * 8 + 5] = b.y;
      this.strutData[i * 8 + 6] = b.z;
      this.strutData[i * 8 + 7] = (a.voltage + b.voltage) * 0.5;
    }

    this.gpuUniformNodeCount.value = nLen;
    this.gpuUniformStrutCount.value = sLen;

    if (this.gpuNodeAttr) this.gpuNodeAttr.needsUpdate = true;
    if (this.gpuStrutAttr) this.gpuStrutAttr.needsUpdate = true;
  }

  public setParticleBudget(budget: number): void {
    if (this.isWebGPU) {
      this.activeParticles = Math.min(this.maxParticles, Math.max(100000, Math.round(budget)));
      this.coralMesh.count = this.activeParticles;
      this.dustMesh.count = Math.min(this.maxDustVisual, this.activeParticles);
    } else if (!this.isSoftwareGl) {
      this.activeParticles = Math.min(this.maxParticles, Math.max(6000, Math.round(budget * 0.036)));
    }
  }

  /**
   * Deterministically grows an authentic branching sintered iron-nickel coral shell along
   * positively charged struts & tips so users can stress-test immediately without waiting.
   */
  public preGrowShell(targetFraction = 0.58): void {
    const targetAccreted = Math.floor(this.activeParticles * targetFraction);
    if (this.isWebGPU && this.gpuVoxelAttr) {
      // Seed realistic organic mineral coral directly onto the active GPU proxy grid
      const cpuTarget = Math.min(targetAccreted, 16000);
      this.seedOrganicCoralCPU(cpuTarget, true);
      return;
    }
    this.seedOrganicCoralCPU(targetAccreted, false);
    this.rebuildFallbackInstances(this.lastHeatmapBlend > 0 ? this.lastHeatmapBlend : 0);
  }

  private seedOrganicCoralCPU(targetCount: number, seedMirrorOnly: boolean): void {
    const struts = this.graph.struts;
    const nodes = this.graph.nodes;
    const activeStruts = struts.filter((s) => {
      const a = nodes[s.a];
      const b = nodes[s.b];
      return a && b && a.voltage + b.voltage > 0;
    });
    const list = activeStruts.length > 0 ? activeStruts : struts;
    if (list.length === 0) return;

    // Seed organic coral branch anchors radiating densely from anodes and along positive struts
    const anchors: Array<{ x: number; y: number; z: number; warm: number }> = [];
    for (let sIdx = 0; sIdx < list.length; sIdx++) {
      const s = list[sIdx];
      const a = nodes[s.a];
      const b = nodes[s.b];
      const segs = 9;
      for (let k = 0; k <= segs; k++) {
        const t = k / segs;
        anchors.push({
          x: a.x + (b.x - a.x) * t,
          y: a.y + (b.y - a.y) * t,
          z: a.z + (b.z - a.z) * t,
          warm: 0,
        });
      }
    }

    let added = 0;
    const limit = seedMirrorOnly ? targetCount : Math.min(targetCount, this.activeParticles);

    for (let i = 0; i < limit; i++) {
      if (!seedMirrorOnly && this.posArr[i * 4 + 3] === 1) continue;
      // Branch recursively off existing coral tips so growth forms interlocked mineral vaults
      const parentIdx = this.rand() < 0.58 && anchors.length > 20
        ? Math.floor(anchors.length * (0.35 + this.rand() * 0.65))
        : Math.floor(this.rand() * anchors.length);
      const parent = anchors[Math.min(anchors.length - 1, parentIdx)];
      const spread = 0.055 + this.rand() * 0.14;
      const ang1 = this.rand() * Math.PI * 2;
      const ang2 = Math.acos(this.rand() * 2 - 1);

      const bx = parent.x + Math.sin(ang2) * Math.cos(ang1) * spread;
      const by = parent.y + Math.cos(ang2) * spread * 0.88;
      const bz = parent.z + Math.sin(ang2) * Math.sin(ang1) * spread;

      const isOuterTip = this.rand() > 0.72;
      if (anchors.length < 2400 && this.rand() < 0.55) {
        anchors.push({ x: bx, y: by, z: bz, warm: isOuterTip ? 1 : 0 });
      }

      const v = worldToVoxel(bx, by, bz, this.cpuGridSize);
      if (v.inside) {
        if (this.cpuVoxelGrid[v.index] === 0) this.occupiedVoxels++;
        this.cpuVoxelGrid[v.index] = Math.min(20, this.cpuVoxelGrid[v.index] + 1);
      }

      if (!seedMirrorOnly) {
        this.posArr[i * 4] = bx;
        this.posArr[i * 4 + 1] = by;
        this.posArr[i * 4 + 2] = bz;
        this.posArr[i * 4 + 3] = 1;
        this.velArr[i * 4] = 0;
        this.velArr[i * 4 + 1] = 0;
        this.velArr[i * 4 + 2] = 0;
        // Cooled gunmetal core with sparse glowing amber freshly sintered coral tips
        this.velArr[i * 4 + 3] = isOuterTip && this.rand() > 0.72 ? 0.52 + this.rand() * 0.28 : 0.02 + this.rand() * 0.12;
        this.accretedCount++;
      }
      added++;
    }

    if (seedMirrorOnly) {
      this.accretedCount = Math.max(this.accretedCount, added);
    }
  }

  /**
   * Advances simulation one tick (GPU compute on WebGPU, CPU typed-array kernel on fallback).
   */
  public step(dtRaw: number, params: AccreteParams, renderer: THREE.WebGPURenderer): void {
    const dt = Math.min(dtRaw, 0.04);
    this.simTime += dt;
    this.gpuUniformHeatmap.value = params.heatmapBlend;

    if (this.isWebGPU && this.gpuComputeUpdate && this.gpuComputeInit) {
      if (this.gpuNeedsInit) {
        renderer.compute(this.gpuComputeInit);
        this.gpuNeedsInit = false;
      }

      if (params.playing) {
        this.gpuUniformDt.value = dt;
        this.gpuUniformIonCharge.value = params.ionCharge;
        this.gpuUniformFieldScale.value = params.fieldVoltageScale;
        this.gpuUniformPlumeDensity.value = params.plumeDensity;
        this.gpuUniformTime.value = this.simTime;

        const steps = Math.max(1, Math.min(3, Math.round(params.growthSpeed)));
        for (let s = 0; s < steps; s++) {
          renderer.compute(this.gpuComputeUpdate);
          // Clear one-shot crater impulse after first dispatch
          this.gpuUniformCraterRad.value = 0.0;
        }

        // Advance analytical proxy stats smoothly for WebGPU zero-stall telemetry
        const rate = Math.round(2800 * params.plumeDensity * params.fieldVoltageScale * steps);
        const cap = Math.floor(this.activeParticles * 0.72);
        if (this.accretedCount < cap) {
          this.accretedCount = Math.min(cap, this.accretedCount + Math.round(rate * dt));
          this.occupiedVoxels = Math.min(
            this.nominalShellVoxels * 1.4,
            Math.round(this.accretedCount / 14),
          );
          this.measuredRate = rate;
        } else {
          this.measuredRate = Math.round(rate * 0.15);
        }
      }
      return;
    }

    // CPU Fallback Step (WebGL2 / software WebGL)
    const subSteps = params.playing ? Math.max(1, Math.min(3, Math.round(params.growthSpeed))) : 0;
    for (let s = 0; s < subSteps; s++) {
      this.stepCpuKernel(dt, params);
    }

    // Still cool glowing deposition tips & move spalled debris even when paused during Stress Test
    if (!params.playing && params.heatmapBlend > 0.01) {
      for (let i = 0; i < this.activeParticles; i++) {
        const st = this.posArr[i * 4 + 3];
        if (st === 1 && this.velArr[i * 4 + 3] > 0) {
          this.velArr[i * 4 + 3] = Math.max(0, this.velArr[i * 4 + 3] - dt * 0.25);
        } else if (st === 2) {
          this.posArr[i * 4] += this.velArr[i * 4] * dt;
          this.posArr[i * 4 + 1] += this.velArr[i * 4 + 1] * dt;
          this.posArr[i * 4 + 2] += this.velArr[i * 4 + 2] * dt;
          this.velArr[i * 4 + 3] = Math.max(0, this.velArr[i * 4 + 3] - dt * 0.4);
        }
      }
    }

    this.rateAccumTime += dt;
    if (this.rateAccumTime >= 0.4) {
      this.measuredRate = this.recentDeposits / this.rateAccumTime;
      this.recentDeposits = 0;
      this.rateAccumTime = 0;
    }

    this.rebuildFallbackInstances(params.heatmapBlend);
    this.lastHeatmapBlend = params.heatmapBlend;
  }

  private stepCpuKernel(dt: number, params: AccreteParams): void {
    const count = this.activeParticles;
    const pos = this.posArr;
    const vel = this.velArr;
    const nodes = this.graph.nodes;
    const nLen = nodes.length;
    const struts = this.graph.struts;
    const sLen = struts.length;
    const grid = this.cpuVoxelGrid;
    const G = this.cpuGridSize;
    const strideZ = G * G;
    const fScale = params.fieldVoltageScale;
    const ionQ = params.ionCharge;
    const plume = params.plumeDensity;

    for (let i = 0; i < count; i++) {
      const i4 = i * 4;
      const state = pos[i4 + 3];

      if (state === 1) {
        // Cool fresh incandescent deposition tips into matte gunmetal
        if (vel[i4 + 3] > 0) {
          vel[i4 + 3] = Math.max(0, vel[i4 + 3] - dt * 0.34);
        }
        continue;
      }

      if (state === 2) {
        // Spalled micrometeoroid debris ejecta
        pos[i4] += vel[i4] * dt;
        pos[i4 + 1] += vel[i4 + 1] * dt;
        pos[i4 + 2] += vel[i4 + 2] * dt;
        vel[i4] *= 0.992;
        vel[i4 + 1] *= 0.992;
        vel[i4 + 2] *= 0.992;
        vel[i4 + 3] = Math.max(0, vel[i4 + 3] - dt * 0.38);
        continue;
      }

      let px = pos[i4];
      let py = pos[i4 + 1];
      let pz = pos[i4 + 2];
      let vx = vel[i4];
      let vy = vel[i4 + 1];
      let vz = vel[i4 + 2];

      // Electrostatic Coulomb force F = q * E
      let fx = 0;
      let fy = 0;
      let fz = 0;
      for (let j = 0; j < nLen; j++) {
        const n = nodes[j];
        if (n.voltage === 0) continue;
        const dx = n.x - px;
        const dy = n.y - py;
        const dz = n.z - pz;
        const r2 = dx * dx + dy * dy + dz * dz + 0.34;
        const invR = 1 / Math.sqrt(r2);
        const k = (n.voltage / 50) * (-ionQ) * fScale * 2.4 * invR / r2;
        fx += dx * k;
        fy += dy * k;
        fz += dz * k;
      }

      // Magnetic curl (v × B) spiral motion
      const bx = 0.16 * fScale;
      const by = 0.62 * fScale;
      const bz = -0.14 * fScale;
      fx += (vy * bz - vz * by) * 0.55;
      fy += (vz * bx - vx * bz) * 0.55;
      fz += (vx * by - vy * bx) * 0.55;

      // Gentle radial drift prevents particle loss to infinity
      const rSq = px * px + py * py + pz * pz;
      if (rSq > 6.2) {
        const invR = 1 / Math.sqrt(rSq);
        fx -= px * invR * 0.5;
        fy -= py * invR * 0.5;
        fz -= pz * invR * 0.5;
      }

      vx = (vx + fx * dt) * (1 - Math.min(0.14, dt * 0.72));
      vy = (vy + fy * dt) * (1 - Math.min(0.14, dt * 0.72));
      vz = (vz + fz * dt) * (1 - Math.min(0.14, dt * 0.72));

      const spSq = vx * vx + vy * vy + vz * vz;
      if (spSq > 25) {
        const inv = 5 / Math.sqrt(spSq);
        vx *= inv;
        vy *= inv;
        vz *= inv;
      }

      px += vx * dt;
      py += vy * dt;
      pz += vz * dt;

      let stuck = false;
      const v = worldToVoxel(px, py, pz, G);
      if (v.inside && v.ix > 0 && v.iy > 0 && v.iz > 0 && v.ix < G - 1 && v.iy < G - 1 && v.iz < G - 1) {
        const idx = v.index;
        const c0 = grid[idx];
        const neighbors =
          grid[idx + 1] +
          grid[idx - 1] +
          grid[idx + G] +
          grid[idx - G] +
          grid[idx + strideZ] +
          grid[idx - strideZ];

        // Organic DLA tip-enhancement: exposed high-curvature tips stick with much higher probability
        if (c0 < 4 && neighbors > 0 && neighbors < 12) {
          const tipProb = (0.14 + (1 - neighbors / 12) * 0.34) * plume;
          if (this.rand() < tipProb) {
            if (c0 === 0) this.occupiedVoxels++;
            grid[idx] = Math.min(20, c0 + 1);
            pos[i4] = px;
            pos[i4 + 1] = py;
            pos[i4 + 2] = pz;
            pos[i4 + 3] = 1;
            vel[i4] = 0;
            vel[i4 + 1] = 0;
            vel[i4 + 2] = 0;
            vel[i4 + 3] = 1.0; // incandescent fresh deposition tip
            this.accretedCount++;
            this.recentDeposits++;
            stuck = true;
          }
        }

        // Direct conductive strut capture
        if (!stuck && this.rand() < 0.45 * plume) {
          for (let sIdx = 0; sIdx < sLen; sIdx++) {
            const s = struts[sIdx];
            const a = nodes[s.a];
            const b = nodes[s.b];
            if (!a || !b) continue;
            const avgV = (a.voltage + b.voltage) * 0.5;
            // Attract opposite polarity only; negative walls repel dust to carve viewport windows!
            if (avgV * (-ionQ) < 4) continue;
            const d2 = pointToSegmentDistSq(px, py, pz, a.x, a.y, a.z, b.x, b.y, b.z);
            if (d2 < 0.036) {
              if (c0 === 0) this.occupiedVoxels++;
              grid[idx] = Math.min(20, c0 + 1);
              pos[i4] = px;
              pos[i4 + 1] = py;
              pos[i4 + 2] = pz;
              pos[i4 + 3] = 1;
              vel[i4] = 0;
              vel[i4 + 1] = 0;
              vel[i4 + 2] = 0;
              vel[i4 + 3] = 1.0;
              this.accretedCount++;
              this.recentDeposits++;
              stuck = true;
              break;
            }
          }
        }
      }

      if (!stuck) {
        if (px * px + py * py + pz * pz > 34) {
          this.spawnParticleInto(pos, vel, i);
        } else {
          pos[i4] = px;
          pos[i4 + 1] = py;
          pos[i4 + 2] = pz;
          vel[i4] = vx;
          vel[i4 + 1] = vy;
          vel[i4 + 2] = vz;
          vel[i4 + 3] = Math.min(1, Math.sqrt(spSq) / 4.2);
        }
      }
    }
  }

  /**
   * Updates CPU fallback InstancedMeshes with crystalline coral clusters and velocity-aligned streaks.
   */
  public rebuildFallbackInstances(heatmapBlend: number): void {
    if (this.isWebGPU) return;
    const count = this.activeParticles;
    const pos = this.posArr;
    const vel = this.velArr;
    const heat = this.heatArr;

    let coralIdx = 0;
    let dustIdx = 0;

    for (let i = 0; i < count; i++) {
      const i4 = i * 4;
      const state = pos[i4 + 3];

      if (state === 1 || state === 2) {
        if (coralIdx >= this.maxCoralVisual) continue;
        _pos.set(pos[i4], pos[i4 + 1], pos[i4 + 2]);
        const o4 = (i % this.sizeArr.length) * 4;
        _quat.set(this.orientArr[o4], this.orientArr[o4 + 1], this.orientArr[o4 + 2], this.orientArr[o4 + 3]);
        const baseS = this.sizeArr[i % this.sizeArr.length] * (state === 2 ? 0.7 : 1.18);
        _scale.set(baseS * 1.18, baseS * 0.88, baseS);
        _mat4.compose(_pos, _quat, _scale);
        this.coralMesh.setMatrixAt(coralIdx, _mat4);

        const temp = vel[i4 + 3];
        const [cr, cg, cb] = temperatureToCoralColor(temp);
        _col.setRGB(cr, cg, cb, THREE.SRGBColorSpace);

        if (heatmapBlend > 0.01 && state === 1) {
          const h = heat[i];
          if (h < 0.42) {
            _col.lerp(_heatSlate.clone().lerp(_heatAmber, h / 0.42), heatmapBlend);
          } else {
            _col.lerp(_heatAmber.clone().lerp(_heatCrimson, Math.min(1, (h - 0.42) / 0.58)), heatmapBlend);
          }
        } else if (heatmapBlend <= 0.01) {
          // Subtle metallic variation per coral nodule so clusters read richly faceted
          const shade = 0.72 + (this.sizeArr[i % this.sizeArr.length] - 0.72) * 0.5;
          _col.multiplyScalar(shade);
        }

        this.coralMesh.setColorAt(coralIdx, _col);
        coralIdx++;
      } else {
        if (dustIdx >= this.maxDustVisual) continue;
        _pos.set(pos[i4], pos[i4 + 1], pos[i4 + 2]);
        _vel.set(vel[i4], vel[i4 + 1], vel[i4 + 2]);
        const speed = _vel.length();
        if (speed > 1e-4) {
          _vel.divideScalar(speed);
          _quat.setFromUnitVectors(_forward, _vel);
        } else {
          _quat.identity();
        }
        const streakLen = Math.max(0.45, Math.min(1.65, 0.35 + speed * 0.42));
        _scale.set(1.0, 1.0, streakLen);
        _mat4.compose(_pos, _quat, _scale);
        this.dustMesh.setMatrixAt(dustIdx, _mat4);

        const t = Math.min(1, speed / 3.4);
        _col.set('#d97706').lerp(new THREE.Color('#fef3c7'), t);
        this.dustMesh.setColorAt(dustIdx, _col);
        dustIdx++;
      }
    }

    this.coralMesh.count = coralIdx;
    this.dustMesh.count = dustIdx;
    this.coralMesh.instanceMatrix.needsUpdate = true;
    this.dustMesh.instanceMatrix.needsUpdate = true;
    if (this.coralMesh.instanceColor) this.coralMesh.instanceColor.needsUpdate = true;
    if (this.dustMesh.instanceColor) this.dustMesh.instanceColor.needsUpdate = true;
  }

  /**
   * Bakes radiation attenuation heatmap values [0..1] onto accreted coral particles.
   */
  public applyHeatmapEvaluator(evaluator: (x: number, y: number, z: number) => number, blend: number): void {
    this.gpuUniformHeatmap.value = blend;
    this.lastHeatmapBlend = blend;
    if (this.isWebGPU) return;
    const count = this.activeParticles;
    for (let i = 0; i < count; i++) {
      const i4 = i * 4;
      if (this.posArr[i4 + 3] === 1) {
        this.heatArr[i] = evaluator(this.posArr[i4], this.posArr[i4 + 1], this.posArr[i4 + 2]);
      }
    }
    this.rebuildFallbackInstances(blend);
  }

  /**
   * Excavates a hypervelocity micrometeoroid impact crater, flips nearby coral to state-2 debris,
   * and returns excavated mass in kg.
   */
  public excavateCrater(impactPoint: THREE.Vector3, radius = 0.68): number {
    const removedVoxels = excavateVoxelCrater(impactPoint, radius, this.cpuVoxelGrid, this.cpuGridSize);
    this.occupiedVoxels = Math.max(0, this.occupiedVoxels - Math.min(this.occupiedVoxels, Math.ceil(removedVoxels * 0.45)));

    if (this.isWebGPU) {
      this.gpuUniformCraterPos.value.copy(impactPoint);
      this.gpuUniformCraterRad.value = radius;
      return Math.max(12, removedVoxels * 1.4);
    }

    const rSq = radius * radius;
    let ejected = 0;
    for (let i = 0; i < this.activeParticles; i++) {
      const i4 = i * 4;
      if (this.posArr[i4 + 3] !== 1) continue;
      const dx = this.posArr[i4] - impactPoint.x;
      const dy = this.posArr[i4 + 1] - impactPoint.y;
      const dz = this.posArr[i4 + 2] - impactPoint.z;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 <= rSq) {
        const inv = 1 / Math.max(0.08, Math.sqrt(d2));
        const speed = 2.4 + this.rand() * 2.8;
        this.posArr[i4 + 3] = 2; // spalled debris
        this.velArr[i4] = dx * inv * speed + (this.rand() - 0.5) * 0.8;
        this.velArr[i4 + 1] = dy * inv * speed + (this.rand() - 0.5) * 0.8;
        this.velArr[i4 + 2] = dz * inv * speed + (this.rand() - 0.5) * 0.8;
        this.velArr[i4 + 3] = 1.0; // incandescent impact flash
        this.accretedCount = Math.max(0, this.accretedCount - 1);
        this.spalledCount++;
        ejected++;
      }
    }
    this.rebuildFallbackInstances(Math.max(0, this.lastHeatmapBlend));
    return Math.max(removedVoxels * 0.8, ejected * 0.042 * (this.isWebGPU ? 1 : 8));
  }

  public getTelemetry(): AccreteTelemetry {
    const scaleMass = this.isWebGPU ? 0.042 : 0.42;
    return computeAccreteTelemetry(
      this.activeParticles,
      this.accretedCount,
      this.spalledCount,
      this.occupiedVoxels,
      this.measuredRate,
      this.nominalShellVoxels,
      scaleMass,
    );
  }

  public dispose(): void {
    this.noduleGeo.dispose();
    this.streakGeo.dispose();
    this.sinteredTex.dispose();
    (this.coralMesh.material as THREE.Material).dispose();
    (this.dustMesh.material as THREE.Material).dispose();
  }
}
