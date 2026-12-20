import * as THREE from 'three/webgpu';
import { pass } from 'three/tsl';
import { bloom } from 'three/examples/jsm/tsl/display/BloomNode.js';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { SkeletonManager } from './SkeletonManager';
import { AccreteCompute, AccreteParams } from '../sim/AccreteCompute';
import { StressSolver } from '../sim/StressSolver';
import { DEMO_STEPS, HudActions, HudController, HudSnapshot } from '../ui/HudController';
import { AppMode, PresetId, VoltageValue, doseToHeatFactor } from '../sim/physics';

function detectSoftwareGl(): boolean {
  try {
    const gl = document.createElement('canvas').getContext('webgl2');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param));
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return false;
  }
}

const DEFAULT_CAM_POS = new THREE.Vector3(8.2, 4.4, 9.8);
const DEFAULT_CAM_TARGET = new THREE.Vector3(0, -0.15, 0);

export class AccreteEngine {
  public readonly hudController = new HudController();
  public readonly actions: HudActions;

  private container: HTMLElement;
  private renderer: THREE.WebGPURenderer | null = null;
  private renderPipeline: THREE.RenderPipeline | null = null;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls | null = null;
  private skeleton: SkeletonManager;
  private compute: AccreteCompute | null = null;
  private stress: StressSolver;

  private isWebGPU = false;
  private isSoftwareGl = false;
  private mode: AppMode = 'skeleton';
  private hudVisible = true;
  private disposed = false;

  private params: AccreteParams = {
    playing: false,
    ionCharge: -1,
    plumeDensity: 1.0,
    fieldVoltageScale: 1.0,
    growthSpeed: 2,
    heatmapBlend: 0,
    particleBudget: 250000,
  };

  private frameId = 0;
  private lastTime = 0;
  private elapsed = 0;
  private cameraResetActive = false;
  private heatmapDirty = false;
  private stressEvalAccum = 0;

  // Live narrated demo state
  private demoStep: number | null = null;
  private demoElapsed = 0;
  private demoCamGoal: THREE.Vector3 | null = null;
  private demoSecondMeteorFired = false;

  // Input / raycasting helpers (pre-allocated to avoid GC churn)
  private raycaster = new THREE.Raycaster();
  private pointerNdc = new THREE.Vector2();
  private pointerDownPos = new THREE.Vector2();
  private lastHoverCheck = 0;
  private boundResize: (() => void) | null = null;
  private boundPointerDown: ((e: PointerEvent) => void) | null = null;
  private boundPointerUp: ((e: PointerEvent) => void) | null = null;
  private boundPointerMove: ((e: PointerEvent) => void) | null = null;
  private boundUnbindKeys: (() => void) | null = null;

  constructor(container: HTMLElement) {
    this.container = container;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#09090b');
    this.scene.fog = new THREE.FogExp2('#09090b', 0.024);

    const w = Math.max(1, container.clientWidth);
    const h = Math.max(1, container.clientHeight);
    this.camera = new THREE.PerspectiveCamera(42, w / h, 0.1, 160);
    this.camera.position.copy(DEFAULT_CAM_POS);

    this.skeleton = new SkeletonManager('GEODESIC_DOME');
    this.stress = new StressSolver();
    this.scene.add(this.skeleton.root);
    this.scene.add(this.stress.root);

    this.setupLighting();

    this.actions = {
      setMode: (mode) => this.setMode(mode),
      loadPreset: (preset) => this.loadPreset(preset),
      togglePlay: () => this.togglePlay(),
      resetCamera: () => {
        this.cameraResetActive = true;
      },
      toggleHud: () => {
        this.hudVisible = !this.hudVisible;
        this.emitHud(true);
      },
      setShowFieldLines: (show) => {
        this.skeleton.setShowFieldLines(show, this.mode);
        this.emitHud(true);
      },
      setWorkPlaneY: (y) => {
        this.skeleton.setWorkPlaneY(y);
        this.emitHud(true);
      },
      cycleSelectedVoltage: () => {
        if (this.skeleton.selectedNodeId !== null) {
          this.skeleton.cycleNodeVoltage(this.skeleton.selectedNodeId);
          this.compute?.syncSkeleton(this.skeleton.graph);
          this.emitHud(true);
        }
      },
      setAllVoltages: (v: VoltageValue) => {
        this.skeleton.setAllVoltages(v);
        this.compute?.syncSkeleton(this.skeleton.graph);
        this.emitHud(true);
      },
      setParticleBudget: (n) => {
        this.params.particleBudget = n;
        this.compute?.setParticleBudget(n);
        this.emitHud(true);
      },
      setIonCharge: (q) => {
        this.params.ionCharge = q;
        this.emitHud(true);
      },
      setPlumeDensity: (d) => {
        this.params.plumeDensity = d;
        this.emitHud(true);
      },
      setFieldVoltageScale: (s) => {
        this.params.fieldVoltageScale = s;
        this.skeleton.rebuildFieldLines(s);
        this.emitHud(true);
      },
      setGrowthSpeed: (g) => {
        this.params.growthSpeed = g;
        this.emitHud(true);
      },
      resetSimulation: () => {
        this.stress.resetDamages();
        this.compute?.reset(this.skeleton.graph);
        this.heatmapDirty = true;
        this.evaluateStress(true);
        this.emitHud(true);
      },
      preGrowShell: () => {
        this.compute?.preGrowShell(0.58);
        this.heatmapDirty = true;
        this.evaluateStress(true);
        this.emitHud(true);
      },
      setFlareAngles: (az, el) => {
        this.stress.setFlareAngles(az, el);
        this.heatmapDirty = true;
        this.evaluateStress(true);
        this.emitHud(true);
      },
      setFlareActive: (active) => {
        this.stress.setFlareActive(active, this.mode === 'stress');
        this.heatmapDirty = true;
        this.evaluateStress(true);
        this.emitHud(true);
      },
      setFlareIntensity: (intensity) => {
        this.stress.flareIntensity = intensity;
        this.heatmapDirty = true;
        this.evaluateStress(true);
        this.emitHud(true);
      },
      fireRandomMeteor: () => {
        const hit = this.pickRepresentativeImpactPoint();
        this.launchMeteorAt(hit);
      },
      startDemo: () => this.startDemo(),
      stopDemo: () => this.stopDemo(),
      goToDemoStep: (step) => this.applyDemoStep(step),
    };
  }

  private setupLighting(): void {
    // Cool cosmic fill vs warm directional key sun for high-contrast metallic sculpting
    const hemi = new THREE.HemisphereLight('#a5b4fc', '#141418', 0.85);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight('#fff2dc', 2.4);
    key.position.set(9, 11, 8);
    key.castShadow = false; // enabled conditionally after software-GL check
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.camera.near = 1;
    key.shadow.camera.far = 30;
    key.shadow.camera.left = -6;
    key.shadow.camera.right = 6;
    key.shadow.camera.top = 6;
    key.shadow.camera.bottom = -6;
    key.shadow.bias = -0.0005;
    key.shadow.normalBias = 0.025;
    key.name = 'sun_key';
    this.scene.add(key);

    // Sharp cool rim light separating brushed gunmetal coral from obsidian void
    const rim = new THREE.DirectionalLight('#93c5fd', 1.25);
    rim.position.set(-8, 4, -9);
    this.scene.add(rim);

    // Subtle warm bounce from the Crew Core viewport side
    const bounce = new THREE.PointLight('#f59e0b', 1.2, 12, 1.8);
    bounce.position.set(0, 0.2, 0);
    this.scene.add(bounce);
  }

  public async init(): Promise<void> {
    this.isSoftwareGl = detectSoftwareGl();

    const renderer = new THREE.WebGPURenderer({
      antialias: !this.isSoftwareGl,
    });

    // Mac-friendly Retina cap: 1.5x stays razor-sharp while cutting fill-rate ~44% vs 2x
    renderer.setPixelRatio(this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.setSize(Math.max(1, this.container.clientWidth), Math.max(1, this.container.clientHeight));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.12;
    renderer.shadowMap.enabled = !this.isSoftwareGl;

    await renderer.init();

    if (this.disposed) {
      renderer.dispose();
      return;
    }

    this.renderer = renderer;
    const backend = renderer.backend as { isWebGPUBackend?: boolean };
    this.isWebGPU = Boolean(backend?.isWebGPUBackend);

    // Enable tight shadow caster only on hardware GPU
    const sunKey = this.scene.getObjectByName('sun_key') as THREE.DirectionalLight | undefined;
    if (sunKey && !this.isSoftwareGl) {
      sunKey.castShadow = true;
    }

    // Procedural RoomEnvironment studio reflection for sintered metallic luster
    try {
      const pmrem = new THREE.PMREMGenerator(renderer);
      const envScene = new RoomEnvironment();
      this.scene.environment = pmrem.fromScene(envScene, 0.04).texture;
      pmrem.dispose();
    } catch {
      // Non-fatal: metallic surfaces still lit by 3-point rig
    }

    // Subtle selective bloom strictly on real WebGPU hardware (zero haze, zero SwiftShader stall)
    if (this.isWebGPU && !this.isSoftwareGl) {
      try {
        const pipeline = new THREE.RenderPipeline(renderer);
        const scenePass = pass(this.scene, this.camera);
        const colorTex = scenePass.getTextureNode('output');
        const bloomNode = bloom(colorTex, 0.34, 0.38, 0.92);
        pipeline.outputNode = colorTex.add(bloomNode);
        this.renderPipeline = pipeline;
      } catch {
        this.renderPipeline = null;
      }
    }

    this.container.appendChild(renderer.domElement);
    renderer.domElement.style.display = 'block';
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    renderer.domElement.setAttribute('data-testid', 'accrete-canvas');

    this.controls = new OrbitControls(this.camera, renderer.domElement);
    this.controls.enableDamping = !this.isSoftwareGl;
    this.controls.dampingFactor = 0.06;
    this.controls.minDistance = 2.6;
    this.controls.maxDistance = 22;
    this.controls.target.copy(DEFAULT_CAM_TARGET);
    this.controls.addEventListener('start', () => {
      this.cameraResetActive = false;
      this.demoCamGoal = null;
    });
    this.controls.update();

    this.compute = new AccreteCompute(
      this.skeleton.graph,
      this.isWebGPU,
      this.isSoftwareGl,
      this.params.particleBudget,
    );
    this.scene.add(this.compute.root);

    // Pre-warm initial dust cloud view invisibly (hidden until Accrete/Stress, or soft preview)
    this.compute.root.visible = false;
    this.skeleton.setModeVisibility(this.mode);
    this.stress.setVisible(false);

    this.attachEvents(renderer.domElement);
    this.boundUnbindKeys = this.hudController.bindShortcuts(this.actions);

    this.evaluateStress(true);
    this.emitHud(true);

    this.lastTime = performance.now();
    this.scheduleNextFrame();
  }

  private attachEvents(canvas: HTMLCanvasElement): void {
    this.boundResize = () => {
      if (!this.renderer) return;
      const w = Math.max(1, this.container.clientWidth);
      const h = Math.max(1, this.container.clientHeight);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h);
    };
    window.addEventListener('resize', this.boundResize);

    this.boundPointerDown = (e: PointerEvent) => {
      this.pointerDownPos.set(e.clientX, e.clientY);
    };
    canvas.addEventListener('pointerdown', this.boundPointerDown);

    this.boundPointerMove = (e: PointerEvent) => {
      if (this.mode !== 'skeleton') {
        this.skeleton.hoverReticle.visible = false;
        return;
      }
      const now = performance.now();
      if (now - this.lastHoverCheck < 40) return;
      this.lastHoverCheck = now;

      this.updatePointerNdc(e, canvas);
      this.raycaster.setFromCamera(this.pointerNdc, this.camera);
      const nodeHits = this.raycaster.intersectObjects(this.skeleton.nodePickMeshes, false);
      if (nodeHits.length > 0) {
        this.skeleton.hoverReticle.visible = false;
        canvas.style.cursor = 'pointer';
        return;
      }
      const planeHits = this.raycaster.intersectObject(this.skeleton.workPlaneCollider, false);
      if (planeHits.length > 0) {
        const p = planeHits[0].point;
        this.skeleton.hoverReticle.position.set(
          Math.round(p.x * 2) / 2,
          this.skeleton.workPlaneY + 0.015,
          Math.round(p.z * 2) / 2,
        );
        this.skeleton.hoverReticle.visible = true;
        canvas.style.cursor = 'crosshair';
      } else {
        this.skeleton.hoverReticle.visible = false;
        canvas.style.cursor = 'grab';
      }
    };
    canvas.addEventListener('pointermove', this.boundPointerMove);

    this.boundPointerUp = (e: PointerEvent) => {
      if (e.button !== 0) return;
      const dragDist = Math.hypot(e.clientX - this.pointerDownPos.x, e.clientY - this.pointerDownPos.y);
      if (dragDist > 5) return; // Ignore camera orbits

      this.updatePointerNdc(e, canvas);
      this.raycaster.setFromCamera(this.pointerNdc, this.camera);

      if (this.mode === 'stress') {
        // Click anywhere on structure to fire hypervelocity micrometeoroid impactor
        const targetSphere = new THREE.Sphere(
          new THREE.Vector3(
            this.skeleton.graph.coreCenter.x,
            this.skeleton.graph.coreCenter.y,
            this.skeleton.graph.coreCenter.z,
          ),
          this.skeleton.graph.boundsRadius * 0.85,
        );
        const hitPt = new THREE.Vector3();
        if (this.raycaster.ray.intersectSphere(targetSphere, hitPt)) {
          this.launchMeteorAt(hitPt);
        }
        return;
      }

      // Check existing node click first (cycles polarity + selects extend anchor in both Skeleton & Accrete modes)
      const nodeHits = this.raycaster.intersectObjects(this.skeleton.nodePickMeshes, false);
      if (nodeHits.length > 0) {
        const nodeId = nodeHits[0].object.userData.nodeId as number;
        this.skeleton.cycleNodeVoltage(nodeId);
        this.compute?.syncSkeleton(this.skeleton.graph);
        this.emitHud(true);
        return;
      }

      // In Skeleton mode, clicking the work plane adds a new joint & auto-links struts
      if (this.mode === 'skeleton') {
        const planeHits = this.raycaster.intersectObject(this.skeleton.workPlaneCollider, false);
        if (planeHits.length > 0) {
          const p = planeHits[0].point;
          const sx = Math.round(p.x * 2) / 2;
          const sz = Math.round(p.z * 2) / 2;
          this.skeleton.addNodeAt(sx, this.skeleton.workPlaneY, sz, 50);
          this.compute?.syncSkeleton(this.skeleton.graph);
          this.emitHud(true);
        }
      }
    };
    canvas.addEventListener('pointerup', this.boundPointerUp);
  }

  private updatePointerNdc(e: PointerEvent, canvas: HTMLCanvasElement): void {
    const rect = canvas.getBoundingClientRect();
    this.pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  }

  private pickRepresentativeImpactPoint(): THREE.Vector3 {
    const c = this.skeleton.graph.coreCenter;
    const r = this.skeleton.graph.boundsRadius * 0.72;
    const az = ((this.stress.azimuthDeg + (Math.random() - 0.5) * 70) * Math.PI) / 180;
    const el = ((this.stress.elevationDeg + (Math.random() - 0.5) * 40) * Math.PI) / 180;
    return new THREE.Vector3(
      c.x + Math.cos(az) * Math.cos(el) * r,
      c.y + Math.sin(el) * r,
      c.z + Math.sin(az) * Math.cos(el) * r,
    );
  }

  private launchMeteorAt(impactPoint: THREE.Vector3): void {
    if (!this.compute) return;
    this.stress.fireMicrometeoroid(impactPoint, this.camera.position, () => {
      const lostKg = this.compute ? this.compute.excavateCrater(impactPoint, 0.72) : 0;
      this.heatmapDirty = true;
      this.evaluateStress(true);
      this.emitHud(true);
      return lostKg;
    });
  }

  public setMode(mode: AppMode): void {
    this.mode = mode;
    this.skeleton.setModeVisibility(mode);
    this.stress.setVisible(mode === 'stress');

    if (this.compute) {
      if (mode === 'skeleton') {
        this.params.playing = false;
        this.params.heatmapBlend = 0;
        this.compute.setDustVisible(false);
        this.compute.root.visible = this.compute.getTelemetry().accretedCount > 0;
        this.skeleton.setCoreRadiationTint(0, false);
      } else if (mode === 'accrete') {
        this.compute.root.visible = true;
        this.compute.setDustVisible(true);
        this.params.playing = true;
        this.params.heatmapBlend = 0;
        this.skeleton.setCoreRadiationTint(0, false);
        this.compute.rebuildFallbackInstances(0);
      } else if (mode === 'stress') {
        this.compute.root.visible = true;
        this.compute.setDustVisible(false);
        this.params.playing = false;
        // If user enters Stress Test with only sparse dust plated, seed an organic coral vault
        if (this.compute.getTelemetry().shellCoveragePct < 22) {
          this.compute.preGrowShell(0.62);
        }
        this.params.heatmapBlend = 1.0;
        this.heatmapDirty = true;
        this.evaluateStress(true);
      }
    }

    this.emitHud(true);
  }

  public loadPreset(preset: PresetId): void {
    const graph = this.skeleton.loadPreset(preset);
    this.stress.resetDamages();
    this.compute?.reset(graph);
    if (this.mode === 'stress') {
      this.compute?.preGrowShell(0.56);
      this.heatmapDirty = true;
    } else if (this.compute) {
      this.compute.root.visible = this.mode === 'accrete';
    }
    this.evaluateStress(true);
    this.emitHud(true);
  }

  public togglePlay(): void {
    if (this.mode === 'skeleton') {
      this.setMode('accrete');
      return;
    }
    if (this.mode === 'stress') {
      this.stress.setFlareActive(!this.stress.flareActive, true);
      this.heatmapDirty = true;
      this.evaluateStress(true);
      this.emitHud(true);
      return;
    }
    this.params.playing = !this.params.playing;
    this.emitHud(true);
  }

  public startDemo(): void {
    this.hudVisible = true;
    this.loadPreset('GEODESIC_DOME');
    this.applyDemoStep(1);
  }

  public stopDemo(): void {
    this.demoStep = null;
    this.demoElapsed = 0;
    this.demoCamGoal = null;
    this.emitHud(true);
  }

  private applyDemoStep(step: number): void {
    const clamped = Math.max(1, Math.min(DEMO_STEPS.length, step));
    this.demoStep = clamped;
    this.demoElapsed = 0;
    this.demoSecondMeteorFired = false;
    this.cameraResetActive = false;

    if (clamped === 1) {
      this.stress.resetDamages();
      this.compute?.reset(this.skeleton.graph);
      this.skeleton.setShowFieldLines(true, 'skeleton');
      this.setMode('skeleton');
      this.demoCamGoal = new THREE.Vector3(8.2, 4.4, 10.2);
    } else if (clamped === 2) {
      this.params.fieldVoltageScale = 1.4;
      this.params.plumeDensity = 1.3;
      this.skeleton.rebuildFieldLines(1.4);
      this.skeleton.setShowFieldLines(true, 'accrete');
      this.setMode('accrete');
      this.demoCamGoal = new THREE.Vector3(-8.8, 3.8, 9.6);
    } else if (clamped === 3) {
      this.setMode('accrete');
      if (this.compute && this.compute.getTelemetry().shellCoveragePct < 30) {
        this.compute.preGrowShell(0.62);
      }
      this.params.playing = true;
      this.demoCamGoal = new THREE.Vector3(7.4, 6.2, 9.4);
    } else if (clamped === 4) {
      this.stress.setFlareAngles(36, 28);
      this.stress.setFlareActive(true, true);
      this.setMode('stress');
      this.demoCamGoal = new THREE.Vector3(8.6, 4.8, 10.2);
    } else if (clamped === 5) {
      this.stress.setFlareActive(true, true);
      this.setMode('stress');
      this.demoCamGoal = new THREE.Vector3(8.2, 4.2, 10.0);
      this.launchMeteorAt(new THREE.Vector3(1.1, 0.9, 1.9));
    }

    this.emitHud(true);
  }

  private evaluateStress(forceBake = false): void {
    if (!this.compute) return;
    const acc = this.compute.getTelemetry();
    const s = this.stress.evaluate(
      this.skeleton.graph.coreCenter,
      this.skeleton.graph.coreRadius,
      this.compute.cpuVoxelGrid,
      this.compute.cpuGridSize,
      acc.massKg,
    );

    if (this.mode === 'stress') {
      this.skeleton.setCoreRadiationTint(doseToHeatFactor(s.coreDoseMsvHr), true);
      if (forceBake || this.heatmapDirty) {
        const coreCenter = this.skeleton.graph.coreCenter;
        const coreRadius = this.skeleton.graph.coreRadius;
        const grid = this.compute.cpuVoxelGrid;
        const gSize = this.compute.cpuGridSize;
        this.compute.applyHeatmapEvaluator(
          (x, y, z) => this.stress.samplePointHeat(x, y, z, coreCenter, coreRadius, grid, gSize),
          this.params.heatmapBlend,
        );
        this.heatmapDirty = false;
      }
    }
  }

  private emitHud(force = false): void {
    const selected = this.skeleton.graph.nodes.find((n) => n.id === this.skeleton.selectedNodeId);
    const snap: HudSnapshot = {
      mode: this.mode,
      preset: this.skeleton.graph.preset,
      playing: this.params.playing,
      hudVisible: this.hudVisible,
      isWebGPU: this.isWebGPU,
      isSoftwareGl: this.isSoftwareGl,
      nodeCount: this.skeleton.graph.nodes.length,
      strutCount: this.skeleton.graph.struts.length,
      selectedNodeId: this.skeleton.selectedNodeId,
      selectedNodeVoltage: selected?.voltage ?? 0,
      showFieldLines: this.skeleton.showFieldLines,
      workPlaneY: this.skeleton.workPlaneY,
      particleBudget: this.params.particleBudget,
      ionCharge: this.params.ionCharge,
      plumeDensity: this.params.plumeDensity,
      fieldVoltageScale: this.params.fieldVoltageScale,
      growthSpeed: this.params.growthSpeed,
      demoStep: this.demoStep,
      demoElapsed: this.demoElapsed,
      demoDuration:
        this.demoStep !== null ? (DEMO_STEPS[this.demoStep - 1]?.durationSec ?? 5.5) : 0,
      accrete: this.compute
        ? this.compute.getTelemetry()
        : {
            totalParticles: 0,
            accretedCount: 0,
            freeCount: 0,
            spalledCount: 0,
            massKg: 0,
            shellCoveragePct: 0,
            avgWallThicknessMm: 0,
            depositionRate: 0,
            occupiedVoxels: 0,
          },
      stress: this.stress.getTelemetry(),
    };
    this.hudController.emit(snap, force);
  }

  private afterSoftwareDraw(cb: () => void): void {
    if (!this.renderer || this.disposed) return;
    const gl = (this.renderer.backend as { gl?: WebGL2RenderingContext })?.gl;
    if (gl && typeof gl.fenceSync === 'function') {
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (this.disposed) {
          if (sync) gl.deleteSync(sync);
          return;
        }
        const st = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (st === gl.UNSIGNALED) {
          this.frameId = window.setTimeout(poll, 6);
        } else {
          if (sync) gl.deleteSync(sync);
          this.frameId = window.setTimeout(cb, 80);
        }
      };
      this.frameId = window.setTimeout(poll, 6);
    } else {
      this.frameId = window.setTimeout(cb, 85);
    }
  }

  private scheduleNextFrame(): void {
    if (this.disposed) return;
    if (this.isSoftwareGl) {
      this.afterSoftwareDraw(() => this.tick());
    } else {
      this.frameId = requestAnimationFrame(() => this.tick());
    }
  }

  private tick(): void {
    if (this.disposed || !this.renderer) return;

    const now = performance.now();
    const dt = Math.min(0.05, Math.max(0.001, (now - this.lastTime) / 1000));
    this.lastTime = now;
    this.elapsed += dt;

    // Advance live narrated demo timer, flare sweep & second meteoroid impact
    if (this.demoStep !== null) {
      const info = DEMO_STEPS[this.demoStep - 1];
      this.demoElapsed += dt;

      if (this.demoStep === 4) {
        this.stress.setFlareAngles(36 + this.demoElapsed * 24, 28);
        this.heatmapDirty = true;
      } else if (this.demoStep === 5 && !this.demoSecondMeteorFired && this.demoElapsed > 2.2) {
        this.demoSecondMeteorFired = true;
        this.launchMeteorAt(new THREE.Vector3(-1.4, 0.65, 1.75));
      }

      if (info && this.demoElapsed >= info.durationSec) {
        if (this.demoStep < DEMO_STEPS.length) {
          this.applyDemoStep(this.demoStep + 1);
        } else {
          this.stopDemo();
        }
      }
    }

    // Smooth exponential camera reset / demo glide
    if (this.cameraResetActive && this.controls) {
      const k = 1 - Math.exp(-7 * dt);
      this.camera.position.lerp(DEFAULT_CAM_POS, k);
      this.controls.target.lerp(DEFAULT_CAM_TARGET, k);
      if (this.camera.position.distanceTo(DEFAULT_CAM_POS) < 0.04) {
        this.camera.position.copy(DEFAULT_CAM_POS);
        this.controls.target.copy(DEFAULT_CAM_TARGET);
        this.cameraResetActive = false;
      }
    } else if (this.demoCamGoal && this.controls) {
      const k = 1 - Math.exp(-2.6 * dt);
      this.camera.position.lerp(this.demoCamGoal, k);
      this.controls.target.lerp(DEFAULT_CAM_TARGET, k);
    }

    this.controls?.update();

    if (this.compute && (this.mode !== 'skeleton' || this.compute.getTelemetry().accretedCount > 0)) {
      this.compute.step(dt, this.params, this.renderer);
    }

    this.stress.update(dt, this.elapsed);

    if (this.mode === 'stress') {
      this.stressEvalAccum += dt;
      if (this.stressEvalAccum >= 0.45 || this.heatmapDirty) {
        this.stressEvalAccum = 0;
        this.evaluateStress(false);
      }
    }

    // Subtle slow orbital float on E-field group glow doesn't distort real positions
    if (this.renderPipeline) {
      this.renderPipeline.render();
    } else {
      this.renderer.render(this.scene, this.camera);
    }

    this.emitHud(false);
    this.scheduleNextFrame();
  }

  public dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.frameId);
    window.clearTimeout(this.frameId);
    if (this.boundResize) window.removeEventListener('resize', this.boundResize);
    if (this.boundUnbindKeys) this.boundUnbindKeys();
    const canvas = this.renderer?.domElement;
    if (canvas) {
      if (this.boundPointerDown) canvas.removeEventListener('pointerdown', this.boundPointerDown);
      if (this.boundPointerUp) canvas.removeEventListener('pointerup', this.boundPointerUp);
      if (this.boundPointerMove) canvas.removeEventListener('pointermove', this.boundPointerMove);
    }
    this.controls?.dispose();
    this.skeleton.dispose();
    this.compute?.dispose();
    this.stress.dispose();
    this.renderer?.dispose();
    if (canvas && canvas.parentElement === this.container) {
      this.container.removeChild(canvas);
    }
  }
}
