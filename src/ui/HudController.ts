import { AccreteTelemetry, AppMode, PresetId, StressTelemetry, VoltageValue } from '../sim/physics';

export interface DemoStepInfo {
  step: number;
  title: string;
  body: string;
  durationSec: number;
}

export const DEMO_STEPS: readonly DemoStepInfo[] = [
  {
    step: 1,
    title: 'Charged Wireframe',
    body: 'Green +50 kV anodes attract dust while red −50 kV cathodes repel it to keep the airlock clear.',
    durationSec: 5.5,
  },
  {
    step: 2,
    title: 'Ionized Dust Flow',
    body: 'Metallic dust spirals along magnetic field lines and electroplates onto positively charged struts.',
    durationSec: 6.5,
  },
  {
    step: 3,
    title: 'Space Coral Growth',
    body: 'Field strength peaks at outer tips, branching fresh amber deposits into cooled iron-nickel armor.',
    durationSec: 5.5,
  },
  {
    step: 4,
    title: 'Solar Flare Heatmap',
    body: 'Incoming protons are raymarched to the core: slate shields well, amber and crimson expose gaps.',
    durationSec: 6.0,
  },
  {
    step: 5,
    title: 'Micrometeoroid Impact',
    body: 'Hypervelocity strikes excavate craters, eject glowing debris, and drop local shielding right away.',
    durationSec: 6.0,
  },
];

export interface HudSnapshot {
  mode: AppMode;
  preset: PresetId;
  playing: boolean;
  hudVisible: boolean;
  isWebGPU: boolean;
  isSoftwareGl: boolean;
  nodeCount: number;
  strutCount: number;
  selectedNodeId: number | null;
  selectedNodeVoltage: VoltageValue;
  showFieldLines: boolean;
  workPlaneY: number;
  particleBudget: number;
  ionCharge: -1 | 1;
  plumeDensity: number;
  fieldVoltageScale: number;
  growthSpeed: number;
  demoStep: number | null;
  demoElapsed: number;
  demoDuration: number;
  accrete: AccreteTelemetry;
  stress: StressTelemetry;
}

export interface HudActions {
  setMode: (mode: AppMode) => void;
  loadPreset: (preset: PresetId) => void;
  togglePlay: () => void;
  resetCamera: () => void;
  toggleHud: () => void;
  setShowFieldLines: (show: boolean) => void;
  setWorkPlaneY: (y: number) => void;
  cycleSelectedVoltage: () => void;
  setAllVoltages: (v: VoltageValue) => void;
  setParticleBudget: (n: number) => void;
  setIonCharge: (q: -1 | 1) => void;
  setPlumeDensity: (d: number) => void;
  setFieldVoltageScale: (s: number) => void;
  setGrowthSpeed: (g: number) => void;
  resetSimulation: () => void;
  preGrowShell: () => void;
  setFlareAngles: (az: number, el: number) => void;
  setFlareActive: (active: boolean) => void;
  setFlareIntensity: (intensity: number) => void;
  fireRandomMeteor: () => void;
  startDemo: () => void;
  stopDemo: () => void;
  goToDemoStep: (step: number) => void;
}

/**
 * Coordinates keyboard shortcuts (1/2/3 mode switch, Space play/pause, R reset camera, H toggle HUD)
 * and throttled HUD snapshot delivery to keep the React shell decoupled from the render loop.
 */
export class HudController {
  private readonly listeners = new Set<(snap: HudSnapshot) => void>();
  private keydownHandler: ((e: KeyboardEvent) => void) | null = null;
  private lastEmitTime = 0;

  public subscribe(listener: (snap: HudSnapshot) => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  public emit(snapshot: HudSnapshot, force = false): void {
    const now = performance.now();
    if (!force && now - this.lastEmitTime < 110) return;
    this.lastEmitTime = now;
    this.listeners.forEach((fn) => fn(snapshot));
  }

  public bindShortcuts(actions: HudActions): () => void {
    this.keydownHandler = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'SELECT' || target.tagName === 'TEXTAREA')) {
        return;
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      switch (e.key.toLowerCase()) {
        case '1':
          actions.setMode('skeleton');
          break;
        case '2':
          actions.setMode('accrete');
          break;
        case '3':
          actions.setMode('stress');
          break;
        case ' ':
          e.preventDefault();
          actions.togglePlay();
          break;
        case 'r':
          actions.resetCamera();
          break;
        case 'h':
          actions.toggleHud();
          break;
      }
    };
    window.addEventListener('keydown', this.keydownHandler);
    return () => {
      if (this.keydownHandler) {
        window.removeEventListener('keydown', this.keydownHandler);
        this.keydownHandler = null;
      }
    };
  }
}
