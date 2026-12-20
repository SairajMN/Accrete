'use client';

import { useEffect, useRef, useState } from 'react';
import {
  BookOpen,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Crosshair,
  Flame,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  X,
} from 'lucide-react';
import { AccreteEngine } from '@/src/scene/AccreteEngine';
import { DEMO_STEPS, HudSnapshot } from '@/src/ui/HudController';
import { AppMode, PresetId, formatMass, formatRate } from '@/src/sim/physics';

const PRESETS: Array<{ id: PresetId; label: string }> = [
  { id: 'GEODESIC_DOME', label: 'Dome' },
  { id: 'TORUS_RING', label: 'Torus' },
  { id: 'SPINAL_TRUSS', label: 'Truss' },
];

const MODES: Array<{ id: AppMode; keyHint: string; label: string }> = [
  { id: 'skeleton', keyHint: '01', label: 'Skeleton' },
  { id: 'accrete', keyHint: '02', label: 'Accrete' },
  { id: 'stress', keyHint: '03', label: 'Stress Test' },
];

export default function AccreteViewport() {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<AccreteEngine | null>(null);
  const [snap, setSnap] = useState<HudSnapshot | null>(null);
  const [dismissFallback, setDismissFallback] = useState(false);
  const [docsOpen, setDocsOpen] = useState(false);

  useEffect(() => {
    const el = mountRef.current;
    if (!el) return;

    let cancelled = false;
    const engine = new AccreteEngine(el);
    engineRef.current = engine;

    const unsub = engine.hudController.subscribe((next) => {
      if (!cancelled) setSnap(next);
    });

    engine.init().catch((err) => {
      console.error('ACCRETE init error:', err);
    });

    return () => {
      cancelled = true;
      unsub();
      engine.dispose();
      engineRef.current = null;
    };
  }, []);

  const run = (fn: (a: AccreteEngine['actions']) => void) => {
    const a = engineRef.current?.actions;
    if (a) fn(a);
  };

  const verdictColor =
    snap?.stress.verdict === 'PASS'
      ? 'text-[#34d399]'
      : snap?.stress.verdict === 'WARNING'
        ? 'text-[#f59e0b]'
        : 'text-[#f43f5e]';

  const voltageLabel = (v: number) => (v > 0 ? `+${v} kV` : `${v} kV`);
  const voltageColor = (v: number) =>
    v > 0 ? 'text-[#34d399]' : v < 0 ? 'text-[#f43f5e]' : 'text-[#a1a1aa]';

  return (
    <main
      className="relative w-screen h-screen overflow-hidden bg-[#09090b] text-[#fafafa] select-none"
      data-mode={snap?.mode ?? 'loading'}
      data-backend={snap ? (snap.isWebGPU ? 'webgpu' : 'webgl2-fallback') : 'initializing'}
      data-accreted={snap?.accrete.accretedCount ?? 0}
      data-verdict={snap?.stress.verdict ?? 'BREACH'}
    >
      {/* Dedicated empty canvas mount isolated from React HUD updates */}
      <div ref={mountRef} className="absolute inset-0 w-full h-full" />

      {/* Top-Left: Brand mark, demo trigger & backend fallback notice */}
      <div className="pointer-events-none absolute top-4 left-4 z-10 flex flex-col gap-2">
        <div className="pointer-events-auto flex items-center gap-3 border border-white/10 bg-[#09090b]/90 px-3 py-1.5">
          <h1 className="text-xs font-semibold tracking-[0.22em] text-[#fafafa]">ACCRETE</h1>
          <span className="h-3 w-px bg-white/15" aria-hidden="true" />
          <span className="text-[11px] text-[#a1a1aa]">
            {snap ? (snap.isWebGPU ? 'WebGPU Compute' : 'WebGL2 Fallback') : 'Initializing'}
          </span>
          <span className="h-3 w-px bg-white/15" aria-hidden="true" />
          <button
            type="button"
            onClick={() => run((a) => (snap?.demoStep ? a.stopDemo() : a.startDemo()))}
            className={`flex items-center gap-1.5 text-[10px] tracking-wide whitespace-nowrap cursor-pointer transition-colors ${
              snap?.demoStep
                ? 'text-[#f59e0b] hover:text-[#fafafa]'
                : 'text-[#fafafa] hover:text-[#f59e0b]'
            }`}
          >
            {snap?.demoStep ? <X className="w-3 h-3" /> : <Play className="w-3 h-3" />}
            <span>{snap?.demoStep ? 'Stop Demo' : 'Watch Demo'}</span>
          </button>
          <span className="h-3 w-px bg-white/15" aria-hidden="true" />
          <button
            type="button"
            onClick={() => setDocsOpen((v) => !v)}
            aria-expanded={docsOpen}
            className={`flex items-center gap-1.5 text-[10px] tracking-wide whitespace-nowrap cursor-pointer transition-colors ${
              docsOpen ? 'text-[#f59e0b]' : 'text-[#a1a1aa] hover:text-[#fafafa]'
            }`}
          >
            <BookOpen className="w-3 h-3" />
            <span>Docs</span>
          </button>
        </div>

        {snap && !snap.isWebGPU && !dismissFallback && (
          <div
            role="status"
            className="pointer-events-auto flex items-center gap-2 border border-[#f59e0b]/40 bg-[#09090b]/92 px-2.5 py-1 text-[10px] text-[#f59e0b]"
          >
            <span>
              WebGPU unavailable · reduced particle budget ({snap.accrete.totalParticles.toLocaleString()})
            </span>
            <button
              type="button"
              onClick={() => setDismissFallback(true)}
              aria-label="Dismiss fallback notice"
              className="text-[#f59e0b]/80 hover:text-[#fafafa] cursor-pointer"
            >
              <X className="w-3 h-3" />
            </button>
          </div>
        )}

        {docsOpen && (
          <aside
            aria-label="How ACCRETE works"
            className="pointer-events-auto relative z-30 w-[min(410px,calc(100vw-2rem))] max-h-[calc(100vh-11.5rem)] overflow-y-auto border border-white/15 bg-[#09090b]/96 text-[10px] leading-snug"
          >
            <div className="flex items-center justify-between border-b border-white/10 px-3 py-1.5">
              <span className="text-[10px] font-semibold tracking-[0.18em] text-[#fafafa]">
                HOW IT WORKS
              </span>
              <button
                type="button"
                onClick={() => setDocsOpen(false)}
                aria-label="Close docs"
                className="text-[#a1a1aa] hover:text-[#fafafa] cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>

            <div className="space-y-2 px-3 py-2.5 text-[#a1a1aa]">
              <p>
                Charge a zero-G conductive wireframe, release ionized metal dust to grow radiation-shielding coral, then stress-test it with solar flares and micrometeoroids.
              </p>

              <div className="border-t border-white/10 pt-2">
                <div className="mb-1 text-[9px] tracking-[0.16em] text-[#71717a]">
                  PROCESS (CLICK TO JUMP LIVE)
                </div>
                <ol className="space-y-1">
                  {DEMO_STEPS.map((s) => (
                    <li key={s.step}>
                      <button
                        type="button"
                        onClick={() => {
                          run((a) => a.goToDemoStep(s.step));
                          setDocsOpen(false);
                        }}
                        className="w-full text-left border border-white/10 px-2 py-1 hover:border-[#f59e0b]/50 hover:bg-white/[0.03] transition-colors cursor-pointer"
                      >
                        <div className="flex items-center gap-2 text-[#fafafa]">
                          <span className="text-[#f59e0b] tabular-nums">
                            {String(s.step).padStart(2, '0')}
                          </span>
                          <span className="font-medium">{s.title}</span>
                        </div>
                        <p className="mt-0.5 text-[9.5px] text-[#a1a1aa]">{s.body}</p>
                      </button>
                    </li>
                  ))}
                </ol>
              </div>

              <div className="border-t border-white/10 pt-2">
                <div className="mb-1 text-[9px] tracking-[0.16em] text-[#71717a]">
                  COLOR KEY
                </div>
                <div className="grid grid-cols-2 gap-x-3 gap-y-1">
                  <div className="flex items-center gap-1.5">
                    <span className="h-2 w-2 shrink-0 bg-[#34d399]" aria-hidden="true" />
                    <span>+50 kV anode (attracts)</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="h-2 w-2 shrink-0 bg-[#f43f5e]" aria-hidden="true" />
                    <span>−50 kV cathode (repels)</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="h-2 w-2 shrink-0 bg-[#f59e0b]" aria-hidden="true" />
                    <span>Fresh hot coral tips</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="h-2 w-2 shrink-0 bg-[#3f3f46]" aria-hidden="true" />
                    <span>Cooled iron-nickel armor</span>
                  </div>
                  <div className="col-span-2 flex items-center gap-1.5">
                    <span
                      className="h-1.5 w-10 shrink-0"
                      style={{
                        background: 'linear-gradient(90deg, #1e293b 0%, #f59e0b 52%, #ef4444 100%)',
                      }}
                      aria-hidden="true"
                    />
                    <span>Solar dose: &lt;50 shielded → &gt;500 mSv/h breach</span>
                  </div>
                </div>
              </div>

              <div className="border-t border-white/10 pt-2 space-y-0.5 text-[9.5px]">
                <div className="text-[9px] tracking-[0.16em] text-[#71717a]">CONTROLS & PHYSICS</div>
                <p>
                  <span className="text-[#fafafa]">Skeleton:</span> Click plane to add joints · click joint for +50 / −50 / 0 kV.
                </p>
                <p>
                  <span className="text-[#fafafa]">Accrete:</span> Tune Voltage, Plume, Ion (−e/+e), or press Pre-Grow.
                </p>
                <p>
                  <span className="text-[#fafafa]">Stress:</span> Sweep flare Az/El · click habitat for crater impact.
                </p>
                <p className="text-[#71717a]">
                  Coulomb (F = qE) + magnetic curl (v × B) + DLA tip growth + Beer-Lambert raymarching. WebGPU compute with WebGL2 fallback.
                </p>
                <p className="text-[#71717a]">
                  Keys: 1–3 Mode · Space Run/Pause · R Camera · H HUD
                </p>
              </div>

              <button
                type="button"
                onClick={() => {
                  run((a) => a.startDemo());
                  setDocsOpen(false);
                }}
                className="flex w-full items-center justify-center gap-1.5 border border-[#f59e0b]/60 bg-[#f59e0b]/12 py-1.5 text-[10px] tracking-wider text-[#f59e0b] hover:bg-[#f59e0b]/20 cursor-pointer"
              >
                <Play className="w-3 h-3" />
                <span>Start Live Guided Demo</span>
              </button>
            </div>
          </aside>
        )}
      </div>

      {/* Top-Right: Compact live tabular telemetry readout */}
      {snap && snap.hudVisible && (
        <aside
          aria-label="Live telemetry"
          className="pointer-events-none absolute top-4 right-4 z-10 border border-white/10 bg-[#09090b]/90 px-3 py-2"
        >
          {snap.mode === 'skeleton' && (
            <div className="flex items-center gap-4 text-[11px] tabular-nums">
              <div className="flex flex-col">
                <span className="text-[9px] tracking-wider text-[#71717a]">JOINTS</span>
                <span className="text-[#fafafa]">{snap.nodeCount}</span>
              </div>
              <span className="h-6 w-px bg-white/10" aria-hidden="true" />
              <div className="flex flex-col">
                <span className="text-[9px] tracking-wider text-[#71717a]">STRUTS</span>
                <span className="text-[#fafafa]">{snap.strutCount}</span>
              </div>
              <span className="h-6 w-px bg-white/10" aria-hidden="true" />
              <div className="flex flex-col">
                <span className="text-[9px] tracking-wider text-[#71717a]">
                  NODE {snap.selectedNodeId ?? '—'}
                </span>
                <span className={voltageColor(snap.selectedNodeVoltage)}>
                  {voltageLabel(snap.selectedNodeVoltage)}
                </span>
              </div>
              <span className="h-6 w-px bg-white/10" aria-hidden="true" />
              <div className="flex flex-col">
                <span className="text-[9px] tracking-wider text-[#71717a]">PLANE Y</span>
                <span className="text-[#fafafa]">{snap.workPlaneY.toFixed(2)} m</span>
              </div>
            </div>
          )}

          {snap.mode === 'accrete' && (
            <div className="flex items-center gap-4 text-[11px] tabular-nums">
              <div className="flex flex-col">
                <span className="text-[9px] tracking-wider text-[#71717a]">MASS</span>
                <span className="text-[#fafafa]">{formatMass(snap.accrete.massKg)}</span>
              </div>
              <span className="h-6 w-px bg-white/10" aria-hidden="true" />
              <div className="flex flex-col">
                <span className="text-[9px] tracking-wider text-[#71717a]">COVERAGE</span>
                <span className="text-[#f59e0b]">{snap.accrete.shellCoveragePct.toFixed(1)}%</span>
              </div>
              <span className="h-6 w-px bg-white/10" aria-hidden="true" />
              <div className="flex flex-col">
                <span className="text-[9px] tracking-wider text-[#71717a]">AVG WALL</span>
                <span className="text-[#fafafa]">{snap.accrete.avgWallThicknessMm.toFixed(0)} mm</span>
              </div>
              <span className="h-6 w-px bg-white/10" aria-hidden="true" />
              <div className="flex flex-col">
                <span className="text-[9px] tracking-wider text-[#71717a]">RATE</span>
                <span className="text-[#34d399]">{formatRate(snap.accrete.depositionRate)}</span>
              </div>
            </div>
          )}

          {snap.mode === 'stress' && (
            <div className="flex flex-col gap-2">
              <div className="flex items-center gap-4 text-[11px] tabular-nums">
                <div className="flex flex-col">
                  <span className="text-[9px] tracking-wider text-[#71717a]">CORE DOSE</span>
                  <span className="text-[#fafafa]">{snap.stress.coreDoseMsvHr.toFixed(0)} mSv/h</span>
                </div>
                <span className="h-6 w-px bg-white/10" aria-hidden="true" />
                <div className="flex flex-col">
                  <span className="text-[9px] tracking-wider text-[#71717a]">ATTENUATION</span>
                  <span className="text-[#f59e0b]">{snap.stress.attenuationPct.toFixed(1)}%</span>
                </div>
                <span className="h-6 w-px bg-white/10" aria-hidden="true" />
                <div className="flex flex-col">
                  <span className="text-[9px] tracking-wider text-[#71717a]">CRATERS</span>
                  <span className="text-[#fafafa]">{snap.stress.craterCount}</span>
                </div>
                <span className="h-6 w-px bg-white/10" aria-hidden="true" />
                <div className="flex flex-col">
                  <span className="text-[9px] tracking-wider text-[#71717a]">VERDICT</span>
                  <span className={`font-semibold ${verdictColor}`}>{snap.stress.verdict}</span>
                </div>
              </div>
              <div className="flex items-center gap-2 border-t border-white/10 pt-1.5 text-[9px] text-[#71717a]">
                <span>&lt;50 mSv</span>
                <span
                  className="h-1.5 flex-1"
                  style={{
                    background: 'linear-gradient(90deg, #1e293b 0%, #f59e0b 52%, #ef4444 100%)',
                  }}
                  aria-hidden="true"
                />
                <span>&gt;500 mSv</span>
              </div>
            </div>
          )}
        </aside>
      )}

      {/* Top-Center: Live narrated demo caption strip (or quiet helper prompt) */}
      {snap && snap.demoStep !== null && (() => {
        const info = DEMO_STEPS[snap.demoStep - 1];
        const pct = Math.min(100, (snap.demoElapsed / Math.max(0.1, snap.demoDuration)) * 100);
        return (
          <section
            aria-label="Guided demo narration"
            className="pointer-events-auto absolute top-4 left-1/2 -translate-x-1/2 z-20 w-[min(460px,calc(100vw-2rem))] border border-[#f59e0b]/40 bg-[#09090b]/94"
          >
            <div className="flex items-start justify-between gap-3 px-3 py-2">
              <div className="min-w-0">
                <div className="flex items-center gap-2 text-[10px] tracking-wider">
                  <span className="text-[#f59e0b] tabular-nums">
                    {String(info.step).padStart(2, '0')} / {String(DEMO_STEPS.length).padStart(2, '0')}
                  </span>
                  <span className="text-[#fafafa] font-medium">{info.title}</span>
                </div>
                <p className="mt-0.5 text-[10px] leading-snug text-[#a1a1aa]">{info.body}</p>
              </div>
              <div className="flex items-center gap-1 shrink-0 pt-0.5">
                <button
                  type="button"
                  onClick={() => run((a) => a.goToDemoStep(info.step - 1))}
                  disabled={info.step <= 1}
                  aria-label="Previous demo step"
                  className="border border-white/10 p-1 text-[#a1a1aa] hover:text-[#fafafa] disabled:opacity-30 cursor-pointer disabled:cursor-default"
                >
                  <ChevronLeft className="w-3 h-3" />
                </button>
                <button
                  type="button"
                  onClick={() =>
                    run((a) => (info.step < DEMO_STEPS.length ? a.goToDemoStep(info.step + 1) : a.stopDemo()))
                  }
                  aria-label={info.step < DEMO_STEPS.length ? 'Next demo step' : 'Finish demo'}
                  className="border border-white/10 p-1 text-[#a1a1aa] hover:text-[#fafafa] cursor-pointer"
                >
                  {info.step < DEMO_STEPS.length ? (
                    <ChevronRight className="w-3 h-3" />
                  ) : (
                    <X className="w-3 h-3" />
                  )}
                </button>
              </div>
            </div>
            <div className="h-[2px] w-full bg-white/10">
              <div
                className="h-full bg-[#f59e0b] transition-[width] duration-100 ease-linear"
                style={{ width: `${pct}%` }}
              />
            </div>
          </section>
        );
      })()}

      {snap && snap.hudVisible && snap.demoStep === null && (
        <div className="pointer-events-none hidden lg:block absolute top-5 left-1/2 -translate-x-1/2 z-10 text-[10px] tracking-wide text-[#71717a]">
          {snap.mode === 'skeleton' && 'Click plane to add joint · Click joint to cycle +50 / −50 / 0 kV'}
          {snap.mode === 'accrete' && 'Click any joint live to sculpt shield thickness and viewport windows'}
          {snap.mode === 'stress' && 'Click anywhere on the habitat to fire a micrometeoroid impactor'}
        </div>
      )}

      {/* Bottom-Center: Sleek collapsible CAD control dock */}
      {snap && (
        <div className="pointer-events-none absolute bottom-4 left-1/2 -translate-x-1/2 z-10 flex flex-col items-center max-w-[94vw]">
          <button
            type="button"
            onClick={() => run((a) => a.toggleHud())}
            aria-expanded={snap.hudVisible}
            aria-label={snap.hudVisible ? 'Hide controls' : 'Show controls'}
            className="pointer-events-auto flex items-center gap-1.5 border border-b-0 border-white/10 bg-[#09090b]/92 px-3 py-1 text-[10px] tracking-wider text-[#a1a1aa] hover:text-[#fafafa] cursor-pointer"
          >
            {snap.hudVisible ? <ChevronDown className="w-3 h-3" /> : <ChevronUp className="w-3 h-3" />}
            <span>{snap.hudVisible ? 'Hide HUD' : 'Show HUD'}</span>
          </button>

          {snap.hudVisible && (
            <div className="pointer-events-auto border border-white/10 bg-[#09090b]/94 text-[11px]">
              {/* Primary Row: Mode tabs + Preset selector */}
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 px-3 py-2">
                <nav aria-label="Simulation modes" className="flex items-center gap-1">
                  {MODES.map((m) => {
                    const active = snap.mode === m.id;
                    return (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => run((a) => a.setMode(m.id))}
                        aria-pressed={active}
                        className={`flex items-center gap-1.5 border px-2.5 py-1 whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                          active
                            ? 'border-white/30 bg-white/10 text-[#fafafa]'
                            : 'border-transparent text-[#a1a1aa] hover:text-[#fafafa] hover:border-white/10'
                        }`}
                      >
                        <span className="text-[9px] text-[#71717a]">{m.keyHint}</span>
                        <span>{m.label}</span>
                      </button>
                    );
                  })}
                </nav>

                <span className="hidden sm:block h-4 w-px bg-white/10" aria-hidden="true" />

                <div className="flex items-center gap-1" role="group" aria-label="Habitat presets">
                  {PRESETS.map((p) => {
                    const active = snap.preset === p.id;
                    return (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => run((a) => a.loadPreset(p.id))}
                        aria-pressed={active}
                        className={`border px-2 py-1 text-[10px] whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                          active
                            ? 'border-[#f59e0b]/60 bg-[#f59e0b]/12 text-[#f59e0b]'
                            : 'border-white/10 text-[#a1a1aa] hover:text-[#fafafa]'
                        }`}
                      >
                        {p.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Secondary Row: Contextual controls for active mode */}
              <div className="flex flex-wrap lg:flex-nowrap items-center gap-x-3 gap-y-2 px-3 py-2 text-[10px]">
                {snap.mode === 'skeleton' && (
                  <>
                    <button
                      type="button"
                      onClick={() => run((a) => a.setShowFieldLines(!snap.showFieldLines))}
                      aria-pressed={snap.showFieldLines}
                      className={`border px-2 py-1 whitespace-nowrap cursor-pointer ${
                        snap.showFieldLines
                          ? 'border-[#34d399]/50 bg-[#34d399]/10 text-[#34d399]'
                          : 'border-white/10 text-[#a1a1aa] hover:text-[#fafafa]'
                      }`}
                    >
                      E-Field Lines
                    </button>

                    <label className="flex items-center gap-2 text-[#a1a1aa]">
                      <span className="whitespace-nowrap">Plane Y</span>
                      <input
                        type="range"
                        className="cad-slider w-20"
                        min={-2.2}
                        max={2.2}
                        step={0.25}
                        value={snap.workPlaneY}
                        onChange={(e) => run((a) => a.setWorkPlaneY(parseFloat(e.target.value)))}
                      />
                    </label>

                    <button
                      type="button"
                      onClick={() => run((a) => a.cycleSelectedVoltage())}
                      className="border border-white/15 px-2 py-1 text-[#fafafa] hover:border-white/35 whitespace-nowrap cursor-pointer"
                    >
                      Cycle Joint ({voltageLabel(snap.selectedNodeVoltage)})
                    </button>

                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        onClick={() => run((a) => a.setAllVoltages(50))}
                        className="border border-white/10 px-1.5 py-1 text-[#34d399] hover:border-[#34d399]/50 cursor-pointer"
                      >
                        All +50
                      </button>
                      <button
                        type="button"
                        onClick={() => run((a) => a.setAllVoltages(-50))}
                        className="border border-white/10 px-1.5 py-1 text-[#f43f5e] hover:border-[#f43f5e]/50 cursor-pointer"
                      >
                        All −50
                      </button>
                    </div>
                  </>
                )}

                {snap.mode === 'accrete' && (
                  <>
                    <button
                      type="button"
                      onClick={() => run((a) => a.togglePlay())}
                      className={`flex items-center gap-1 border px-2.5 py-1 whitespace-nowrap cursor-pointer ${
                        snap.playing
                          ? 'border-[#f59e0b]/60 bg-[#f59e0b]/15 text-[#f59e0b]'
                          : 'border-white/20 text-[#fafafa]'
                      }`}
                    >
                      {snap.playing ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
                      <span>{snap.playing ? 'Pause' : 'Emit Dust'}</span>
                    </button>

                    <button
                      type="button"
                      onClick={() => run((a) => a.setIonCharge(snap.ionCharge === -1 ? 1 : -1))}
                      className="border border-white/10 px-2 py-1 text-[#fafafa] hover:border-white/30 whitespace-nowrap cursor-pointer"
                    >
                      Ion {snap.ionCharge < 0 ? '−e' : '+e'}
                    </button>

                    <div className="flex items-center gap-1" role="group" aria-label="Particle budget">
                      {[100000, 250000, 500000].map((val) => (
                        <button
                          key={val}
                          type="button"
                          onClick={() => run((a) => a.setParticleBudget(val))}
                          className={`border px-1.5 py-1 tabular-nums cursor-pointer ${
                            snap.particleBudget === val
                              ? 'border-white/35 bg-white/10 text-[#fafafa]'
                              : 'border-white/10 text-[#71717a] hover:text-[#fafafa]'
                          }`}
                        >
                          {val / 1000}k
                        </button>
                      ))}
                    </div>

                    <label className="flex items-center gap-2 text-[#a1a1aa]">
                      <span className="whitespace-nowrap">Voltage</span>
                      <input
                        type="range"
                        className="cad-slider w-16"
                        min={0.4}
                        max={2.0}
                        step={0.1}
                        value={snap.fieldVoltageScale}
                        onChange={(e) => run((a) => a.setFieldVoltageScale(parseFloat(e.target.value)))}
                      />
                    </label>

                    <label className="flex items-center gap-2 text-[#a1a1aa]">
                      <span className="whitespace-nowrap">Plume</span>
                      <input
                        type="range"
                        className="cad-slider w-16"
                        min={0.4}
                        max={1.5}
                        step={0.1}
                        value={snap.plumeDensity}
                        onChange={(e) => run((a) => a.setPlumeDensity(parseFloat(e.target.value)))}
                      />
                    </label>

                    <button
                      type="button"
                      onClick={() => run((a) => a.preGrowShell())}
                      className="flex items-center gap-1 border border-white/10 px-2 py-1 text-[#a1a1aa] hover:text-[#fafafa] whitespace-nowrap cursor-pointer"
                    >
                      <Sparkles className="w-3 h-3" />
                      <span>Pre-Grow</span>
                    </button>

                    <button
                      type="button"
                      onClick={() => run((a) => a.resetSimulation())}
                      aria-label="Reset accretion"
                      className="flex items-center gap-1 border border-white/10 px-2 py-1 text-[#a1a1aa] hover:text-[#fafafa] cursor-pointer"
                    >
                      <RotateCcw className="w-3 h-3" />
                      <span>Reset</span>
                    </button>
                  </>
                )}

                {snap.mode === 'stress' && (
                  <>
                    <button
                      type="button"
                      onClick={() => run((a) => a.setFlareActive(!snap.stress.flareActive))}
                      aria-pressed={snap.stress.flareActive}
                      className={`flex items-center gap-1 border px-2 py-1 whitespace-nowrap cursor-pointer ${
                        snap.stress.flareActive
                          ? 'border-[#f43f5e]/60 bg-[#f43f5e]/15 text-[#f43f5e]'
                          : 'border-white/15 text-[#a1a1aa] hover:text-[#fafafa]'
                      }`}
                    >
                      <Flame className="w-3 h-3" />
                      <span>{snap.stress.flareActive ? 'Flare Active' : 'Fire Flare'}</span>
                    </button>

                    <label className="flex items-center gap-2 text-[#a1a1aa]">
                      <span className="whitespace-nowrap">Az {Math.round(snap.stress.flareAzimuthDeg)}°</span>
                      <input
                        type="range"
                        className="cad-slider w-20"
                        min={0}
                        max={360}
                        step={2}
                        value={snap.stress.flareAzimuthDeg}
                        onChange={(e) =>
                          run((a) => a.setFlareAngles(parseFloat(e.target.value), snap.stress.flareElevationDeg))
                        }
                      />
                    </label>

                    <label className="flex items-center gap-2 text-[#a1a1aa]">
                      <span className="whitespace-nowrap">El {Math.round(snap.stress.flareElevationDeg)}°</span>
                      <input
                        type="range"
                        className="cad-slider w-16"
                        min={-60}
                        max={80}
                        step={2}
                        value={snap.stress.flareElevationDeg}
                        onChange={(e) =>
                          run((a) => a.setFlareAngles(snap.stress.flareAzimuthDeg, parseFloat(e.target.value)))
                        }
                      />
                    </label>

                    <button
                      type="button"
                      onClick={() => run((a) => a.fireRandomMeteor())}
                      className="flex items-center gap-1 border border-[#f59e0b]/50 px-2 py-1 text-[#f59e0b] hover:bg-[#f59e0b]/12 whitespace-nowrap cursor-pointer"
                    >
                      <Crosshair className="w-3 h-3" />
                      <span>Fire Impactor</span>
                    </button>

                    <button
                      type="button"
                      onClick={() => run((a) => a.preGrowShell())}
                      className="border border-white/10 px-2 py-1 text-[#a1a1aa] hover:text-[#fafafa] whitespace-nowrap cursor-pointer"
                    >
                      Add Coral
                    </button>

                    <button
                      type="button"
                      onClick={() => run((a) => a.resetSimulation())}
                      className="border border-white/10 px-2 py-1 text-[#a1a1aa] hover:text-[#fafafa] whitespace-nowrap cursor-pointer"
                    >
                      Clear
                    </button>
                  </>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Bottom-Right: Discreet keyboard shortcut hint */}
      {snap && snap.hudVisible && (
        <div className="pointer-events-none hidden md:block absolute bottom-4 right-4 z-10 text-[10px] text-[#71717a]">
          1–3 Mode · Space Run · R Camera · H HUD
        </div>
      )}
    </main>
  );
}
