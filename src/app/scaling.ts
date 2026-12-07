import { dynamicResolution, profiler, targets, type Frame, type Owner, type Surface } from '@typegpu/kit';
import type { TgpuRoot } from 'typegpu';
import type { Taa } from '../render/taa.ts';

/** Per-side TAA upscale factor when the world is drawn below full size */
export const UPSCALE = 1.5;
const PIXELS = 2560 * 1440;
/** Horizontal powered-flight speeds bracketing the boosted one- and two-notch tiers */
const FAST_SCALE_ENTER = 320;
const FAST_SCALE_LEAVE = 290;
const FAST_DRAW = 0.75;
const FAST_RAMP = 0.3;
const FAST_STEPS = 6;

export interface Preset {
  readonly upscale?: number;
  readonly share?: number;
  readonly reactive?: number;
  readonly sharpen?: number;
  readonly fastFlightScale?: boolean;
}

export interface Options extends Preset {
  readonly resolved?: number;
  readonly world?: number;
  readonly budget?: number;
  readonly fps?: number;
}

interface FrameTiming extends profiler.Timing {
  ms: number | undefined;
  count: number;
  last: number | undefined;
  lastFrame: number;
  slowSpike: boolean;
  skipNext: boolean;
}

/**
 * The world's drawn and resolved sizes: the preset's, shrunk during fast flight and to meet a GPU
 * time budget, measured with timestamp queries or smoothed frame intervals without them
 */
export function create(root: TgpuRoot, surface: Surface, own: Owner, options: Options) {
  let chosen: Preset = options;
  /** Whether `toggleUpscale` swapped the preset's size */
  let swapped = false;
  let upscale = options.upscale ?? 1;
  let share = options.share ?? 1;
  let world = options.world ?? 1;
  let scaledFlight = options.fastFlightScale === true;
  let fastFlight = false;
  let flightRamp = 0;
  let flightScale = 1;

  let budget = options.budget;
  let targetFps = options.fps ?? 60;
  const hasTimestamps = root.device.features.has('timestamp-query');
  let timing: profiler.Profiler | undefined;
  let pictureBegins: profiler.Timer | undefined;
  let worldBegins: profiler.Timer | undefined;
  let pictureEnds: profiler.Timer | undefined;
  let frameTiming: FrameTiming | undefined;
  let budgeted: dynamicResolution.DynamicResolution | undefined;
  /** Budget timing is created lazily the first time a budget is set */
  const timeBudget = () => {
    if (budgeted || !budget) return;
    if (hasTimestamps) {
      // The picture starts at an empty pass before the frame's first work. Some devices stamp an
      // empty pass's start and end alike, which the profiler skips, so the world's first pass is the fallback
      timing = own(profiler.create(root, { capacity: 3 }));
      pictureBegins = timing.timer('picture begins');
      worldBegins = timing.timer('world begins');
      pictureEnds = timing.timer('picture ends');
      budgeted = dynamicResolution.create(timing.frame, { budget: () => budget ?? Infinity });
      return;
    }
    // Without `timestamp-query`, feed smoothed frame intervals against the target frame period so
    // vsync-floored smooth frames never shrink resolution, and skip creating an unused GPU profiler
    frameTiming = { name: 'frame', ms: undefined, count: 0, last: undefined, lastFrame: -1, slowSpike: false, skipNext: false };
    budgeted = dynamicResolution.create(frameTiming, {
      budget: (interval) => {
        const ms = budget ?? 12;
        const period = targetFps > 0 ? 1000 / targetFps : Math.min(interval, 1000 / 60);
        // Keep AIM (0.85) * headroom > 1 so scale can step back up once frames return to the target period
        const headroom = Math.min(1.6, Math.max(1.25, 1.1 + (ms / 12) * 0.4));
        return Math.max(ms, period * headroom);
      },
    });
  };
  timeBudget();

  const forget = (skipNext: boolean) => {
    if (!frameTiming) return;
    frameTiming.last = undefined;
    frameTiming.ms = undefined;
    frameTiming.slowSpike = false;
    frameTiming.skipNext = skipNext;
  };
  const sampleInterval = (frame: Frame, timed: FrameTiming) => {
    if (timed.skipNext) {
      timed.skipNext = false;
      return;
    }
    const dtMs = frame.dt * 1000;
    if (dtMs > 500 && !timed.slowSpike) {
      timed.slowSpike = true;
      timed.last = undefined;
    } else if (dtMs > 0) {
      timed.slowSpike = dtMs > 500;
      const sample = Math.min(dtMs, 250);
      const smoothed = timed.last === undefined ? sample : timed.last + (sample - timed.last) * 0.25;
      timed.last = smoothed;
      timed.ms = smoothed;
      timed.lastFrame = frame.index;
      timed.count++;
    }
  };

  /** Per-side drawn share: at most `PIXELS`, `upscale` times smaller, and never below what TAA can resolve up from */
  const drawn = () => Math.max(1 / Math.max(UPSCALE, upscale), Math.min(1 / upscale, Math.sqrt(PIXELS / (surface.width * surface.height))));
  const drawnShare = () => flightScale * (budget && budgeted ? budgeted.scale : 1);
  const resolved = options.resolved ?? 1;

  /** Applies the preset, or when swapped, full size without reconstruction (or `UPSCALE` for a native preset) */
  const choose = (aa: Taa) => {
    const native = (chosen.upscale ?? 1) === 1 && (chosen.share ?? 1) === 1;
    const full = swapped && !native;
    upscale = swapped && native ? UPSCALE : full ? 1 : (chosen.upscale ?? 1);
    share = full ? 1 : (chosen.share ?? 1);
    aa.settings.patch({ reactive: full ? 0 : (chosen.reactive ?? 0) });
    aa.setSharpen(full ? 0 : (chosen.sharpen ?? 0));
    fastFlight = false;
    flightRamp = 0;
    flightScale = 1;
  };

  return {
    /** Flight shrinks the source region while the resolve and its history stay at the preset's size */
    resolve: targets.scaled(surface, () => Math.min(1, drawn() * UPSCALE) * (drawn() < 1 ? resolved : 1)),
    /** The screen targets' size, of which `drawnShare` is drawn */
    screen: targets.scaled(surface, () => drawn() * world * share),
    drawnShare,
    /** Per-side share of the preset's size the world draws at, before flight and budget shrink it */
    get world() {
      return world * share;
    },
    /** Budgeted resolution scale, undefined without a budget */
    get budgeted() {
      return budget ? budgeted?.scale : undefined;
    },

    /** Toggles between the preset and full size; returns the per-side downscale, 1 at full size */
    toggleUpscale(aa: Taa) {
      swapped = !swapped;
      choose(aa);
      return upscale / share;
    },
    setPreset(preset: Preset, aa: Taa) {
      chosen = preset;
      swapped = false;
      scaledFlight = preset.fastFlightScale === true;
      choose(aa);
    },
    setWorld(value: number) {
      world = value;
    },
    setBudget(ms: number | undefined) {
      budget = ms;
      forget(false);
      timeBudget();
    },
    /** Drops smoothed frame intervals after the tab was hidden */
    resetTiming: () => forget(true),
    setFps(fps: number) {
      targetFps = fps;
    },

    /** Ramps the fast-flight shrink and moves the budgeted scale, before the screen fits */
    update(frame: Frame, flying: boolean, velocity: readonly number[]) {
      if (scaledFlight && upscale === UPSCALE) {
        const speed = flying ? Math.hypot(velocity[0]!, velocity[2]!) : 0;
        fastFlight = speed >= (fastFlight ? FAST_SCALE_LEAVE : FAST_SCALE_ENTER);
        if (fastFlight ? flightRamp < 1 : flightRamp > 0) {
          const step = frame.dt / FAST_RAMP;
          flightRamp = fastFlight ? Math.min(1, flightRamp + step) : Math.max(0, flightRamp - step);
          flightScale = 1 - ((1 - FAST_DRAW) * Math.round(flightRamp * FAST_STEPS)) / FAST_STEPS;
        }
      }
      if (budget) {
        if (frameTiming) sampleInterval(frame, frameTiming);
        budgeted?.update(frame);
      }
    },

    /** Timestamp writes for the picture's empty opening pass */
    pictureBegins: () => (budget ? pictureBegins?.writes() : undefined),
    /** Begin options for the world's first pass */
    worldBegins: () => (budget && worldBegins ? { timestampWrites: worldBegins.writes() } : undefined),
    pictureEnds: () => (budget && pictureEnds ? pictureEnds.writes() : undefined),
    capture(frame: Frame) {
      if (budget) timing?.capture(frame);
    },
  };
}

export type Scaling = ReturnType<typeof create>;
