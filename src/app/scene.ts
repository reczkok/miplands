import {
  bindings,
  bloom,
  cameras,
  dynamicResolution,
  exposure,
  finish,
  images,
  lighting,
  owner,
  passes,
  pipelines,
  profiler,
  table,
  targets,
  tone,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import tgpu, { d, std, type Configurable, type TgpuRoot } from 'typegpu';
import { mat4 } from 'wgpu-matrix';
import * as chargesOf from '../effects/charges.ts';
import * as effectsOf from '../effects/effects.ts';
import * as leavesOf from '../effects/leaves.ts';
import * as motesOf from '../effects/motes.ts';
import * as torchesOf from '../effects/torches.ts';
import * as boxesOf from '../render/boxes.ts';
import * as cloudsOf from '../render/clouds.ts';
import * as facesOf from '../render/faces.ts';
import { METAL_PRESETS, STAIN_PRESETS } from '../world/stain.ts';
import * as foliage from '../render/foliage.ts';
import * as grassOf from '../render/grass.ts';
import * as pebblesOf from '../render/pebbles.ts';
import * as sheetOf from '../render/sheet.ts';
import * as skyOf from '../render/sky.ts';
import * as standsOf from '../render/stands.ts';
import * as taa from '../render/taa.ts';
import * as airOf from '../sim/air.ts';
import * as birdsOf from '../sim/birds.ts';
import * as bodiesOf from '../sim/bodies.ts';
import * as playerOf from '../sim/player.ts';
import * as stiltsOf from '../sim/stilts.ts';
import * as wispsOf from '../sim/wisps.ts';
import * as editorOf from '../terrain/editor.ts';
import * as cacheOf from '../terrain/editor/cache.ts';
import * as deriveOf from '../terrain/editor/derive.ts';
import * as giOf from '../terrain/core/gi.ts';
import * as shadowOf from '../terrain/shadow.ts';
import * as terrainOf from '../terrain/terrain.ts';
import * as brushesOf from '../tools/brushes.ts';
import * as highlightOf from '../tools/highlight.ts';
import * as causticsOf from '../water/caustics.ts';
import * as fallsOf from '../water/falls.ts';
import * as fluidOf from '../water/fluid.ts';
import * as waterOf from '../water/water.ts';
import * as blocksOf from '../world/blocks.ts';
import { boxOf, LEAVE } from '../world/bricks.ts';
import { glassy, Kind, LEVEL, NEAR, SEA, woody } from '../world/cells.ts';
import { surfaceOf, wetOf } from '../world/land.ts';
import * as recipesOf from '../world/recipes.ts';
import * as sourcesOf from '../world/sources.ts';
import * as treesOf from '../world/trees.ts';
import * as actionsOf from './actions.ts';
import * as groundOf from './ground.ts';
import { PHONE } from './reach.ts';
import { row, type Rows } from './rows.ts';
import { off } from './suspects.ts';

export type { Aim, Command, Verb } from './actions.ts';

export const FOV = 1.05;
/** How much wider the view grows at full gliding speed, and the speeds it widens between. */
const RUSH = 0.3;
const RUSHING = [12, 55] as const;
/** How much narrower the view gets with the wings tucked into a stoop, in radians. */
const TUCK_NARROWS = 0.16;
/** How much wider the view kicks out as a caught wisp's surge starts, on wings and on foot. */
const KICK = [0.34, 0.12] as const;
/** How much wider the view grows in a sprint, in radians. */
const SPRINT_WIDENS = 0.12;
/** How fast a fall pours down onto the body, in cells a second for each unit of the churn it raises, at most `POURS.top`, reaching `POURS.reach` columns about it. */
const POURS = { speed: 1.5, top: 3, reach: 1.5 } as const;
/** How far the camera banks for each radian a second the view turns on open wings, and at most. */
const BANK = 0.14;
const BANKED = 0.4;
/** Warm air over a lamp: how wide its column, how high it reaches and how fast it rises at its foot. */
const THERMAL = { radius: 6, height: 110, rise: 16 } as const;
/**
 * How the view's near plane moves out from `NEAR` with the eye's height over the land so the far
 * ranges keep their depth precision; the far plane lies past the farthest level.
 */
const NEAR_PER_HEIGHT = 0.02;
const NEAR_MOST = 3;
/**
 * How far over the highest land within the lawn's reach, trees on it, the eye flies before the
 * lawn and the pebbles are left out: their nearest lies that far off, a blade a third of a pixel
 * across.
 */
const LAWN_CLEAR = 320;
/** The view's near plane for an eye `clearance` cells over the land. */
export const nearFor = (clearance: number) => Math.min(NEAR_MOST, Math.max(NEAR, clearance * NEAR_PER_HEIGHT));
/**
 * The most a frame advances what simulates, in seconds: the player, charges, bursts, creatures,
 * wells, the water and the hour. Time past it in one frame is dropped, never carried.
 */
export const CATCHUP = 0.1;
export const FAR = 40000;
/** How many times per side TAA resolves the drawn world up when it is not drawn at full size. */
export const UPSCALE = 1.5;
const PIXELS = 2560 * 1440;
/** Horizontal powered-flight speeds bracketing the boosted one- and two-notch tiers. */
const FAST_SCALE_ENTER = 320;
const FAST_SCALE_LEAVE = 290;
const FAST_DRAW = 0.75;
const FAST_RAMP = 0.3;
const FAST_STEPS = 6;

/** The fine detail the lower presets leave out of the same world: fine twigs and falling leaves. */
const DETAIL = ['twigs', 'leaves'] as const;

/**
 * The graphics presets, each the same world in less detail. `max` draws everything at three
 * quarters per side; `high` draws it `UPSCALE` times smaller per side, as without a preset;
 * `medium` does so without `DETAIL`; each of them TAA resolves to full size, taking history from
 * moving water and translucent drawings, unsharpened: sharpening speckles the ground's crisp
 * texels. `low` draws it half the size per side, without the low cloud either.
 */
export const QUALITY = {
  low: { upscale: 2, without: DETAIL, clouds: false },
  medium: { upscale: UPSCALE, reactive: 0.3, without: DETAIL, fastFlightScale: true, clouds: true },
  high: { upscale: UPSCALE, reactive: 0.3, without: [], clouds: true },
  max: { upscale: 1, share: 0.75, reactive: 0.3, without: [], clouds: true },
} as const satisfies Record<string, Preset & Pick<Options, 'clouds'>>;

/** What a graphics preset sets, which `setQuality` changes. */
export type Preset = Pick<Options, 'upscale' | 'share' | 'reactive' | 'sharpen' | 'without' | 'fastFlightScale'>;

/** The cells of noise the drawn noise repeats over. */
const GRADIENTS = 256;

/**
 * Where the player starts, on the south shore of a lake, and the way they face: across the water to
 * a range of mountains, the low sun to their left. They stand on the ground there once it is known.
 */
export const SPAWN = { position: [3850.5, 60, -2735.5], yaw: 0.35, pitch: 0.04 } as const;

/**
 * The light that glows: above the threshold, with a single bright texel eased down by its own
 * brightness, as Karis weights bloom's first taps, so one hot pixel never blooms into a blot.
 */
const glowing = (color: d.v3f) => {
  'use gpu';
  return bloom.threshold(color / (1 + std.max(color.x, std.max(color.y, color.z)) / 256));
};

/**
 * The canopy over the eye, looked for in the columns `reach` round it `step` apart, up to `height`
 * cells over it, every `every` frames; under a closed one the exposure aims for `key` of its
 * usual brightness.
 */
const CANOPY = { reach: 6, step: 3, height: 32, every: 6, key: 0.4 } as const;
/**
 * The night's exposure, fixed rather than adapted, so the moonlit land keeps one brightness;
 * between day and night the adapted range closes in on it. From dusk bloom's threshold rises to
 * `threshold`, so the lamps' cores spill, warm, and the walls they light do not.
 */
const NIGHT = { exposure: 3, threshold: 0.5 } as const;
/**
 * The adapted exposure's range by day, and how many times higher its ceiling lifts after sunset,
 * as the sine of the sun's height falls over `LIFTS`, so the darkening sky dims the picture as the
 * night closes the range rather than all at once where it first meets the ceiling.
 */
const DAY_EXPOSURE = { lowest: 0.05, highest: 24 } as const;
const DUSK_LIFT = 4;
const LIFTS = [0.02, -0.06] as const;

/** Wraps a drawn item so empty dynamic systems skip issuing degenerate draw calls. */
const gated = (drawn: passes.Drawn, active: () => boolean): passes.Drawn => ({
  draw(pass) {
    if (active()) drawn.draw(pass);
  },
  initAsync: () => drawn.initAsync(),
  destroy: () => drawn.destroy(),
  [Symbol.dispose]: () => drawn[Symbol.dispose](),
});

const ruleHasKind = (rule: number, kind: number) =>
  (rule & LEAVE) === kind || ((rule >>> 5) & LEAVE) === kind || ((rule >>> 10) & LEAVE) === kind;

const MOSS = d.vec3f(0.82, 1.08, 1.02);
const WARM = d.vec3f(1.08, 1, 0.86);
/**
 * Moonlight's hue at a luminance of 1, a deep blue: by night the darkest of the picture loses its
 * colour towards it, as eyes do in the dark, `MOONLIT_LOSS` of the way under a luminance of
 * `MOONLIT_DIM[0]` and none over `MOONLIT_DIM[1]`. What a warm light reaches keeps its warmth,
 * and the sky, bluer already, its own blue.
 */
const MOONLIT = d.vec3f(0.55, 0.92, 2.2);
const MOONLIT_DIM = [0.008, 0.05] as const;
const MOONLIT_LOSS = 0.5;
/**
 * After the tone curve: a gentle S-curve for contrast, the shade towards
 * moss and the lights warmer, and warm lights, copper and flame, kept rich where the curve paled
 * them.
 */
const grade = (color: d.v3f, _uv: d.v2f, night: number) => {
  'use gpu';
  const encoded = std.sqrt(std.saturate(color));
  const curved = std.mix(encoded, encoded * encoded * (3 - 2 * encoded), 0.22);
  let graded = curved * curved;
  const grey = tone.luminance(graded);
  const light = std.smoothstep(0.25, 0.85, grey);
  const warm = std.saturate((graded.x - graded.z) * 3);
  graded = std.max(std.mix(d.vec3f(grey), graded, 0.97 + 0.35 * light * warm), d.vec3f());
  const shade = 1 - std.smoothstep(0.02, 0.3, grey);
  const lamplit = std.saturate(((graded.x - graded.z) / std.max(std.max(graded.x, graded.z), 1e-4) + 0.3) * 3);
  const bluer = std.saturate((graded.z / std.max(graded.y, 1e-4) - 1.5) * 2);
  const moonlit = night * MOONLIT_LOSS * (1 - std.smoothstep(MOONLIT_DIM[0], MOONLIT_DIM[1], grey));
  graded = std.mix(graded, MOONLIT * grey, moonlit * (1 - std.max(lamplit, bluer)));
  return graded * std.mix(d.vec3f(1), MOSS, shade * 0.35 * (1 - night)) * std.mix(d.vec3f(1), WARM, light * 0.6);
};

export interface Options {
  /**
   * Whether a field of low heaped cloud drifts over the land. The pipelines compile it in, so a
   * preset's choice takes the next load. Default false.
   */
  readonly clouds?: boolean;
  /** The clouds' lists' rooms, smaller to force their loss in tests. Default `clouds.ROOMS`. */
  readonly cloudRooms?: cloudsOf.Rooms;
  /** Tells the player something, as a line on the screen. Default nothing. */
  readonly tell?: (words: string) => void;
  /**
   * What the rows wait for before they compile what the first frames never use, such as the
   * session becoming playable, so they leave the load to itself. Default nothing.
   */
  readonly after?: Promise<unknown>;
  readonly stats?: boolean;
  /** Smooths edges over time. Default true. */
  readonly smooth?: boolean;
  /** The blocks' patterns, the layers of `public/blocks.png`. Default plain faces. */
  readonly blocks?: readonly images.Picture[];
  /** Records the fades' coverage after the land, into `probeMin` and `probeSum`, for tests. Default off. */
  readonly coverage?: boolean;
  /** Hangs shafts of sunlight in the water under its surface. Default on. */
  readonly shafts?: boolean;
  /**
   * How many times smaller per side the world is drawn than the surface: 1, `UPSCALE`, or more,
   * when TAA resolves it `UPSCALE` times larger and the finish scales that up. Default 1.
   */
  readonly upscale?: number;
  /** Reduces the drawn region during fast powered flight. Used by Medium. */
  readonly fastFlightScale?: boolean;
  /**
   * The share of the surface, per side, that TAA resolves a world drawn smaller up to; the finish
   * scales the rest of the way. Default 1.
   */
  readonly resolved?: number;
  /**
   * The share of each side the preset draws the world at, which TAA resolves up to its size;
   * `world` multiplies it. Default 1.
   */
  readonly share?: number;
  /** The share of each side of what the preset draws that the world is drawn at. Default 1. */
  readonly world?: number;
  /** How much of TAA's history moving water and translucent drawings take away, from 0. Default 0. */
  readonly reactive?: number;
  /** How much TAA sharpens what it resolves, from 0 to 1. Default 0. */
  readonly sharpen?: number;
  /**
   * Keeps the picture's GPU time, from the frame's first pass to its last, under this many
   * milliseconds by drawing the world smaller, down to half per side, where the device times
   * passes, or falls back to smoothed frame intervals otherwise. Default none.
   */
  readonly budget?: number;
  /** The target frame rate in frames a second, or 0 for uncapped; used by dynamic resolution without `timestamp-query`. Default 60. */
  readonly fps?: number;
  /** How many edited tiles the editor's pool holds at once, for tests. Default the editor's. */
  readonly pooled?: number;
  /** Plants the recipe bench and starts the player there. */
  readonly treeBench?: boolean;
  /**
   * Where the player starts and which way they face, as a world built again after a lost device
   * keeps it, kept off the ground's top. Default the spawn, or the bench's, on the ground there.
   */
  readonly place?: { readonly position: readonly [number, number, number]; readonly yaw: number; readonly pitch: number };
  /** Outlines the cell the player aims at; stills of the world leave it out. Default true. */
  readonly aim?: boolean;
  /** Hears how far each stage of the load has come, from 0 to 1, as the loading screen shows it. Default nothing. */
  readonly progress?: (stage: 'trees' | 'shaders', share: number) => void;
  /** Called once the load's list has started every pipeline its first frames need. */
  readonly asked?: () => void;
  /** Called once every pipeline the first frames need has compiled. */
  readonly compiled?: () => void;
  /**
   * Omits fine twigs and vines or falling leaves. Carrying wood remains visible.
   */
  readonly without?: readonly ('twigs' | 'leaves')[];
  /** Bobs the view with the steps on foot and the strokes under the water. Default on. */
  readonly bob?: boolean;
  /** Uses smaller GPU allocations (e.g. 1024 shadow map) for constrained or recovering startups. Default false. */
  readonly lean?: boolean;
  /** Global illumination mode: `'standard'` (1-bounce shelter) or `'multi'` (real-time multi-bounce coloured voxel GI). Default `'standard'`. */
  readonly gi?: 'standard' | 'multi';
  /** Called once if the initial terrain volume mirror exhausts its retries without adopting a copy. */
  readonly onMirrorFailure?: (error: unknown) => void;
}

export async function createScene(root: TgpuRoot, surface: Surface, options: Options = {}) {
  // Everything the scene makes, to compile at load and free at `destroy`; what it makes later, such as leaves a preset asks for, it frees at once after
  const own = owner('The scene was destroyed.');
  const view = cameras.custom(root, { reversed: true });
  // Past the volume's floor and top, the land's height comes from the levels' maps; every edit asks the water's admission
  const blocks = blocksOf.create(
    (x, z) => terrain.landAt(x, z),
    (draft) => terrain.water.reserveEdit(draft),
  );
  /** Every lamp's warm air lifts open wings. */
  const updraft = (x: number, y: number, z: number) => {
    let rise = 0;
    sources.lamps(Math.floor(x - THERMAL.radius), Math.floor(z - THERMAL.radius), Math.ceil(x + THERMAL.radius), Math.ceil(z + THERMAL.radius), (cx, cy, cz) => {
      const above = y - cy;
      const off = Math.hypot(x - cx - 0.5, z - cz - 0.5) / THERMAL.radius;
      if (above > 0 && above < THERMAL.height && off < 1) {
        rise = Math.max(rise, THERMAL.rise * (1 - off * off) * (1 - above / THERMAL.height));
      }
    });
    return Math.max(rise, air.updraft(x, y, z), wisps.updraft(x, y, z));
  };
  /** The drift in the player's interval, with any falls landing in the ground interval. */
  const current = (x: number, y: number, z: number): [number, number, number] | undefined => {
    const drift = fluid.currentAt(x, y, z);
    if (!drift) return undefined;
    let churn = 0;
    if (drift.ground) {
      for (const spot of fluid.churning()) {
        if (Math.abs(spot.x - x) < POURS.reach && Math.abs(spot.z - z) < POURS.reach) churn = Math.max(churn, spot.churn);
      }
    }
    return [drift.x, -Math.min(POURS.top, churn * POURS.speed), drift.z];
  };
  /** The cells, and out of the volume the land up to its height as the levels' maps were last read. */
  const solid = (x: number, y: number, z: number) => (blocks.holds(x, z) ? blocks.solid(x, y, z) : y < (blocks.top(x, z) ?? Number.NEGATIVE_INFINITY));
  // Fast flight keeps over the land's trees in the volume and the land or the sea past it
  const skimmed = (x: number, z: number) => {
    const [cx, cz] = [Math.floor(x), Math.floor(z)];
    const mapped = terrain.heightAt(x, z);
    return blocks.holds(cx, cz) ? Math.max(blocks.roof(cx, cz) ?? 0, mapped ?? 0) : mapped;
  };
  /** The water's interval at the feet, dry where it says so; past its window the sea in the volume, and nothing where neither answers. */
  const waterAt = (x: number, y: number, z: number) => {
    const top = fluid.surfaceAtPoint(x, y, z);
    if (top !== undefined) return top;
    return blocks.holds(Math.floor(x), Math.floor(z)) ? (blocks.wet(x, y, z) ? LEVEL : null) : undefined;
  };
  const player = playerOf.create(
    {
      solid,
      water: waterAt,
      current,
      updraft,
      surface: skimmed,
      firm: (x, y, z) => solid(x, y, z) && !woody(blocks.get(x, y, z)),
      roof: (x, z) => (blocks.holds(x, z) ? blocks.roof(x, z) : blocks.top(x, z)),
    },
  );
  let editor: ReturnType<typeof editorOf.create> | undefined;
  const benched = options.treeBench;
  const spawn = options.place ?? (benched ? recipesOf.BENCH_SPAWN : SPAWN);
  const planted = benched ? recipesOf.BENCH : [];
  const library = await recipesOf.bake(planted, (share) => options.progress?.('trees', share));
  const recipes = own(recipesOf.create(root, planted, library));
  const leanMode = options.lean || off.has('lean');
  const terrain = own(
    terrainOf.create(
      root,
      (editing) =>
        (editor = editorOf.create(root, blocks, editing, {
          ...(leanMode && { size: Math.floor(cacheOf.CACHE / 2) }),
          pooled: options.pooled ?? (leanMode ? Math.floor(deriveOf.POOL / 2) : undefined),
          onMirrorFailure: options.onMirrorFailure,
        })),
      recipes,
      { onMirrorFailure: options.onMirrorFailure, giAllocated: !PHONE && !leanMode },
    ),
  );
  const trees = own(treesOf.create(root, terrain, recipes, library));
  const shown = root.createUniform(facesOf.Shown);
  const time = root.createUniform(d.f32);
  const fluid = own(fluidOf.create(root, terrain));
  const falls = own(fallsOf.create(root, fluid, time, (position) => {
    'use gpu';
    return terrain.shelterAt(position, d.f32(1));
  }));
  /** The preset's choices, and whether `toggleUpscale` swapped its size for the other. */
  let chosen: Preset = options;
  let swapped = false;
  /** How many times smaller per side the world is drawn than TAA resolves it. */
  let upscale = options.upscale ?? 1;
  /** The share of each side the preset draws the world at, within what TAA resolves. */
  let share = options.share ?? 1;
  let scaledFlight = options.fastFlightScale === true;
  let fastFlight = false;
  let flightRamp = 0;
  let flightScale = 1;
  /**
   * The normal share of each side the world is drawn at: at most `PIXELS`, `upscale` times smaller, and a
   * large surface never smaller than TAA resolves up from.
   */
  const drawn = () => Math.max(1 / Math.max(UPSCALE, upscale), Math.min(1 / upscale, Math.sqrt(PIXELS / (surface.width * surface.height))));
  // A budget times the picture and draws the world smaller while it runs over, made once one is first set
  let budget = options.budget;
  let targetFps = options.fps ?? 60;
  const hasTimestamps = root.device.features.has('timestamp-query');
  let timing: ReturnType<typeof profiler.create> | undefined;
  let pictureBegins: ReturnType<NonNullable<typeof timing>['timer']> | undefined;
  let worldBegins: typeof pictureBegins;
  let pictureEnds: typeof pictureBegins;
  let frameTiming: { readonly name: string; ms: number | undefined; count: number; last: number | undefined; lastFrame: number; slowSpike: boolean; skipNext: boolean } | undefined;
  let budgeted: ReturnType<typeof dynamicResolution.create> | undefined;
  const timeBudget = () => {
    if (budgeted || !budget) return;
    if (hasTimestamps) {
      // The picture starts at an empty pass before the frame's first work, and at the world's first
      // pass where a device stamps an empty pass's start and end alike, which the profiler skips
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
  const drawnShare = () => flightScale * (budget && budgeted ? budgeted.scale : 1);
  /** Flight shrinks the source region. The resolve and its history stay at the preset's size. */
  const resolved = options.resolved ?? 1;
  let world = options.world ?? 1;
  const resolve = targets.scaled(surface, () => Math.min(1, drawn() * UPSCALE) * (drawn() < 1 ? resolved : 1));
  // At the drawn size, so passes load and store no tiles outside the picture; flight draws less of it
  const screen = own(targets.create(
    root,
    targets.scaled(surface, () => drawn() * world * share),
    {
      hdr: { format: 'rgba16float', sampled: true },
      depth: { format: 'depth32float', sampled: true },
      // The land with the sea laid over it, which the sea draws while it reads the land
      lit: { format: 'rgba16float', sampled: true },
      // The window's water, which the sea reads where it covers the land
      waterline: { format: 'rgba32uint', sampled: true },
      // The nearest of the land where levels fade, whose point the fades share
      nearest: { format: 'depth32float', sampled: true },
      // The far water's boxes, nearest first
      boxes: { format: 'depth32float' },
      ...(options.coverage ? { probeMin: { format: 'rgba16float', sampled: true }, probeSum: { format: 'rgba16float', sampled: true } } : {}),
    },
    { resolution: drawnShare },
  ));
  /**
   * The targets each part a pass samples binds, by the part's key: the one place their names meet.
   * The parts bind them at creation and again after every resize, so the two cannot drift apart.
   */
  const sampled = {
    nearest: { nearest: 'nearest' },
    behind: { depth: 'depth' },
    land: { depth: 'depth', land: 'hdr', waterline: 'waterline', nearest: 'nearest' },
    beds: { depth: 'depth', land: 'hdr', nearest: 'nearest' },
  } as const satisfies Record<string, Record<string, ScreenTarget>>;
  type ScreenTarget = keyof typeof screen.textures;
  /** The screen's current textures that `from` names, by the part's key. */
  const pick = <F extends Readonly<Record<string, ScreenTarget>>>(from: F) =>
    Object.fromEntries(Object.entries(from).map(([key, name]) => [key, screen.textures[name]])) as { [K in keyof F]: (typeof screen.textures)[F[K]] };
  function recordScreen<W extends passes.Writes>(
    frame: Frame,
    description: passes.Description<W>,
    drawings: passes.Drawn | readonly passes.Drawn[],
    options?: passes.BeginOptions<W>,
  ) {
    if (drawnShare() === 1) {
      description.record(frame, drawings, options);
      return;
    }
    const pass = description.begin(frame, options);
    const { width, height } = screen.regions.hdr;
    pass.setScissorRect(0, 0, width, height);
    if ('draw' in drawings) drawings.draw(pass);
    else for (const drawing of drawings) drawing.draw(pass);
    pass.end();
  }
  // What the land, sea, vapour and grass read noise's gradients from, not hashes, repeating
  // every so many cells of noise
  const gradients = own(perlin2d.staticCache({ root, size: d.vec2u(GRADIENTS, GRADIENTS) }));
  const stands = own(standsOf.create(root, gradients));
  const faces = own(facesOf.create(root, terrain, shown, view, pick(sampled.nearest).nearest, stands, options.blocks, { anisotropy: PHONE ? 4 : 8, lean: leanMode, time }));
  const fadesRead = bindings.share(root, { nearest: faces.nearest });
  const aimed = own(options.aim === false ? undefined : highlightOf.create(root));
  const lamps = own(table.create(root, lighting.PointLight, {
    capacity: 28,
    defaults: { ...lighting.WHITE, color: [1, 0.62, 0.26], intensity: 16, range: 22 },
  }));
  const shadow = own(shadowOf.create(root, view, terrain, { length: skyOf.DAY }, faces.casting, { size: leanMode || PHONE ? 1024 : 2048, casts: facesOf.CASTS }));
  const sheet = own(sheetOf.create(root, time));
  const boxes = own(boxesOf.create(root));
  const banks = own(options.clouds ? cloudsOf.create(root, sheet.weather, boxes, options.cloudRooms) : undefined);
  /** The share of the sun the high sheet and the low cloud let through to a point. */
  const cloudAt = banks
    ? (position: d.v3f) => {
        'use gpu';
        return sheet.shadowAt(position) * banks.shadowAt(position);
      }
    : sheet.shadowAt;
  // A crown's leaves read the sun once over its trunk, in the sun's shadow and the clouds'
  const crownSun = (cell: d.v3f, top: number) => {
    'use gpu';
    const over = foliage.overOf(cell, top);
    return shadow.sunAt(over) * cloudAt(over);
  };
  /** The share of the sun a point takes, in the sun's shadow and the clouds'. */
  const pointSun = (position: d.v3f) => {
    'use gpu';
    return shadow.sunAt(position) * cloudAt(position);
  };
  /** How much of the sky a point of the air near the eye sees, plus its canopy/enclosure channels. */
  const airSky = (position: d.v3f) => {
    'use gpu';
    return terrain.shelterAt(position, d.f32(1));
  };
  const airInfo = (position: d.v3f) => {
    'use gpu';
    return terrain.shelterInfoAt(position, d.f32(1));
  };
  const day = own(skyOf.create(
    root,
    lamps,
    view,
    sheet.weather,
    { sunlit: shadow.sunlit, sunAt: shadow.sunAt, cloudAt, airCloudAt: sheet.shadowAt, skyAt: airSky, airInfoAt: airInfo },
  ));
  const { light } = day;
  // The cloud round the eye is lit by the scene's light, made after the clouds as it reads their shadow
  banks?.light(light.inject());
  const air = airOf.create(terrain, () => 1 - day.night);
  // What the main pass fills, for the grass's kernel to read alike
  const drawnBy = (cfg: Configurable) => light.inject()(cfg).pipe(view.inject()).with(foliage.crownSun, crownSun).with(foliage.pointSun, pointSun).pipe(gradients.inject());
  const grass = own(grassOf.create(root, terrain, drawnBy, time, shown, faces.lawnInk));
  const pebbles = pebblesOf.create(terrain, faces.propInk, shown);
  const effects = own(effectsOf.create(root, view, boxes));
  const charges = own(chargesOf.create(root));
  const torches = own(torchesOf.create(root));
  const torchWall = (cx: number, cy: number, cz: number) => {
    const k = blocks.get(cx, cy, cz);
    return k !== Kind.air && k !== Kind.lamp;
  };
  /** Preallocated scratch for active torches, dancing firelights, and live spark emitters (zero steady-frame allocations). */
  const torchPose = torchesOf.createTorchPose();
  const lampPatch = { position: torchPose.lightPos, intensity: 16, range: 22, color: torchPose.color };
  const lampCells = new Map<table.RowId<typeof lighting.PointLight>, [number, number, number]>();
  const visibleTorches: [number, number, number][] = Array.from({ length: 64 }, () => [0, 0, 0]);
  const warmCells: [number, number, number][] = Array.from({ length: sourcesOf.LIGHTS }, () => [0, 0, 0]);
  const warmFlames: [number, number, number][] = Array.from({ length: sourcesOf.LIGHTS }, () => [0, 0, 0]);
  let warmCount = 0;
  let torchTime = 0;
  /** The torches, springs and drains the bricks hold, which light, warm and pour wherever they stand. */
  const sources = own(sourcesOf.create(blocks, {
    light: (position) => {
      const cell: [number, number, number] = [Math.floor(position[0]), Math.floor(position[1]), Math.floor(position[2])];
      torchesOf.sampleTorch(cell[0], cell[1], cell[2], torchTime, torchWall, torchPose);
      lampPatch.intensity = torchPose.intensity;
      const row = lamps.add(lampPatch);
      lampCells.set(row, cell);
      return row;
    },
    dark: (row) => {
      lampCells.delete(row);
      lamps.remove(row);
    },
    warm: (cells) => {
      warmCount = Math.min(cells.length, warmCells.length);
      for (let i = 0; i < warmCount; i++) {
        const src = cells[i]!;
        const dst = warmCells[i]!;
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
        torchesOf.sampleTorch(dst[0], dst[1], dst[2], torchTime, torchWall, torchPose);
        const flame = warmFlames[i]!;
        flame[0] = torchPose.sparkPos[0];
        flame[1] = torchPose.sparkPos[1];
        flame[2] = torchPose.sparkPos[2];
      }
      effects.warm(warmFlames, warmCount);
    },
    stream: fluid.stream,
  }));
  const motes = own(motesOf.create(root, view, { shadowedSpray: !PHONE }));
  // A falling leaf comes to rest on the ground under the trees, or on the water over it
  const restAt = (column: d.v2i) => {
    'use gpu';
    const held = fluid.columnAt(column);
    const word = faces.waterAt(0, column - terrain.where.$.levels[0].xy);
    const still = std.select(d.f32(-1e4), surfaceOf(word), wetOf(word));
    const flowing = std.select(d.f32(-1e4), held.x + held.y, held.y > 0.05);
    const surface = std.max(still, flowing);
    return d.vec2f(std.max(held.x, surface), std.select(d.f32(0), d.f32(1), surface > held.x));
  };
  /**
   * Falling leaves, made once the load has compiled or when a preset first asks for them, and
   * kept; drawn while `leafy` once their row is ready.
   */
  let leafy = !options.without?.includes('leaves');
  let leaves: ReturnType<typeof leavesOf.create> | undefined;
  let fallen: passes.Drawn | undefined;
  const stilts = stiltsOf.create(
    { landAt: (x, z) => terrain.landAt(x, z), waterAt: fluid.waterAt, revision: () => terrain.mapsRevision, readings: fluid.readings },
    (x, y, z, size) => bodies.ripple(x, y, z, size),
  );
  const bodies = own(bodiesOf.create(root, stilts));
  /** Dynamic point light for the closest nearby wisp, held torch light, and preallocated frame scratch. */
  let wispLight: table.RowId<typeof lighting.PointLight> | undefined;
  let heldTorchLight: table.RowId<typeof lighting.PointLight> | undefined;
  const wispColor: [number, number, number] = [0.42, 0.92, 1];
  const wispPatch = { position: [0, 0, 0] as readonly [number, number, number], color: wispColor, intensity: 10, range: 20 };
  const playerHeading: [number, number] = [0, 0];
  const wispUpdate = { gliding: false, heading: playerHeading };
  const heldTorchPos: [number, number, number] = [0, 0, 0];
  const heldTorchColor: [number, number, number] = [1, 0.59, 0.23];
  const heldTorchPatch = { position: heldTorchPos, color: heldTorchColor, intensity: 4.8, range: 17 };
  let glassCells = 0;
  let stainedCells = 0;
  let wispMoteSince = 0;
  let thermalSince = 0;
  const wisps = own(wispsOf.create(root, terrain));
  /** The changes to the land, which the thermals, wisps and stilts read again where they reach. */
  const changes = blocks.bricks.reader();
  const glassChanges = blocks.bricks.reader();
  own(() => {
    changes.close();
    glassChanges.close();
  });
  const { refused, answered } = actionsOf.refusalsOf((words) => options.tell?.(words), terrain.rows.edits!);
  const previewRow = row('brush preview');
  const fillRow = row('brush fill');
  const brushes = own(brushesOf.create(
    root,
    {
      ground: groundOf.create(terrain, fluid, blocks),
      blocks,
      solid,
      kindAt: (x, z) => terrain.surfaceAt(x, z)?.kind,
      waterAt: fluid.waterAt,
      stream: fluid.stream,
      player: () => player.cells,
      refused,
      told: answered,
      // The volume here follows the bricks put back from a volume the GPU copies out anew
      restored: () => terrain.refill(1),
    },
    { previewRow, fillRow, tell: options.tell },
  ));
  const birds = own(birdsOf.create(root, air, boxes));

  const aa = own(taa.create(root, {
    source: () => screen.textures.lit,
    region: screen.regions.lit,
    size: resolve,
    depth: () => screen.textures.depth,
    camera: view,
    // A gentler blend and a wider clamp than the defaults settle jittered edges of grass and
    // far shores, which otherwise change from frame to frame on a still view
    settings: { blend: 0.07, spread: 1.4, reactive: options.reactive ?? 0 },
    sharpen: options.sharpen ?? 0,
    cross: PHONE,
  }));
  /**
   * Draws as the preset chose or, swapped, at full size without its reconstruction, or `UPSCALE`
   * times smaller per side for a preset drawn at full size.
   */
  const choose = () => {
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
  if (options.smooth === false) aa.enable(false);
  const caustics = own(causticsOf.create(root));
  const sea = own(waterOf.create(root, pick(sampled.land), terrain, time, sheet, fluid, shown, faces, caustics, { shafts: options.shafts !== false }));
  // Depth runs reversed, 1 at the near plane and 0 at the far, for its precision out to the ranges
  const depthed = { jitter: aa.jitter, depthClear: 0, depthCompare: 'greater' } as const;
  // The nearest of the land where levels fade, undithered; then the depth of the pixels the fades
  // keep, so the scene shades only what stays in front
  const nearest = own(passes.create(root, screen, { nearest: passes.depth }, depthed).pipe(view.inject()));
  const fades = own(passes.create(root, screen, { depth: passes.depth }, { ...depthed, shared: fadesRead }).pipe(view.inject()));
  const scene = own(passes
    .create(root, screen, { hdr: passes.color, depth: passes.depth }, { ...depthed, label: 'main', shared: fadesRead })
    .pipe(view.inject())
    .pipe((cfg) => cfg.with(foliage.crownSun, crownSun).with(foliage.pointSun, pointSun))
    .pipe(gradients.inject())
    .beneath(light.inject()));
  // The window's water and the far water's boxes, in front of the land, for the sea to read: the
  // nearest first by a depth of their own, which starts as the land's so the land hides what lies
  // behind it before it shades
  const boxed = own(passes
    .create(root, screen, { waterline: fluidOf.waterline, boxes: passes.depth }, { ...depthed, shared: { beds: sea.beds } })
    .pipe(view.inject()));
  // The sea draws over the finished land, whose depth and colour it reads
  const over = own(passes
    .create(root, screen, { lit: passes.color }, { jitter: aa.jitter, shared: { scenery: sea.part } })
    .pipe(view.inject())
    .pipe(gradients.inject())
    .pipe(day.sky.inject())
    .beneath(light.inject()));
  // The sea's surface into the depth the sea read, for TAA to follow
  const level = own(passes
    .create(root, screen, { depth: passes.depth }, depthed)
    .pipe(view.inject()));
  // What moves through the air, over the sea and hidden only by what stands in front of it,
  // the sea's surface included
  const aloft = own(passes
    .create(root, screen, { lit: passes.color, depth: passes.depth }, depthed)
    .pipe(view.inject())
    .pipe(gradients.inject())
    .pipe(day.sky.inject())
    .beneath(light.inject()));
  // Smoke over everything drawn, which it reads the depth of rather than testing against it, so
  // The main pass's parts in drawing order, named for a measure: the sky part holds the aim's
  // outline and, once the preview's row is ready, Level's preview under the water too
  const blades = grass.drawings.map((drawing) => scene.add(drawing));
  const pebbled = scene.add(pebbles.drawing);
  /** What an eye high over the land leaves out of the main pass. */
  const lawn: readonly passes.Drawn[] = [...blades, pebbled];
  const parts: { readonly name: string; readonly drawn: passes.Drawn[] }[] = [
    { name: 'terrain', drawn: [scene.add(faces.drawing)] },
    { name: 'far land', drawn: [scene.add(faces.rings), scene.add(faces.fading)] },
    // The recipes' own thin wood stands only on their bench
    { name: 'detail', drawn: [...blades, pebbled, ...(benched ? [scene.add(faces.twigs)] : []), scene.add(faces.woodTwigs)] },
    {
      name: 'bodies',
      drawn: [
        scene.add(bodies.renderer),
        scene.add(wisps.renderer),
        scene.add(birds.renderer),
        gated(scene.add(charges.renderer), () => charges.active),
        gated(scene.add(torches.renderer), () => torches.active),
      ],
    },
    {
      name: 'sky',
      drawn: [scene.add(day.background), ...(aimed ? [scene.add(aimed.drawing)] : [])],
    },
  ];
  /** The main pass's part a measure leaves out, if any. */
  let omitted: string | undefined;
  const mainOf = () => parts.flatMap((part) => (part.name === omitted ? [] : part.drawn));
  let mainDrawn = mainOf();
  /** The main pass's drawings without the lawn, for an eye high over the land; and whether the lawn shows this frame. */
  let mainHigh = mainDrawn.filter((drawn) => !lawn.includes(drawn));
  let lawnShown = true;
  const regroupMain = () => {
    mainDrawn = mainOf();
    mainHigh = mainDrawn.filter((drawn) => !lawn.includes(drawn));
  };
  const nearestOf = [nearest.add(faces.nearestDepth[0]), nearest.add(faces.nearestDepth[1])];
  const fading = [fades.add(faces.depth), fades.add(faces.handoverDepth), fades.add(faces.fadingDepth)];
  const fadingWithBlades = [...fading, ...grass.depths.map((drawing) => fades.add(drawing))];
  const waves = [boxed.add(fluid.water), boxed.add(fluid.shelves), boxed.add(sea.tops)];
  /** With `coverage`, two passes that count, per pixel, the levels whose fades keep its land: the least and how many. */
  function createFadeProbe() {
    const config = { jitter: aa.jitter, shared: fadesRead };
    const min = own(passes.create(root, screen, { probeMin: passes.color, depth: passes.depth }, config).pipe(view.inject()));
    const sum = own(passes.create(root, screen, { probeSum: passes.color, depth: passes.depth }, config).pipe(view.inject()));
    const { nearest, counted } = faces.coverage;
    return { min, sum, least: [min.add(nearest[0]), min.add(nearest[1])], counts: [sum.add(counted[0]), sum.add(counted[1])] };
  }
  const fadeProbe = options.coverage ? createFadeProbe() : undefined;
  const water = over.add(sea.drawing);
  const surfaced = [level.add(sea.surface), level.add(fluid.waterDepth), level.add(fluid.shelvesDepth), level.add(sea.topsDepth)];
  const glassDrawn = gated(aloft.add(faces.glass), () => glassCells + stainedCells > 0);
  const floating = [...(banks ? banks.renderers.map((drawn) => aloft.add(drawn)) : []), aloft.add(falls.nearest), aloft.add(falls.blocks), aloft.add(bodies.rings), glassDrawn, ...effects.drawings.map((drawing) => aloft.add(drawing)), ...motes.drawings.map((drawing) => aloft.add(drawing))];
  /** What the first frames do without, each compiled behind them once the rows may start. */
  const rows: Rows = {
    edits: terrain.rows.edits!,
    tiles: terrain.rows.tiles,
    far: row('far water'),
    heavy: effects.rows.heavy,
    preview: previewRow,
    fill: fillRow,
    // The leaves compile behind the first frames, as the load's preset or a later one asks for them
    leaves: row('leaves'),
    // Multi-bounce voxel GI compiles lazily only when enabled in graphics settings
    gi: row('gi'),
  };
  // The air rushing past the eye, over the finished picture, where nothing in the world hides it;
  // the brush's ring, which reads the scene's depth to fade where the world hides it
  const ringBehind = brushesOf.behind.bind(pick(sampled.behind));
  const overlay = own(passes.create(root, surface, { shared: { behind: ringBehind } }).pipe(view.inject()));
  const kept = { clear: false } as const;
  const still = [...faces.casters, ...(benched ? [faces.twigCaster] : []), faces.woodTwigCaster].map((caster) => shadow.add(caster));
  const moving = [shadow.add(bodies.renderer)];

  // Turning off TAA exposes the active world region to post-processing.
  const postRegion = {
    get width() { return aa.region.width; },
    get height() { return aa.region.height; },
  };
  // A phone's small screen spreads the glow as far over one level fewer
  const glow = own(bloom.create(root, { source: aa, region: postRegion, bright: glowing, levels: PHONE ? 5 : 6 }));
  const adapted = own(exposure.create(root, { source: aa, region: postRegion, settings: DAY_EXPOSURE }));
  /** The adapted exposure's range at a share of the night, its lift, and rock cave cover: deep caves cap the ceiling while shallow alcoves transition smoothly. */
  const exposureRange = (night: number, lift: number, cave: number) => {
    const dayHigh = DAY_EXPOSURE.highest * DUSK_LIFT ** lift;
    const highest = dayHigh + (NIGHT.exposure - dayHigh) * night;
    const deep = Math.max(0, Math.min(1, (cave - 0.35) / 0.58));
    const smoothDeep = deep * deep * (3 - 2 * deep);
    const caveGoal = 1.85 + (NIGHT.exposure - 1.85) * night;
    const caveCap = caveGoal + (highest - caveGoal) * (1 - smoothDeep) ** 2;
    return {
      lowest: DAY_EXPOSURE.lowest + (NIGHT.exposure - DAY_EXPOSURE.lowest) * night,
      highest: Math.min(highest, caveCap),
    };
  };
  /** The night, lift, canopy shade, and cave cover the exposure was last set for. */
  let keyed = -1;
  let keyedLift = -1;
  /** Whether a matched shot holds the exposure at a value. */
  let exposureHeld = false;
  /** How far into dusk bloom's threshold was last set for. */
  let thresholdFor = -1;
  /** How much of the sky over the eye foliage canopy or a solid rock roof hides. */
  let shaded = 0;
  let keyedShade = 0;
  let caved = 0;
  let keyedCave = 0;
  let canopyIn = 0;
  const coverResult = { leaves: 0, rock: 0 };
  const coverOver = (at: readonly number[]) => {
    let leaves = 0;
    let rock = 0;
    const x = Math.floor(at[0]!);
    const y = Math.floor(at[1]!);
    const z = Math.floor(at[2]!);
    for (let dx = -CANOPY.reach; dx <= CANOPY.reach; dx += CANOPY.step) {
      for (let dz = -CANOPY.reach; dz <= CANOPY.reach; dz += CANOPY.step) {
        const cx = x + dx;
        const cz = z + dz;
        const roof = blocks.roof(cx, cz);
        if (roof !== undefined && roof <= y + 1) continue;
        let sawLeaf = false;
        let sawRock = false;
        for (let up = 1; up <= CANOPY.height; up++) {
          const kind = blocks.get(cx, y + up, cz);
          if (kind === Kind.air) continue;
          if (woody(kind)) sawLeaf = true;
          else if (kind !== Kind.lamp && !glassy(kind)) {
            sawRock = true;
            break;
          }
        }
        if (sawRock) rock++;
        else if (sawLeaf) leaves++;
      }
    }
    const side = (2 * CANOPY.reach) / CANOPY.step + 1;
    const total = side * side;
    coverResult.leaves = leaves / total;
    coverResult.rock = rock / total;
    return coverResult;
  };
  /** How white a big charge's burst turns the picture, from 0 to 1. */
  const whiteout = root.createUniform(d.f32);
  /** The night the grade was last given, as the exposure was set for it. */
  const nightGrade = root.createUniform(d.f32);
  const final = own(finish.create(root, {
    format: surface.format,
    source: aa,
    region: postRegion,
    glow,
    exposure: adapted,
    // Inside a cloud its light veils the picture before the tone curve, in the exposure's terms
    ...(banks ? { tone: tgpu.fn((color: d.v3f) => {
      'use gpu';
      return tone.neutral(banks.veil(color));
    }).pipe(day.sky.inject()).pipe(light.inject()) } : {}),
    grade: (color: d.v3f, uv: d.v2f) => {
      'use gpu';
      return std.mix(grade(color, uv, nightGrade.$), d.vec3f(1, 0.98, 0.94), whiteout.$);
    },
    settings: { vignette: 0.22, glowIntensity: 0.1 },
  }));

  // The list starts its items in order, so this last one starts once every other has started
  own({ initAsync: async () => options.asked?.() });
  const compiling = options.stats ? performance.now() : 0;
  await pipelines.compile(own, {
    onProgress: (share) => options.progress?.('shaders', share),
  });
  options.compiled?.();
  const compiled = options.stats ? performance.now() - compiling : 0;

  // What the first frames never draw or dispatch compiles behind them, the editor's laying first:
  // until each has, edits and moves wait for it, and blasts, falling leaves and the brushes' ring
  // and Level's preview go without
  /** Crisp 3D voxel explosion smoke, big-charge base surge + shockwave, and mushroom cubes drawn inside `aloft`. */
  const blastSmoke = aloft.add(effects.dust);
  const plume = aloft.add(effects.plumes);
  const mushroom = aloft.add(effects.mushroom.renderer);
  const wind = overlay.add(effects.overlay);
  const ring = overlay.add(brushes.drawing);
  const ghost = overlay.add(brushes.ghost);
  /** Level's preview: under the water in the main pass, and over it in the air's. */
  const shelfUnder = scene.add(brushes.shelf.under);
  const shelfOver = aloft.add(brushes.shelf.over);
  /** Makes the falling leaves and their drawing, which the scene owns from then on. */
  const plant = () => {
    if (leaves) return;
    leaves = own(leavesOf.create(root, view, faces, terrain, time, restAt, gradients));
    fallen = aloft.add(leaves.drawing);
  };
  if (leafy) plant();
  /**
   * The air's drawings, and with a big charge about; the overlay's: the ring, and the ghost under
   * it, each with the air rushing past the eye while it does, and none at all while nothing shows,
   * so no pass loads and stores the whole surface.
   */
  let airborne: readonly passes.Drawn[] = floating;
  let heavyAirborne: readonly passes.Drawn[] = floating;
  const unseen: readonly passes.Drawn[] = [];
  let rushing: readonly passes.Drawn[] = [];
  const ringed: readonly passes.Drawn[] = [ring];
  const ghosted: readonly passes.Drawn[] = [ghost, ring];
  let ringedInWind: readonly passes.Drawn[] = ringed;
  let ghostedInWind: readonly passes.Drawn[] = ghosted;
  /** Draws what each row adds once it is ready: run as a row settles or a preset changes, never in a frame. */
  const regroup = () => {
    const previewing = rows.preview.ready;
    const sky = parts[parts.length - 1]!.drawn;
    if (previewing && !sky.includes(shelfUnder)) {
      sky.push(shelfUnder);
      regroupMain();
    }
    const shown = [...(previewing ? [shelfOver] : []), ...floating, ...(leafy && fallen && rows.leaves.ready ? [fallen] : [])];
    airborne = shown;
    heavyAirborne = [...shown, mushroom, plume, blastSmoke];
    rushing = rows.heavy.ready ? [wind] : [];
    // Brush mode draws the ring, and the ghost under it while it shows
    ringedInWind = [...rushing, ...ringed];
    ghostedInWind = [...rushing, ...ghosted];
  };
  for (const each of [rows.preview, rows.heavy, rows.leaves]) each.settled.then(regroup, () => {});
  /** Resolves once the rows may compile, as the session says. */
  const gate = Promise.resolve(options.after);
  /** Compiles the falling leaves once the rows may start, the first time anything asks. */
  const fall = () => {
    const [made, drawn] = [leaves, fallen];
    return made && drawn ? rows.leaves.start(() => gate.then(() => pipelines.compile([made, drawn]))) : Promise.resolve();
  };
  /** Multi-bounce coloured voxel GI solver: created and compiled lazily when first enabled on capable GPUs. */
  let giGoal = options.gi === 'multi' && terrain.giFields.allocated ? 1 : 0;
  let giBlend = 0;
  let giSolver: giOf.GiSolver | undefined;
  const startGi = () => {
    if (!terrain.giFields.allocated) return Promise.resolve();
    if (!giSolver) {
      giSolver = own(
        giOf.createSolver(root, {
          fields: terrain.giFields,
          where: terrain.where,
          origins: terrain.origins,
          floorOf: () => terrain.floor,
          voxelAt: terrain.voxelAt,
          clearTo: terrain.clearTo,
          clearTintTo: terrain.clearTintTo,
          roofs: terrain.roofs,
          view,
          light,
          weather: sheet.weather,
          lamps,
          pointSun,
        }),
      );
      const preset = STAIN_PRESETS[stainIndex]!;
      giSolver.setStain(preset.rgb[0], preset.rgb[1], preset.rgb[2], preset.prism);
    }
    return rows.gi.start(() => gate.then(() => giSolver!.initAsync()));
  };
  void gate.then(() => {
    void terrain.later();
    void rows.far.start(() => Promise.all([fluid.later(), falls.later()]));
    // The heavy row settles after the leaves the load's preset asks for, so every row at play is in
    // once it is; their failure fails only their own row
    const falling = leafy ? fall() : Promise.resolve();
    const bouncing = giGoal > 0 ? startGi() : Promise.resolve();
    void effects.later([mushroom, plume, blastSmoke, wind, { initAsync: () => falling }, { initAsync: () => bouncing }]);
    void rows.preview.start(() => Promise.all([ring.initAsync(), ghost.initAsync(), shelfUnder.initAsync(), shelfOver.initAsync()]));
    void rows.fill.start(() => brushes.initFill());
  });

  player.position.splice(0, 3, ...spawn.position);
  player.face(spawn.yaw, spawn.pitch);
  /** Whether the water and the hour stand still, and a frame with no time passing for what stands still. */
  const frozen = { water: false, hour: false };
  /** Where the volume is held instead of round the eye, as a shot from afar asks. */
  let holding: readonly number[] | undefined;
  const paused = (frame: Frame): Frame => Object.create(frame, { dt: { value: 0 } });
  /** Whether the session is playable: until then no gameplay time passes. */
  let playable = options.after === undefined;
  void gate.then(() => (playable = true));
  /** The gameplay clock: the seconds played so far, which stamp what the body does, and the last frame's share of them. */
  const clock = { time: 0, dt: 0 };
  /** A frame as what simulates sees it: at most `CATCHUP` long, and none of it before the session is playable. */
  const played = (frame: Frame): Frame => Object.create(frame, { dt: { value: playable ? Math.min(frame.dt, CATCHUP) : 0 } });
  /** How many times faster than its own the hour runs. */
  let pace = 1;
  let bobbing = options.bob ?? true;
  let previewed = true;
  const hastened = (frame: Frame): Frame => (pace === 1 ? frame : Object.create(frame, { dt: { value: frame.dt * pace } }));
  let levels = false;
  /** Whether the player stands where the first ready frame put them: on the ground under the spawn, or at the place given. */
  let started = options.place !== undefined;
  /** Whether the next frame lists every ring's faces and the far water again whole, as a probe of stale lists asks. */
  let relisting = false;
  /** How many times the picture was settled, which the generation counts with the light's jumps. */
  let settles = 0;
  const projection = mat4.create();
  const looking = mat4.create();
  const viewProjection = mat4.create();
  /** The frame's eye, the point it looks at and its up, written in place. */
  const eye: [number, number, number] = [0, 0, 0];
  const ahead = [0, 0, 0];
  const direction: [number, number, number] = [0, 0, 0];
  const up = [0, 1, 0];
  /** The wind's velocity past the eye, and none. */
  const calm = [0, 0, 0] as const;
  /** The direction towards the light at an hour, the frame's own from the day's last update. */
  const towardsAt = (hour: number) => (hour === day.hour ? day.towards : skyOf.towards(hour));
  let stainIndex = 0;
  let metalIndex = 0;
  const showing = {
    levels: 0,
    frame: 0,
    drawn: [0, 0] as [number, number],
    focal: 1,
    depths: [0, 0] as [number, number],
    resolved: 1,
    twigs: options.without?.includes('twigs') ? 0 : 1,
    world: 1,
    gi: 0,
    giFrom: 0,
    flags: 0,
    stain: d.vec4f(...STAIN_PRESETS[0].rgb, STAIN_PRESETS[0].prism),
    metal: d.vec4f(...METAL_PRESETS[0].rgb, METAL_PRESETS[0].rough),
  };
  const cleared = { hdr: { clear: ['hdr'] }, waves: { clear: ['waterline'] } } as const;
  /**
   * The land's depth into the waterline's, which keeps it: the water and boxes behind the land then
   * fail the depth test before they shade, as their cutouts would drop them. A depth copy takes the
   * whole texture, and the two are one set's, so of one size.
   */
  const underWaves = (frame: Frame) => {
    const { depth, boxes } = screen.textures;
    root.unwrap(frame.encoder).copyTextureToTexture({ texture: root.unwrap(depth) }, { texture: root.unwrap(boxes) }, depth.props.size);
  };
  /** A part a pass samples the screen through, and the targets it binds. */
  const read = <F extends Readonly<Record<string, ScreenTarget>>>(part: { readonly resources: object; replace(resources: ReturnType<typeof pick<F>>): void }, from: F) => ({
    part: part as { readonly resources: Readonly<Record<string, unknown>> },
    from: from as Readonly<Record<string, ScreenTarget>>,
    refill: () => part.replace(pick(from)),
  });
  /**
   * A screen pass as a row of the frame's table: when it runs, what it draws, how it begins, the
   * targets it writes and the parts it samples others through.
   */
  const screenPass = <W extends passes.Writes>(
    name: string,
    pass: passes.Description<W>,
    row: {
      readonly when?: () => boolean;
      readonly draws: () => passes.Drawn | readonly passes.Drawn[];
      readonly begin?: () => passes.BeginOptions<W> | undefined;
      /** Records into the frame's encoder before the pass begins. */
      readonly before?: (frame: Frame) => void;
      readonly writes: readonly (keyof W & ScreenTarget)[];
      readonly reads?: readonly ReturnType<typeof read>[];
      /** Draws into reduced targets, which the kit's viewport bounds and the screen's region would overrun. */
      readonly reduced?: boolean;
    },
  ) => ({
    name,
    when: row.when,
    writes: row.writes as readonly ScreenTarget[],
    reads: row.reads ?? [],
    record(frame: Frame) {
      row.before?.(frame);
      if (row.reduced) pass.record(frame, row.draws(), row.begin?.());
      else recordScreen(frame, pass, row.draws(), row.begin?.());
    },
  });
  const nearestRead = read(faces.nearest, sampled.nearest);
  /** The screen's passes in the order the frame records them, each reading only what a row before it wrote, and the falls' compute between them. */
  const screenPasses = [
    screenPass('nearest', nearest, {
      draws: () => nearestOf,
      begin: () => (budget && worldBegins ? { timestampWrites: worldBegins.writes() } : undefined),
      writes: ['nearest'],
    }),
    screenPass('fades', fades, { draws: () => (omitted === 'detail' || !lawnShown ? fading : fadingWithBlades), writes: ['depth'], reads: [nearestRead] }),
    screenPass('main', scene, { draws: () => (lawnShown ? mainDrawn : mainHigh), begin: () => cleared.hdr, writes: ['hdr', 'depth'], reads: [nearestRead] }),
    ...(fadeProbe
      ? [
          screenPass('least level', fadeProbe.min, { draws: () => fadeProbe.least, begin: () => ({ clear: ['probeMin'] }), writes: ['probeMin', 'depth'], reads: [nearestRead] }),
          screenPass('levels kept', fadeProbe.sum, { draws: () => fadeProbe.counts, begin: () => ({ clear: ['probeSum'] }), writes: ['probeSum', 'depth'], reads: [nearestRead] }),
        ]
      : []),
    // The falls list from the fluid alone, while the land draws, before the waterline draws them
    { name: 'falls', when: undefined, writes: [], reads: [], record: (frame: Frame) => falls.record(frame) },
    screenPass('waterline', boxed, { draws: () => waves, before: underWaves, begin: () => cleared.waves, writes: ['waterline', 'boxes'], reads: [read(sea.beds, sampled.beds)] }),
    screenPass('sea', over, { draws: () => water, writes: ['lit'], reads: [read(sea.part, sampled.land)] }),
    screenPass('sea depth', level, { draws: () => surfaced, begin: () => kept, writes: ['depth'] }),
    screenPass('aloft', aloft, { draws: () => (effects.heavy ? heavyAirborne : airborne), begin: () => kept, writes: ['lit', 'depth'] }),
  ];
  /** Each part the rows sample through once, to bind the screen's new textures after a resize. */
  const refills = new Map(screenPasses.flatMap((row) => row.reads.map((sample) => [sample.part, sample.refill] as const)));
  refills.set(ringBehind, read(ringBehind, sampled.behind).refill);
  let fov = FOV;
  let roll = 0;
  let cpu = 0;
  /** The last frame the terrain's levels moved, its rings went stale or the volume scrolled, for a record of a lost device. */
  let streamed = { at: Number.NaN, moved: 0, stale: 0, scrolled: 0 };
  const actions = actionsOf.create({
    blocks,
    terrain,
    trees,
    fluid,
    effects,
    motes,
    sources,
    lamps,
    sheet,
    player,
    brushes,
    eye,
    whiteout,
    solid,
    shed: (x, y, z, kind, count) => {
      if (leafy && rows.leaves.ready) leaves?.shed(x, y, z, kind, count);
    },
    tell: (words) => options.tell?.(words),
    refused,
    answered,
  });

  function recordFrame(frame: Frame) {
    const play = played(frame);
    const { dt } = play;
    clock.dt = dt;
    clock.time += dt;
    // Flight needs only the terrain's read-back land, not the blocks
    if (!blocks.ready && player.flying) player.update(dt);
    if (blocks.ready) {
      if (!started) {
        const [x, , z] = player.position.map(Math.floor) as [number, number, number];
        player.position[1] = blocks.ground(x, z);
      }
      started = true;
      player.update(dt);
    }
    actions.update(dt, blocks.ready);
    charges.update(actions.charges, dt);
    changes.take((deltas) => {
      actions.took(deltas);
      for (const delta of deltas) {
        const box = boxOf(delta);
        air.forget(box, delta.revision);
        wisps.forget(box, delta.revision);
        stilts.forget(box, delta.revision);
      }
    });
    const dark = day.dark;
    playerHeading[0] = -Math.sin(player.yaw);
    playerHeading[1] = -Math.cos(player.yaw);
    wispUpdate.gliding = player.gliding;
    const caught = wisps.update(dt, player.position, wispUpdate);
    if (caught) {
      const chain = wisps.chain;
      player.boost(1 + Math.min(4, chain - 1) * 0.12);
      const course = player.gliding ? player.velocity : playerOf.facing(player.yaw, 0).map((v) => v * 6);
      effects.caught(caught, player.eye, course, chain);
      if (chain >= 2) options.tell?.(`Glide chain ×${chain}`);
    }
    const nearWisp = wisps.nearest;
    if (nearWisp && nearWisp.distance < 65) {
      const warm = Math.min(1, Math.max(0, (wisps.chain - 1) / 3));
      const fade = Math.min(1, (65 - nearWisp.distance) / 18);
      const pulse = 0.85 + 0.15 * Math.sin(frame.time * 3.1);
      wispColor[0] = 0.42 + warm * 0.58;
      wispColor[1] = 0.92 - warm * 0.14;
      wispColor[2] = 1.0 - warm * 0.62;
      wispPatch.position = nearWisp.position;
      wispPatch.intensity = 10 * fade * pulse;
      if (wispLight === undefined) wispLight = lamps.add(wispPatch);
      else lamps.write(wispLight, wispPatch);
    } else if (wispLight !== undefined) {
      lamps.remove(wispLight);
      wispLight = undefined;
    }
    if (nearWisp && nearWisp.distance < 85) {
      wispMoteSince += dt;
      if (wispMoteSince >= 0.22) {
        wispMoteSince = 0;
        const warm = Math.min(1, Math.max(0, (wisps.chain - 1) / 3));
        effects.burst(nearWisp.position, {
          count: 2,
          scatter: 1.5,
          color: [0.8 + warm * 2.4, 2.2 + warm * 0.2, 2.8 - warm * 1.6, 1],
          size: 0.09,
          life: 1.4,
        });
      }
    }
    const { aim } = player;
    const placeable =
      aim.found &&
      !brushes.on &&
      !player.overlaps(aim.x + aim.nx, aim.y + aim.ny, aim.z + aim.nz);
    aimed?.aim(aim, placeable);
    time.write(frame.time);
    // The levels' shared dither moves on with each frame TAA blends, and holds still without it
    if (aa.enabled) showing.frame = (showing.frame + 1) % 64;

    // On open wings the view widens with speed and banks into turns
    const { gliding, velocity } = player;
    if (scaledFlight && upscale === UPSCALE) {
      const speed = player.flying ? Math.hypot(velocity[0], velocity[2]) : 0;
      fastFlight = speed >= (fastFlight ? FAST_SCALE_LEAVE : FAST_SCALE_ENTER);
      if (fastFlight ? flightRamp < 1 : flightRamp > 0) {
        const step = frame.dt / FAST_RAMP;
        flightRamp = fastFlight ? Math.min(1, flightRamp + step) : Math.max(0, flightRamp - step);
        flightScale = 1 - (1 - FAST_DRAW) * Math.round(flightRamp * FAST_STEPS) / FAST_STEPS;
      }
    }
    if (budget) {
      if (frameTiming) {
        if (frameTiming.skipNext) {
          frameTiming.skipNext = false;
        } else {
          const dtMs = frame.dt * 1000;
          if (dtMs > 500 && !frameTiming.slowSpike) {
            frameTiming.slowSpike = true;
            frameTiming.last = undefined;
          } else if (dtMs > 0) {
            frameTiming.slowSpike = dtMs > 500;
            const sample = Math.min(dtMs, 250);
            const smoothed = frameTiming.last === undefined ? sample : frameTiming.last + (sample - frameTiming.last) * 0.25;
            frameTiming.last = smoothed;
            frameTiming.ms = smoothed;
            frameTiming.lastFrame = frame.index;
            frameTiming.count++;
          }
        }
      }
      budgeted?.update(frame);
    }
    if (screen.fit()) for (const refill of refills.values()) refill();
    // A blast shakes the view, hard at first and dying fast, and a big one's ring
    for (let n = 0; n < 3; n++) eye[n] = player.position[n]! + (n === 1 ? player.eyeHeight : 0);
    actions.shake(eye, frame.time, frame.dt);
    // The view bobs with the steps and strokes, to its right and up; the aim stays still
    if (bobbing) {
      const [aside, up] = player.bob;
      eye[0] += aside * Math.cos(player.yaw);
      eye[1] += up;
      eye[2] -= aside * Math.sin(player.yaw);
    }
    const speed = gliding ? Math.hypot(velocity[0]!, velocity[1]!, velocity[2]!) : 0;
    const rush = Math.min(1, Math.max(0, (speed - RUSHING[0]) / (RUSHING[1] - RUSHING[0])));
    const kick = player.surge * (gliding ? KICK[0] : KICK[1]);
    fov += (FOV + RUSH * rush + kick + SPRINT_WIDENS * Number(player.sprinting) - TUCK_NARROWS * player.tuck - 0.04 * player.flare - fov) * (1 - Math.exp(-(caught ? 30 : 3) * frame.dt));
    const bank = gliding ? Math.max(-BANKED, Math.min(BANKED, -player.turning * BANK)) : 0;
    roll += (bank - roll) * (1 - Math.exp(-4 * frame.dt));
    const [dx, dy, dz] = playerOf.facing(player.yaw, player.pitch, direction);
    // Up leans towards the view's right as the camera banks right
    const side = Math.hypot(dx, dz) || 1;
    const lean = Math.sin(roll);
    up[0] = (-dz / side) * lean;
    up[1] = Math.cos(roll);
    up[2] = (dx / side) * lean;
    ahead[0] = eye[0] + dx;
    ahead[1] = eye[1] + dy;
    ahead[2] = eye[2] + dz;
    if (brushes.on) brushes.show(eye, direction, surface.width, surface.height);
    brushes.settle(dt);
    torchTime = frame.time;
    sources.update(dt, player.position);
    let visibleCount = 0;
    if (lampCells.size > 0) {
      const [tx, , tz] = player.position;
      sources.lamps(Math.floor(tx - 96), Math.floor(tz - 96), Math.ceil(tx + 96), Math.ceil(tz + 96), (cx, cy, cz) => {
        if (visibleCount >= visibleTorches.length) return;
        const slot = visibleTorches[visibleCount++]!;
        slot[0] = cx;
        slot[1] = cy;
        slot[2] = cz;
      });
    }
    torches.update(visibleTorches, visibleCount, torchWall, torchTime);
    if (lampCells.size > 0) {
      for (const [row, cell] of lampCells) {
        torchesOf.sampleTorch(cell[0], cell[1], cell[2], torchTime, torchWall, torchPose);
        lampPatch.intensity = torchPose.intensity;
        lamps.write(row, lampPatch);
      }
    }
    if (warmCount > 0) {
      for (let i = 0; i < warmCount; i++) {
        const cell = warmCells[i]!;
        torchesOf.sampleTorch(cell[0], cell[1], cell[2], torchTime, torchWall, torchPose);
        const flame = warmFlames[i]!;
        flame[0] = torchPose.sparkPos[0];
        flame[1] = torchPose.sparkPos[1];
        flame[2] = torchPose.sparkPos[2];
      }
      effects.warm(warmFlames, warmCount);
    }
    // Carrying a torch on the hotbar casts warm living lantern light around the player (clamped out of solid walls)
    if (actions.selected === Kind.lamp && !brushes.on) {
      const rx = -dz / side;
      const rz = dx / side;
      let hx = eye[0] + dx * 0.20 + rx * 0.26;
      let hy = eye[1] + dy * 0.14 - 0.18;
      let hz = eye[2] + dz * 0.20 + rz * 0.26;
      if (torchWall(Math.floor(hx), Math.floor(hy), Math.floor(hz))) {
        hx = eye[0];
        hy = eye[1] - 0.10;
        hz = eye[2];
      }
      heldTorchPos[0] = hx;
      heldTorchPos[1] = hy;
      heldTorchPos[2] = hz;
      const breath = 0.65 * Math.sin(2.5 * torchTime + 0.4 * Math.sin(1.1 * torchTime)) + 0.35 * Math.sin(5.3 * torchTime);
      const warm = 0.5 + 0.5 * breath;
      heldTorchPatch.intensity = 4.8 * (1 + 0.06 * breath);
      heldTorchColor[1] = 0.56 + 0.05 * warm;
      heldTorchColor[2] = 0.20 + 0.05 * warm;
      if (heldTorchLight === undefined) heldTorchLight = lamps.add(heldTorchPatch);
      else lamps.write(heldTorchLight, heldTorchPatch);
    } else if (heldTorchLight !== undefined) {
      lamps.remove(heldTorchLight);
      heldTorchLight = undefined;
    }
    const clearance = eye[1] - (terrain.heightAt(eye[0], eye[2]) ?? eye[1]);
    const near = nearFor(clearance);
    mat4.perspectiveReverseZ(fov, surface.width / surface.height, near, FAR, projection);
    mat4.lookAt(eye, ahead, up, looking);
    view.write(looking, projection);
    mat4.multiply(projection, looking, viewProjection);
    const playerEye = player.eye;
    stilts.daylight(dark);
    stilts.update(dt, playerEye, viewProjection);
    bodies.update(dt, playerEye);
    const { width, height } = screen.regions.hdr;
    showing.drawn[0] = width;
    showing.drawn[1] = height;
    // At the preset's size, however much smaller the world is drawn, so no switch measured in its
    // pixels comes nearer
    showing.focal = height / (world * share) / 2 / Math.tan(fov / 2);
    showing.world = world * share;
    showing.resolved = width / resolve.width;
    showing.depths[0] = -near / (FAR - near);
    showing.depths[1] = (-near * FAR) / (FAR - near);

    effects.trail(eye, gliding ? velocity : calm, player.surge);
    // Shimmering daytime thermal air motes let gliders read rising warm columns in the sky
    if ((gliding || eye[1]! > SEA + 28) && day.night < 0.7) {
      thermalSince += dt;
      if (thermalSince >= 0.24) {
        thermalSince = 0;
        const columns = air.thermals(eye[0]!, eye[2]!);
        let emitted = 0;
        for (const column of columns) {
          if (Math.hypot(column.x - eye[0]!, column.z - eye[2]!) > 240) break;
          const bandY = Math.min(column.top - 20, Math.max(column.base + 18, eye[1]! - 12));
          effects.thermal([column.x, bandY, column.z], column.rise);
          if (++emitted >= 3) break;
        }
      }
    }
    birds.update(dt, eye[0], eye[2]);
    // The picture's time starts before the frame's first work
    const begins = budget ? pictureBegins?.writes() : undefined;
    if (begins) frame.encoder.beginComputePass({ timestampWrites: begins }).end();
    effects.record(play, player.position, eye, dark);
    motes.record(play);
    if (leafy && rows.leaves.ready) leaves?.record(play);
    day.update(frozen.hour ? paused(frame) : hastened(play));
    if (--canopyIn <= 0) {
      canopyIn = CANOPY.every;
      const overhead = coverOver(eye);
      shaded = overhead.leaves;
      caved = overhead.rock;
    }
    const night = day.night;
    const dusk = Math.min(1, Math.max(0, (0.1 - skyOf.sunHeightAt(day.hour)) / 0.16));
    if (Math.abs(dusk - thresholdFor) > 0.01) {
      thresholdFor = dusk;
      glow.settings.patch({ threshold: 1 + (NIGHT.threshold - 1) * dusk });
    }
    const lift = Math.min(1, Math.max(0, (LIFTS[0] - skyOf.sunHeightAt(day.hour)) / (LIFTS[0] - LIFTS[1])));
    if (Math.abs(night - keyed) > 0.01 || Math.abs(lift - keyedLift) > 0.01 || shaded !== keyedShade || caved !== keyedCave) {
      keyed = night;
      keyedLift = lift;
      keyedShade = shaded;
      keyedCave = caved;
      // Under a canopy or deep inside a cave by day the eye keeps a lower key and capped ceiling while shallow alcoves stay readable
      const deepCave = Math.max(0, Math.min(1, (keyedCave - 0.35) / 0.58));
      const under = 1 - (1 - CANOPY.key) * Math.min(1, shaded + deepCave * 1.1) * (1 - keyed);
      adapted.settings.patch({ key: (0.18 - 0.15 * keyed) * under, ...(exposureHeld ? {} : exposureRange(keyed, keyedLift, keyedCave)) });
      nightGrade.write(keyed);
      falls.setNight(keyed);
    }
    actions.spray(dt);
    lamps.flush();
    actions.work(frame.dt, dt);
    glassChanges.take((deltas) => {
      for (const delta of deltas) {
        if (delta.by < 0) continue;
        if (glassCells === 0 && stainedCells === 0 && delta.op !== undefined && !ruleHasKind(delta.op, Kind.glass) && !ruleHasKind(delta.op, Kind.stained)) continue;
        const { before, after } = delta;
        for (let i = 0; i < before.length; i++) {
          const b = before[i]!;
          const a = after[i]!;
          const hadGlass = ruleHasKind(b, Kind.glass);
          const hasGlass = ruleHasKind(a, Kind.glass);
          if (hasGlass !== hadGlass) glassCells += hasGlass ? 1 : -1;
          const hadStained = ruleHasKind(b, Kind.stained);
          const hasStained = ruleHasKind(a, Kind.stained);
          if (hasStained !== hadStained) stainedCells += hasStained ? 1 : -1;
        }
      }
    });
    const centre = holding ?? eye;
    let { stale, moved, wet, strips, edited, patched, scrolled, touched, burnt } = terrain.record(frame, centre[0]!, centre[1]!, centre[2]!);
    trees.record(frame);
    if (relisting) {
      relisting = false;
      const rings = ((1 << terrainOf.LEVELS) - 1) << 1;
      [stale, wet, scrolled] = [stale | rings, wet | rings, 0];
      strips = new Uint32Array(terrainOf.LEVELS).fill(2 ** (terrainOf.SPAN / terrainOf.STRIP) - 1);
    }
    if (moved || stale || scrolled) streamed = { at: performance.now(), moved, stale, scrolled };
    fluid.record(frozen.water ? paused(frame) : play, player.position[0]!, player.position[1]!, player.position[2]!);
    faces.record(frame, stale, scrolled, wet, eye[0], eye[1], eye[2], touched);
    caustics.record(frame);
    stands.record(frame, eye[0], eye[2]);
    sea.record(frame, wet, moved, eye, strips);
    const bodiesNear = stilts.stilts.some((stilt, i) => stilts.shown(i) && Math.hypot(stilt.x - eye[0], stilt.z - eye[2]) < shadowOf.AROUND * 1.5);
    // A burn changes the trees that cast, and the heights of the levels that rise to crowns alone
    const refilled = ((moved | (moved << 1)) & ((1 << terrainOf.LEVELS) - 1)) | (burnt & terrainOf.CROWNED) | (stale & 1);
    sheet.record(frame, eye, frame.time);
    const generation = settles + day.jumps;
    banks?.record(frame, day.towards, eye, generation);
    shadow.record(frame, day.hour, towardsAt, still, moving, bodiesNear, refilled, (moved & 0b11) !== 0 || (stale & 0b111) !== 0 || patched || (burnt & 0b111) !== 0, edited, generation);
    day.record(frame, generation);
    if (giGoal > 0 && rows.gi.ready && giSolver) {
      showing.giFrom = giSolver.record(frame, generation, terrain.raised, stainedCells > 0);
      giBlend = Math.min(1, giBlend + (frame.dt > 0 ? frame.dt / 0.8 : 0.05));
    } else if (giBlend > 0) {
      giBlend = Math.max(0, giBlend - (frame.dt > 0 ? frame.dt / 0.35 : 0.1));
      if (giBlend === 0) giSolver?.reset();
    }
    showing.gi = giBlend;
    showing.flags = stainedCells > 0 ? 1 : 0;
    shown.patch(showing);
    // High over the land the lawn's nearest blade is too far to see: it is neither listed nor drawn
    const highest = terrain.highestWithin(0, eye[0], eye[2], grassOf.OUTER);
    lawnShown = highest === undefined || eye[1] - highest <= LAWN_CLEAR;
    if (lawnShown && mainDrawn.includes(blades[0]!)) grass.record(frame);
    for (const row of screenPasses) if (row.when?.() ?? true) row.record(frame);
    aa.record(frame);
    glow.record(frame);
    adapted.record(frame);
    // The picture's time ends with the overlay, or with the finish when the overlay draws nothing
    // and records no pass to load and store the whole surface for
    const brushing = brushes.on && previewed && rows.preview.ready;
    const windy = effects.windy;
    let overlaid = windy ? rushing : unseen;
    if (brushing && brushes.ghostShows) overlaid = windy ? ghostedInWind : ghosted;
    else if (brushing && brushes.target.found) overlaid = windy ? ringedInWind : ringed;
    const ends = budget && pictureEnds ? pictureEnds.writes() : undefined;
    final.record(frame, surface.view(frame), ends && overlaid.length === 0 ? { timestampWrites: ends } : undefined);
    if ((brushes.on && (rows.preview.ready || rows.fill.ready)) || (brushes.needsFillFrame && rows.fill.ready)) brushes.record(frame);
    if (overlaid.length > 0) overlay.record(frame, overlaid, ends ? { ...kept, timestampWrites: ends } : kept);
    if (budget) timing?.capture(frame);
  }

  return {
    /** The camera the picture and the shadow's cascades follow. */
    view,
    leaves,
    player,
    blocks,
    /** The scene's targets, for tests that read the picture before TAA. */
    screen,
    /** The screen's passes in recording order, with the targets each writes and samples, for tests. */
    screenPasses: screenPasses.map(({ name, writes, reads }) => ({ name, writes, reads: reads.map(({ part, from }) => ({ part, from })) })),
    stilts,
    terrain,
    /** The land trees asked of the GPU, for tests. */
    trees,
    fluid,
    sea,
    faces,
    effects,
    day,
    /** The sun's shadow, for tests that read its horizon. */
    shadow,
    wisps,
    /** Places a kind in a cell, with the frame's other cells put, as one edit once the water admits it: tests and tools build with it. */
    put: actions.put,
    /** The low cloud, when it drifts over the land. */
    banks,
    /** Brush mode's tools, which index.ts drives. */
    brushes,
    /** Whether the water and the hour stand still. */
    frozen: frozen as Readonly<typeof frozen>,
    /** The gameplay clock, which every frame advances by at most `CATCHUP`. */
    clock: clock as Readonly<typeof clock>,
    /** The charges on their way or burning, and the big bursts spreading, for tests. */
    charges: actions.charges,
    bursts: actions.bursts,
    /** Sets a big charge off at once on the cell at a point, as one landing there does, as a shot from afar asks. */
    setOffBig: actions.setOffBig,
    /** Holds the volume round a point rather than the eye, as a shot from afar does; `undefined` follows the eye again. */
    holdAt(point: readonly number[] | undefined) {
      holding = point && [...point];
    },
    /** Stops the water where it is, or lets it run again; says whether it stands still. */
    freezeWater() {
      return (frozen.water = !frozen.water);
    },
    /** Stops the hour, or lets it run again; says whether it stands still. */
    freezeHour() {
      return (frozen.hour = !frozen.hour);
    },
    /** How many times faster than its own the hour runs, from 1. */
    get pace() {
      return pace;
    },
    set pace(value: number) {
      pace = Math.max(1, value);
    },
    /** Whether the view bobs with the steps and strokes. */
    get bob() {
      return bobbing;
    },
    set bob(value: boolean) {
      bobbing = value;
    },
    /** Whether brush mode draws its ring and ghost over the picture; a recording hides them. */
    get preview() {
      return previewed;
    },
    set preview(value: boolean) {
      previewed = value;
    },
    /** Blasts a crater at a point at once, as a charge bursting there does. */
    blast: actions.blast,

    get selected() {
      return actions.selected;
    },
    /** The springs and drains standing, and how many of them pour now. */
    get wells() {
      const { wells, pouring } = sources.counts;
      return { standing: wells, pouring };
    },

    /** Active stained-glass colour preset index (`0..STAIN_PRESETS.length - 1`). */
    get stain() {
      return stainIndex;
    },
    /** Live-switches the stained-glass cathedral jewel tint in both glass rendering and multi-bounce GI. */
    setStain(index: number) {
      stainIndex = ((index % STAIN_PRESETS.length) + STAIN_PRESETS.length) % STAIN_PRESETS.length;
      const preset = STAIN_PRESETS[stainIndex]!;
      showing.stain.x = preset.rgb[0];
      showing.stain.y = preset.rgb[1];
      showing.stain.z = preset.rgb[2];
      showing.stain.w = preset.prism;
      giSolver?.setStain(preset.rgb[0], preset.rgb[1], preset.rgb[2], preset.prism);
      return preset;
    },
    /** Active architectural metal alloy preset index (`0..METAL_PRESETS.length - 1`). */
    get metal() {
      return metalIndex;
    },
    /** Live-switches the Studio metal block alloy (`Gold` / `Iron` / `Chrome` / `Copper`) and roughness. */
    setMetal(index: number) {
      metalIndex = ((index % METAL_PRESETS.length) + METAL_PRESETS.length) % METAL_PRESETS.length;
      const preset = METAL_PRESETS[metalIndex]!;
      showing.metal.x = preset.rgb[0];
      showing.metal.y = preset.rgb[1];
      showing.metal.z = preset.rgb[2];
      showing.metal.w = preset.rough;
      return preset;
    },
    /** Chooses the kind that `place` puts down, one of the hotbar's. */
    select: actions.select,

    /**
     * The command a verb gives at an aim, the player's unless a recording's, with its target
     * resolved; or nothing, when the land refuses it, telling the player why.
     */
    command: actions.command,
    /** Does a verb where the player aims now, and gives the command it was, or nothing when refused. */
    use: actions.use,
    /**
     * Does a command as it was resolved, from the player now or from a recording, which it never
     * aims again; says whether it was accepted, which an undo or redo with no stroke is not.
     */
    apply: actions.apply,

    /** Shows each level in a colour of its own, or the land again. */
    toggleLevels() {
      levels = !levels;
      showing.levels = levels ? 1 : 0;
    },

    /**
     * Draws the world at full size, without the preset's sharpening or reactive history, or back as
     * the preset chose, and says how many times smaller per side it is drawn: 1 at full size. A
     * preset that draws at full size toggles to `UPSCALE` times smaller per side.
     */
    toggleUpscale() {
      swapped = !swapped;
      choose();
      return upscale / share;
    },

    /**
     * Sets the graphics preset: how many times smaller per side the world is drawn, which fine
     * detail is left out, and whether fast flight draws less. Falling leaves compile the first time
     * a preset asks for them, which the promise waits for; the clouds keep the load's preset.
     */
    async setQuality(preset: Preset) {
      chosen = preset;
      swapped = false;
      scaledFlight = preset.fastFlightScale === true;
      choose();
      showing.twigs = preset.without?.includes('twigs') ? 0 : 1;
      leafy = !preset.without?.includes('leaves');
      // The frames record and draw the leaves only once their row is ready
      if (leafy) {
        plant();
        await fall();
      }
      regroup();
    },

    /** Sets the share of each side of what the preset draws that the world is drawn at. */
    setWorld(share: number) {
      world = share;
    },

    /** Live-toggles multi-bounce coloured voxel GI (`'standard'` vs `'multi'`), compiling lazily on first enable. */
    async setGi(mode: 'standard' | 'multi') {
      if (mode === 'multi' && terrain.giFields.allocated) {
        giGoal = 1;
        await startGi();
      } else {
        giGoal = 0;
      }
    },
    /** The GI compute pipeline once compiled, for binding-limit tests. */
    get giPipeline() {
      return giSolver?.pipeline;
    },
    /** The active ping-pong radiance field index (`0` or `1`), for GPU tests. */
    get giLatest() {
      return showing.giFrom as 0 | 1;
    },

    /**
     * Keeps the picture's GPU time under `ms` milliseconds by drawing the world smaller, down to
     * half per side, or stops with undefined. The timing it needs is made the first time.
     */
    setBudget(ms: number | undefined) {
      budget = ms;
      if (frameTiming) {
        frameTiming.last = undefined;
        frameTiming.ms = undefined;
        frameTiming.slowSpike = false;
        frameTiming.skipNext = false;
      }
      timeBudget();
    },

    /** Clears smoothed frame-interval timing after a tab hide or visibility resume. */
    resetTiming() {
      if (!frameTiming) return;
      frameTiming.last = undefined;
      frameTiming.ms = undefined;
      frameTiming.slowSpike = false;
      frameTiming.skipNext = true;
    },

    /** Sets the target frame rate used by frame-interval dynamic resolution when `timestamp-query` is unavailable. */
    setFps(fps: number) {
      targetFps = fps;
    },

    /** Turns TAA off or on again, and says which. */
    toggleSmooth() {
      aa.enable(!aa.enabled);
      return aa.enabled;
    },

    /** Lists every ring's faces and the far water again whole at the next frame, from the maps as they are. */
    relist() {
      relisting = true;
    },

    /** Lets the finer or the coarser level alone fill each band where two levels trade pixels, or both again. */
    showBands(side?: 'finer' | 'coarser') {
      levels = false;
      showing.levels = side === 'finer' ? 2 : side === 'coarser' ? 3 : 0;
    },
    /** Takes one of the coverage test's captures of the frames, `facesOf.CAPTURES`, or none. */
    capture(mode?: facesOf.Capture) {
      levels = false;
      showing.levels = mode ? facesOf.CAPTURES[mode] : 0;
    },

    /** What compiles behind the first frames, each its own row: edits lay, blasts smoke and the brushes' ring shows. */
    rows,
    /** The error that ended the initial terrain volume mirror after retries, if any. */
    get mirrorError() {
      return terrain.mirrorError;
    },
    /** The terrain's last streaming and the work still going on, as short words for a record. */
    doing: () => ({
      streaming: `moved ${streamed.moved.toString(2)}, stale ${streamed.stale.toString(2)}, scrolled ${streamed.scrolled} ${((performance.now() - streamed.at) / 1000).toFixed(1)} s ago`,
      busy: actions.busy,
    }),
    /** The frame's numbers for the HUD and records; `capacity`, each list's room as last read back, and the sea's runs from `sea.runs()`. */
    stats: () => ({ compiled, cpu, faces: faces.counts, lost: faces.lost, capacity: { faces: faces.capacity, falls: falls.counts, clouds: banks?.capacity }, cache: editor?.cached, budgeted: budget ? budgeted?.scale : undefined, falls: { ...falls.counts, awake: fluid.pooled.awake } }),

    /** The names of the main pass's parts, in drawing order. */
    parts: parts.map((part) => part.name),

    /** Leaves the main pass's part of this name out of every frame, for a measure to time the frame without it, or none. */
    omitPart(name?: string) {
      if (name !== undefined && !parts.some((part) => part.name === name)) throw new Error(`No part of the main pass is called ${name}`);
      omitted = name;
      regroupMain();
    },

    /** Holds the exposure at a value, as matched shots do; `undefined` lets it adapt again. */
    expose(value: number | undefined) {
      exposureHeld = value !== undefined;
      adapted.settings.patch(value === undefined ? exposureRange(keyed, keyedLift, keyedCave) : { lowest: value, highest: value });
    },

    /**
     * Which picture the fields that keep history hold: it moves on with each `settle` and each
     * jump of the light, and a field takes none of its history into the first frame of a new one.
     */
    get generation() {
      return settles + day.jumps;
    },

    /** Takes the picture as it is at once, after a jump of place or hour. */
    settle() {
      settles++;
      aa.reset();
      adapted.reset();
    },

    frame: options.stats
      ? (frame: Frame) => {
          const began = performance.now();
          recordFrame(frame);
          cpu += (performance.now() - began - cpu) * 0.05;
        }
      : recordFrame,

    destroy: own.destroy,
  };
}

export type Scene = Awaited<ReturnType<typeof createScene>>;
