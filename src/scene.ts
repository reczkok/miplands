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
import * as blastsOf from './blasts.ts';
import * as blocksOf from './blocks.ts';
import { boxOf, brickKey, type Delta, lutOf, SIDE } from './bricks.ts';
import { openToWater } from './pools.ts';
import { bottomOf, topOf } from './runs.ts';
import * as bodiesOf from './bodies.ts';
import * as stiltsOf from './stilts.ts';
import * as brushesOf from './brushes.ts';
import * as editorOf from './editor.ts';
import * as effectsOf from './effects.ts';
import * as motesOf from './motes.ts';
import * as smokeOf from './smoke.ts';
import { heatOf } from './mushroom.ts';
import { SHOCKS, shockOf, shockStrength } from './plume.ts';
import * as fluidOf from './fluid.ts';
import * as fallsOf from './falls.ts';
import * as facesOf from './faces.ts';
import * as grassOf from './grass.ts';
import { GROVE, heightOf, kindOf, surfaceOf, wetOf } from './land.ts';
import * as leavesOf from './leaves.ts';
import * as pebblesOf from './pebbles.ts';
import * as recipesOf from './recipes.ts';
import * as treesOf from './trees.ts';
import { row, type Rows } from './rows.ts';
import * as highlightOf from './highlight.ts';
import { barky, CEILING, Kind, kindInWord, laidOf, leafy as leafKind, LEVEL, NEAR, SEA, STOREYS, VOLUME, welling, woody } from './cells.ts';
import * as ghostOf from './ghost.ts';
import * as playerOf from './player.ts';
import * as shadowOf from './shadow.ts';
import * as sheetOf from './sheet.ts';
import * as foliage from './foliage.ts';
import * as skyOf from './sky.ts';
import * as sourcesOf from './sources.ts';
import * as terrainOf from './terrain.ts';
import * as waterOf from './water.ts';
import * as taa from './taa.ts';
import * as causticsOf from './caustics.ts';
import * as standsOf from './stands.ts';
import * as wispsOf from './wisps.ts';
import * as airOf from './air.ts';
import * as birdsOf from './birds.ts';
import * as cloudsOf from './clouds.ts';
import * as boxesOf from './boxes.ts';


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
/** Lava at least this deep lifts wings this hard. */
const LAVA_THERMAL = { deep: 0.3, rise: 24 } as const;
/**
 * How the view's near plane moves out from `NEAR` with the eye's height over the land so the far
 * ranges keep their depth precision; the far plane lies past the farthest level.
 */
const NEAR_PER_HEIGHT = 0.02;
const NEAR_MOST = 3;
/** The view's near plane for an eye `clearance` cells over the land. */
export const nearFor = (clearance: number) => Math.min(NEAR_MOST, Math.max(NEAR, clearance * NEAR_PER_HEIGHT));
/** A blast's flash: its light at the start, how long it fades, and how many may shine at once. */
const FLASH = { intensity: 600, fades: 0.5, most: 2 };
/**
 * The big charge: its crater's radius; its fireball's light and how long it shines, fading as the
 * plume's heat; its blast's scale, which its mushroom stands in; how bright its burst lights all
 * around, as suns, and how fast that fades; how long the picture stays white and fades, how white
 * it turns it at most, never so white that the burst hides, and how far off it does; how far out it burns the land; how hard its front
 * shoves a player within two radii; and the milliseconds a frame its crater takes to shape and carve.
 */
const BIG = {
  radius: 48,
  scale: 230,
  flash: 14,
  flashes: 0.6,
  light: 60000,
  glows: 6,
  white: 0.07,
  whitens: 0.4,
  whitest: 0.2,
  near: 300,
  burns: 430,
  shove: 30,
  shaping: 1,
  carving: 4,
};
/**
 * The most a frame advances what simulates, in seconds: the player, charges, bursts, creatures,
 * wells, the water and the hour. Time past it in one frame is dropped, never carried.
 */
export const CATCHUP = 0.1;
/** How far, in cells, the view shakes at most, and how fast a shake dies. */
const SHAKE = { reach: 0.35, dies: 5 };
/** How wide a mound the raise tool heaps. */
const MOUND = 2.6;
/** Where, in radii from a burst, the cells lie whose kinds its chips show. */
const BITTEN = [[0, -0.2, 0], [0, -0.5, 0], [0.4, -0.2, 0], [-0.4, -0.2, 0], [0, -0.2, 0.4], [0, -0.2, -0.4]] as const;
/** A spring the player opens: water a second on each column it wells from, how far from the cell, and for how long. */
const SPRING = { rate: 6, reach: 1, seconds: 20 };
/** The most spring and drain blocks that stand at once. */
const WELLS = { most: 8 };
/**
 * The motes where falls land, full from water churned this hard, within this far of the eye; a
 * plunge from ground `plunge[0]` cells over the water's surface within `round` cells starts to
 * throw more, and fully from `plunge[1]`.
 */
const SPRAY = { full: 3, near: 90, plunge: [3, 8], round: 2 } as const;
/** The lights over the largest pools of lava: how many, how bright and far they reach over a pool of `full` columns, how high they hang, and how often they move. */
/**
 * Big charges live at once, from the throw until the fireball's light goes out. Each holds a lamp
 * while it glows: with the 16 lamp blocks, the pools' lights and the small flashes, the lamps'
 * 24 rows hold.
 */
const BIG_MOST = 2;
const POOL_LIGHT = { count: 3, intensity: 260, full: 120, reach: 14, height: 4, every: 0.25 };
/** A blast into a volcano's hot rock lets lava well up from its floor, in cells a second, for a while. */
const BLEEDS = { rate: 2.5, seconds: 10 };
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
 * The milliseconds a frame gives the shapes waiting to go in, so a large crater takes a few frames,
 * not one long one; a held brush stroke gets a big charge's share, so its ticks keep up.
 */
const STAMPING = 1.5;
/** A burning tree's cells reach this far from where the lava touched it, its height counting a third. */
const FELLED = 5;
const NEIGHBOURS = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]] as const;
/** How far from a cell taken away a land tree's trunk may stand, across, and so the cell be its trunk's or its ground. */
const CUT_REACH = 4;
/**
 * A cut tree crumbles over `lasts` seconds, longer by that again for each `cells` cells, a cell at
 * a time in from the farthest, so what holds it up goes last, the cut itself: each leaf cell sheds
 * `leaves` leaves, each wood cell throws `chips` chips, those of at most `most` cells over the whole tree.
 */
const CRUMBLE = { lasts: 0.5, cells: 4000, leaves: 2, chips: 3, most: 150 } as const;
/** Every cell of a brick. */
const WHOLE = Uint16Array.from({ length: SIDE ** 3 }, (_, cell) => cell);

/**
 * Whether a change of the bricks can take cells away that hold a tree up: a rule that turns some
 * kind to air, or rules set cell by cell. Openings take wood away with the rest. A crumble's sweep
 * takes only cells no standing tree grows, so it holds none up.
 */
function takesAway(delta: Delta) {
  if (delta.opened || delta.by < 0 || delta.cause === 'sweep') return false;
  if (delta.op === undefined) return true;
  const lut = lutOf(delta.op);
  return lut.some((to, from) => from !== Kind.air && to === Kind.air);
}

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

/** The hue of open shade, moss under a pale sky, and of the lights, the sun's warmth, at a luminance of 1. */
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
 * moss and the lights warmer, and warm lights, copper and lava, kept rich where the curve paled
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
   * Keeps the picture's GPU time, from the first depth pass to the overlay, under this many
   * milliseconds by drawing the world smaller, down to half per side, where the device times
   * passes. Default none.
   */
  readonly budget?: number;
  /** How many edited tiles the editor's pool holds at once, for tests. Default the editor's. */
  readonly pooled?: number;
  /** Plants the recipe bench and starts the player there. */
  readonly treeBench?: boolean;
  /**
   * Where the player starts and which way they face, as a world built again after a lost device
   * keeps it, kept off the ground's top. Default the spawn, or the bench's, on the ground there.
   */
  readonly place?: { readonly position: readonly [number, number, number]; readonly yaw: number; readonly pitch: number };
  /** Lights each puff of a big charge's plume once, as at its middle, rather than at every pixel. Default off. */
  readonly flatPuffs?: boolean;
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
    // Molten lava's heat lifts wings hard high over it
    const lava = fluid.depthsAt(x, z);
    if (lava && lava.lava > LAVA_THERMAL.deep && y - lava.ground < THERMAL.height) {
      rise = Math.max(rise, LAVA_THERMAL.rise * lava.melt * (1 - (y - lava.ground) / THERMAL.height));
    }
    return Math.max(rise, air.updraft(x, y, z));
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
  const terrain = own(terrainOf.create(root, (editing) => (editor = editorOf.create(root, blocks, editing, { pooled: options.pooled })), recipes));
  const trees = own(treesOf.create(root, terrain, recipes, library));
  const shown = root.createUniform(facesOf.Shown);
  const time = root.createUniform(d.f32);
  const fluid = own(fluidOf.create(root, terrain, time));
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
  let timing: ReturnType<typeof profiler.create> | undefined;
  let pictureBegins: ReturnType<NonNullable<typeof timing>['timer']> | undefined;
  let pictureEnds: typeof pictureBegins;
  let budgeted: ReturnType<typeof dynamicResolution.create> | undefined;
  const timeBudget = () => {
    if (timing || !budget) return;
    timing = own(profiler.create(root, { capacity: 2 }));
    pictureBegins = timing.timer('picture begins');
    pictureEnds = timing.timer('picture ends');
    budgeted = dynamicResolution.create(timing.frame, { budget: () => budget ?? Infinity });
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
      // A big charge's plume at reduced resolution, and the nearest of the land under each of its pixels
      puffs: { format: 'rgba16float', sampled: true, scale: 1 / smokeOf.REDUCE },
      puffsDepth: { format: 'depth32float', sampled: true, scale: 1 / smokeOf.REDUCE },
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
    reducedBehind: { depth: 'puffsDepth' },
    plumed: { puffs: 'puffs', nearest: 'puffsDepth' },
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
  // What the land, lava, sea, vapour and grass read noise's gradients from, not hashes, repeating
  // every so many cells of noise
  const gradients = own(perlin2d.staticCache({ root, size: d.vec2u(GRADIENTS, GRADIENTS) }));
  const stands = own(standsOf.create(root, gradients));
  const faces = own(facesOf.create(root, terrain, shown, view, pick(sampled.nearest).nearest, stands, options.blocks));
  const fadesRead = bindings.share(root, { nearest: faces.nearest });
  const aimed = options.aim === false ? undefined : highlightOf.create(root);
  const lamps = own(table.create(root, lighting.PointLight, {
    capacity: 24,
    defaults: { ...lighting.WHITE, color: [1, 0.55, 0.22], intensity: 7, range: 12 },
  }));
  const shadow = own(shadowOf.create(root, view, terrain, { length: skyOf.DAY }, faces.casting));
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
  /** How much of the sky a point of the air near the eye sees. */
  const airSky = (position: d.v3f) => {
    'use gpu';
    return terrain.shelterAt(position, d.f32(1));
  };
  const day = own(skyOf.create(
    root,
    lamps,
    view,
    sheet.weather,
    { sunlit: shadow.sunlit, sunAt: shadow.sunAt, warmthAt: fluid.warmthAt, cloudAt, airCloudAt: sheet.shadowAt, skyAt: airSky },
  ));
  const { light } = day;
  const air = airOf.create(terrain, () => 1 - day.night);
  // What the main pass fills, for the grass's kernel to read alike
  const drawnBy = (cfg: Configurable) => light.inject()(cfg).pipe(view.inject()).with(foliage.crownSun, crownSun).pipe(gradients.inject());
  const grass = own(grassOf.create(root, terrain, drawnBy, time, shown, faces.lawnInk));
  const pebbles = pebblesOf.create(terrain, faces.propInk);
  const effects = own(effectsOf.create(root, view, boxes));
  /** The lamps, springs and drains the bricks hold, which light, warm and pour wherever they stand. */
  const sources = sourcesOf.create(blocks, {
    light: (position) => lamps.add({ position }),
    dark: (row) => lamps.remove(row),
    warm: (cells) => effects.warm(cells),
    stream: fluid.stream,
  });
  const motes = own(motesOf.create(root, view));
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
  /** Falling leaves, made when a preset first asks for them and kept, drawn while `leafy` once their row is ready. */
  let leafy = !options.without?.includes('leaves');
  let leaves = own(leafy ? leavesOf.create(root, view, faces, terrain, time, restAt, gradients) : undefined);
  const stilts = stiltsOf.create(
    { landAt: (x, z) => terrain.landAt(x, z), waterAt: fluid.waterAt, revision: () => terrain.mapsRevision, readings: fluid.readings },
    (x, y, z, size) => bodies.ripple(x, y, z, size),
  );
  const bodies = own(bodiesOf.create(root, stilts));
  const wisps = own(wispsOf.create(root, terrain));
  /** The changes to the land, which the thermals, wisps and stilts read again where they reach. */
  const changes = blocks.bricks.reader();
  // The ghost reads the volume and, past it, level 0's map, then coarser ones, as the blocks and `landAt` do
  const volumeRead = terrain.volume.as('readonly');
  const mapsRead = terrain.maps.as('readonly');
  const basinCorner = () => {
    'use gpu';
    return d.vec2i(terrain.where.$.levels[0].xy);
  };
  const basinFloor = (xz: d.v2i, y: number) => {
    'use gpu';
    if (y < 0 || y >= CEILING) return d.i32(-1);
    const origin = volumeRead.$.origin;
    const row = xz - origin.xy;
    const cy = d.i32(y) - origin.z;
    if (std.all(std.ge(row, d.vec2i())) && std.all(std.lt(row, d.vec2i(VOLUME))) && cy >= 0 && cy < STOREYS) {
      const at = d.u32(row.x + VOLUME * (row.y + VOLUME * cy));
      const kind = kindInWord(volumeRead.$.voxels[at >>> 2], at & 3);
      return std.select(d.i32(-1), d.i32(0), openToWater(kind));
    }
    const local = xz - basinCorner();
    const at = d.u32(local.y * terrainOf.SPAN + local.x);
    const block = mapsRead.$[terrainOf.HANDLES + at];
    if (block === 0) {
      const top = heightOf(mapsRead.$[at]);
      return std.select(d.i32(-1), top, y >= top);
    }
    let floor = d.i32(0);
    const count = mapsRead.$[block] & 0xffff;
    for (let k = d.u32(0); k < count; k++) {
      const run = mapsRead.$[block + 1 + k];
      if (y < bottomOf(run)) break;
      if (y < topOf(run)) return d.i32(-1);
      floor = d.i32(topOf(run));
    }
    return floor;
  };
  const ground: ghostOf.Ground = {
    origin: () => {
      'use gpu';
      const origin = volumeRead.$.origin;
      return d.vec3i(origin.x, origin.z, origin.y);
    },
    voxel: (local) => {
      'use gpu';
      const cell = d.u32(local.x + VOLUME * (local.z + VOLUME * local.y));
      return kindInWord(volumeRead.$.voxels[cell >>> 2], cell & 3);
    },
    top: (xz) => {
      'use gpu';
      for (let level = d.u32(0); level < terrainOf.LEVELS; level++) {
        const cell = std.bitShiftRight(xz - terrain.where.$.levels[level].xy, d.vec2u(level));
        if (std.all(std.ge(cell, d.vec2i())) && std.all(std.lt(cell, d.vec2i(terrainOf.SPAN)))) return heightOf(mapsRead.$[(level * terrainOf.SPAN + d.u32(cell.y)) * terrainOf.SPAN + d.u32(cell.x)]);
      }
      return d.i32(ghostOf.NONE);
    },
    // The kind of the land's top from level 2 out, as `terrain.surfaceAt` reads it
    surface: (xz) => {
      'use gpu';
      for (let level = d.u32(2); level < terrainOf.LEVELS; level++) {
        const cell = std.bitShiftRight(xz - terrain.where.$.levels[level].xy, d.vec2u(level));
        if (std.all(std.ge(cell, d.vec2i())) && std.all(std.lt(cell, d.vec2i(terrainOf.SPAN)))) return d.i32(kindOf(mapsRead.$[(level * terrainOf.SPAN + d.u32(cell.y)) * terrainOf.SPAN + d.u32(cell.x)]));
      }
      return d.i32(-1);
    },
    space: fluid.previewSpaceAt,
    tiles: terrainOf.AWAKE,
    tileOf: fluid.farTileOf,
    farSpace: fluid.farSpaceAt,
    basin: {
      side: terrainOf.SPAN,
      tiles: terrainOf.AWAKE,
      corner: basinCorner,
      window: fluid.cornerOf,
      floor: basinFloor,
      missing: (xz) => {
        'use gpu';
        return ground.top(xz) === ghostOf.NONE;
      },
      near: fluid.basinNear,
      tile: fluid.basinTile,
      far: fluid.farSpaceAt,
      cold: fluid.basinCold,
      nearOutlet: fluid.basinNearOutlet,
      farOutlet: fluid.basinFarOutlet,
      origin: () => [terrain.origins[0]!.x, terrain.origins[0]!.y],
      revision: () => `${blocks.bricks.revision}/${terrain.raised}/${terrain.water.layoutEpoch}/${fluid.basinLayout}`,
    },
  };
  const brushes = own(brushesOf.create(root, {
    ground,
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
  }));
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
    .pipe((cfg) => cfg.with(foliage.crownSun, crownSun))
    .pipe(gradients.inject())
    .beneath(light.inject()));
  // The window's water and the far water's boxes, in front of the land, for the sea to read: the
  // nearest first by a depth of their own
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
  // it fades out softly where it meets the land
  const smokeBehind = smokeOf.behind.bind(pick(sampled.behind), { unshared: 'Smoke reads the scene\'s depth: give it to the pass that draws smoke as `shared`.' });
  const plumed = smokeOf.reduced.bind(pick(sampled.plumed));
  // The smoke and the plume's depth read the scene's depth; laying the plume reads it again, beside
  // the reduced targets, which the plume's depth pass writes and so must not bind
  const smoky = bindings.share(root, { behind: smokeBehind });
  const overBehind = smokeOf.behind.bind(pick(sampled.behind));
  const smoke = own(passes
    .create(root, screen, { lit: passes.color }, { jitter: aa.jitter, shared: smoky })
    .pipe(view.inject())
    .pipe(gradients.inject())
    .pipe(day.sky.inject())
    .beneath(light.inject()));
  // A big charge's plume, drawn at reduced resolution over the nearest of the land each of its
  // pixels covers and laid over the picture where its depth matches
  const reducedBehind = smokeOf.behind.bind(pick(sampled.reducedBehind));
  const plumeDepth = own(passes.create(root, screen, { puffsDepth: passes.depth }, { depthClear: 0, depthCompare: 'always', shared: smoky }));
  const plumePass = own(passes
    .create(root, screen, { puffs: passes.color }, { jitter: aa.jitter, shared: { behind: reducedBehind } })
    .pipe(view.inject())
    .pipe(gradients.inject())
    .pipe(day.sky.inject())
    .beneath(light.inject()));
  const plumeOver = own(passes.create(root, screen, { lit: passes.color }, { shared: { behind: overBehind, reduced: plumed } }).pipe(view.inject()));
  const plumeReduced = plumeDepth.add(smokeOf.reduction);
  const plumeLaid = plumeOver.add(smokeOf.composite);
  // The main pass's parts in drawing order, named for a measure: the sky part holds the aim's
  // outline and Level's preview under the water too
  const blades = grass.drawings.map((drawing) => scene.add(drawing));
  const parts = [
    { name: 'terrain', drawn: [scene.add(faces.drawing), scene.add(faces.handover)] },
    { name: 'far land', drawn: [scene.add(faces.rings), scene.add(faces.fading)] },
    { name: 'lava', drawn: [scene.add(fluid.lava)] },
    // The recipes' own thin wood stands only on their bench
    { name: 'detail', drawn: [...blades, scene.add(pebbles.drawing), ...(benched ? [scene.add(faces.twigs)] : []), scene.add(faces.woodTwigs)] },
    {
      name: 'bodies',
      drawn: [scene.add(bodies.renderer), scene.add(wisps.renderer), scene.add(birds.renderer)],
    },
    {
      name: 'sky',
      drawn: [scene.add(day.background), ...(aimed ? [scene.add(aimed.drawing)] : []), scene.add(brushes.shelf.under)],
    },
  ];
  const main = parts.flatMap((part) => part.drawn);
  let mainDrawn = main;
  const nearestOf = [nearest.add(faces.nearestDepth[0]), nearest.add(faces.nearestDepth[1])];
  const fading = [fades.add(faces.depth), fades.add(faces.handoverDepth), fades.add(faces.fadingDepth)];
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
  const floating = [aloft.add(brushes.shelf.over), ...(banks ? banks.renderers.map((drawn) => aloft.add(drawn)) : []), aloft.add(falls.nearest), aloft.add(falls.blocks), aloft.add(bodies.rings), ...effects.drawings.map((drawing) => aloft.add(drawing)), ...motes.drawings.map((drawing) => aloft.add(drawing))];
  /** A big charge's body and its mushroom, added once the first frames' pipelines have compiled. */
  let shells: passes.Drawn | undefined;
  let mushroom: passes.Drawn | undefined;
  let fallen = leaves && aloft.add(leaves.drawing);
  /** What the first frames do without, each compiled behind them once the rows may start. */
  const rows: Rows = {
    edits: terrain.rows.edits!,
    tiles: terrain.rows.tiles,
    heavy: effects.rows.heavy,
    preview: row('brush preview'),
    // The leaves the load compiled are ready with it; those a later preset asks for compile then
    leaves: row('leaves', { ready: leaves !== undefined }),
    look: row('plume look'),
  };
  const sort = () => {
    const shown = leafy && fallen && rows.leaves.ready ? [...floating, fallen] : floating;
    return [shown, shells && mushroom ? [...shown, shells, mushroom] : shown] as const;
  };
  let [airborne, heavyAirborne] = sort();
  /** The plumes' drawing, lit at every pixel or each puff once, the other made when first asked for. */
  let flatPuffs = options.flatPuffs === true;
  const plumes: [passes.Drawn | undefined, passes.Drawn | undefined] = [undefined, undefined];
  // The air rushing past the eye, over the finished picture, where nothing in the world hides it;
  // the brush's ring, which reads the scene's depth to fade where the world hides it
  const ringBehind = brushesOf.behind.bind(pick(sampled.behind));
  const overlay = own(passes.create(root, surface, { shared: { behind: ringBehind } }).pipe(view.inject()));
  const rushing = [overlay.add(effects.overlay)];
  const kept = { clear: false } as const;
  const still = [...faces.casters, ...(benched ? [faces.twigCaster] : []), faces.woodTwigCaster].map((caster) => shadow.add(caster));
  const moving = [shadow.add(bodies.renderer)];

  // Turning off TAA exposes the active world region to post-processing.
  const postRegion = {
    get width() { return aa.region.width; },
    get height() { return aa.region.height; },
  };
  const glow = own(bloom.create(root, { source: aa, region: postRegion, bright: glowing }));
  const adapted = own(exposure.create(root, { source: aa, region: postRegion, settings: DAY_EXPOSURE }));
  /** The adapted exposure's range at a share of the night and of its lift: the day's, lifted, closing to the night's fixed exposure. */
  const exposureRange = (night: number, lift: number) => {
    const highest = DAY_EXPOSURE.highest * DUSK_LIFT ** lift;
    return {
      lowest: DAY_EXPOSURE.lowest + (NIGHT.exposure - DAY_EXPOSURE.lowest) * night,
      highest: highest + (NIGHT.exposure - highest) * night,
    };
  };
  /** The night and lift the exposure was last set for: a dark scene keeps a low key and a fixed exposure. */
  let keyed = -1;
  let keyedLift = -1;
  /** Whether a matched shot holds the exposure at a value. */
  let exposureHeld = false;
  /** How far into dusk bloom's threshold was last set for. */
  let thresholdFor = -1;
  /** How much of the sky over the eye the canopy hides, as last looked, and as the exposure was last set for. */
  let shaded = 0;
  let keyedShade = 0;
  let canopyIn = 0;
  /**
   * How much of the sky over the eye the canopy hides, from 0 in the open to 1 under a closed
   * one: the share of the columns round the eye with a tree over it.
   */
  const canopyOver = (at: readonly number[]) => {
    let covered = 0;
    const [x, y, z] = at.map(Math.floor) as [number, number, number];
    for (let dx = -CANOPY.reach; dx <= CANOPY.reach; dx += CANOPY.step) {
      for (let dz = -CANOPY.reach; dz <= CANOPY.reach; dz += CANOPY.step) {
        for (let up = 1; up <= CANOPY.height; up++) {
          if (woody(blocks.get(x + dx, y + up, z + dz))) {
            covered++;
            break;
          }
        }
      }
    }
    const side = (2 * CANOPY.reach) / CANOPY.step + 1;
    return covered / (side * side);
  };
  /** How white a big charge's burst turns the picture, from 0 to 1. */
  const whiteout = root.createUniform(d.f32);
  /** The night the grade was last given, as the exposure was set for it. */
  const nightGrade = root.createUniform(d.f32);
  let whitened = 0;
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
  // until each has, edits and moves wait for it, and blasts and the brushes' ring go without
  plumes[Number(flatPuffs)] = plumePass.add(effects.plumes[Number(flatPuffs)]);
  const smoked = [smoke.add(effects.dust)];
  let plume = plumes[Number(flatPuffs)]!;
  /** The plume's look the load compiled; the other is the look row's. */
  const loadedLook = Number(flatPuffs);
  shells = aloft.add(effects.shells);
  mushroom = aloft.add(effects.mushroom.renderer);
  [airborne, heavyAirborne] = sort();
  const ring = overlay.add(brushes.drawing);
  const ghost = overlay.add(brushes.ghost);
  // Brush mode draws the ring, and the ghost under it while it shows
  const ringed = [...rushing, ring];
  const ghosted = [...rushing, ghost, ring];
  /** Resolves once the rows may compile, as the session says. */
  const gate = Promise.resolve(options.after);
  void gate.then(() => {
    void terrain.later();
    void effects.later([shells, mushroom, ...smoked, plume, plumeReduced, plumeLaid]);
    void rows.preview.start(() => Promise.all([ring.initAsync(), ghost.initAsync(), brushes.initFill()]));
  });

  player.position.splice(0, 3, ...spawn.position);
  player.face(spawn.yaw, spawn.pitch);
  let selected: number = Kind.soil;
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
  const showing = {
    levels: 0,
    frame: 0,
    drawn: [0, 0] as [number, number],
    focal: 1,
    depths: [0, 0] as [number, number],
    resolved: 1,
    twigs: options.without?.includes('twigs') ? 0 : 1,
    world: 1,
  };
  const cleared = { hdr: { clear: ['hdr'] }, waves: { clear: ['waterline', 'boxes'] } } as const;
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
      if (row.reduced) pass.record(frame, row.draws(), row.begin?.());
      else recordScreen(frame, pass, row.draws(), row.begin?.());
    },
  });
  const nearestRead = read(faces.nearest, sampled.nearest);
  const behindRead = read(smokeBehind, sampled.behind);
  /** The screen's passes in the order the frame records them, each reading only what a row before it wrote, and the falls' compute between them. */
  const screenPasses = [
    screenPass('nearest', nearest, {
      draws: () => nearestOf,
      begin: () => (budget && pictureBegins ? { timestampWrites: pictureBegins.writes() } : undefined),
      writes: ['nearest'],
    }),
    screenPass('fades', fades, { draws: () => fading, writes: ['depth'], reads: [nearestRead] }),
    screenPass('main', scene, { draws: () => mainDrawn, begin: () => cleared.hdr, writes: ['hdr', 'depth'], reads: [nearestRead] }),
    ...(fadeProbe
      ? [
          screenPass('least level', fadeProbe.min, { draws: () => fadeProbe.least, begin: () => ({ clear: ['probeMin'] }), writes: ['probeMin', 'depth'], reads: [nearestRead] }),
          screenPass('levels kept', fadeProbe.sum, { draws: () => fadeProbe.counts, begin: () => ({ clear: ['probeSum'] }), writes: ['probeSum', 'depth'], reads: [nearestRead] }),
        ]
      : []),
    // The falls list from the fluid alone, while the land draws, before the waterline draws them
    { name: 'falls', when: undefined, writes: [], reads: [], record: (frame: Frame) => falls.record(frame) },
    screenPass('waterline', boxed, { draws: () => waves, begin: () => cleared.waves, writes: ['waterline', 'boxes'], reads: [read(sea.beds, sampled.beds)] }),
    screenPass('sea', over, { draws: () => water, writes: ['lit'], reads: [read(sea.part, sampled.land)] }),
    screenPass('sea depth', level, { draws: () => surfaced, begin: () => kept, writes: ['depth'] }),
    screenPass('aloft', aloft, { draws: () => (effects.heavy ? heavyAirborne : airborne), begin: () => kept, writes: ['lit', 'depth'] }),
    screenPass('smoke', smoke, { when: () => effects.smoky, draws: () => smoked, begin: () => kept, writes: ['lit'], reads: [behindRead] }),
    screenPass('plume depth', plumeDepth, { when: () => effects.plumy, draws: () => plumeReduced, writes: ['puffsDepth'], reads: [behindRead], reduced: true }),
    screenPass('plume', plumePass, { when: () => effects.plumy, draws: () => plume, writes: ['puffs'], reads: [read(reducedBehind, sampled.reducedBehind)], reduced: true }),
    screenPass('plume over', plumeOver, {
      when: () => effects.plumy,
      draws: () => plumeLaid,
      begin: () => kept,
      writes: ['lit'],
      reads: [read(overBehind, sampled.behind), read(plumed, sampled.plumed)],
    }),
  ];
  /** Each part the rows sample through once, to bind the screen's new textures after a resize. */
  const refills = new Map(screenPasses.flatMap((row) => row.reads.map((sample) => [sample.part, sample.refill] as const)));
  refills.set(ringBehind, read(ringBehind, sampled.behind).refill);
  let fov = FOV;
  let roll = 0;
  /** The blasts' flashes still fading, and how hard the view shakes. */
  const flashes: { row: table.RowId<typeof lighting.PointLight>; left: number; fades: number; intensity: number; heat?: boolean }[] = [];
  let shake = 0;
  let blasted = 0;
  /** The last frame the terrain's levels moved, its rings went stale or the volume scrolled, for a record of a lost device. */
  let streamed = { at: Number.NaN, moved: 0, stale: 0, scrolled: 0 };
  /** Big charges' craters being shaped while they fall, by charge, and whether one is carving. */
  const shaping = new Map<blastsOf.Charge, { steps: Generator<void, blocksOf.Shape[]>; shapes?: blocksOf.Shape[] }>();
  let carving = 0;
  /** Big charges' bursts: where, how long ago, and whether their shock front has reached the eye. */
  const bursts: { at: readonly number[]; age: number; reached: boolean; white: number; flash: number }[] = [];
  /** The big blasts' footprints burnt into the land, oldest first. */
  const burns: terrainOf.Burn[] = [];
  const shining = { blast: d.vec4f(), front: d.vec4f() };
  /** How hard a big burst's ring shakes the view. */
  let quake = 0;
  /** The sweeps for the land trees edits cut where they took cells away, a step at a time. */
  const sweeps: Generator<void, void>[] = [];
  /** The bricks edits took cells away from that the volume did not hold when they were swept, swept again once it does. */
  const unheld = new Map<number, readonly [bx: number, by: number, bz: number]>();
  /** The cut trees crumbling: their cells in the order they go, with their kinds, and the trunk's column, felled once they are gone. */
  const crumbles: { cells: blocksOf.Cell[]; trunk: readonly [number, number]; gone: number; age: number; owed: number }[] = [];
  /** The trunks' columns of the trees cut this session, which crumble once. */
  const crumbling = new Set<string>();
  let adopted = 0;
  /** The lights over lava's pools, and the time till they move again. */
  const poolLights: table.RowId<typeof lighting.PointLight>[] = [];
  let poolsIn = 0;
  // Out of the volume a charge lands on the land's height
  const blasts = blastsOf.create(
    { solid },
    (charge) => (charge.big ? burstBig(charge) : explode(charge.position, charge.radius)),
  );

  /**
   * A blast at a point: the crater it carves and the rock it scorches, the chips, dust and
   * sparks it throws, a flash, a shake of the view and a shove for a player near it.
   */
  function explode(at: readonly number[], radius: number) {
    // The chips show what the blast takes: the cells around and under the burst
    const kinds = new Set<number>();
    for (const [dx, dy, dz] of BITTEN) {
      const kind = blocks.get(Math.floor(at[0]! + dx * radius), Math.floor(at[1]! + dy * radius), Math.floor(at[2]! + dz * radius));
      if (kind !== Kind.air) kinds.add(kind);
    }
    blocks.stamp(blastsOf.crater(at, radius, ++blasted), undefined, { source: { cause: 'charge', edit: 0, stroke: 0 }, told: answered });
    effects.blast(at, radius, [...kinds]);
    // Hot rock bleeds lava into the hole
    fluid.pour(at[0]!, at[2]!, { reach: radius * 0.4, lava: BLEEDS.rate, hot: true, seconds: BLEEDS.seconds });
    if (flashes.length < FLASH.most) {
      const row = lamps.add({ position: [at[0]!, at[1]! + 1, at[2]!], color: [1, 0.62, 0.3], intensity: FLASH.intensity, range: radius * 6 });
      flashes.push({ row, left: FLASH.fades, fades: FLASH.fades, intensity: FLASH.intensity });
    }
    const away = Math.hypot(player.position[0]! - at[0]!, player.eye[1] - at[1]!, player.position[2]! - at[2]!);
    shake = Math.min(1, Math.max(shake, (radius * 2) / (away + 4)));
    if (away < radius * 2) {
      const [dx, dz] = [player.position[0]! - at[0]!, player.position[2]! - at[2]!];
      const length = Math.max(0.5, Math.hypot(dx, dz));
      const push = 14 * (1 - away / (radius * 2));
      player.shove((dx / length) * push, (dz / length) * push);
    }
  }

  /**
   * A big charge bursting at a point: the picture flashes pale, a fireball grows and rises as a
   * mushroom, a ring of dust races out over the land and the crater goes in under it all, shaped
   * on the cell the charge rests in.
   */
  function burstBig(charge: Readonly<blastsOf.Charge>, look = { plume: true, burns: true, flash: 1 }) {
    const cell = charge.position.map(Math.floor);
    const prepared = shaping.get(charge)!;
    shaping.delete(charge);
    const placed = (shapes: readonly blocksOf.Shape[]) =>
      shapes.map((shape) => ({ ...shape, min: [shape.min[0] + cell[0]!, shape.min[1] + cell[1]!, shape.min[2] + cell[2]!] as const }));
    const shaped = prepared.shapes
      ? placed(prepared.shapes)
      : (function* () {
          for (let step = prepared.steps.next(); ; step = prepared.steps.next()) {
            if (step.done) return placed(step.value);
            yield;
          }
        })();
    carving++;
    blocks.stamp(
      shaped,
      () => {
        carving--;
      },
      {
        source: { cause: 'charge', edit: 0, stroke: 0 },
        told(answer) {
          if (answer.kind === 'refused') carving--;
          answered(answer);
        },
      },
    );
    const centre = [cell[0]! + 0.5, cell[1]!, cell[2]! + 0.5];
    if (look.plume) effects.plume(centre, BIG.scale, BIG.radius, (x, z) => terrain.surfaceAt(x, z)?.height);
    if (look.burns) {
      burns.push(burnAt(centre));
      if (burns.length > terrainOf.BLASTS) burns.shift();
      terrain.burn(burns);
    }
    const away = Math.hypot(eye[0] - centre[0]!, eye[1] - centre[1]!, eye[2] - centre[2]!);
    const white = BIG.whitest * Math.min(1, Math.max(0, 1 - (away - BIG.near) / (BIG.near * 5)));
    bursts.push({ at: centre, age: 0, reached: false, white, flash: look.flash });
    const row = lamps.add({ position: [centre[0]!, centre[1]! + BIG.radius * 0.8, centre[2]!], color: [1, 0.72, 0.45], intensity: BIG.light, range: BIG.radius * 8 });
    flashes.push({ row, left: BIG.glows, fades: BIG.glows, intensity: BIG.light, heat: true });
  }

  /**
   * Moves big bursts on by `dt`: the white fading, the ring of dust racing out over the land, and
   * the view shaken and the player shoved as it passes the eye.
   */
  function spreadBursts(dt: number) {
    let white = 0;
    let lit = false;
    for (let n = bursts.length - 1; n >= 0; n--) {
      const burst = bursts[n]!;
      burst.age += dt;
      const { age, at } = burst;
      const fading = age < BIG.white ? 1 : Math.max(0, 1 - (age - BIG.white) / BIG.whitens);
      white = Math.max(white, burst.white * fading * fading * (3 - 2 * fading));
      // The newest burst lights the land and the sheet, and its shock front runs out over the land
      const front = shockOf(age);
      if (!lit && front < SHOCKS) {
        lit = true;
        const easing = Math.min(1, Math.max(0, (age - BIG.flashes) / BIG.flashes));
        const flash = BIG.flash * burst.flash * (1 - easing * easing * (3 - 2 * easing) + 0.1 * heatOf(age));
        shining.blast = d.vec4f(at[0]!, at[1]! + BIG.scale * 0.45, at[2]!, flash);
        shining.front = d.vec4f(at[0]!, at[2]!, front, shockStrength(front, BIG.scale));
        sheet.weather.patch(shining);
      }
      // The front shakes the view and shoves the player as it passes
      const off = Math.hypot(eye[0] - at[0]!, eye[2] - at[2]!);
      if (!burst.reached && front >= off) {
        burst.reached = true;
        quake = Math.max(quake, Math.min(1, 0.3 + 1.2 * (1 - off / SHOCKS)));
        if (off < BIG.radius * 2) {
          const [dx, dz] = [player.position[0]! - at[0]!, player.position[2]! - at[2]!];
          const length = Math.max(0.5, Math.hypot(dx, dz));
          const push = BIG.shove * (1 - off / (BIG.radius * 2));
          player.shove((dx / length) * push, (dz / length) * push);
        }
      }
      if (front >= SHOCKS) bursts.splice(n, 1);
    }
    if (!lit && shining.blast.w + shining.front.w > 0) {
      shining.blast = d.vec4f();
      shining.front = d.vec4f();
      sheet.weather.patch(shining);
    }
    if (white !== whitened) whiteout.write((whitened = white));
  }

  /**
   * Finds the land trees edits cut where they took cells away, a brick a step: those of the grove
   * squares within `CUT_REACH` of a cell taken away where the land grows a tree. A brick the volume
   * does not hold waits in `unheld` until it does, and is then swept whole.
   */
  function* sweep(removals: Iterable<Delta | readonly [bx: number, by: number, bz: number]>) {
    const squares = new Map<string, readonly [number, number]>();
    for (const removal of removals) {
      const [bx, by, bz] = 'cells' in removal ? [removal.bx, removal.by, removal.bz] : removal;
      const [x0, y0, z0] = [bx * SIDE, by * SIDE, bz * SIDE];
      if (![x0, x0 + SIDE - 1].every((x) => blocks.holds(x, z0) && blocks.holds(x, z0 + SIDE - 1))) {
        unheld.set(brickKey(bx, by, bz), [bx, by, bz]);
        continue;
      }
      for (const cell of 'cells' in removal ? removal.cells : WHOLE) {
        const [x, y, z] = [x0 + (cell % SIDE), y0 + (cell >> 8), z0 + ((cell >> 4) % SIDE)];
        if (blocks.get(x, y, z) !== Kind.air) continue;
        for (const sz of [z - CUT_REACH, z + CUT_REACH]) {
          for (const sx of [x - CUT_REACH, x + CUT_REACH]) {
            const square = [Math.floor(sx / GROVE), Math.floor(sz / GROVE)] as const;
            if (terrain.treeAt(square[0] * GROVE, square[1] * GROVE) !== false) squares.set(`${square}`, square);
          }
        }
      }
      yield;
    }
    if (squares.size > 0) cut([...squares.values()]).catch(() => {});
  }

  /**
   * Crumbles the land trees of the grove squares `squares` that no longer stand, from where they
   * were cut up: every cell of theirs there that still holds what they grew, but those a tree
   * still standing grows too. What stays under the cut is set as it is, so felling the tree keeps it.
   */
  async function cut(squares: readonly (readonly [number, number])[]) {
    const keyOf = ({ trunk }: { trunk: readonly [number, number] }) => `${trunk[0]},${trunk[1]}`;
    const fallen: { tree: treesOf.LandTree; at: number }[] = [];
    for (const tree of await trees.grow((await trees.ask(squares)).filter((found) => !crumbling.has(keyOf(found))), blocks.get)) {
      const at = tree && !crumbling.has(keyOf(tree)) && blocks.holds(tree.foot[0], tree.foot[2]) ? treesOf.cutOf(tree, blocks.get) : undefined;
      if (at === undefined) continue;
      crumbling.add(keyOf(tree!));
      fallen.push({ tree: tree!, at });
    }
    if (fallen.length === 0) return;
    // The trees whose cells may share a fallen tree's stand within twice a stamp's reach of its square
    const ring = new Map<string, readonly [number, number]>();
    for (const { tree } of fallen) {
      const [sx, sz] = tree.trunk.map((v) => Math.floor(v / GROVE)) as [number, number];
      for (let dz = -4; dz <= 4; dz++) for (let dx = -4; dx <= 4; dx++) ring.set(`${sx + dx},${sz + dz}`, [sx + dx, sz + dz]);
    }
    const near = (await trees.ask([...ring.values()])).filter((found) => !crumbling.has(keyOf(found)));
    const standing = (await trees.grow(near, blocks.get)).filter((tree) => tree !== undefined && (!blocks.holds(tree.foot[0], tree.foot[2]) || treesOf.cutOf(tree, blocks.get) === undefined)) as treesOf.LandTree[];
    for (const { tree, at } of fallen) {
      const others = standing.filter((other) => treesOf.meet(tree, other));
      const [cx, cy, cz] = [tree.trunk[0], tree.foot[1] + at, tree.trunk[1]];
      const cells: blocksOf.Cell[] = [];
      for (const [key, kind] of tree.cells) {
        const [x, y, z] = treesOf.cellOf(key);
        if (blocks.get(x, y, z) !== kind || !blocks.grown(x, y, z) || others.some((other) => other.kindAt(x, y, z) !== 0)) continue;
        if (y >= cy) cells.push([x, y, z, kind]);
        else put(x, y, z, kind, 'sweep');
      }
      const far = ([x, y, z]: blocksOf.Cell) => (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2;
      cells.sort((a, b) => far(b) - far(a));
      crumbles.push({ cells, trunk: tree.trunk, gone: 0, age: 0, owed: 0 });
      // Dust where it was cut, off the first ground below
      let below = cy - 1;
      while (below > cy - 8 && blocks.get(cx, below, cz) === Kind.air) below--;
      const ground = blocks.get(cx, below, cz);
      motes.landed([cx + 0.5, below + 1, cz + 0.5], 12, ground === Kind.air ? cells.at(-1)?.[3] ?? Kind.wood : ground);
    }
  }

  /**
   * Takes away the cells of the crumbling trees due by now, through the world's edits as a sweep,
   * each throwing its leaves or chips, and fells a tree once its cells are gone. A cell something
   * else took or set since stays as it is.
   */
  function crumble(dt: number) {
    for (let n = crumbles.length - 1; n >= 0; n--) {
      const piece = crumbles[n]!;
      const { cells } = piece;
      piece.age += dt;
      const due = Math.ceil(cells.length * Math.min(1, piece.age / (CRUMBLE.lasts * (1 + cells.length / CRUMBLE.cells))));
      const share = Math.min(1, CRUMBLE.most / cells.length);
      for (; piece.gone < due; piece.gone++) {
        const [x, y, z, kind] = cells[piece.gone]!;
        if (blocks.holds(x, z) && (blocks.get(x, y, z) !== kind || !blocks.grown(x, y, z))) continue;
        put(x, y, z, Kind.air, 'sweep');
        const leaf = leafKind(kind);
        piece.owed += share * (leaf ? CRUMBLE.leaves : CRUMBLE.chips);
        const count = Math.floor(piece.owed);
        piece.owed -= count;
        if (count === 0) continue;
        if (!leaf) motes.broke(x, y, z, kind, count);
        else if (leafy && rows.leaves.ready) leaves?.shed(x, y, z, kind, count);
      }
      if (piece.gone < cells.length) continue;
      crumbles.splice(n, 1);
      terrain.fell(...piece.trunk);
    }
  }

  /** Shapes the craters of big charges still falling, for as long as `budget` milliseconds. */
  function shapeAhead(budget: number) {
    const began = performance.now();
    for (const prepared of shaping.values()) {
      while (!prepared.shapes && performance.now() - began < budget) {
        const step = prepared.steps.next();
        if (step.done) prepared.shapes = step.value;
      }
    }
  }
  /** The burn a big charge bursting at `at` leaves, round the middle of its cell. */
  function burnAt(at: readonly number[]) {
    const [x, z] = [Math.floor(at[0]!) + 0.5, Math.floor(at[2]!) + 0.5];
    return { x, z, reach: BIG.burns, seed: (x * 0.0131 + z * 0.0217) % 1 };
  }
  /** The burn each quiet big charge was last foreseen to leave, which the terrain generates ahead of it. */
  const foreseen = new WeakMap<blastsOf.Charge, { x: number; z: number }>();
  /** Has the terrain generate the burn a quiet big charge will leave, again whenever its landing moves to another cell. */
  function foresee(charge: blastsOf.Charge) {
    const landing = blasts.landing(charge);
    if (!landing) return;
    const burn = burnAt(landing);
    const was = foreseen.get(charge);
    if (was?.x === burn.x && was.z === burn.z) return;
    foreseen.set(charge, burn);
    terrain.prepare(burn);
  }
  /**
   * Whether a big charge's fuse has gone quiet: for the last second before it bursts, resting or
   * falling to a landing fast enough to burst it.
   */
  function quietens(charge: blastsOf.Charge) {
    if (charge.resting) return charge.fuse < 1;
    const [x, y, z] = charge.position as [number, number, number];
    const ground = terrain.surfaceAt(x, z)?.height;
    if (ground === undefined) return false;
    const rise = charge.velocity[1]!;
    const landing = (rise + Math.sqrt(rise * rise + 2 * blastsOf.GRAVITY * Math.max(0, y - ground))) / blastsOf.GRAVITY;
    return landing < 1 && Math.hypot(charge.velocity[0]!, rise - blastsOf.GRAVITY * landing, charge.velocity[2]!) > blastsOf.IMPACT;
  }
  let cpu = 0;

  /** Hangs a warm light over each of the largest pools of lava, as bright as the pool is wide. */
  function glowOverPools() {
    const pools = fluid.pools(POOL_LIGHT.count);
    for (let n = 0; n < POOL_LIGHT.count; n++) {
      const pool = pools[n];
      if (!pool) {
        if (poolLights[n] !== undefined) lamps.write(poolLights[n]!, { intensity: 0 });
        continue;
      }
      const share = Math.min(1, pool.columns / POOL_LIGHT.full);
      const light = {
        position: [pool.x, pool.y + POOL_LIGHT.height, pool.z] as [number, number, number],
        color: [1, 0.36, 0.06] as [number, number, number],
        intensity: POOL_LIGHT.intensity * share,
        range: POOL_LIGHT.reach * (1 + 2 * Math.sqrt(share)),
      };
      if (poolLights[n] === undefined) poolLights[n] = lamps.add(light);
      else lamps.write(poolLights[n]!, light);
    }
  }

  /** The way on the ground away from the rock standing round a cell at a height, such as a fall's cliff; any way if none. */
  function awayFrom(x: number, y: number, z: number): [number, number] {
    let [ax, az] = [0, 0];
    for (let dz = -2; dz <= 2; dz++) {
      for (let dx = -2; dx <= 2; dx++) {
        if ((dx || dz) && blocks.solid(x + dx, y, z + dz)) [ax, az] = [ax - dx, az - dz];
      }
    }
    const length = Math.hypot(ax, az);
    if (length > 0) return [ax / length, az / length];
    const turn = Math.random() * Math.PI * 2;
    return [Math.cos(turn), Math.sin(turn)];
  }

  /** Throws up the motes where falls land near the eye, more where the water churns harder. */
  function sprayOverFalls(dt: number, eye: readonly number[]) {
    const churning = fluid.churning();
    for (const { x, z, churn, surface } of churning) {
      if (Math.hypot(x - eye[0]!, z - eye[2]!) > SPRAY.near) continue;
      const strength = Math.min(1, churn / SPRAY.full);
      const [cx, cz] = [Math.floor(x), Math.floor(z)];
      let over = 0;
      for (let dz = -SPRAY.round; dz <= SPRAY.round; dz++) {
        for (let dx = -SPRAY.round; dx <= SPRAY.round; dx++) over = Math.max(over, blocks.ground(cx + dx, cz + dz) - surface);
      }
      const plunge = Math.min(1, Math.max(0, (over - SPRAY.plunge[0]) / (SPRAY.plunge[1] - SPRAY.plunge[0])));
      const foot = [x, surface, z];
      motes.fall(foot, strength, plunge, dt, awayFrom(cx, Math.floor(foot[1]!) + 2, cz));
    }
  }

  /**
   * The motes the player's feet kick up, from what the body told: dust off the ground it lands on
   * or jumps from, a splash and a ring where it meets water, and a slide's trail while it slides.
   * Nothing is kicked up in flight.
   */
  function kickUp(dt: number) {
    let told = false;
    for (const event of player.events) {
      if (event.from === 'fly' && event.to === 'fly') continue;
      if (event.told === 'enteredWater') motes.splash(event.at, event.speed);
      else if (event.told === 'landed') motes.landed(event.at, event.from === 'glide' ? Math.max(event.speed, event.slide) : event.speed, blocks.get(...event.cell));
      else if (event.told === 'tookOff' && event.cause === 'jump') motes.tookOff(event.at, blocks.get(...event.cell));
      else continue;
      told = true;
    }
    const { slide, position } = player;
    if (told || slide === 0) return;
    const [x, , z] = position.map(Math.floor) as [number, number, number];
    motes.slid(position, slide, blocks.get(x, blocks.ground(x, z) - 1, z), slide * dt);
  }

  /**
   * Sets the glass lava leaves where it met water and the rock it cools into, and burns what grows
   * where hot lava ran.
   */
  function told(event: number, x: number, y: number, z: number) {
    if (event === fluidOf.Event.glass) {
      if (blocks.get(x, y, z) === Kind.air) put(x, y, z, Kind.glass, 'reaction');
      effects.steam([x + 0.5, y + 1, z + 0.5]);
      return;
    }
    if (event === fluidOf.Event.cool) {
      const kind = blocks.get(x, y, z);
      if (kind !== Kind.basalt && kind !== Kind.glass && kind !== Kind.lamp && !woody(kind)) put(x, y, z, Kind.basalt, 'reaction');
      return;
    }
    if (blocks.get(x, y - 1, z) === Kind.grass) put(x, y - 1, z, Kind.ash, 'reaction');
    // A tree whose trunk stands in the column burns whole
    for (let up = y; up < y + 3; up++) {
      if (woody(blocks.get(x, up, z))) {
        fell(x, up, z);
        break;
      }
    }
  }

  /**
   * Takes away the tree a cell belongs to: a recipe's tree whole, from its box over the ground its
   * foot stands on, a grove's as far as `FELLED` cells from the cell.
   */
  function fell(x: number, y: number, z: number) {
    for (const row of recipes.rows) {
      const [fx, fz] = [row.foot.x, row.foot.z];
      if (x - fx < row.low.x || x - fx >= row.high.x || z - fz < row.low.z || z - fz >= row.high.z) continue;
      const foot = blocks.ground(fx, fz);
      if (y - foot < row.low.y || y - foot >= row.high.y) continue;
      for (let cz = fz + row.low.z; cz < fz + row.high.z; cz++) {
        for (let cx = fx + row.low.x; cx < fx + row.high.x; cx++) {
          if (!blocks.holds(cx, cz)) continue;
          for (let cy = foot + row.low.y; cy < foot + row.high.y; cy++) if (woody(blocks.get(cx, cy, cz))) put(cx, cy, cz, Kind.air, 'fell');
        }
      }
      return;
    }
    // A world recipe tree goes whole where it burns at its foot, from the next fill on: the tree
    // whose trunk the bark round the cell, in its layer, stands on
    if (barky(blocks.get(x, y, z))) {
      const [tx, tz] = boleAt(x, y, z);
      terrain.fell(tx, tz);
      terrain.regenerate(tx, tz);
      blocks.renew();
      return;
    }
    const reached = new Set<string>([`${x},${y},${z}`]);
    const open = [[x, y, z]];
    for (let cell = open.pop(); cell; cell = open.pop()) {
      const [cx, cy, cz] = cell as [number, number, number];
      put(cx, cy, cz, Kind.air, 'fell');
      for (const [dx, dy, dz] of NEIGHBOURS) {
        const [nx, ny, nz] = [cx + dx, cy + dy, cz + dz];
        const key = `${nx},${ny},${nz}`;
        if (reached.has(key) || !woody(blocks.get(nx, ny, nz)) || Math.max(Math.abs(nx - x), Math.abs(nz - z), Math.abs(ny - y) / 3) > FELLED) continue;
        reached.add(key);
        open.push([nx, ny, nz]);
      }
    }
  }

  /** The middle of the bark joined to the cell `x, y, z` in its layer, as far as `FELLED` cells from it: a bole's middle, its trunk. */
  function boleAt(x: number, y: number, z: number) {
    const reached = new Set<number>([64 * 128 + 64]);
    const open = [[x, z]];
    let [sx, sz, count] = [0, 0, 0];
    for (let cell = open.pop(); cell; cell = open.pop()) {
      const [cx, cz] = cell as [number, number];
      sx += cx;
      sz += cz;
      count++;
      for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]] as const) {
        const [nx, nz] = [cx + dx, cz + dz];
        const key = (nx - x + 64) * 128 + nz - z + 64;
        if (reached.has(key) || Math.max(Math.abs(nx - x), Math.abs(nz - z)) > FELLED || !barky(blocks.get(nx, y, nz))) continue;
        reached.add(key);
        open.push([nx, nz]);
      }
    }
    return [sx / count, sz / count] as const;
  }

  /** Whether the player may not change the land yet, telling them so. */
  function refused() {
    // Until laying compiles an edit would reach the volume alone, under the maps' land as it was
    if (!rows.edits.ready) {
      options.tell?.('The land is still getting ready');
      return true;
    }
    return false;
  }

  /** Tells the player an edit waits for the water store to free room, or that the water refused it whole. */
  function answered(answer: blocksOf.Unadmitted) {
    if (answer.kind === 'waiting') options.tell?.('Waiting for water room');
    else if (answer.reason === 'window-spaces') options.tell?.('The water store is full: the land takes no more changes');
  }

  /** Puts a kind in a cell the player aims at, once the water admits it, as `cause`. */
  function edit(x: number, y: number, z: number, kind: number, cause: 'place' | 'dig') {
    blocks.place([[x, y, z, kind]], {
      source: { cause, edit: 0, stroke: 0 },
      told: answered,
    });
  }

  /** The cells the world changed since its changes last went to the blocks, by cause. */
  const changing = new Map<'reaction' | 'fell' | 'sweep', blocksOf.Cell[]>();
  /** The cells `put` set since they last went to the blocks. */
  const putting: blocksOf.Cell[] = [];

  /**
   * Sets a cell as the world does, by `cause`: lava's reactions, and a tree felled or swept. It
   * goes in with the frame's other cells of its cause, as one edit, once the water admits it.
   */
  function put(x: number, y: number, z: number, kind: number, cause: 'reaction' | 'fell' | 'sweep') {
    let cells = changing.get(cause);
    if (!cells) changing.set(cause, (cells = []));
    cells.push([x, y, z, kind]);
  }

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
      kickUp(dt);
      blasts.update(dt);
      for (const charge of blasts.burning) {
        if (!charge.big) effects.fizz(charge.position);
        else {
          effects.shell(charge.position, charge.resting ? calm : charge.velocity);
          if (!quietens(charge)) effects.fizz(charge.position, true);
          else foresee(charge);
        }
      }
    }
    spreadBursts(dt);
    for (let n = flashes.length - 1; n >= 0; n--) {
      const flash = flashes[n]!;
      flash.left -= dt;
      const fading = flash.heat ? heatOf(flash.fades - flash.left) : (flash.left / flash.fades) ** 3;
      if (flash.left > 0) lamps.write(flash.row, { intensity: flash.intensity * fading });
      else {
        lamps.remove(flash.row);
        flashes.splice(n, 1);
      }
    }
    changes.take((deltas) => {
      const removals = deltas.filter(takesAway);
      if (removals.length > 0) sweeps.push(sweep(removals));
      for (const delta of deltas) {
        const box = boxOf(delta);
        air.forget(box, delta.revision);
        wisps.forget(box, delta.revision);
        stilts.forget(box, delta.revision);
      }
    });
    const dark = day.dark;
    const caught = wisps.update(dt, player.position);
    if (caught) {
      player.boost();
      const course = player.gliding ? player.velocity : playerOf.facing(player.yaw, 0).map((v) => v * 6);
      effects.caught(caught, player.eye, course);
    }
    aimed?.aim(player.aim);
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
    if (budget) budgeted?.update(frame);
    if (screen.fit()) for (const refill of refills.values()) refill();
    // A blast shakes the view, hard at first and dying fast, and a big one's ring
    shake *= Math.exp(-SHAKE.dies * frame.dt);
    quake *= Math.exp(-SHAKE.dies * 0.6 * frame.dt);
    const jolt = shake * shake * SHAKE.reach;
    const t = frame.time;
    const rocked = quake * quake * SHAKE.reach * 2.5;
    for (let n = 0; n < 3; n++) eye[n] = player.position[n]! + (n === 1 ? player.eyeHeight : 0) + jolt * Math.sin(t * (47 + n * 13) + n * 2.1) + rocked * Math.sin(t * (41 + n * 11) + n * 1.3);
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
    fov += (FOV + RUSH * rush + kick + SPRINT_WIDENS * Number(player.sprinting) - TUCK_NARROWS * player.tuck - fov) * (1 - Math.exp(-(caught ? 30 : 3) * frame.dt));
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
    sources.update(dt, player.position);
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
    shown.patch(showing);

    effects.trail(eye, gliding ? velocity : calm, player.surge);
    birds.update(dt, eye[0], eye[2]);
    effects.record(play, player.position, eye, dark);
    motes.record(play);
    if (leafy && rows.leaves.ready) leaves?.record(play);
    day.update(frozen.hour ? paused(frame) : hastened(play));
    if (--canopyIn <= 0) {
      canopyIn = CANOPY.every;
      shaded = canopyOver(eye);
    }
    const night = day.night;
    const dusk = Math.min(1, Math.max(0, (0.1 - skyOf.sunHeightAt(day.hour)) / 0.16));
    if (Math.abs(dusk - thresholdFor) > 0.01) {
      thresholdFor = dusk;
      glow.settings.patch({ threshold: 1 + (NIGHT.threshold - 1) * dusk });
    }
    const lift = Math.min(1, Math.max(0, (LIFTS[0] - skyOf.sunHeightAt(day.hour)) / (LIFTS[0] - LIFTS[1])));
    if (Math.abs(night - keyed) > 0.01 || Math.abs(lift - keyedLift) > 0.01 || shaded !== keyedShade) {
      keyed = night;
      keyedLift = lift;
      keyedShade = shaded;
      // Under a canopy by day the eye keeps a lower key, so a wood stays darker than the open
      const under = 1 - (1 - CANOPY.key) * shaded * (1 - keyed);
      adapted.settings.patch({ key: (0.18 - 0.15 * keyed) * under, ...(exposureHeld ? {} : exposureRange(keyed, keyedLift)) });
      nightGrade.write(keyed);
      falls.setNight(keyed);
    }
    if ((poolsIn -= frame.dt) <= 0) {
      poolsIn = POOL_LIGHT.every;
      glowOverPools();
    }
    sprayOverFalls(dt, eye);
    lamps.flush();
    crumble(dt);
    for (const [cause, cells] of changing) blocks.place(cells, { source: { cause, edit: 0, stroke: 0 } });
    changing.clear();
    if (putting.length > 0) blocks.place(putting.splice(0), { source: { cause: 'place', edit: 0, stroke: 0 }, told: answered });
    blocks.work(Math.min(8, Math.max(carving > 0 || brushes.stroking ? BIG.carving : STAMPING, frame.dt * 100)));
    // A volume that moved may hold bricks edits took cells away from past it, whose trees are swept then
    if (blocks.adopted !== adopted) {
      adopted = blocks.adopted;
      if (unheld.size > 0) {
        const bricks = [...unheld.values()];
        unheld.clear();
        sweeps.push(sweep(bricks));
      }
    }
    if (!blocks.working && sweeps.length) {
      const began = performance.now();
      while (sweeps.length && performance.now() - began < STAMPING) if (sweeps[0]!.next().done) sweeps.shift();
    }
    if (!blocks.working && shaping.size) shapeAhead(BIG.shaping);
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
    fluid.record(frozen.water ? paused(frame) : play, told, player.position[0]!, player.position[1]!, player.position[2]!);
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
    if (mainDrawn.includes(blades[0]!)) grass.record(frame);
    for (const row of screenPasses) if (row.when?.() ?? true) row.record(frame);
    aa.record(frame);
    glow.record(frame);
    adapted.record(frame);
    final.record(frame, surface.view(frame));
    if ((brushes.on || brushes.needsFillFrame) && rows.preview.ready) brushes.record(frame);
    overlay.record(frame, brushes.on && previewed && rows.preview.ready ? (brushes.ghostShows ? ghosted : ringed) : rushing, budget && pictureEnds ? { ...kept, timestampWrites: pictureEnds.writes() } : kept);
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
    put(x: number, y: number, z: number, kind: number) {
      putting.push([x, y, z, kind]);
    },
    /** The low cloud, when it drifts over the land. */
    banks,
    /** Brush mode's tools, which index.ts drives. */
    brushes,
    /** Whether the water and the hour stand still. */
    frozen: frozen as Readonly<typeof frozen>,
    /** The gameplay clock, which every frame advances by at most `CATCHUP`. */
    clock: clock as Readonly<typeof clock>,
    /** The charges on their way or burning, and the big bursts spreading, for tests. */
    charges: blasts.burning,
    bursts: bursts as readonly { readonly age: number }[],
    /** Sets a big charge off at once on the cell at a point, as one landing there does, as a shot from afar asks. */
    setOffBig(at: readonly number[]) {
      const charge = { position: [...at], velocity: [0, 0, 0], fuse: 0, resting: true, radius: BIG.radius, big: true };
      shaping.set(charge, { steps: blastsOf.crater([0.5, 0.5, 0.5], BIG.radius, ++blasted, blastsOf.HEAVY) });
      burstBig(charge);
    },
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
    blast: explode,

    get selected() {
      return selected;
    },
    /** The springs and drains standing, and how many of them pour now. */
    get wells() {
      const { wells, pouring } = sources.counts;
      return { standing: wells, pouring };
    },

    /** Chooses the kind that `place` puts down, one of the hotbar's. */
    select(kind: number) {
      selected = kind;
    },

    /**
     * The command a verb gives at an aim, the player's unless a recording's, with its target
     * resolved; or nothing, when the land refuses it, telling the player why.
     */
    command(verb: Verb, aim: Aim = player.aim): Command | undefined {
      if (refused()) return;
      const eye: Vec = [...player.eye];
      const facing: Vec = [...playerOf.facing(player.yaw, player.pitch)];
      if (verb === 'throw') return { command: 'throw', eye, facing };
      if (verb === 'big') {
        const live = blasts.burning.filter((charge) => charge.big).length + flashes.filter((flash) => flash.heat).length;
        if (live < BIG_MOST) return { command: 'big', eye, facing, velocity: player.gliding ? [...player.velocity] : [...calm] };
        options.tell?.(`${BIG_MOST} big charges at a time`);
        return;
      }
      if (!aim.found) return;
      const cell: Vec = [aim.x, aim.y, aim.z];
      const side: Vec = [aim.x + aim.nx, aim.y + aim.ny, aim.z + aim.nz];
      switch (verb) {
        case 'dig':
          if (blocks.get(...cell) !== Kind.bedrock) return { command: 'dig', cell };
          options.tell?.('Bedrock: the bottom of the world');
          return;
        case 'place':
          if (side[1] >= CEILING) return void options.tell?.('Too high to build');
          if (welling(selected) && sources.counts.wells >= WELLS.most) return void options.tell?.(`${WELLS.most} springs and drains at most: dig one up first`);
          if (player.overlaps(...side)) return;
          return { command: 'place', cell: side, kind: selected };
        case 'heap':
          return { command: 'heap', centre: [side[0] + 0.5, side[1] + 0.5, side[2] + 0.5], kind: laidOf(selected) };
        case 'set':
        case 'spring':
          return { command: verb, cell: side };
      }
    },

    /** Does a verb where the player aims now, and gives the command it was, or nothing when refused. */
    use(verb: Verb): Command | undefined {
      const done = this.command(verb);
      if (done) this.apply(done);
      return done;
    },

    /**
     * Does a command as it was resolved, from the player now or from a recording, which it never
     * aims again; says whether it was accepted, which an undo or redo with no stroke is not.
     */
    apply(command: Command): boolean {
      switch (command.command) {
        case 'dig': {
          const [x, y, z] = command.cell;
          effects.chip(x, y, z, blocks.get(x, y, z));
          edit(x, y, z, Kind.air, 'dig');
          return true;
        }
        case 'place':
          edit(...command.cell, command.kind, 'place');
          return true;
        case 'heap': {
          const shape = blastsOf.mound(command.centre, MOUND, command.kind);
          // The heap leaves the player standing where they are, not inside it
          blocksOf.eachMarked(shape, (x, y, z) => {
            if (player.overlaps(x, y, z)) {
              const [sx, , sz] = shape.size;
              const bit = blocksOf.stampIndex(x - shape.min[0], y - shape.min[1], z - shape.min[2], sx, sz);
              shape.bits[bit >> 5]! &= ~(1 << (bit & 31));
            }
          });
          blocks.stamp([shape], undefined, { source: { cause: 'heap', edit: 0, stroke: 0 }, told: answered });
          return true;
        }
        case 'throw':
          blasts.throw(command.eye, command.facing);
          return true;
        case 'big': {
          const charge = blasts.heave(command.eye, command.facing, command.velocity, BIG.radius);
          shaping.set(charge, { steps: blastsOf.crater([0.5, 0.5, 0.5], BIG.radius, ++blasted, blastsOf.HEAVY) });
          return true;
        }
        case 'set':
          blasts.place(...command.cell);
          return true;
        case 'spring': {
          const [x, y, z] = command.cell;
          fluid.pour(x, z, { water: SPRING.rate, reach: SPRING.reach, seconds: SPRING.seconds, y: y + 0.5 });
          return true;
        }
        case 'tick':
          return brushes.apply(command.tick);
        case 'lift':
          brushes.lift();
          return true;
        case 'undo':
        case 'redo':
          return brushes[command.command]();
      }
    },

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
      // The frames record and draw the leaves only once their row is ready; the scene owns them from now
      if (leafy && !leaves) {
        leaves = own(leavesOf.create(root, view, faces, terrain, time, restAt, gradients));
        fallen = aloft.add(leaves.drawing);
      }
      const made = leaves;
      if (leafy && made) await rows.leaves.start(() => gate.then(() => pipelines.compile([made, aloft])));
      [airborne, heavyAirborne] = sort();
    },

    /** Sets the share of each side of what the preset draws that the world is drawn at. */
    setWorld(share: number) {
      world = share;
    },

    /**
     * Keeps the picture's GPU time under `ms` milliseconds by drawing the world smaller, down to
     * half per side, or stops with undefined. The timing it needs is made the first time.
     */
    setBudget(ms: number | undefined) {
      budget = ms;
      timeBudget();
    },

    /** Lights each puff of a big charge's plume once, or at every pixel, compiling the other look the first time; a look that fails keeps the loaded one. */
    async setFlatPuffs(flat: boolean) {
      flatPuffs = flat;
      const at = Number(flat);
      if (at !== loadedLook) {
        const other = (plumes[at] ??= plumePass.add(effects.plumes[at]!));
        await rows.look.start(() => gate.then(() => other.initAsync()));
      }
      if (flatPuffs === flat && (at === loadedLook || rows.look.ready)) plume = plumes[at]!;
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

    /** What the frames cost: the milliseconds pipelines took to compile and the scene's own CPU work. */
    /** What compiles behind the first frames, each its own row: edits lay, blasts smoke and the brushes' ring shows. */
    rows,
    /** The terrain's last streaming and the work still going on, as short words for a record. */
    doing: () => ({
      streaming: `moved ${streamed.moved.toString(2)}, stale ${streamed.stale.toString(2)}, scrolled ${streamed.scrolled} ${((performance.now() - streamed.at) / 1000).toFixed(1)} s ago`,
      busy: `blasts ${blasted}, carving ${carving}, stamping ${blocks.working ? 'on' : 'off'}, bursts ${bursts.length}, water awake ${fluid.pooled.awake}`,
    }),
    /** The frame's numbers for the HUD and records; `capacity`, each list's room as last read back, and the sea's runs from `sea.runs()`. */
    stats: () => ({ compiled, cpu, faces: faces.counts, lost: faces.lost, capacity: { faces: faces.capacity, falls: falls.counts, clouds: banks?.capacity }, cache: editor?.cached, budgeted: budget ? budgeted?.scale : undefined, falls: { ...falls.counts, awake: fluid.pooled.awake } }),

    /** The names of the main pass's parts, in drawing order. */
    parts: parts.map((part) => part.name),

    /** Leaves the main pass's part of this name out of every frame, for a measure to time the frame without it, or none. */
    omitPart(name?: string) {
      if (name === undefined) {
        mainDrawn = main;
        return;
      }
      const omitted = parts.find((part) => part.name === name);
      if (!omitted) throw new Error(`No part of the main pass is called ${name}`);
      mainDrawn = parts.flatMap((part) => (part === omitted ? [] : part.drawn));
    },

    /** Holds the exposure at a value, as matched shots do; `undefined` lets it adapt again. */
    expose(value: number | undefined) {
      exposureHeld = value !== undefined;
      adapted.settings.patch(value === undefined ? exposureRange(keyed, keyedLift) : { lowest: value, highest: value });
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

export type Loam = Awaited<ReturnType<typeof createScene>>;

type Vec = [number, number, number];

/** Where the player aims: the cell the eye lands on and the side it meets, if it found one. */
export interface Aim {
  readonly found: boolean;
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
}

/** The verbs on the world a player aims or throws, which `command` resolves. */
export type Verb = 'dig' | 'place' | 'heap' | 'throw' | 'set' | 'big' | 'spring';

/**
 * A player's command on the world with its target resolved, as the session records it and a
 * replay applies it: a cell, a heap's centre, a charge's flight, a brush's tick, or the stroke's
 * end and its history. A spring no key opens now; recordings of it still replay.
 */
export type Command =
  | { readonly command: 'dig' | 'set' | 'spring'; readonly cell: Vec }
  | { readonly command: 'place'; readonly cell: Vec; readonly kind: number }
  | { readonly command: 'heap'; readonly centre: Vec; readonly kind: number }
  | { readonly command: 'throw'; readonly eye: Vec; readonly facing: Vec }
  | { readonly command: 'big'; readonly eye: Vec; readonly facing: Vec; readonly velocity: Vec }
  | { readonly command: 'tick'; readonly tick: brushesOf.Tick }
  | { readonly command: 'lift' | 'undo' | 'redo' };
