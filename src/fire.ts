import { cameras, clock, environment, particles, readback, shading, type Frame } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { WIND } from './air.ts';
import { Mode, stampIndex, type Shape } from './blocks.ts';
import { HEIGHT_MASK, Kind, KIND_MASK, KIND_SHIFT, woody } from './cells.ts';
import * as billowsOf from './billows.ts';
import { columnAt } from './land.ts';

/**
 * A wildfire over one valley: a grid of `GRID` cells a side, each `CELL` world cells across,
 * centred `AHEAD` of its width downwind of where it starts. Each cell holds what is left of its
 * fuel, how long it has burnt, and whether it burnt out, lies wet or was cleared.
 */
const GRID = 512;
const CELL = 2;
const AHEAD = 0.2;
const WIDE = GRID * CELL;
/** A step of the fire runs `STEP` seconds of its own time; the bench runs it `FAST` times faster at a key. */
const STEP = 0.25;
const FAST = 10;
/**
 * The spread, as a heat each unburnt cell gathers from its hottest burning neighbour, at the
 * burning cell's own `rate` a second on flat ground in still air, times the wind's term for the way,
 * times `1 + grade` times the rise over the run uphill and `falls` of that downhill, held within
 * `grades`. A smouldering cell passes on `smoulders` of its heat to the cells beside it, so a front
 * a calm lays down flares again with the next gust. The wind's term is
 * an ellipse's reach from its rear focus, `flank` times as fast as still air across the wind: a
 * burn grows `long` times as long as it is broad, its head running downwind several times faster
 * than its flanks and its back creeping upwind slower still. A roof catches `roof` times as fast.
 * A cell lights when its heat passes a gate of its own within `gate`, and loses `cools` of it a
 * second, so heat that comes slower than that never lights it: a weak flank, a calm or a damp
 * night lets the fire lie down.
 */
const SPREAD = { flank: 1.4, long: 3, grade: 2.5, falls: 0.2, grades: [0.7, 2.5], smoulders: 0.25, roof: 0.8, gate: [0.7, 1.3], cools: 0.015 } as const;
/**
 * Two fires. A grass fire is low and slow: it heats only the eight cells round it, at `GRASS.rate`,
 * and turns a corner only past a cell that burns, so a path, a bare strip or a stream stops it. A
 * crown fire, in cells whose canopy passes `CROWN.canopy` and in houses, runs at `CROWN.rate` and
 * throws embers `CROWN.spots` cells off over whatever lies between, so a clearing wider than that
 * stops it; it drops to a grass fire where the trees end.
 */
const GRASS = { rate: 0.04 } as const;
const CROWN = { rate: 0.09, canopy: 0.3, spots: 2 } as const;
/**
 * The wind's strength over the fire's seconds, from `least` to `most` of its own: two slow swells
 * of `swells` seconds that sometimes meet in a calm and sometimes in a gust. The night's damp
 * takes up to `damp` of the spread.
 */
const GUSTS = { mean: 0.85, swells: [90, 27], sizes: [0.45, 0.25], least: 0.2, most: 1.5, damp: 0.6 } as const;
/** Patches `PATCHES` columns across where the woods catch slower or faster, by up to `patchy` of the gate, so the edge runs ragged. */
/** The spread's ellipse's eccentricity, from how long it grows. */
const ECCENTRIC = Math.sqrt(1 - 1 / SPREAD.long ** 2);
/** The ellipse's reach straight across the wind from its focus, which sets its flanks' pace to `flank`. */
const LATUS = SPREAD.flank * Math.sqrt(1 - ECCENTRIC ** 2);
const PATCHES = 40;
const PATCHY = 0.35;
/** A cell's fuel byte: grass alone, and the most a wood's canopy adds. */
const FUEL = { grass: 50, canopy: 330 } as const;
/** Seconds a cell burns hot, passing heat on: grass, a full crown, a house; then it smoulders, passing none. */
const BURN = { grass: 30, crown: 30, house: 45, smoulders: 15 } as const;
/** A cell's heat sits above its flags, `HEAT` to one. */
const HEAT_SHIFT = 20;
const HEAT = 3000;
/** The water over a cell's ground that wets it for good: the water's own wet line, so a sheet of run-off soaks it. */
const SOAKED = 0.02;
/**
 * What a cell starts from where it lights: the crater's rim from `rim[0]` to `rim[1]` cells out of
 * the strike burns at once.
 */
const STRIKE = { rim: [44, 54] } as const;
/**
 * How far into a burn the land shows a cell: burnt out, charred under bare trunks; burning, its
 * crowns turned and thinning; cleared, bare ground with nothing standing; wet, past any burn,
 * where the land shows it soaked.
 */
const SHOWN = { burnt: 0.33, burning: 0.72, cleared: 0.1, wet: 3 } as const;
/** A tile of `TILED` cells a side tells when it last changed, for the land to fill it again. */
const TILED = 16;
const TILES = GRID / TILED;
/** How often the land fills again where the fire changed it, in seconds, and at the fast key. */
const REFILLS = [2, 0.75] as const;
/** The most clearings and houses the fire is told of at once. */
const CLEARINGS = 16;
const HOUSES = 32;
/** The readbacks that may be in flight when the houses are told again. */
const READS_IN_FLIGHT = 2;

/** The side of a chunk of the record of columns laid bare. */
const BARE = 64;

/** The fire's flags over its fuel and its burning time in a cell's word. */
const BURNT = 1 << 16;
const WET = 1 << 17;
const CLEARED = 1 << 18;
const HOUSE = 1 << 19;

/**
 * What a burning cell gives off, each a second of real time: blocky tongues of flame over its
 * crowns, `FLAMES.grass` of their height in grass, embers carried up and downwind, and smoke that
 * rises in a column leaning downwind.
 */
const FLAMES = { rate: 3, life: [0.5, 1.1], size: [2, 3.8], rise: 5, grass: 0.45, color: [2.6, 0.95, 0.22] } as const;
const EMBERS = { rate: 0.08, life: [2.5, 5], size: 0.28, rise: 11, drift: 6, color: [2.4, 0.8, 0.18] } as const;
/**
 * Smoke rises from each tile that burns, from where it burns most, `rate` puffs a second for each
 * of its cells' square root; it rises at `rise` and drifts at `drift` along the wind.
 */
const SMOKE = { rate: 0.05, most: 2, life: [10, 16], size: [5, 10], rise: 8, drift: 3, swells: 3, thin: 0.3 } as const;
/**
 * The head's column: puffs from where the front burns hottest, weighted downwind out to `ahead`
 * cells, `rate` a second once `full` cells burn hot, larger and longer lived, so it stands over the
 * land as a landmark.
 */
const HEAD = { rate: 5, full: 600, ahead: 64, base: 60, life: [60, 75], size: [80, 120], rise: 17, drift: 7, swells: 2.6 } as const;
/**
 * How a puff lives out its life: its rise cools by `cools` a second, and from `tops` of its life on
 * by `caps` more, as it joins the wind aloft at `aloft` by `joins` a second; there the head's puffs
 * roll out from the column at up to `heaps` a second, each its own way, and heap into a cauliflower
 * cap, its puffs `fine` times as lumpy as a blast's. It goes from `low`, dark and brown with soot, to `high`, pale grey where the sun lights it,
 * over `pales` of its life. Each puff is a ball of lumps lit by the sun, wrapping `wraps` past its
 * edge, and by the sky, `hollows` less in the hollows between its billows.
 */
const PLUME = { cools: 0.004, caps: 0.12, tops: [0.25, 0.5], aloft: 22, joins: 0.08, heaps: 6, fine: 1, low: [0.11, 0.095, 0.08], high: [0.5, 0.49, 0.47], pales: [0.15, 0.7], wraps: 0.3, hollows: 0.35 } as const;
/**
 * Coals in the scar: a burnt cell cools a count every `every` steps, and gives off glowing coals
 * at `rate` a second while fresh, fewer as it cools, until `last` counts.
 */
const COALS = { every: 8, last: 120, rate: 0.15, life: [1.5, 3], size: [1, 1.8], color: [1.7, 0.36, 0.05] } as const;
/** Smouldering stumps: a `share` of the burnt cells that held crowns glow `rate` coals a second `high` up their trunks until they have cooled `until` of the way. */
const STUMPS = { share: 0.12, until: 0.4, rate: 0.6, high: [1.5, 4.5] } as const;

const Fire = d.struct({
  /** The grid's least world corner, and whether a fire burns. */
  origin: d.vec2f,
  burns: d.u32,
  /** The fire's seconds a step; the real seconds since the last frame, which smoke and flames are given off over, and a count of frames, which seeds them. */
  dt: d.f32,
  real: d.f32,
  frame: d.f32,
  wind: d.vec2f,
  /** The wind's strength and how much the spread keeps through the night's damp, each a share. */
  gust: d.f32,
  damp: d.f32,
  /** Where it starts, while it lights: the strike's column. */
  strike: d.vec2f,
  clearings: d.u32,
  houses: d.u32,
  /** Columns to clear of fuel: x, z, the radius cleared and the radius snuffed round it, at the next step. */
  cleared: d.arrayOf(d.vec4f, CLEARINGS),
  /** Houses: their least and greatest columns, x then z, which burn as one wood. */
  homes: d.arrayOf(d.vec4f, HOUSES),
  /** Each house's roof, in cells. */
  roofs: d.arrayOf(d.vec4f, HOUSES),
});
/** A cell's ground and its fuel's top, which slope and flames read. */
const Site = d.vec2f;
/** Each tile's last changing step, then each house's last burning step, then how many cells lit and how many burnt out. */
const COUNTED = TILES * TILES + HOUSES + 2;
const none = (count: number) => Array.from({ length: count }, () => d.vec4f());

/** How much of a cell's fuel is canopy, from 0 for grass to 1 for a full wood. */
const canopyOf = (word: number) => {
  'use gpu';
  return std.saturate((d.f32(word & 0xff) - FUEL.grass) / 150);
};
/** Whether a cell burns as a crown fire: a wood's canopy, or a house. */
const crownOf = (word: number) => {
  'use gpu';
  return (word & HOUSE) !== 0 || canopyOf(word) > CROWN.canopy;
};
/** The steps a cell burns hot, and the steps until it is out. */
const hotStepsOf = (word: number) => {
  'use gpu';
  if ((word & HOUSE) !== 0) return d.u32(BURN.house / STEP);
  return d.u32(std.mix(BURN.grass, BURN.crown, canopyOf(word)) / STEP);
};
const outStepsOf = (word: number) => {
  'use gpu';
  return std.min(hotStepsOf(word) + d.u32(BURN.smoulders / STEP), 255);
};

/** Whether cells of a kind are fuel: turf, wood and leaves. */
export const burns = (kind: number) => kind === Kind.grass || woody(kind);

/** The grid every scene with a fire keeps, which the land reads before the fire is made. */
export function grid(root: TgpuRoot) {
  const uniform = root.createUniform(Fire, { origin: d.vec2f(), burns: 0, dt: STEP, real: 0, frame: 0, wind: d.vec2f(WIND[0], WIND[1]), gust: 1, damp: 1, strike: d.vec2f(), clearings: 0, houses: 0, cleared: none(CLEARINGS), homes: none(HOUSES), roofs: none(HOUSES) });
  const cells = root.createBuffer(d.arrayOf(d.u32, GRID * GRID)).$usage('storage');
  const shown = cells.as('readonly');
  /** How far into a burn the fire leaves the land at a column, as `land.burntOf` gives it: 2 where it never came. */
  const scorched = (xz: d.v2f) => {
    'use gpu';
    if (uniform.$.burns === 0) return d.f32(2);
    const at = std.floor((xz - uniform.$.origin) / CELL);
    if (at.x < 0 || at.y < 0 || at.x >= GRID || at.y >= GRID) return d.f32(2);
    const word = shown.$[d.u32(at.y) * GRID + d.u32(at.x)];
    if ((word & WET) !== 0) return d.f32(SHOWN.wet);
    if ((word & CLEARED) !== 0) return d.f32(SHOWN.cleared);
    if ((word & BURNT) !== 0) return d.f32(SHOWN.burnt);
    const burning = (word >>> 8) & 0xff;
    if (burning === 0) return d.f32(2);
    return std.select(d.f32(SHOWN.burnt), d.f32(SHOWN.burning), burning <= hotStepsOf(word));
  };
  return { uniform, cells, scorched };
}

export type Grid = ReturnType<typeof grid>;

export interface Needs {
  readonly view: cameras.CustomCamera;
  /** The water over a world column's ground in the water's window, on the GPU. */
  readonly wetAt: (column: d.v2i) => number;
  /** Fills the land again from `x0, z0` up to `x1, z1`, where the fire changed it. */
  readonly scorch: (x0: number, z0: number, x1: number, z1: number) => void;
  /** Lays shapes of cells into the world, as a crater is. */
  readonly stamp: (shapes: readonly Shape[]) => void;
  /** The ground's top at a column, or undefined before it is known. */
  readonly groundAt: (x: number, z: number) => number | undefined;
  /** The kind on top of a column as the player and the town left it, or undefined where it is not known. */
  readonly topAt?: (x: number, z: number) => number | undefined;
  /** How far the night has come, from 0 by day to 1, whose damp slows the fire. */
  readonly night?: () => number;
  readonly tell?: (words: string) => void;
}

/** A house standing in the fire's way: its walls' cells, highest first, and how many of them have burnt. */
interface House {
  readonly min: readonly [number, number, number];
  readonly size: readonly [number, number, number];
  /** Its wood and thatch, the cells that burn, as offsets in its box, roof first. */
  readonly burns: number[];
  gone: number;
  /** When it caught, in the fire's seconds, or Infinity. */
  caught: number;
}

/** A house's footprint, along and across its row, its walls' height and its roof's. */
const HOME = { along: 7, across: 6, walls: 4, roof: 3, apart: 11 } as const;
/** A house burns from roof to footing over this many of the fire's seconds once it catches. */
const HOUSE_BURNS = 45;

/** Creates the fire over the scene's grid. Nothing burns until `ignite`. */
export function create(root: TgpuRoot, { uniform, cells }: Grid, { view, wetAt, scorch, stamp, groundAt, topAt, night, tell }: Needs) {
  const sites = root.createBuffer(d.arrayOf(Site, GRID * GRID)).$usage('storage');
  /** A bit for each cell whose land was laid bare since the land was made: a path, a dug strip, a crater. */
  const bareBits = root.createBuffer(d.arrayOf(d.u32, (GRID * GRID) / 32)).$usage('storage');
  const bare = bareBits.as('readonly');
  const next = root.createBuffer(d.arrayOf(d.u32, GRID * GRID)).$usage('storage');
  const counts = root.createBuffer(d.arrayOf(d.atomic(d.u32), COUNTED)).$usage('storage');
  /** Each tile's burning this frame: its weight, and its cells' x, z and top so weighted, which smoke rises from. */
  const plumes = root.createBuffer(d.arrayOf(d.atomic(d.u32), TILES * TILES * 4 + 5)).$usage('storage');
  const plumed = plumes.as('mutable');
  /** The steps run, counted on the GPU, which seed each one and date the tiles it changes. */
  const stepped = root.createBuffer(d.u32).$usage('storage');
  const steps$ = stepped.as('mutable');
  const stepsShown = stepped.as('readonly');
  const cell = cells.as('mutable');
  const after = next.as('mutable');
  const site = sites.as('mutable');
  const counted = counts.as('mutable');
  const shownCells = cells.as('readonly');
  const readSites = sites.as('readonly');

  const flames = particles.create(root, view, {
    label: 'fire flames',
    capacity: 16384,
    step: 1 / 60,
    place: (particle, corner) => {
      'use gpu';
      const shrunk = particles.Particle(particle);
      shrunk.size = particle.size * (1 - (0.75 * particle.age) / particle.life);
      return particles.facing(shrunk, corner);
    },
    shade: (particle, local) => {
      'use gpu';
      // A square tongue, hotter at its heart and at its start: blocky, with no soft halo
      const edge = std.max(std.abs(local.x), std.abs(local.y));
      const young = 1 - particle.age / particle.life;
      const hot = std.mix(d.vec3f(1, 0.55, 0.3), d.vec3f(1, 1, 0.75), (1 - edge) * young);
      return d.vec4f(particle.color.xyz * hot * (0.55 + 0.45 * young), 0);
    },
    settings: { gravity: [0, 2, 0], drag: 0.6 },
  });
  const embers = particles.create(root, view, {
    label: 'fire embers',
    capacity: 4096,
    step: 1 / 60,
    shade: (particle, local) => {
      'use gpu';
      const life = std.sin((particle.age / particle.life) * 3.1416);
      const flicker = 0.6 + 0.4 * std.sin(particle.age * 9 + particle.seed * 50);
      return particles.glowingDisc(particle, local) * (life * flicker);
    },
    settings: { gravity: [0, -0.6, 0], drag: 0.25 },
  });
  const coals = particles.create(root, view, {
    label: 'fire coals',
    capacity: 8192,
    step: 1 / 60,
    shade: (particle, local) => {
      'use gpu';
      // A square coal lying in the ash, glowing up and dying as it cools
      const edge = std.max(std.abs(local.x), std.abs(local.y));
      const life = std.sin((particle.age / particle.life) * 3.1416);
      return d.vec4f(particle.color.xyz * life * (1 - edge * 0.6), 0);
    },
    settings: { gravity: [0, 0, 0], drag: 0 },
  });
  const billows = billowsOf.create(root);
  const smoke = particles.create(root, view, {
    label: 'fire smoke',
    capacity: 8192,
    step: 1 / 60,
    blend: 'over',
    update: (particle, dt) => {
      'use gpu';
      // Its rise cools, slowly and then fast, as it joins the wind aloft: the column leans and caps
      const moved = particles.Particle(particle);
      const spent = std.smoothstep(PLUME.tops[0], PLUME.tops[1], particle.age / particle.life);
      const rise = particle.velocity.y * std.exp(-dt * (PLUME.cools + PLUME.caps * spent));
      const drift = std.mix(particle.velocity.xz, d.vec2f(WIND[0], WIND[1]) * PLUME.aloft, std.saturate(dt * PLUME.joins * std.mix(0.3, 1, spent)));
      // The head's spent puffs roll out over the column's top, each its own way
      const way = particle.seed * 6.2832;
      const heaped = d.vec2f(std.cos(way), std.sin(way)) * (PLUME.heaps * spent * std.select(d.f32(0), 1, particle.color.w > 0.5));
      moved.velocity = d.vec3f(drift.x, rise, drift.y);
      moved.position = particle.position + d.vec3f(heaped.x, 0, heaped.y) * dt;
      return moved;
    },
    place: (particle, corner) => {
      'use gpu';
      const head = particle.color.w > 0.5;
      const t = particle.age / particle.life;
      const grown = particles.Particle(particle);
      grown.size = particle.size * (1 + (std.select(d.f32(SMOKE.swells), HEAD.swells, head) - 1) * std.sqrt(t));
      return particles.facing(grown, corner);
    },
    shade: (particle, local) => {
      'use gpu';
      const t = particle.age / particle.life;
      const head = particle.color.w > 0.5;
      const thins = std.smoothstep(0, 3, particle.age) * (1 - std.smoothstep(0.75, 1, t));
      // A ball of lumps: its billows round its edge, and fray it into holes as it thins
      const lumps = billows.lumps(local, particle.seed * 7.3, 0.6 * (1 - thins), std.select(d.f32(1.3), PLUME.fine, head));
      if (lumps.density <= 0.002) {
        std.discard();
      }
      const near = std.smoothstep(0.6, 1.5, std.distance(particle.position, cameras.current.$.position) / std.max(particle.size, 1e-3));
      const alpha = particle.color.w * lumps.density * 0.9 * thins * near * (0.75 + 0.25 * particle.seed);
      // Sooty and dark low down, pale where it climbs into the sun
      const pale = std.smoothstep(PLUME.pales[0], PLUME.pales[1], t) * std.select(d.f32(0.55), 1, head);
      const albedo = std.mix(d.vec3f(PLUME.low[0], PLUME.low[1], PLUME.low[2]), d.vec3f(PLUME.high[0], PLUME.high[1], PLUME.high[2]), pale);
      // Round towards the eye, bumped by its billows, and in the cap turned up and out
      const camera = cameras.current.$;
      const toEye = std.cross(camera.right, camera.up);
      const across = std.min(std.length(local), 1);
      const ball = camera.right * local.x + camera.up * local.y + toEye * std.sqrt(1 - across * across);
      const capped = std.smoothstep(PLUME.tops[0], PLUME.tops[1], t) * std.select(d.f32(0), 1, head);
      const normal = std.normalize(ball + d.vec3f(0, 0.6 * capped, 0) - camera.right * lumps.slope.x - camera.up * lumps.slope.y);
      // The sun unshadowed, and the sky: a shadowed sun costs too much over this many layers
      const air = shading.settings();
      const sunward = std.saturate((std.dot(normal, shading.towardsSun()) + PLUME.wraps) / (1 + PLUME.wraps));
      const hollow = 1 - PLUME.hollows * std.saturate(0.5 - lumps.billow);
      const light = air.sunColor * (air.sunIntensity * std.mix(0.3, 0.5, pale) * sunward) + environment.irradiance(normal) * (0.6 * hollow);
      // Lit from under by the fire while it is low
      const under = d.vec3f(1.6, 0.55, 0.12) * (1 - std.smoothstep(0, 6, particle.age)) * 0.6 * std.saturate(0.5 - normal.y);
      return d.vec4f(albedo * (light + under) * alpha, alpha);
    },
    settings: { gravity: [0, 0, 0], drag: 0 },
  });
  const systems = [flames, embers, coals, smoke];

  const index = (at: d.v2u) => {
    'use gpu';
    return at.y * GRID + at.x;
  };
  /** A cell's centre column in the world. */
  const columnOf = (at: d.v2u) => {
    'use gpu';
    return uniform.$.origin + (d.vec2f(at) + 0.5) * CELL;
  };
  /** Which house a column stands in, or `HOUSES`. */
  const houseOf = (xz: d.v2f) => {
    'use gpu';
    let found = d.u32(HOUSES);
    for (let n = d.u32(0); n < uniform.$.houses; n++) {
      const home = uniform.$.homes[n];
      if (xz.x >= home.x && xz.y >= home.y && xz.x < home.z && xz.y < home.w) found = n;
    }
    return found;
  };

  /** Reads each cell's ground, fuel and fuel's top from the land as it was generated, and lights the strike's rim. */
  const lay = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= GRID || id.y >= GRID) return;
      const at = id.xy;
      if (index(at) < COUNTED) std.atomicStore(counted.$[index(at)], 0);
      if (index(at) === 0) steps$.$ = 1;
      const xz = columnOf(at);
      const column = columnAt(d.vec2i(std.floor(xz)), d.i32(CELL), d.vec4f(2, 0, 0, 0));
      const kind = (column.column >>> KIND_SHIFT) & KIND_MASK;
      const height = d.f32(column.column & HEIGHT_MASK);
      const canopy = std.unpack4x8unorm(column.look).w;
      let fuel = d.f32(0);
      if (column.still === 0 && (kind === Kind.grass || kind === Kind.basalt)) fuel = FUEL.grass + FUEL.canopy * canopy;
      let top = height + 0.5 + std.select(d.f32(0), 6 + 12 * canopy, canopy > 0.12);
      let word = d.u32(std.min(fuel, 255));
      const home = houseOf(xz);
      if (home < HOUSES) {
        word = 255 | HOUSE;
        top = uniform.$.roofs[home].x;
      }
      // The strike's rim burns from the first step; the crater inside it has nothing left to burn
      const out = std.distance(xz, uniform.$.strike);
      if (out < STRIKE.rim[0]) word = 0;
      else if (out < STRIKE.rim[1] && (word & 0xff) > 0) word = word | (1 << 8);
      site.$[index(at)] = d.vec2f(height, top);
      cell.$[index(at)] = word;
    }),
  }).$name('fire lay');

  /** Clears the fuel of the columns the scene cleared since the last step: a crater, a lane. */
  const clear = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= GRID || id.y >= GRID) return;
      const xz = columnOf(id.xy);
      for (let n = d.u32(0); n < uniform.$.clearings; n++) {
        const clearing = uniform.$.cleared[n];
        const away = std.distance(xz, clearing.xy);
        const word = cell.$[index(id.xy)];
        if (away < clearing.z) cell.$[index(id.xy)] = CLEARED;
        // The blast round a crater snuffs what burns there
        else if (away < clearing.w && ((word >>> 8) & 0xff) > 0 && (word & (BURNT | WET | CLEARED)) === 0) cell.$[index(id.xy)] = (word & d.u32(0xff | HOUSE)) | BURNT;
      }
    }),
  }).$name('fire clear');

  /** Clears the cells whose land was laid bare, putting out what burns there; houses burn as houses. */
  const strip = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= GRID || id.y >= GRID) return;
      const i = index(id.xy);
      if ((bare.$[i >>> 5] & (d.u32(1) << (i & 31))) === 0) return;
      const word = cell.$[i];
      if ((word & (HOUSE | BURNT | CLEARED)) === 0) cell.$[i] = CLEARED;
    }),
  }).$name('fire strip');

  /** Makes the cells under each house a house's, its roof the top its flames rise from, unless it burnt. */
  const home = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= GRID || id.y >= GRID) return;
      const i = index(id.xy);
      // The houses were told again, in a new order: each one's catching counts afresh
      if (i < HOUSES) std.atomicStore(counted.$[TILES * TILES + i], 0);
      const found = houseOf(columnOf(id.xy));
      const word = cell.$[i];
      if (found >= HOUSES || (word & (HOUSE | BURNT)) !== 0) return;
      cell.$[i] = 255 | HOUSE | (word & d.u32(0xff00));
      site.$[i] = d.vec2f(site.$[i].x, uniform.$.roofs[found].x);
    }),
  }).$name('fire home');

  /** Whether fire may pass through a cell: it has fuel, and is not burnt out, wet or cleared. */
  const openOf = (word: number) => {
    'use gpu';
    return (word & 0xff) > 0 && (word & (BURNT | WET | CLEARED)) === 0;
  };

  /**
   * One step of the fire into `next`: hot cells burn down to smoulders and out, and each unburnt
   * cell gathers heat from its hottest burning neighbour until it lights.
   */
  const spread = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= GRID || id.y >= GRID) return;
      const at = id.xy;
      const i = index(at);
      const word = cell.$[i];
      const step = steps$.$;
      const xz = columnOf(at);
      const burning = (word >>> 8) & 0xff;
      const tile = std.intdiv(at.y, TILED) * TILES + std.intdiv(at.x, TILED);
      if (!openOf(word)) {
        // A burnt cell's coals cool, a count every few steps
        const cooled = (word >>> 8) & 0xff;
        if ((word & BURNT) !== 0 && cooled < 255 && step % COALS.every === 0) after.$[i] = (word & d.u32(0xffff00ff)) | ((cooled + 1) << 8);
        else after.$[i] = word;
        return;
      }
      // Water that reaches a cell wets it for good, and puts it out
      if (wetAt(d.vec2i(std.floor(xz))) > SOAKED) {
        std.atomicMax(counted.$[tile], step);
        after.$[i] = (word & d.u32(0xff | HOUSE)) | WET;
        return;
      }
      if (burning > 0) {
        const aged = burning + 1;
        if (aged >= outStepsOf(word)) {
          after.$[i] = (word & d.u32(0xff | HOUSE)) | BURNT;
          std.atomicAdd(counted.$[TILES * TILES + HOUSES + 1], 1);
          return;
        }
        // The land shows its crowns lost once it stops burning hot
        if (aged === hotStepsOf(word) + 1) std.atomicMax(counted.$[tile], step);
        after.$[i] = (word & d.u32(0xffff00ff)) | (aged << 8);
        if ((word & HOUSE) !== 0 && aged <= hotStepsOf(word)) {
          const home = houseOf(xz);
          if (home < HOUSES) std.atomicMax(counted.$[TILES * TILES + home], step);
        }
        return;
      }
      // The hottest way in: from a neighbour burning hot, by its fire's rate, the wind along the way and the rise up to here
      const here = site.$[i].x;
      const wind = std.normalize(uniform.$.wind);
      const gust = uniform.$.gust;
      let heat = d.f32(0);
      for (let dz = -CROWN.spots; dz <= CROWN.spots; dz++) {
        for (let dx = -CROWN.spots; dx <= CROWN.spots; dx++) {
          const far2 = dx * dx + dz * dz;
          if (far2 === 0 || far2 > CROWN.spots * CROWN.spots) continue;
          const there = d.vec2i(at) + d.vec2i(dx, dz);
          if (there.x < 0 || there.y < 0 || there.x >= GRID || there.y >= GRID) continue;
          const j = index(d.vec2u(there));
          const neighbour = cell.$[j];
          const lit = (neighbour >>> 8) & 0xff;
          const smouldering = lit > hotStepsOf(neighbour);
          if (lit === 0 || !openOf(neighbour) || (smouldering && far2 > 1)) continue;
          // A grass fire heats only the cells beside it; a crown fire's embers fly over what lies between
          const crowned = crownOf(neighbour);
          if (!crowned && (far2 > 2 || (far2 === 2 && !openOf(cell.$[index(d.vec2u(d.vec2i(at) + d.vec2i(dx, 0)))]) && !openOf(cell.$[index(d.vec2u(d.vec2i(at) + d.vec2i(0, dz)))])))) continue;
          const way = d.vec2f(d.f32(-dx), d.f32(-dz));
          const run = std.length(way) * CELL;
          const along = LATUS / (1 - ECCENTRIC * std.dot(std.normalize(way), wind));
          const blown = std.mix(1, along, std.min(gust, 1)) * std.max(gust, 1);
          const rise = (here - site.$[j].x) / run;
          const grade = std.clamp(1 + SPREAD.grade * rise * std.select(d.f32(SPREAD.falls), 1, rise > 0), SPREAD.grades[0], SPREAD.grades[1]);
          const strength = std.select(d.f32(1), SPREAD.smoulders, smouldering);
          heat = std.max(heat, (std.select(d.f32(GRASS.rate), CROWN.rate, crowned) * blown * grade * strength) / run);
        }
      }
      const held = d.f32(word >>> HEAT_SHIFT) / HEAT;
      if (heat === 0) {
        after.$[i] = word & d.u32((1 << HEAT_SHIFT) - 1);
        return;
      }
      const fuel = std.select(d.f32(1), SPREAD.roof, (word & HOUSE) !== 0);
      const gathered = std.max(held - uniform.$.dt * SPREAD.cools, 0) + uniform.$.dt * uniform.$.damp * fuel * heat;
      randf.seed2(std.floor(xz) * 0.0137);
      const patch = perlin2d.sample(xz / PATCHES + 3.1) * 0.7 + perlin2d.sample(xz / (PATCHES * 0.35) + 8.4) * 0.3;
      const gate = std.mix(SPREAD.gate[0], SPREAD.gate[1], randf.sample()) * (1 + PATCHY * patch);
      if (gathered >= gate) {
        after.$[i] = (word & d.u32(0xff | HOUSE)) | (1 << 8);
        std.atomicMax(counted.$[tile], step);
        std.atomicAdd(counted.$[TILES * TILES + HOUSES], 1);
        return;
      }
      after.$[i] = (word & d.u32((1 << HEAT_SHIFT) - 1)) | (d.u32(gathered * HEAT) << HEAT_SHIFT);
    }),
  }).$name('fire spread');
  /** Takes the step's cells as the fire's. */
  const commit = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= GRID || id.y >= GRID) return;
      const i = index(id.xy);
      cell.$[i] = after.$[i];
      if (i === 0) steps$.$ = steps$.$ + 1;
    }),
  }).$name('fire commit');

  /** A burning cell's strength, from its burning time and fuel, and where it gives off from: the top of its fuel. */
  const burningAt = (at: d.v2u) => {
    'use gpu';
    const word = shownCells.$[index(at)];
    const burning = (word >>> 8) & 0xff;
    if (burning === 0 || (word & (BURNT | WET | CLEARED)) !== 0) return d.vec4f();
    const xz = columnOf(at);
    const hot = d.f32(hotStepsOf(word));
    const flash = 1 - std.smoothstep(0, 8, d.f32(burning));
    const strength = std.select(0.12, 0.55 + 0.25 * (1 - d.f32(burning) / hot) + 0.4 * flash, d.f32(burning) <= hot) * (0.5 + 0.5 * canopyOf(word));
    return d.vec4f(xz.x, readSites.$[index(at)].y, xz.y, strength);
  };
  const seeded = (at: d.v2u, salt: number) => {
    'use gpu';
    randf.seed3(d.vec3f(d.f32(at.x) + salt, d.f32(at.y), d.f32(stepsShown.$ % 65536) * 0.618 + uniform.$.frame));
  };
  /** Flames and embers from each burning cell, over the real seconds since the last frame. */
  const flare = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= GRID || id.y >= GRID) return;
      const burning = burningAt(id.xy);
      const strength = burning.w;
      if (strength <= 0) return;
      seeded(id.xy, 0.37);
      const top = burning.xyz;
      const wind = d.vec3f(uniform.$.wind.x, 0, uniform.$.wind.y);
      // A grass fire's flames are low and short
      const tall = std.select(FLAMES.grass, 1, crownOf(shownCells.$[index(id.xy)]));
      if (strength > 0.2 && randf.sample() < FLAMES.rate * uniform.$.real * strength) {
        const off = d.vec3f(randf.sample() - 0.5, randf.sample() * 0.6 - 0.4, randf.sample() - 0.5) * CELL;
        flames.emit(
          particles.Particle({
            position: top + off,
            age: 0,
            velocity: d.vec3f(0, FLAMES.rise * tall * (0.6 + 0.8 * randf.sample()), 0) + wind * 0.8,
            life: std.mix(FLAMES.life[0], FLAMES.life[1], randf.sample()) * std.sqrt(tall),
            color: d.vec4f(d.vec3f(FLAMES.color[0], FLAMES.color[1], FLAMES.color[2]) * (0.6 + 0.6 * randf.sample()), 1),
            size: std.mix(FLAMES.size[0], FLAMES.size[1], randf.sample()) * (0.6 + 0.4 * strength) * tall,
            seed: randf.sample(),
          }),
        );
      }
      if (randf.sample() < EMBERS.rate * uniform.$.real * strength) {
        embers.emit(
          particles.Particle({
            position: top + d.vec3f(0, 1, 0),
            age: 0,
            velocity: d.vec3f(randf.sample() - 0.5, 0, randf.sample() - 0.5) * 4 + d.vec3f(0, EMBERS.rise * (0.6 + 0.8 * randf.sample()), 0) + wind * EMBERS.drift,
            life: std.mix(EMBERS.life[0], EMBERS.life[1], randf.sample()),
            color: d.vec4f(EMBERS.color[0], EMBERS.color[1], EMBERS.color[2], 1),
            size: EMBERS.size,
            seed: randf.sample(),
          }),
        );
      }
    }),
  }).$name('fire flare');
  /** Gathers where each tile burns this frame, for its smoke. */
  const fume = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= GRID || id.y >= GRID) return;
      const word = shownCells.$[index(id.xy)];
      if ((word & BURNT) !== 0) {
        // Coals glow in the scar while it is fresh
        const cooled = d.f32((word >>> 8) & 0xff) / COALS.last;
        if (cooled >= 1) return;
        // A few of the burnt trees' stumps smoulder on for the first part of it
        randf.seed2(d.vec2f(id.xy) * 0.37 + 5.1);
        const stump = randf.sample() < STUMPS.share && canopyOf(word) > 0.3 && cooled < STUMPS.until;
        seeded(id.xy, 0.53);
        const rate = COALS.rate * (1 - cooled) * (1 - cooled) + std.select(d.f32(0), STUMPS.rate, stump);
        if (randf.sample() >= rate * uniform.$.real) return;
        const xz = columnOf(id.xy) + (d.vec2f(randf.sample(), randf.sample()) - 0.5) * std.select(d.f32(CELL), 1, stump);
        const lift = std.select(d.f32(1.1), STUMPS.high[0] + (STUMPS.high[1] - STUMPS.high[0]) * randf.sample(), stump);
        coals.emit(
          particles.Particle({
            position: d.vec3f(xz.x, readSites.$[index(id.xy)].x + lift, xz.y),
            age: 0,
            velocity: d.vec3f(0, 0.15, 0),
            life: std.mix(COALS.life[0], COALS.life[1], randf.sample()),
            color: d.vec4f(d.vec3f(COALS.color[0], COALS.color[1], COALS.color[2]) * (0.5 + randf.sample()), 1),
            size: std.mix(COALS.size[0], COALS.size[1], randf.sample()),
            seed: randf.sample(),
          }),
        );
        return;
      }
      const burning = burningAt(id.xy);
      // Smoke rises from the hot cells; a smouldering one adds none to the column
      if (burning.w <= 0.2) return;
      const weight = d.u32(burning.w * 8 + 0.5);
      const tile = (std.intdiv(id.y, TILED) * TILES + std.intdiv(id.x, TILED)) * 4;
      std.atomicAdd(plumed.$[tile], weight);
      std.atomicAdd(plumed.$[tile + 1], id.x * weight);
      std.atomicAdd(plumed.$[tile + 2], id.y * weight);
      std.atomicAdd(plumed.$[tile + 3], d.u32(burning.y) * weight);
      // The head: weighted by how far downwind of the strike a cell burns
      const along = std.max(0, std.dot(d.vec2f(burning.x, burning.z) - uniform.$.strike, std.normalize(uniform.$.wind)) / HEAD.ahead);
      const leads = d.u32(burning.w * 4 + 0.5) * d.u32(1 + along * along);
      const head = d.u32(TILES * TILES * 4);
      std.atomicAdd(plumed.$[head], leads);
      std.atomicAdd(plumed.$[head + 1], id.x * leads);
      std.atomicAdd(plumed.$[head + 2], id.y * leads);
      std.atomicAdd(plumed.$[head + 3], d.u32(burning.y) * leads);
      std.atomicAdd(plumed.$[head + 4], 1);
    }),
  }).$name('fire fume');
  /** The head's column: big, long-lived puffs from where the front burns hottest downwind. */
  const headColumn = () => {
    'use gpu';
    const head = d.u32(TILES * TILES * 4);
    const weight = d.f32(std.atomicLoad(plumed.$[head]));
    const hot = d.f32(std.atomicLoad(plumed.$[head + 4]));
    if (weight <= 0) return;
    const mean = d.vec3f(d.f32(std.atomicLoad(plumed.$[head + 1])), d.f32(std.atomicLoad(plumed.$[head + 3])), d.f32(std.atomicLoad(plumed.$[head + 2]))) / weight;
    for (let n = d.u32(0); n < 5; n++) std.atomicStore(plumed.$[head + n], 0);
    randf.seed3(d.vec3f(0.29, 0.83, d.f32(stepsShown.$ % 65536) * 0.618 + uniform.$.frame));
    const wind = d.vec3f(uniform.$.wind.x, 0, uniform.$.wind.y);
    const owed = HEAD.rate * std.saturate(hot / HEAD.full) * uniform.$.real;
    for (let n = 0; n < 2; n++) {
      if (randf.sample() >= owed - d.f32(n)) break;
      const at = uniform.$.origin + (mean.xz + 0.5) * CELL + (d.vec2f(randf.sample(), randf.sample()) - 0.5) * HEAD.base;
      smoke.emit(
        particles.Particle({
          position: d.vec3f(at.x, mean.y + 6, at.y),
          age: 0,
          velocity: d.vec3f(0, HEAD.rise * (0.85 + 0.3 * randf.sample()), 0) + wind * HEAD.drift * (0.8 + 0.4 * randf.sample()),
          life: std.mix(HEAD.life[0], HEAD.life[1], randf.sample()),
          color: d.vec4f(1, 1, 1, 1),
          size: std.mix(HEAD.size[0], HEAD.size[1], randf.sample()),
          seed: randf.sample(),
        }),
      );
    }
  };
  /** Smoke from each tile that burns, from where it burns most, which rises in a column leaning and bending downwind. */
  const plume = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= TILES || id.y >= TILES) return;
      if (id.x === 0 && id.y === 0) headColumn();
      const tile = (id.y * TILES + id.x) * 4;
      const weight = d.f32(std.atomicLoad(plumed.$[tile]));
      if (weight <= 0) return;
      const mean = d.vec3f(d.f32(std.atomicLoad(plumed.$[tile + 1])), d.f32(std.atomicLoad(plumed.$[tile + 3])), d.f32(std.atomicLoad(plumed.$[tile + 2]))) / weight;
      for (let n = d.u32(0); n < 4; n++) std.atomicStore(plumed.$[tile + n], 0);
      randf.seed3(d.vec3f(d.f32(id.x) + 0.71, d.f32(id.y), d.f32(stepsShown.$ % 65536) * 0.618 + uniform.$.frame));
      const wind = d.vec3f(uniform.$.wind.x, 0, uniform.$.wind.y);
      const owed = SMOKE.rate * std.sqrt(weight / 8) * uniform.$.real;
      for (let n = 0; n < SMOKE.most; n++) {
        if (randf.sample() >= owed - d.f32(n)) break;
        const spread = (d.vec2f(randf.sample(), randf.sample()) - 0.5) * (TILED * CELL * 0.4);
        const at = uniform.$.origin + (mean.xz + 0.5) * CELL + spread;
        smoke.emit(
          particles.Particle({
            position: d.vec3f(at.x, mean.y + 3, at.y),
            age: 0,
            velocity: d.vec3f(0, SMOKE.rise * (0.8 + 0.4 * randf.sample()), 0) + wind * SMOKE.drift * (0.8 + 0.4 * randf.sample()),
            life: std.mix(SMOKE.life[0], SMOKE.life[1], randf.sample()),
            color: d.vec4f(1, 1, 1, SMOKE.thin),
            size: std.mix(SMOKE.size[0], SMOKE.size[1], randf.sample()),
            seed: randf.sample(),
          }),
        );
      }
    }),
  }).$name('fire plume');

  const probe = readback.create(root, counts, { bytes: true, decode: (bytes) => new Uint32Array(bytes.slice(0)), hz: 4 });

  let burning = false;
  let steps = 0;
  /** The fire's own seconds owed to steps, its seconds run, and how fast it runs. */
  let owed = 0;
  let fireTime = 0;
  let speed = 1;
  let laying = false;
  const pendingClear: [number, number, number, number][] = [];
  let smoky = true;
  let unsmoked = false;
  /** The land cleared since the last frame, which shows bare once the fire has cleared it. */
  let clearedLand: [number, number, number, number][] = [];
  let clearedShown: [number, number, number, number][] = [];
  const sim = clock.fixedStep({ step: 1 / 60 });
  let framed = 0;
  let origin: [number, number] = [0, 0];
  /** Where the star struck. */
  let struck: [number, number] = [0, 0];
  /** The last step the land was filled again for, and the seconds until it fills again. */
  let refilledFor = 0;
  let refillIn = 0;
  let houses: House[] = [];
  /** Readbacks still to pass over since the houses were told again. */
  let rehomed = 0;
  let lit = 0;
  let out = 0;
  /** Whether the houses changed since their cells were laid. */
  let homed = false;
  /**
   * The columns the player and the town laid bare or covered, by chunk of `BARE` a side, kept from
   * before any fire so a fire finds the paths and breaks already there: 1 bare, 2 fuel again.
   */
  const laidBare = new Map<number, Uint8Array>();
  /** The land changed since the last frame, waiting to be read: x0, z0, x1, z1. */
  let changed: [number, number, number, number][] = [];
  /** The grid's bits of bare cells, and whether they changed since the GPU last took them. */
  const bareWords = new Uint32Array((GRID * GRID) / 32);
  let bared = false;

  const write = () =>
    uniform.patch({
      origin: d.vec2f(origin[0], origin[1]),
      burns: burning ? 1 : 0,
      dt: STEP,
      houses: houses.length,
      homes: none(HOUSES).map((zero, n) => {
        const house = houses[n];
        return house ? d.vec4f(house.min[0], house.min[2], house.min[0] + house.size[0], house.min[2] + house.size[2]) : zero;
      }),
      roofs: none(HOUSES).map((zero, n) => (houses[n] ? d.vec4f(houses[n]!.min[1] + houses[n]!.size[1], 0, 0, 0) : zero)),
    });

  const bareKey = (cx: number, cz: number) => (cx + 4096) * 8192 + (cz + 4096);
  /** Marks a world column bare, or fuel again, in the record and, inside the grid, its cell's bit. */
  function markBare(x: number, z: number, kind: number) {
    const [cx, cz] = [Math.floor(x / BARE), Math.floor(z / BARE)];
    let chunk = laidBare.get(bareKey(cx, cz));
    if (!chunk) laidBare.set(bareKey(cx, cz), (chunk = new Uint8Array(BARE * BARE)));
    const isBare = !burns(kind);
    chunk[(x - cx * BARE) + BARE * (z - cz * BARE)] = isBare ? 1 : 2;
    if (burning && isBare) bareCell(x, z);
  }
  function bareCell(x: number, z: number) {
    const [gx, gz] = [Math.floor((x - origin[0]) / CELL), Math.floor((z - origin[1]) / CELL)];
    if (gx < 0 || gz < 0 || gx >= GRID || gz >= GRID) return;
    const i = gz * GRID + gx;
    bareWords[i >> 5]! |= 1 << (i & 31);
    bared = true;
  }
  /** Reads the columns the land changed in since the last frame. */
  function readChanged() {
    if (!topAt) return;
    for (const [x0, z0, x1, z1] of changed) {
      for (let z = Math.floor(z0); z < Math.ceil(z1); z++) {
        for (let x = Math.floor(x0); x < Math.ceil(x1); x++) {
          const kind = topAt(x, z);
          if (kind !== undefined) markBare(x, z, kind);
        }
      }
    }
    changed = [];
  }
  /** Lays the record's bare columns into a new fire's grid. */
  function bareGrid() {
    bareWords.fill(0);
    const [x1, z1] = [origin[0] + WIDE, origin[1] + WIDE];
    for (const [key, chunk] of laidBare) {
      const [cx, cz] = [Math.floor(key / 8192) - 4096, (key % 8192) - 4096];
      if ((cx + 1) * BARE <= origin[0] || (cz + 1) * BARE <= origin[1] || cx * BARE >= x1 || cz * BARE >= z1) continue;
      chunk.forEach((state, n) => {
        if (state === 1) bareCell(cx * BARE + (n % BARE), cz * BARE + Math.floor(n / BARE));
      });
    }
    bared = true;
  }
  /** The wind's strength at a second of the fire's own. */
  const gustAt = (t: number) =>
    Math.min(GUSTS.most, Math.max(GUSTS.least, GUSTS.mean + GUSTS.sizes[0] * Math.sin((t * 2 * Math.PI) / GUSTS.swells[0]) + GUSTS.sizes[1] * Math.sin((t * 2 * Math.PI) / GUSTS.swells[1] + 1.3)));

  /** Burns down the houses that caught, roof first, a few cells at a time. */
  function burnHouses() {
    for (const house of houses) {
      if (house.caught === Infinity) continue;
      const due = Math.min(house.burns.length, Math.floor(((fireTime - house.caught) / HOUSE_BURNS) * house.burns.length));
      if (due <= house.gone) continue;
      const bits = new Uint32Array(Math.ceil((house.size[0] * house.size[1] * house.size[2]) / 32));
      for (const offset of house.burns.slice(house.gone, due)) bits[offset >> 5]! |= 1 << (offset & 31);
      house.gone = due;
      stamp([{ min: house.min, size: house.size, kind: Kind.air, mode: Mode.all, bits }]);
    }
  }

  return {
    drawings: systems.map((system) => system.drawing),

    /** Whether the fire runs `FAST` times faster. */
    get fast() {
      return speed > 1;
    },
    set fast(on: boolean) {
      speed = on ? FAST : 1;
    },

    /** Whether the fire gives off smoke; off, its puffs go at the next frame, for timing what they cost. */
    get smoke() {
      return smoky;
    },
    set smoke(on: boolean) {
      if (smoky && !on) unsmoked = true;
      smoky = on;
    },

    /** Whether a fire burns. */
    get burning() {
      return burning;
    },

    /** Lights the woods round a star's strike at `at`, if no fire burns already. Says whether it lit. */
    ignite(at: readonly number[]) {
      if (burning) return false;
      const wind = Math.hypot(WIND[0], WIND[1]);
      origin = [Math.floor(at[0]! - WIDE / 2 + (WIND[0] / wind) * WIDE * AHEAD), Math.floor(at[2]! - WIDE / 2 + (WIND[1] / wind) * WIDE * AHEAD)];
      burning = true;
      laying = true;
      steps = 1;
      fireTime = 0;
      refilledFor = 0;
      struck = [at[0]!, at[2]!];
      uniform.patch({ strike: d.vec2f(at[0]!, at[2]!) });
      write();
      readChanged();
      bareGrid();
      homed = true;
      tell?.('The woods are burning');
      return true;
    },

    /** Clears the fuel within `radius` of a column, as a crater or a lane does, and puts out what burns within `snuff`. */
    clear(at: readonly number[], radius: number, snuff = radius) {
      if (!burning) return;
      pendingClear.push([at[0]!, at[2]!, radius, snuff]);
      clearedLand.push([at[0]! - radius, at[2]! - radius, at[0]! + radius, at[2]! + radius]);
    },

    /**
     * Raises a row of houses, plank walls on a stone footing under a thatch roof, starting at
     * column `x, z` and running along `along`: they burn as one wood with the fire's cells under
     * them, and their footings stay.
     */
    street(x: number, z: number, along: readonly [number, number], count = HOUSES) {
      const [ax, az] = along;
      const shapes: Shape[] = [];
      for (let n = 0; n < count && houses.length < HOUSES; n++) {
        const cx = Math.round(x + ax * HOME.apart * n);
        const cz = Math.round(z + az * HOME.apart * n);
        const wide = Math.abs(ax) >= Math.abs(az);
        const [sx, sz] = wide ? [HOME.along, HOME.across] : [HOME.across, HOME.along];
        let ground = -Infinity;
        for (let dz = 0; dz < sz; dz++) for (let dx = 0; dx < sx; dx++) ground = Math.max(ground, groundAt(cx + dx, cz + dz) ?? 0);
        const base = Math.floor(ground);
        const tall = 1 + HOME.walls + HOME.roof;
        const min = [cx, base, cz] as const;
        const size = [sx, tall, sz] as const;
        const words = Math.ceil((sx * tall * sz) / 32);
        const [stone, wood, thatch] = [new Uint32Array(words), new Uint32Array(words), new Uint32Array(words)];
        const burns: number[] = [];
        const mark = (bits: Uint32Array, x: number, y: number, z: number) => {
          const bit = stampIndex(x, y, z, sx, sz);
          bits[bit >> 5]! |= 1 << (bit & 31);
          return bit;
        };
        const roofs: number[] = [];
        const walls: number[] = [];
        for (let y = 0; y < tall; y++) {
          for (let dz = 0; dz < sz; dz++) {
            for (let dx = 0; dx < sx; dx++) {
              const rim = dx === 0 || dz === 0 || dx === sx - 1 || dz === sz - 1;
              if (y === 0) mark(stone, dx, y, dz);
              else if (y <= HOME.walls) {
                const door = !wide ? dz === 0 && dx === Math.floor(sx / 2) && y <= 2 : dx === Math.floor(sx / 2) && dz === 0 && y <= 2;
                const window = y === 2 && rim && (dx === 1 || dx === sx - 2) && (dz === 0 || dz === sz - 1);
                if (rim && !door && !window) walls.push(mark(wood, dx, y, dz));
              } else {
                // A stepped thatch gable over the length of the house
                const inset = y - HOME.walls - 1;
                const across = wide ? dz : dx;
                const span = wide ? sz : sx;
                if (across >= inset && across < span - inset) roofs.push(mark(thatch, dx, y, dz));
              }
            }
          }
        }
        burns.push(...roofs.reverse(), ...walls.reverse());
        shapes.push({ min, size, kind: Kind.stone, mode: Mode.all, bits: stone }, { min, size, kind: Kind.wood, mode: Mode.all, bits: wood }, { min, size, kind: Kind.rust, mode: Mode.all, bits: thatch });
        houses.push({ min, size, burns, gone: 0, caught: Infinity });
      }
      stamp(shapes);
      write();
    },

    /** Where the houses stand, their boxes, and whether each caught and how much of it burnt. */
    get houses() {
      return houses.map((house) => ({ min: house.min, size: house.size, caught: house.caught < Infinity, burnt: house.gone / house.burns.length }));
    },

    /**
     * Tells the fire of the houses standing, each its box, which burn as one wood from roof to
     * footing once they catch. Houses it knew keep how far they burnt; past `HOUSES` the rest stand.
     */
    homes(boxes: readonly { readonly min: readonly [number, number, number]; readonly size: readonly [number, number, number] }[]) {
      const known = new Map(houses.map((house) => [house.min.join(), house]));
      houses = boxes.slice(0, HOUSES).map(({ min, size }) => {
        const was = known.get(min.join());
        if (was && was.size.join() === size.join()) return was;
        const burns: number[] = [];
        for (let y = size[1] - 1; y >= 1; y--) for (let z = 0; z < size[2]; z++) for (let x = 0; x < size[0]; x++) burns.push(stampIndex(x, y, z, size[0], size[2]));
        return { min, size, burns, gone: 0, caught: Infinity };
      });
      write();
      homed = true;
      rehomed = READS_IN_FLIGHT;
    },

    /** Tells the fire the land changed from `x0, z0` up to `x1, z1`: it reads what lies on top there, bare or fuel. */
    edited(x0: number, z0: number, x1: number, z1: number) {
      changed.push([x0, z0, x1, z1]);
    },

    /** Advances the fire's clock and reads what the GPU last told of it: houses catching, the land to fill again. */
    update(dt: number) {
      readChanged();
      if (!burning) return;
      for (const box of clearedShown) scorch(...box);
      clearedShown = [];
      owed += dt * speed;
      const told = probe.take();
      if (told) {
        lit = told[TILES * TILES + HOUSES]!;
        out = told[TILES * TILES + HOUSES + 1]!;
        // A count read back from before the houses were told again belongs to the old order
        if (rehomed > 0) rehomed--;
        else
          houses.forEach((house, n) => {
            if (house.caught === Infinity && told[TILES * TILES + n]! > 0) house.caught = fireTime;
          });
        refillIn -= dt;
        if (refillIn <= 0) {
          refillIn = REFILLS[speed > 1 ? 1 : 0];
          let [x0, z0, x1, z1] = [TILES, TILES, -1, -1];
          let newest = refilledFor;
          for (let tz = 0; tz < TILES; tz++) {
            for (let tx = 0; tx < TILES; tx++) {
              const when = told[tz * TILES + tx]!;
              if (when <= refilledFor) continue;
              newest = Math.max(newest, when);
              [x0, z0, x1, z1] = [Math.min(x0, tx), Math.min(z0, tz), Math.max(x1, tx), Math.max(z1, tz)];
            }
          }
          if (x1 >= 0) {
            const span = TILED * CELL;
            scorch(origin[0] + x0 * span, origin[1] + z0 * span, origin[0] + (x1 + 1) * span, origin[1] + (z1 + 1) * span);
            refilledFor = newest;
          }
        }
      } else refillIn -= dt;
      burnHouses();
    },

    /** Records the fire's steps owed and its smoke, flames and embers. */
    record(frame: Frame) {
      if (unsmoked) smoke.clear(frame);
      unsmoked = false;
      const pass = frame.encoder.beginComputePass();
      if (smoky) billows.bake(pass);
      if (burning) {
        const groups = GRID / 8;
        if (laying) {
          lay.with(pass).dispatchWorkgroups(groups, groups);
          laying = false;
        }
        if (homed) {
          home.with(pass).dispatchWorkgroups(groups, groups);
          homed = false;
        }
        if (bared) {
          bareBits.write(bareWords);
          strip.with(pass).dispatchWorkgroups(groups, groups);
          bared = false;
        }
        if (pendingClear.length) {
          const batch = pendingClear.splice(0, CLEARINGS);
          uniform.patch({ clearings: batch.length, cleared: none(CLEARINGS).map((zero, n) => (batch[n] ? d.vec4f(batch[n]![0], batch[n]![1], batch[n]![2], batch[n]![3]) : zero)) });
          clear.with(pass).dispatchWorkgroups(groups, groups);
          clearedShown.push(...clearedLand);
          clearedLand = [];
        }
        for (let n = 0; owed >= STEP && n < 4; n++) {
          owed -= STEP;
          fireTime += STEP;
          steps++;
          spread.with(pass).dispatchWorkgroups(groups, groups);
          commit.with(pass).dispatchWorkgroups(groups, groups);
        }
        owed = Math.min(owed, STEP * 4);
        uniform.patch({ real: frame.dt, frame: ++framed % 4096, gust: gustAt(fireTime), damp: 1 - GUSTS.damp * (night?.() ?? 0) });
        flare.with(pass).dispatchWorkgroups(groups, groups);
        fume.with(pass).dispatchWorkgroups(groups, groups);
        if (smoky) plume.with(pass).dispatchWorkgroups(TILES / 8, TILES / 8);
      }
      const running = smoky ? systems : systems.filter((system) => system !== smoke);
      for (const system of running) system.spawn(pass);
      for (let n = sim.advance(frame.dt); n > 0; n--) for (const system of running) system.step(pass);
      // Compacted even with no smoke, so its drawing finds no puffs left alive
      for (const system of systems) system.compact(pass, sim.ahead);
      pass.end();
      if (burning) probe.capture(frame);
    },

    /** What a test reads: the cells lit and burnt out so far, the steps and the fire's seconds. */
    debug: () => ({ burning, lit, out, steps, seconds: fireTime, origin, houses: houses.map((house) => ({ caught: house.caught, gone: house.gone, of: house.burns.length })) }),

    /**
     * Reads the whole grid back, for a test: how far the burn reaches from the strike down the
     * wind, up it and to either side, in columns, how many cells it took and how many its water wet;
     * given points, how near the cells burning now come to any of them.
     */
    async shape(to: readonly (readonly [number, number])[] = []) {
      const words = await cells.read();
      const [sx, sz] = struck;
      const wind = Math.hypot(WIND[0], WIND[1]);
      const [wx, wz] = [WIND[0] / wind, WIND[1] / wind];
      const reach = { ahead: 0, behind: 0, left: 0, right: 0, cells: 0, wet: 0, burning: 0, closest: Infinity };
      words.forEach((word, i) => {
        if ((word & WET) !== 0) reach.wet++;
        if ((word & BURNT) === 0 && ((word >>> 8) & 0xff) === 0) return;
        if ((word & (WET | CLEARED)) !== 0) return;
        const [x, z] = [origin[0] + ((i % GRID) + 0.5) * CELL - sx, origin[1] + (Math.floor(i / GRID) + 0.5) * CELL - sz];
        if (((word >>> 8) & 0xff) !== 0 && (word & BURNT) === 0) {
          reach.burning++;
          for (const [px, pz] of to) reach.closest = Math.min(reach.closest, Math.hypot(x + sx - px, z + sz - pz));
        }
        const along = x * wx + z * wz;
        const across = -x * wz + z * wx;
        reach.ahead = Math.max(reach.ahead, along);
        reach.behind = Math.max(reach.behind, -along);
        reach.left = Math.max(reach.left, across);
        reach.right = Math.max(reach.right, -across);
        reach.cells++;
      });
      return reach;
    },

    initAsync: () => Promise.all([billows.initAsync(), lay.initAsync(), clear.initAsync(), strip.initAsync(), home.initAsync(), spread.initAsync(), commit.initAsync(), flare.initAsync(), fume.initAsync(), plume.initAsync(), ...systems.map((system) => system.initAsync())]),

    destroy() {
      for (const system of systems) system.destroy();
      billows.destroy();
      probe.destroy();
      sites.destroy();
      bareBits.destroy();
      next.destroy();
      counts.destroy();
      plumes.destroy();
      stepped.destroy();
      cells.destroy();
    },
  };
}

export type Fire = ReturnType<typeof create>;
